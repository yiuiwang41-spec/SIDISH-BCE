"""Resolve run configuration and validate the shared input contract."""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

def parse_variant(variant):
    parts=variant.split("_")
    names=dict(entry="InputLN",ln="LN",conditional="Donor",low_kl="LowKL",bulk_bn="BulkBN")
    if (set(parts)-set(names.values())-{"Main"} or len(set(parts))!=len(parts)
        or ("BulkBN" in parts and not variant.endswith("_BulkBN"))
        or ("Main" in parts and variant not in ("Main","Main_BulkBN"))):
        raise ValueError(variant)
    return {key:value in parts for key,value in names.items()}

DEFAULTS = dict(freeze_mode="none",run_frozen=False,save_cycle_vae=False,head_style="upstream", vae_dropout=0.1, head_dropout=0.2,
                free_bits=0., p1_optimizer="AdamW", p1_lr=1e-4,
                p1_weight_decay=.01, p1_decay_policy="all", fb_optimizer="Adam",
                fb_lr=1e-4, fb_weight_decay=0., fb_decay_policy="none",
                device="auto", train_cohort="SCAN")
PATHS = dict(data_dir="data", split_file="locked/B.json", pretrained_dir=None,
             string_dir=None, output_dir="run", labels_dir="labels")

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def config():
    path = Path(os.environ.get("SIDISH_CONFIG", Path(__file__).parents[1]/"config.json")).resolve()
    cfg = {**DEFAULTS, **json.loads(path.read_text())}
    for key, default in PATHS.items():
        value = os.environ.get("SIDISH_"+key.upper(), cfg.get(key, default))
        cfg[key] = str((path.parent / Path(value).expanduser()).resolve()) if value else None
    cfg["device"] = os.environ.get("SIDISH_DEVICE", cfg["device"])
    assert cfg["head_style"] in {"legacy", "upstream","mu_ln"}
    assert cfg["freeze_mode"] in {"none","all","first_layer"}
    for arm in cfg["branches"]:parse_variant(arm)
    assert cfg["branches"] and len(set(cfg["branches"])) == len(cfg["branches"])
    assert cfg["seeds"] and len(set(cfg["seeds"])) == len(cfg["seeds"])
    for key in ("vae_dropout","head_dropout"):
        assert 0 <= cfg[key] < 1
    assert math.isfinite(cfg["free_bits"]) and cfg["free_bits"] >= 0
    return cfg

def base(variant):
    return variant.removesuffix("_BulkBN")

def device(cfg):
    selected = cfg["device"]
    if selected not in {"auto", "cpu", "cuda"}:
        raise ValueError(selected)
    if selected == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable; using CPU", flush=True)
    return torch.device("cuda" if selected != "cpu" and torch.cuda.is_available() else "cpu")

def checked(path, expected=None):
    actual = sha(path)
    if expected and expected != actual:
        raise ValueError(f"SHA256 mismatch for {path}: {actual}")
    return actual

def bulk_input(cfg):
    data = Path(cfg["data_dir"])
    path = data/"B.npz"
    split = Path(cfg["split_file"])
    hashes = dict(data_sha=checked(path,cfg.get("data_sha")),
                  split_sha=checked(split,cfg.get("split_sha")))
    q = np.load(path)
    return q, json.loads(split.read_text()), hashes

def wu_metadata(cfg, ix):
    root = Path(cfg["data_dir"])
    obs = pd.read_table(root/"wu_obs.tsv",index_col=0)
    symbols = pd.read_table(root/"wu.tsv").symbol
    genes = pd.read_table(root/"B_panel.tsv").symbol
    assert obs.index.is_unique and obs.donor_id.notna().all()
    assert genes.is_unique and genes.notna().all() and symbols.is_unique
    assert ix.ndim == 1 and np.issubdtype(ix.dtype, np.integer)
    assert np.all((ix >= 0) & (ix < len(symbols)))
    assert np.array_equal(symbols.to_numpy()[ix],genes.to_numpy())
    return obs, genes.tolist(), sorted(obs.donor_id.astype(str).unique().tolist())

def metadata(cfg, variant, genes, donors):
    branch = base(variant)
    return dict(variant=variant, vae_architecture=branch, latent_dim=16,
                head_style=cfg["head_style"], vae_dropout=cfg["vae_dropout"],
                head_dropout=cfg["head_dropout"], free_bits=cfg["free_bits"],
                genes=genes, donor_order=donors)

def p1_contract(cfg, variant, seed, genes, donors, smoke=False):
    root = Path(cfg["data_dir"])
    return dict(variant=base(variant), seed=seed, genes=genes, donor_order=donors,
                training={k:cfg[k] for k in ("p1_optimizer","p1_lr","p1_weight_decay",
                          "p1_decay_policy","phase1_epochs","vae_dropout","free_bits")},
                inputs={f:sha(root/f) for f in ("wu.npz","wu_obs.tsv","wu.tsv","B_panel.tsv")},
                smoke=smoke)

def root(cfg, smoke=False):
    path = Path(cfg["output_dir"])
    return path/"smoke" if smoke else path
