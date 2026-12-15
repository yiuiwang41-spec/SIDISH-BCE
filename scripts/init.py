"""Prepare only the unique Phase 1 checkpoints required by this run."""
import json
import os
from pathlib import Path

import torch
from SIDISH import VAE
from SIDISH.settings import (base, bulk_input, checked, config, metadata,
                             p1_contract, root, sha, wu_metadata)
from SIDISH.SIDISH import save

def initialize(cfg, smoke=False):
    q, _, hashes = bulk_input(cfg)
    _, genes, donors = wu_metadata(cfg,q["ix"])
    output = root(cfg,smoke)
    output.mkdir(parents=True,exist_ok=True)
    manifest = {}
    data = None
    for arm in dict.fromkeys(map(base,cfg["branches"])):
        for seed in cfg["seeds"]:
            key = arm+str(seed)
            contract = p1_contract(cfg,arm,seed,genes,donors,smoke)
            folder = output/"artifacts"/f"B_{arm}_{seed}"
            path = folder/"w0.pt"
            legacy = None
            if not path.exists() and cfg["pretrained_dir"] and not smoke:
                candidate = Path(cfg["pretrained_dir"])/folder.name/"w0.pt"
                if candidate.exists():
                    path = candidate
                    legacy = cfg.get("legacy_pretrain",{}).get(key)
            if not path.exists():
                folder.mkdir(parents=True,exist_ok=True)
                if data is None:
                    data = VAE.load_wu(q["ix"],smoke,cfg)
                VAE.pretrain(*data,arm,seed,folder,contract,
                             metadata(cfg,arm,genes,donors),smoke,cfg)
            checkpoint = torch.load(path,map_location="cpu",weights_only=True)
            if "contract" in checkpoint:
                if checkpoint["contract"] != contract:
                    raise ValueError(f"Phase 1 input/settings mismatch: {path}")
            elif not (legacy and legacy.get("contract") == contract and
                      legacy.get("sha256") == sha(path) and
                      legacy.get("token") and legacy["token"] == checkpoint.get("token")):
                raise ValueError(f"Legacy checkpoint requires an audited contract, SHA256 and token: {path}")
            assert checkpoint["stage"] == 0
            assert checkpoint["epochs"] == (2 if smoke else cfg["phase1_epochs"])
            manifest[key] = {"source":str(path),"sha":sha(path),"contract":contract}
            print("P1", key, path, flush=True)
    save(output/"pretrain.json",manifest)
    print("INPUT HASHES", hashes, flush=True)

if __name__ == "__main__":
    initialize(config(), os.getenv("SMOKE") == "1")
