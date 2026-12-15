"""Evaluate the locked Wu TNBC clustering protocol on saved VAE checkpoints."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy.sparse import load_npz
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from SIDISH.VAE_ARCHITECTURE import VAE

import os
from SIDISH.settings import config as load_config, root, bulk_input, wu_metadata, base
config = load_config()
output = root(config,os.getenv("SMOKE") == "1")
pretrain = json.loads((output/"pretrain.json").read_text())
q, folds, _ = bulk_input(config)
arms = [(arm, seed) for arm in config["branches"] for seed in config["seeds"]]
arm, seed = arms[int(sys.argv[1])]
architecture = base(arm)
source = pretrain[f"{architecture}{seed}"]
observations,genes,donors = wu_metadata(config,q["ix"])
counts = load_npz(Path(config["data_dir"])/"wu.npz")[:,q["ix"]].tocsr()
assert counts.shape == (len(observations),len(genes))
labels = observations.celltype_major.to_numpy()
decoder_batches = observations.donor_id.to_numpy()
model = VAE(len(genes),len(donors),architecture,config["vae_dropout"],config["free_bits"]).eval()
torch.set_num_threads(2)

def measure(path, state_key, fold):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if state_key == "model":
        assert digest == source["sha"]
    else:
        audit = json.loads(path.with_name(f"{fold}_0.json").read_text())
        assert checkpoint["fingerprint"] == audit["fingerprint"]
        assert checkpoint["dose"] == audit["dose"]
    model.load_state_dict(checkpoint[state_key])
    with torch.inference_mode():
        z = torch.cat([
            model.encoder(torch.from_numpy(counts[i:i+1024].toarray()).float().log1p())[0]
            for i in range(0, len(labels), 1024)
        ]).numpy()
    assert z.shape == (len(labels), 16) and np.isfinite(z).all()
    cells = sc.AnnData(z)
    sc.pp.neighbors(cells, n_neighbors=15, use_rep="X", random_state=209, transformer="sklearn")
    sc.tl.leiden(cells, resolution=0.3, random_state=209, flavor="igraph", directed=False, n_iterations=2)
    clusters = cells.obs.leiden.to_numpy()
    return dict(variant=arm, seed=seed, fold=fold, dose=checkpoint.get("dose", 0),
                clusters=len(set(clusters)), ARI=adjusted_rand_score(labels, clusters),
                NMI=normalized_mutual_info_score(labels, clusters),
                donor_NMI=normalized_mutual_info_score(decoder_batches, clusters), sha256=digest)

initial = measure(Path(source["source"]), "model", "phase1")
directory = output/"artifacts" / f"{arm}_{seed}"
rows = [initial]
for split in folds:
    tag = split["tag"]
    rows.append(measure(directory / f"{tag}_terminal.pt", "vae", tag))
table = pd.DataFrame(rows)
for metric in ("ARI", "NMI", "donor_NMI"):
    table["delta_" + metric] = table[metric] - initial[metric]
output = output/"followup_41042"/f"{arm}_{seed}.tsv"
output.parent.mkdir(exist_ok=True)
table.to_csv(output.with_suffix(".tmp"), sep="\t", index=False)
output.with_suffix(".tmp").replace(output)
