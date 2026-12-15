import json
from pathlib import Path

import pandas as pd

import os
from itertools import product
from SIDISH.settings import config as load_config, root
config = load_config()
output = root(config,os.getenv("SMOKE") == "1")
dest = output/"followup_41042"
folds = json.loads(Path(config["split_file"]).read_text())
expected = set(product(config["branches"],config["seeds"],
                       ["phase1",*[f["tag"] for f in folds]]))
ari = pd.concat([pd.read_table(dest / f"{arm}_{seed}.tsv")
                 for arm in config["branches"] for seed in config["seeds"]])
assert len(ari) == len(expected)
assert set(ari[["variant","seed","fold"]].itertuples(index=False,name=None)) == expected
ari.to_csv(dest/"terminal_ari.tsv",sep="\t",index=False)
p = pd.read_table(output/"report"/"paired.tsv")
same_arm = p.left.str.split("/").str[0].eq(p.right.str.split("/").str[0])
groups = [
    ("Main − Main_BulkBN", p.left.eq("Main/Feedback") & p.right.eq("Main_BulkBN/Feedback")),
    ("Transfer − RandomInit", same_arm & p.left.str.endswith("/Transfer") & p.right.str.endswith("/RandomInit")),
    ("Feedback − Transfer", same_arm & p.left.str.endswith("/Feedback") & p.right.str.endswith("/Transfer")),
    ("Feedback − W1_matched", same_arm & p.left.str.endswith("/Feedback") & p.right.str.endswith("/W1_matched")),
]
selected = pd.concat([p.loc[mask].assign(contrast=name) for name, mask in groups])
n_arms = len(config["branches"])
has_control = "Main_BulkBN" in config["branches"]
n_contrasts = 3*n_arms - int(has_control) + int(has_control and "Main" in config["branches"])
metrics = pd.read_table(output/"report"/"metrics.tsv")
assert len(selected) == metrics.cohort.nunique() * (len(config["seeds"])+1) * n_contrasts
assert not selected.duplicated(["cohort", "seed", "left", "right"]).any()
selected.to_csv(dest / "priority_paired.tsv", sep="\t", index=False)
