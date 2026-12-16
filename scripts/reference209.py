"""Build reference predictions from the checked-out version in an empty workspace."""

import json
import os
import subprocess
import sys
from pathlib import Path
from SIDISH.settings import config, bulk_input, sha

repo = Path(__file__).resolve().parents[1]
hist = Path(os.environ["HIST"]).resolve()
orig = config()
_, folds, _ = bulk_input(orig)
orig.update(seeds=[209], output_dir="run")
ref = hist / "reference"
ref.mkdir(parents=True, exist_ok=False)
spec = ref / "config.json"
for k in ("split_file","labels_dir","data_dir"):
    orig[k]=os.path.relpath(orig[k],ref)
spec.write_text(json.dumps(orig, indent=2))
env = dict(os.environ, SIDISH_CONFIG=str(spec))
for stage in ["init", "dispatch"]:
    subprocess.run(
        [sys.executable, repo / "scripts" / f"{stage}.py"], env=env, check=True
    )
for name, script in [("linear", "linear_lightgbm"), ("trees", "forest_xgboost")]:
    dest = hist / name
    (dest / "out").mkdir(parents=True)
    for i in range(len(folds)):
        subprocess.run(
            [sys.executable, repo / "baselines" / f"{script}.py", str(i)],
            env=env,
            cwd=dest,
            check=True,
        )
lock = {
    os.path.relpath(p, hist / "trees"): sha(p)
    for folder in [ref / "run", hist / "linear", hist / "trees"]
    for p in (folder / "out").glob("*.tsv")
}
if len(lock) != 54:
    raise RuntimeError("Incomplete reference set")
(hist / "trees" / "comparison_prediction_lock.json").write_text(
    json.dumps(lock, indent=2)
)
