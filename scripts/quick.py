"""Small real-data integration run. The output is for troubleshooting only."""
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
cfg = json.loads((root / "config.local.json").read_text())
cfg.update(branches=["Main"], seeds=[209], output_dir="quick_run")
path = root / "config.quick.json"
with path.open("x") as f:
    json.dump(cfg, f, indent=2)
env = dict(os.environ, SMOKE="1", MAX_WORKERS="1", SIDISH_PYTHON=sys.executable)
subprocess.run(["bash", "scripts/run_local.sh", "--config", path, "full"], cwd=root, env=env, check=True)
