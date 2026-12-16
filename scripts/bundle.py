"""Instantiate isolated runs from the historical v2 data contract."""

from pathlib import Path
import os, json, subprocess, sys
from SIDISH.settings import sha, bulk_input

R = Path(os.environ["RUN"])
hist = Path(os.environ["HIST"])
old = hist / "reference"
orig = json.loads((old / "config.json").read_text())
prior = old / orig["output_dir"]
repo = Path(__file__).resolve().parents[1]
local = json.loads((repo / "config.local.json").read_text())
for key in ("data_dir", "labels_dir", "split_file"):
    orig[key] = str((repo / local[key]).resolve())
if any(local[k] != orig[k] for k in ("data_sha", "split_sha")):
    raise ValueError("Rebuild references against current data")
bulk_input(orig)


def read(k):
    return json.load(open("config_s209_" + k + ".json"))


A, B, C = map(read, ["combo", "head", "adapt"])
combo, low = A["branches"]


def plan():
    tree = hist / "trees"
    locked = json.loads((tree / "comparison_prediction_lock.json").read_text())
    assert len(locked) == 54 and all(sha(tree / p) == v for p, v in locked.items())
    runs = {}

    def add(name, arm, **updates):
        cfg = {**orig, **updates}
        cfg.update(
            branches=[arm],
            seeds=[209],
            max_workers=9,
            vram_per_worker_gb=6,
            fold_stride=1,
            split_file=orig["split_file"],
            device="cuda",
            data_dir=orig["data_dir"],
            labels_dir=orig["labels_dir"],
            output_dir=str(R / name),
        )
        parent = R / ("A2" if arm == low else "A1") if arm in A["branches"] else prior
        if name in ["A1", "A2"]:
            parent = None
        if parent:
            cfg["pretrained_dir"] = str(parent / "artifacts")
            if parent == prior:
                ref = json.loads((prior / "pretrain.json").read_text())[arm + "209"]
                path = parent / "artifacts" / ("B_" + arm + "_209") / "w0.pt"
                assert path.is_file() and sha(path) == ref["sha"]
        cfg["free_bits"] = A["free_bits"] if arm in A["branches"] else 0.0
        for k in ("split_file","labels_dir","data_dir","output_dir","pretrained_dir"):
            if cfg[k]:cfg[k]=os.path.relpath(cfg[k],R)
        runs[name] = cfg

    for name, arm in zip(["A1", "A2", "A0"], [combo, low, "Main"]):
        add(name, arm, save_cycle_vae=A["save_cycle_vae"], run_frozen=A["run_frozen"])
    for j, style in enumerate(B["styles"], 1):
        for k, arm in enumerate(B["branches"], 1):
            add(f"B{j}_{k}", arm, head_style=style)
    for j, (mode, wd) in enumerate(C["options"], 1):
        add(
            f"C{j}",
            C["branches"][0],
            freeze_mode=mode,
            decay=wd,
            head_lr=C["head_lr"],
            head_style=C["head_style"],
        )
    for j, arm in enumerate(["LN", "InputLN_LN", combo, low]):
        add("S" + str(j), arm, stack_oof=True, oof_only=True)
    for n, cfg in runs.items():
        (R / (n + ".json")).write_text(json.dumps(cfg, indent=2))
    (R / "plans.json").write_text(json.dumps(runs))
    print("PLAN", list(runs))


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        plan()
    else:
        plans = json.loads((R / "plans.json").read_text())
        for n in sys.argv[2:]:
            c = plans[n]
            if c["pretrained_dir"]:
                assert (
                    R / c["pretrained_dir"]
                    / ("B_" + c["branches"][0] + "_209")
                    / "w0.pt"
                ).is_file()
            os.environ["SIDISH_CONFIG"] = str(R / (n + ".json"))
            subprocess.run(
                [sys.executable, "scripts/" + sys.argv[1] + ".py"], check=True
            )
