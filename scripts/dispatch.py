"""Dispatch every configured branch, seed and fold on the selected device."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from SIDISH.settings import config, device, root
import torch

def main():
    cfg = config()
    smoke = os.getenv("SMOKE") == "1"
    folders = root(cfg,smoke)/"logs"
    folders.mkdir(parents=True,exist_ok=True)
    n_folds = len(json.loads(Path(cfg["split_file"]).read_text()))
    tasks = [(arm,seed,",".join(map(str,range(start,min(start+2,n_folds)))))
             for seed in cfg["seeds"] for start in range(0,n_folds,2)
             for arm in cfg["branches"]]
    cpus = int(os.getenv("SLURM_CPUS_PER_TASK",str(os.cpu_count() or 1)))
    target = device(cfg)
    capacity = max(1,int(torch.cuda.mem_get_info()[0]/(11*2**30))) if target.type=="cuda" else 1
    workers = min(capacity,max(1,cpus//3),int(cfg.get("max_workers",7)))
    assert workers >= 1
    threads = str(max(1,cpus//workers)) if "SLURM_CPUS_PER_TASK" in os.environ else os.getenv("OMP_NUM_THREADS","2")

    def worker(task):
        arm,seed,parts = task
        log_path = folders/f"{arm}_{seed}_{parts.replace(',','_')}.log"
        print("TRAIN",arm,seed,parts,log_path,flush=True)
        with log_path.open("a") as log:
            env = {**os.environ,"OMP_NUM_THREADS":threads,"MKL_NUM_THREADS":threads,
                   "OPENBLAS_NUM_THREADS":threads,"SIDISH_DEVICE":target.type}
            subprocess.run([sys.executable,"-m","SIDISH.SIDISH",arm,str(seed),parts],
                           stdout=log,stderr=subprocess.STDOUT,check=True,env=env)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(worker,tasks))

if __name__ == "__main__":
    main()
