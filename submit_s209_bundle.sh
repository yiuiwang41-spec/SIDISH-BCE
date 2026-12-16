#!/bin/bash
#SBATCH -J BCE209
#SBATCH -A dingjun
#SBATCH -p g3
#SBATCH -c 30
#SBATCH --mem=120G
#SBATCH --gres=gpu:h100:1
#SBATCH -o s209_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HIST=${HIST:-$HOME/SIDISH} RUN=$PWD/run_v21_s209_${SLURM_JOB_ID}
mkdir "$RUN"
export PATH=$HOME/.conda/envs/sidish/bin:$PATH
source env.sh
deps=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["labels_dir"]+"/deps")' "$HIST/BRCA_SIDISH_BCE_v2/config_SCANB_20261215.json")
export PYTHONPATH="$PWD:$PWD/baselines:$PWD/scripts:$deps:$PYTHONPATH"
unset SMOKE
export SIDISH_CONFIG=$RUN/A1.json
echo "$RUN"
cat REVISION > "$RUN/revision.txt" || git rev-parse HEAD > "$RUN/revision.txt"
nvidia-smi
python -c 'import torch;assert torch.cuda.device_count()==1 and "H100" in torch.cuda.get_device_name()'
python scripts/bundle.py plan
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python baselines/clinical209.py & cpu=$!
python scripts/bundle.py init A1 & p1=$!
python scripts/bundle.py init A2 & p2=$!
wait "$p1"; wait "$p2"; wait "$cpu"
python scripts/bundle.py init A0 B1_1 B1_2 B2_1 B2_2 C1 C2 S0 S1 S2 S3
for g in "A1 A2 A0" "B1_1 B1_2 B2_1 B2_2" "C1 C2" "S0 S1 S2 S3";do
    SIDISH_GROUP="$g" python scripts/dispatch.py
done
python baselines/compare.py --bundle
python scripts/bundle.py report A1 A2 A0 B1_1 B1_2 B2_1 B2_2 C1 C2
(cd "$RUN"; python "$SLURM_SUBMIT_DIR/baselines/make_table.py")
for n in A0 "$(cat "$RUN/selected.txt")";do
    export SIDISH_CONFIG=$RUN/$n.json
    arm=$(python -c 'import json,os;print(json.load(open(os.environ["SIDISH_CONFIG"]))["branches"][0])')
    python scripts/qc.py "$arm" 209
    python followup_41042/terminal.py 0
done
python scripts/diagnose209.py
tar --exclude='*.pt' --exclude='clinical.npy' -czf "$RUN.tar.gz" "$(basename "$RUN")"
echo "COMPLETE $RUN.tar.gz"
