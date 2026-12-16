#!/bin/bash
#SBATCH -J BCE209
#SBATCH -c 30
#SBATCH --mem=120G
#SBATCH --gres=gpu:1
#SBATCH -o s209_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
export RUN="$PWD/run_v21_s209_${SLURM_JOB_ID}"
mkdir "$RUN"
export PYTHONPATH="$PWD:$PWD/baselines:$PWD/scripts:$PYTHONPATH"
unset SMOKE SIDISH_GROUP SIDISH_OUTPUT_DIR SIDISH_PRETRAINED_DIR
export SIDISH_CONFIG="$PWD/config.local.json"
test -f "$SIDISH_CONFIG"
echo "$RUN"
(git rev-parse HEAD 2>/dev/null || echo "source archive") > "$RUN/revision.txt"
nvidia-smi
"$sidish_python" -c 'import torch;assert torch.cuda.device_count()==1 and torch.cuda.is_available()'
if [[ -z ${SIDISH_REFERENCE_DIR:-} ]]; then
    export HIST="$RUN/inputs"
    "$sidish_python" scripts/reference209.py
else
    export HIST="$(cd "$SIDISH_REFERENCE_DIR" && pwd)"
fi
export SIDISH_CONFIG="$RUN/A1.json"
"$sidish_python" scripts/bundle.py plan
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$sidish_python" baselines/clinical209.py & cpu=$!
"$sidish_python" scripts/bundle.py init A1 & p1=$!
"$sidish_python" scripts/bundle.py init A2 & p2=$!
wait "$p1"; wait "$p2"; wait "$cpu"
"$sidish_python" scripts/bundle.py init A0 B1_1 B1_2 B2_1 B2_2 C1 C2 S0 S1 S2 S3
for g in "A1 A2 A0" "B1_1 B1_2 B2_1 B2_2" "C1 C2" "S0 S1 S2 S3";do
    SIDISH_GROUP="$g" "$sidish_python" scripts/dispatch.py
done
"$sidish_python" baselines/compare.py --bundle
"$sidish_python" scripts/bundle.py report A1 A2 A0 B1_1 B1_2 B2_1 B2_2 C1 C2
(cd "$RUN"; "$sidish_python" "$SLURM_SUBMIT_DIR/baselines/make_table.py")
for n in A0 "$(cat "$RUN/selected.txt")";do
    export SIDISH_CONFIG=$RUN/$n.json
    arm=$("$sidish_python" -c 'import json,os;print(json.load(open(os.environ["SIDISH_CONFIG"]))["branches"][0])')
    "$sidish_python" scripts/qc.py "$arm" 209
    "$sidish_python" followup_41042/terminal.py 0
done
"$sidish_python" scripts/diagnose209.py
tar --exclude='*.pt' --exclude='clinical.npy' -czf "$RUN.tar.gz" "$(basename "$RUN")"
echo "COMPLETE $RUN.tar.gz"
