#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
if [[ ${1:-} == --config ]]; then
    export SIDISH_CONFIG="$2"
    shift 2
fi
export SIDISH_CONFIG="$("$sidish_python" -c 'import os; from pathlib import Path; from SIDISH import settings; print(Path(os.environ.get("SIDISH_CONFIG",Path(settings.__file__).parents[1]/"config.json")).resolve())')"
job_settings=$("$sidish_python" - <<'PY'
from SIDISH.settings import config
cfg = config()
print(cfg["output_dir"])
print(len(cfg["branches"])*len(cfg["seeds"])-1)
PY
)
output="${job_settings%$'\n'*}"
last_index="${job_settings##*$'\n'}"
mkdir -p "$output/logs"
export SIDISH_REPO="$sidish_repo"
submit() {
    sbatch --parsable --kill-on-invalid-dep=yes --output="$output/logs/%x_%A_%a.log" "$@"
}
gpu_args=(--gres "${SIDISH_GPU_GRES:-gpu:1}")
cpu_args=()
if [[ -n ${SIDISH_GPU_PARTITION:-} ]]; then
    gpu_args+=(--partition "$SIDISH_GPU_PARTITION")
fi
cpu_partition="${SIDISH_CPU_PARTITION:-${SIDISH_GPU_PARTITION:-}}"
if [[ -n $cpu_partition ]]; then
    cpu_args+=(--partition "$cpu_partition")
fi
if [[ -n ${SIDISH_SLURM_ACCOUNT:-} ]]; then
    gpu_args+=(--account "$SIDISH_SLURM_ACCOUNT")
    cpu_args+=(--account "$SIDISH_SLURM_ACCOUNT")
fi
init=$(submit "${gpu_args[@]}" -c 6 --mem=48G -J sidish_init --wrap='bash "$SIDISH_REPO/scripts/run_local.sh" init')
train=$(submit "${gpu_args[@]}" -c 30 --mem=120G -J sidish_train --dependency="afterok:$init" --wrap='bash "$SIDISH_REPO/scripts/run_local.sh" train')
report=$(submit ${cpu_args[@]+"${cpu_args[@]}"} -c 6 --mem=24G -J sidish_report --dependency="afterok:$train" --wrap='bash "$SIDISH_REPO/scripts/run_local.sh" report')
ari=$(submit ${cpu_args[@]+"${cpu_args[@]}"} -c 4 --mem=16G -J sidish_ari --array="0-${last_index}%5" --dependency="afterok:$train" --wrap='bash "$SIDISH_REPO/scripts/run_local.sh" terminal "$SLURM_ARRAY_TASK_ID"')
collect=$(submit ${cpu_args[@]+"${cpu_args[@]}"} -c 2 --mem=8G -J sidish_collect --dependency="afterok:$report:$ari" --wrap='bash "$SIDISH_REPO/scripts/run_local.sh" collect')
printf '%s\n' "$init $train $report $ari $collect" | tee "$output/logs/jobs.txt"
