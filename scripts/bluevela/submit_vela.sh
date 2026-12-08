#!/bin/bash
# Submit a `vela-fsdp-pretrain` run on BlueVela SLURM (--account=slurm_grp_ebm).
#
# Usage:
#   scripts/bluevela/submit_vela.sh <config.yml> [gpus=8] [nodes=1] [partition=gpu-low] [qos=""] [time=24:00:00]
#
# Examples:
#   scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_bpe_cl100k_wsd.yml
#   scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_bpe_cl100k_zpd_lp.yml
#   scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_compact4k_conv_s1_zpd_lp.yml
#   scripts/bluevela/submit_vela.sh configs/auto_curriculum/ac_350M_compact4k_conv_s1_wsd.yml 2 1 gpu-low "" 02:00:00

set -euo pipefail

CONFIG=${1:?Usage: $0 <config.yml> [gpus=8] [nodes=1] [partition=gpu-low] [qos] [time=24:00:00]}
GPUS=${2:-8}
NODES=${3:-1}
PARTITION=${4:-gpu-low}
QOS=${5:-}
WALLTIME=${6:-24:00:00}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SBATCH_SCRIPT="${SCRIPT_DIR}/pretrain_vela.sbatch"

mkdir -p "${HOME}/slurm_logs"

JOB_NAME=$(basename "$CONFIG" .yml)
CPUS=$((GPUS * 8))
MEM=$((GPUS * 50))G
if [[ "$GPUS" -eq 1 ]]; then
    CPUS=16
    MEM=64G
fi

EXTRA_ARGS=()
if [[ -n "$QOS" ]]; then
    EXTRA_ARGS+=(--qos="$QOS")
fi

echo "Submitting ${JOB_NAME}: nodes=${NODES}, gres=gpu:${GPUS}, cpus=${CPUS}, mem=${MEM}, time=${WALLTIME}, partition=${PARTITION} ${QOS:+(qos=$QOS)}"
REPO_ROOT="$REPO_ROOT" sbatch \
    --account=slurm_grp_ebm \
    --partition="$PARTITION" \
    --job-name="$JOB_NAME" \
    --nodes="$NODES" \
    --gres="gpu:${GPUS}" \
    --cpus-per-task="$CPUS" \
    --mem="$MEM" \
    --time="$WALLTIME" \
    --output="${HOME}/slurm_logs/%x_%j.out" \
    --error="${HOME}/slurm_logs/%x_%j.err" \
    "${EXTRA_ARGS[@]}" \
    "$SBATCH_SCRIPT" "$CONFIG"
