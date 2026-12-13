#!/bin/bash
# Submit a 64-Cluster Semantic + Configurable Proxy (`nats/byte`) `ZPD+LP` 350M run on BlueVela SLURM.
#
# Usage:
#   experiments/auto-curriculum/scripts/submit_350M_clustered64_vela.sh \
#       <config.yml> [gpus=8] [nodes=1] [partition=gpu-low] [qos=""] [time=24:00:00]
#
# Optional environment overrides (colleague-friendly):
#   PROXY_MODEL_ADDRESS=/path/to/ckpt_or_http_url \
#   PROXY_EVAL_MODE=online_paired_probe \
#   CLUSTER_INDEX_DIR=/proj/dmfexp/$USER/indices/granite_c64 \
#   AUTO_SCALE_GA=1 \
#   experiments/auto-curriculum/scripts/submit_350M_clustered64_vela.sh \
#       experiments/auto-curriculum/configs/ac_350M_bpe_cl100k_clustered64_proxy_zpd.yml 8 1 gpu-low

set -euo pipefail

CONFIG=${1:?Usage: $0 <config.yml> [gpus=8] [nodes=1] [partition=gpu-low] [qos] [time=24:00:00]}
GPUS=${2:-8}
NODES=${3:-1}
PARTITION=${4:-gpu-low}
QOS=${5:-}
WALLTIME=${6:-24:00:00}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTO_CURR_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${AUTO_CURR_DIR}/../.." && pwd)"
CONFIG_ABS="$(realpath "$CONFIG")"

mkdir -p "${HOME}/slurm_logs"

JOB_NAME=$(basename "$CONFIG_ABS" .yml)
CPUS=$((GPUS * 8))
MEM=$((GPUS * 50))G
if [[ "$GPUS" -eq 1 ]]; then
    CPUS=16
    MEM=64G
fi

EXTRA_SBATCH=()
if [[ -n "$QOS" ]]; then
    EXTRA_SBATCH+=(--qos="$QOS")
fi

echo "Submitting ${JOB_NAME}: nodes=${NODES}, gres=gpu:${GPUS}, cpus=${CPUS}, mem=${MEM}, time=${WALLTIME}, partition=${PARTITION} ${QOS:+(qos=$QOS)}"

sbatch \
    --account="${SLURM_ACCOUNT:-slurm_grp_ebm}" \
    --partition="$PARTITION" \
    --job-name="$JOB_NAME" \
    --nodes="$NODES" \
    --ntasks-per-node=1 \
    --gres="gpu:${GPUS}" \
    --cpus-per-task="$CPUS" \
    --mem="$MEM" \
    --time="$WALLTIME" \
    --requeue \
    --open-mode=append \
    --output="${HOME}/slurm_logs/%x_%j.out" \
    --error="${HOME}/slurm_logs/%x_%j.err" \
    --export="ALL,REPO_ROOT=${REPO_ROOT},AUTO_CURR_DIR=${AUTO_CURR_DIR},CONFIG_ABS=${CONFIG_ABS}" \
    "${EXTRA_SBATCH[@]}" \
    --wrap="bash -c '
set -euo pipefail
unset TMPDIR TEMP TMP
cd \"${REPO_ROOT}\"

if [[ -n \"\${ENV_ACTIVATE:-}\" ]]; then
    source \"\${ENV_ACTIVATE}\"
elif [[ -f \"\${DOLOMITE_VENV:-/proj/dmfexp/nima/Code/nanoGPT-og/.venv}/bin/activate\" ]]; then
    source \"\${DOLOMITE_VENV:-/proj/dmfexp/nima/Code/nanoGPT-og/.venv}/bin/activate\"
fi

export PYTHONPATH=\"${REPO_ROOT}:${AUTO_CURR_DIR}:\${PYTHONPATH:-}\"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR=\"/tmp/inductor_\${SLURM_JOB_ID:-local}\"
export TRITON_CACHE_DIR=\"/tmp/triton_\${SLURM_JOB_ID:-local}\"
mkdir -p \"\${TORCHINDUCTOR_CACHE_DIR}\" \"\${TRITON_CACHE_DIR}\"

export NCCL_NVLS_ENABLE=0
export NCCL_SOCKET_IFNAME=\"ib,bond\"
export NCCL_IB_CUDA_SUPPORT=1
export NCCL_IB_TIMEOUT=22
export NCCL_IB_RETRY_CNT=13
export NCCL_DEBUG=\"\${NCCL_DEBUG:-WARN}\"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT_WAIT_SEC=600
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=600

NNODES=\${SLURM_NNODES:-1}
GPUS_PER_NODE=\$(nvidia-smi -L | wc -l)
MASTER_ADDR=\$(scontrol show hostnames \"\${SLURM_JOB_NODELIST}\" | head -n 1)
MASTER_PORT=\$((25000 + (\${SLURM_JOB_ID:-1000} % 10000)))

RUN_CONFIG=\"${CONFIG_ABS}\"
SAVE_PATH=\$(awk \"/save_path:/ {print \\\$2; exit}\" \"\${RUN_CONFIG}\" | tr -d \"\\\"'\")
TOTAL_GPUS=\$((NNODES * GPUS_PER_NODE))
if [[ \"\${AUTO_SCALE_GA:-0}\" == \"1\" ]] && [[ \"\${TOTAL_GPUS}\" -gt 0 ]] && [[ \"\${TOTAL_GPUS}\" -ne 8 ]]; then
    mkdir -p \"\${SAVE_PATH:-/tmp}\"
    SCALED_CFG=\"\${SAVE_PATH:-/tmp}/runtime_ga_\${TOTAL_GPUS}gpu_\${SLURM_JOB_ID:-$$}.yml\"
    python - \"\${RUN_CONFIG}\" \"\${SCALED_CFG}\" \"\${TOTAL_GPUS}\" <<PY
import sys, yaml
src, dst, ngpu = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = yaml.safe_load(open(src))
old_ga = int(cfg[\"training_parameters\"][\"gradient_accumulation_steps\"])
num = old_ga * 8
assert num % ngpu == 0, f\"Cannot exact-scale 8-GPU GA={old_ga} to {ngpu} GPUs\"
cfg[\"training_parameters\"][\"gradient_accumulation_steps\"] = num // ngpu
with open(dst, \"w\") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PY
    RUN_CONFIG=\"\${SCALED_CFG}\"
fi

CLI_EXTRA=()
if [[ -n \"\${PROXY_MODEL_ADDRESS:-}\" ]]; then
    CLI_EXTRA+=(--proxy-model-address \"\${PROXY_MODEL_ADDRESS}\")
fi
if [[ -n \"\${PROXY_EVAL_MODE:-}\" ]]; then
    CLI_EXTRA+=(--proxy-eval-mode \"\${PROXY_EVAL_MODE}\")
fi
if [[ -n \"\${CLUSTER_INDEX_DIR:-}\" ]]; then
    CLI_EXTRA+=(--cluster-index-dir \"\${CLUSTER_INDEX_DIR}\")
fi
if [[ \"\${ENABLE_TASK_CROSSTALK:-}\" == \"1\" ]] || [[ \"\${ENABLE_TASK_CROSSTALK:-}\" == \"true\" ]]; then
    CLI_EXTRA+=(--enable-task-crosstalk)
elif [[ \"\${ENABLE_TASK_CROSSTALK:-}\" == \"0\" ]] || [[ \"\${ENABLE_TASK_CROSSTALK:-}\" == \"false\" ]]; then
    CLI_EXTRA+=(--no-enable-task-crosstalk)
fi

ENTRYPOINT=\"${AUTO_CURR_DIR}/train_clustered_proxy_zpd.py\"

if [[ \"\${NNODES}\" -eq 1 ]]; then
    torchrun --standalone --nnodes=1 --nproc_per_node=\"\${GPUS_PER_NODE}\" \
        \"\${ENTRYPOINT}\" --config \"\${RUN_CONFIG}\" \"\${CLI_EXTRA[@]}\"
else
    srun --kill-on-bad-exit=1 bash -c \"
        mkdir -p \${TORCHINDUCTOR_CACHE_DIR} \${TRITON_CACHE_DIR}
        torchrun --nnodes=\${NNODES} --nproc_per_node=\${GPUS_PER_NODE} \
            --node_rank=\\\${SLURM_NODEID:-0} --rdzv_id=\${SLURM_JOB_ID:-101} \
            --rdzv_backend=c10d --rdzv_endpoint=\${MASTER_ADDR}:\${MASTER_PORT} \
            \${ENTRYPOINT} --config \${RUN_CONFIG} \${CLI_EXTRA[*]}
    \"
fi
'"
