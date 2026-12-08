#!/bin/bash
#SBATCH --account=slurm_grp_ebm
#SBATCH --partition=gpu-low
#SBATCH --job-name=vela-pretrain
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/u/ndehmamy/slurm_logs/%x_%j.out
#SBATCH --error=/u/ndehmamy/slurm_logs/%x_%j.err
#
# BlueVela SLURM launch script for `thinkahead/dolomite-engine` (`vela-fsdp-pretrain`)
# Supports 350M/400M WSD, Softened ZPD+LP auto-curriculum, and Compact-4k Learned Tokenizer runs.
# Preferred entry point: scripts/bluevela/submit_vela.sh

set -euo pipefail
unset TMPDIR TEMP TMP

CONFIG=${1:?Usage: sbatch scripts/bluevela/pretrain_vela.sbatch <config.yml>}

# Locate repo root safely (SLURM copies the script to /var/spool/slurmd, so never use $0)
REPO="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
if [[ ! -d "${REPO}/lm_engine/training" ]]; then
    for cand in "/u/ndehmamy/Code/dolomite-engine-vela" "/proj/dmfexp/nima/Code/dolomite-engine"; do
        if [[ -d "${cand}/lm_engine/training" ]]; then
            REPO="$cand"
            break
        fi
    done
fi
cd "$REPO"
CONFIG=$(realpath "$CONFIG")

# Activate Python environment
if [[ -n "${ENV_ACTIVATE:-}" ]]; then
    source "$ENV_ACTIVATE"
elif [[ -f "${DOLOMITE_VENV:-/proj/dmfexp/nima/Code/nanoGPT-og/.venv}/bin/activate" ]]; then
    source "${DOLOMITE_VENV:-/proj/dmfexp/nima/Code/nanoGPT-og/.venv}/bin/activate"
fi

export PYTHONPATH="${REPO}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Per-job local caches to avoid shared-FS Triton/Inductor lock contention across concurrent arms
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_${SLURM_JOB_ID:-local}"
export TRITON_CACHE_DIR="/tmp/triton_${SLURM_JOB_ID:-local}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

# Battle-tested BlueVela NCCL / fabric settings
export NCCL_NVLS_ENABLE=0
export NCCL_SOCKET_IFNAME="ib,bond"
export NCCL_IB_CUDA_SUPPORT=1
export NCCL_IB_TIMEOUT=22
export NCCL_IB_RETRY_CNT=13
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT_WAIT_SEC=600
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=600

NNODES=${SLURM_NNODES:-1}
GPUS_PER_NODE=$(nvidia-smi -L | wc -l)
MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
MASTER_PORT=$((25000 + (${SLURM_JOB_ID:-1000} % 10000)))

if [[ "$NNODES" -gt 1 ]]; then
    if [[ "${FORCE_TCP:-0}" = "1" ]] || [[ "${ALLOW_IB:-1}" = "0" ]]; then
        export NCCL_IB_DISABLE=1
    else
        unset NCCL_IB_DISABLE
        if command -v ibstat >/dev/null 2>&1; then
            _maj=$(for d in $(ibstat -l 2>/dev/null); do ibstat "$d" 2>/dev/null | grep -m1 'SM lid:' | awk '{print $3}'; done | sort | uniq -c | sort -rn | head -1 | awk '{print $2}')
            _hcas=$(for d in $(ibstat -l 2>/dev/null); do _s=$(ibstat "$d" 2>/dev/null | grep -m1 'SM lid:' | awk '{print $3}'); [[ "$_s" = "$_maj" ]] && printf '%s,' "$d"; done | sed 's/,$//')
            if [[ -n "$_hcas" ]]; then
                export NCCL_IB_HCA="$_hcas"
                echo "  NCCL_IB_HCA=${NCCL_IB_HCA} (majority IB subnet, SM lid ${_maj})"
            fi
        fi
    fi
fi

SAVE_PATH=$(awk '/save_path:/ {print $2; exit}' "$CONFIG" | tr -d '"'\''')
RUN_CONFIG="$CONFIG"
TOTAL_GPUS=$((NNODES * GPUS_PER_NODE))
if [[ "${AUTO_SCALE_GA:-0}" == "1" ]] && [[ "$TOTAL_GPUS" -gt 0 ]] && [[ "$TOTAL_GPUS" -ne 8 ]]; then
    mkdir -p "${SAVE_PATH:-/tmp}"
    SCALED_CFG="${SAVE_PATH:-/tmp}/runtime_ga_${TOTAL_GPUS}gpu_${SLURM_JOB_ID:-$$}.yml"
    python - "$RUN_CONFIG" "$SCALED_CFG" "$TOTAL_GPUS" <<'PY'
import sys, yaml
src, dst, ngpu = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = yaml.safe_load(open(src))
old_ga = int(cfg["training_parameters"]["gradient_accumulation_steps"])
num = old_ga * 8
assert num % ngpu == 0, f"Cannot exact-scale 8-GPU GA={old_ga} to {ngpu} GPUs"
new_ga = num // ngpu
cfg["training_parameters"]["gradient_accumulation_steps"] = new_ga
with open(dst, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print(f"AUTO_SCALE_GA: scaled gradient_accumulation_steps {old_ga} -> {new_ga} for {ngpu} GPUs")
PY
    RUN_CONFIG="$SCALED_CFG"
fi

if [[ -n "$SAVE_PATH" ]] && [[ -f "${SAVE_PATH}/latest_checkpointed_iteration.json" ]]; then
    if grep -qE "^load_args:" "$RUN_CONFIG"; then
        echo "RESUME: config already specifies load_args; resuming from ${SAVE_PATH}"
    else
        RESUME_CFG="${SAVE_PATH}/runtime_resume_${SLURM_JOB_ID:-$$}.yml"
        cp "$RUN_CONFIG" "$RESUME_CFG"
        printf "\nload_args:\n  load_path: %s\n" "$SAVE_PATH" >> "$RESUME_CFG"
        RUN_CONFIG="$RESUME_CFG"
        echo "RESUME: injected load_path=${SAVE_PATH} into ${RUN_CONFIG}"
    fi
fi

echo "============================================================"
echo "Job       : ${SLURM_JOB_NAME:-local} (ID=${SLURM_JOB_ID:-0}, partition=${SLURM_JOB_PARTITION:-local})"
echo "Host      : $(hostname)"
echo "Repo      : ${REPO}"
echo "Python    : $(which python) ($(python --version 2>&1))"
echo "Config    : ${RUN_CONFIG}"
echo "Nodes     : ${NNODES} x ${GPUS_PER_NODE} GPUs (MASTER=${MASTER_ADDR}:${MASTER_PORT})"
echo "Hostlist  : ${SLURM_JOB_NODELIST:-localhost}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "============================================================"

if [[ "$NNODES" -eq 1 ]]; then
    torchrun \
        --standalone \
        --nnodes=1 \
        --nproc_per_node="${GPUS_PER_NODE}" \
        -m lm_engine.training.train \
        --config "${RUN_CONFIG}"
else
    srun --kill-on-bad-exit=1 bash -c "
        mkdir -p '${TORCHINDUCTOR_CACHE_DIR}' '${TRITON_CACHE_DIR}'
        torchrun \
            --nnodes=${NNODES} \
            --nproc_per_node=${GPUS_PER_NODE} \
            --node_rank=\${SLURM_NODEID:-0} \
            --rdzv_id=${SLURM_JOB_ID:-101} \
            --rdzv_backend=c10d \
            --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
            -m lm_engine.training.train \
            --config ${RUN_CONFIG}
    "
fi
