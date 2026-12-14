#!/bin/bash
# Experiment v1 on one GPU. Submitted by submit.sh (preflight, then the full run).
# Many clusters also need a partition and an account; add them here if yours does:
#   #SBATCH --partition=<gpu partition>
#   #SBATCH --account=<account>
#SBATCH --job-name=v1-posttrain
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
ROOT=$PWD
MODE=${MODE:-full}
WORK=${WORK:-$ROOT/work-v1}
source env/bin/activate
export HF_HOME=$ROOT/hf_cache HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$WORK/logs"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$WORK/logs/gpu.txt"

# The default PyTorch wheel needs a recent NVIDIA driver. If this node's driver is older,
# switch to a wheel built for an older CUDA (once; the environment keeps it).
cuda_ok() { python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; }
if ! cuda_ok; then
  for cu in cu126 cu124 cu121; do
    echo "PyTorch cannot see the GPU; trying the $cu build"
    python -m pip install -q --force-reinstall --no-deps torch --index-url "https://download.pytorch.org/whl/$cu" || continue
    if cuda_ok; then break; fi
  done
  cuda_ok || { echo "PyTorch still cannot use the GPU on this node; stopping"; exit 1; }
fi
python -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.get_device_name(0))"
EXTRA=""
if [ "$MODE" = "preflight" ]; then EXTRA="--preflight"; fi
python clinical-posttrain/experiments/v1/run.py --work "$WORK" $EXTRA 2>&1 | tee -a "$WORK/logs/run.log"
