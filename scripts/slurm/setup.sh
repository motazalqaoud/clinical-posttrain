#!/bin/bash
# One-time setup on a cluster login node (needs internet): Python environment, both
# packages, and a warm download cache so the GPU job does not wait on downloads.
#
#   bash clinical-posttrain/scripts/slurm/setup.sh
#
# Run it from the folder that holds clinical-eval/ and clinical-posttrain/. If your
# cluster provides Python through modules, load one first (e.g. `module load python`);
# Python 3.10 or newer is needed.
set -euo pipefail
cd "$(dirname "$0")/../../.."
ROOT=$PWD

PY=${PYTHON:-python3}
"$PY" - <<'PYCHECK'
import sys
if sys.version_info < (3, 10):
    sys.exit(f"Python 3.10+ needed, found {sys.version.split()[0]}: load a newer Python module first")
PYCHECK

if [ ! -d env ]; then "$PY" -m venv env; fi
source env/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q torch
python -m pip install -q -e "clinical-eval[hf]" -e "clinical-posttrain[train]"
python - <<'PYCHECK'
import torch, transformers, trl, datasets, peft, clinical_eval, clinical_posttrain
print("torch", torch.__version__, "| transformers", transformers.__version__, "| trl", trl.__version__)
print("clinical-eval", clinical_eval.__version__, "| clinical-posttrain", clinical_posttrain.__version__)
PYCHECK

export HF_HOME=$ROOT/hf_cache HF_HUB_DISABLE_TELEMETRY=1
python - <<'PYDL'
from datasets import load_dataset
from huggingface_hub import snapshot_download
for args in [("openlifescienceai/medmcqa",), ("GBaker/MedQA-USMLE-4-options",),
             ("qiaojin/PubMedQA", "pqa_labeled")]:
    load_dataset(*args)
    print("dataset ready:", args[0])
for repo in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]:
    snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    print("model ready:", repo)
PYDL
mkdir -p logs
echo "Setup done. Next: bash clinical-posttrain/scripts/slurm/submit.sh"
