#!/bin/bash
# Submit the preflight (about 10 to 20 minutes) and, only if it succeeds, the full run.
#
#   bash clinical-posttrain/scripts/slurm/submit.sh
#
# Afterwards: `squeue -u $USER` shows the jobs; logs/ has their output. The results
# land in work-v1/results-v1.tgz.
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p logs
SB=clinical-posttrain/scripts/slurm/v1.sbatch
PRE=$(sbatch --parsable --export=ALL,MODE=preflight,WORK=$PWD/work-preflight "$SB")
FULL=$(sbatch --parsable --dependency=afterok:"$PRE" --kill-on-invalid-dep=yes --export=ALL,MODE=full,WORK=$PWD/work-v1 "$SB")
echo "preflight job $PRE; full run job $FULL (starts only if the preflight succeeds)"
echo "watch: squeue -u \$USER    logs: tail -f logs/v1-posttrain-$PRE.out"
