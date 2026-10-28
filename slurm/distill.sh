#!/bin/bash
# Submit a single distillation job. Extra arguments are forwarded to distill.py,
# e.g. bash slurm/distill.sh +subexp=trex teacher_type=L

set -euo pipefail

mkdir -p slurm_logs

args=$(printf '%q ' "$@")

sbatch \
    -p gpu \
    --gres=gpu:1 \
    --time=2-00:00:00 \
    --job-name=distill \
    --output="slurm_logs/%x-%j.out" \
    --error="slurm_logs/%x-%j.err" \
    --wrap="python distill.py ++mask_rho=True ${args}"
