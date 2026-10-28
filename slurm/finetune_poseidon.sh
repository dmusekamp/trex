#!/bin/bash
# Submit a single fine-tuning job, e.g. bash slurm/finetune_poseidon.sh fluids.incompressible.PiecewiseConstants

set -euo pipefail

mkdir -p slurm_logs

DATASET=${1:-fluids.incompressible.PiecewiseConstants}

sbatch \
    -p gpu \
    --gres=gpu:1 \
    --time=2-00:00:00 \
    --job-name=finetune \
    --output="slurm_logs/%x-%j.out" \
    --error="slurm_logs/%x-%j.err" \
    --wrap="accelerate launch finetune_poseidon.py --dataset ${DATASET} --config config/train.yaml --data_path data --checkpoint_path ckpt --wandb_project_name eq-dist-pde --mask_rho"
