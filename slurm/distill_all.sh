#!/bin/bash

set -euo pipefail

mkdir -p slurm_logs

DATASETS=(
    "fluids.incompressible.PiecewiseConstants"
)
SEEDS=(20)
NUM_TRAJECTORIES_LIST=(4)
MODEL_TYPES=("L")
SUBCFG=("trex")

for dataset in "${DATASETS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        for num_trajectories in "${NUM_TRAJECTORIES_LIST[@]}"; do
            for model_type in "${MODEL_TYPES[@]}"; do
                for subcfg in "${SUBCFG[@]}"; do
                    dataset_short=$(echo "$dataset" | tr '.' '_')
                    job_name="${subcfg}_${model_type}_${dataset_short}_${num_trajectories}_s${seed}"

                    job_id=$(sbatch --parsable \
                        -p gpu \
                        --gres=gpu:1 \
                        --time=2-00:00:00 \
                        --job-name="$job_name" \
                        --output="slurm_logs/${job_name}-%j.out" \
                        --error="slurm_logs/${job_name}-%j.err" \
                        --wrap="python distill.py +subexp=${subcfg} wandb.group=${dataset} wandb.name=${job_name} seed=${seed} teacher_type=${model_type} dataset=${dataset} num_trajectories=${num_trajectories} ++mask_rho=True"  )

                    echo "Submitted ${job_name} as job ${job_id}"
                done
            done
        done
    done
done

echo "All jobs submitted."
