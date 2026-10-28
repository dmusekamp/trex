#!/bin/bash

set -euo pipefail

mkdir -p slurm_logs


DATASETS=(
      "fluids.incompressible.PiecewiseConstants" 

)
SEEDS=(0  )
NUM_TRAJECTORIES_LIST=(16)
MODEL_TYPES=("L")
SUBCFG=("gt_only")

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
                        --wrap="python inference.py +subexp=${subcfg}  wandb.group=equivariant_${dataset} ++mask_rho=True wandb.name=${job_name} seed=${seed} ++ood_per_timestep=True ++eq_test=False teacher_type=${model_type} dataset=${dataset} num_trajectories=${num_trajectories}  "  )

                    echo "Submitted ${job_name} as job ${job_id}"
                done
            done
        done
    done
done

echo "All jobs submitted."
