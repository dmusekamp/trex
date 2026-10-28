#!/bin/bash

set -euo pipefail

mkdir -p slurm_logs

DATASETS=(
    "fluids.compressible.RiemannKelvinHelmholtz"
)
SEEDS=(0)
NUM_TRAJECTORIES_LIST=(4 8 16 32)
MODEL_TYPES=("L")

for dataset in "${DATASETS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        for num_trajectories in "${NUM_TRAJECTORIES_LIST[@]}"; do
            for model_type in "${MODEL_TYPES[@]}"; do
                dataset_short=$(echo "$dataset" | tr '.' '_')
                job_name="ft_${model_type}_${dataset_short}_${num_trajectories}_s${seed}"

                job_id=$(sbatch --parsable \
                    -p gpu \
                    --gres=gpu:1 \
                    --time=2-00:00:00 \
                    --job-name="$job_name" \
                    --output="slurm_logs/${job_name}-%j.out" \
                    --error="slurm_logs/${job_name}-%j.err" \
                    --wrap=" accelerate launch finetune_poseidon.py --dataset ${dataset} --config config/train.yaml --data_path data --checkpoint_path ckpt --wandb_project_name eq-dist-pde --modeltype ${model_type} --seed ${seed} --num_trajectories ${num_trajectories} --finetune_from camlab-ethz/Poseidon-${model_type} --mask_rho")

                echo "Submitted ${job_name} as job ${job_id}"
            done
        done
    done
done

echo "All jobs submitted."
