# TREX

Code for the paper ["Distillation of Foundation Models for Time-dependent PDEs"](https://arxiv.org/abs/2608.11937) (NeurIPS 2026).

![TREX overview](overview.svg)

## Code Structure

The code consists of the following run scripts:

- `finetune_poseidon.py`: fine-tunes a pretrained Poseidon model on a downstream task (the teacher).
- `distill.py`: performs the distillation (TREX and baselines, selected via `config/subexp/`).
- `inference.py`: evaluates trained models.

The main methods, training and model interfaces are implemented in the eqdistpde folder:

- `eqdistpde/trex.py`: TREX (teacher rollout extension) training loop.
- `eqdistpde/model_wrapper.py`: teacher/student wrappers and student architectures; `equivariant_spectral.py` holds the shift-equivariant FNO, `unet_2d.py` the UNet.
- `eqdistpde/poseidon_data_interface.py`: datasets and loaders on top of the Poseidon data.
- `eqdistpde/`: also the losses (`batch_losses.py`), relational KD baseline (`feature_based.py`) and evaluation (`eval.py`).


This repository also uses code from [Poseidon](https://github.com/camlab-ethz/poseidon) in `scOT/` and from [PDEArena](https://github.com/pdearena/pdearena) in `pdearena/`.

## Installation
```
conda env create -f environment.yml
```



## Workflow


The example uses the NS-PwC task (`fluids.incompressible.PiecewiseConstants`) with 4 training trajectories and data seed 20.

### 1. Download data
Download a downstream task from [Poseidon](https://github.com/camlab-ethz/poseidon) (Hugging Face collection `camlab-ethz`). The datasets come in chunks that are assembled into a single file with the `assemble_data.py` script shipped with each dataset:
```
huggingface-cli download camlab-ethz/NS-PwC --repo-type dataset --local-dir data/NS-PwC
python data/NS-PwC/assemble_data.py --input_dir data/NS-PwC --output_file data/NS-PwC.nc
```
The code expects the assembled file in `data/`, e.g. `data/NS-PwC.nc`.

### 2. Fine-tune the teacher
Fine-tune a pretrained Poseidon model on the task:
```
accelerate launch finetune_poseidon.py \
    --config config/train.yaml \
    --dataset fluids.incompressible.PiecewiseConstants \
    --modeltype L \
    --finetune_from camlab-ethz/Poseidon-L \
    --num_trajectories 4 \
    --seed 20 \
    --data_path data \
    --checkpoint_path ckpt \
    --wandb_project_name eq-dist-pde \
    --mask_rho
```
The teacher is saved to `ckpt/L_fluids_incompressible_PiecewiseConstants_4/data-20`.

### 3. Distill
Distill the teacher into a small student with TREX:
```
python distill.py +subexp=trex \
    dataset=fluids.incompressible.PiecewiseConstants \
    teacher_type=L \
    num_trajectories=4 \
    seed=20 \
    ++mask_rho=True
```
`dataset`, `teacher_type`, `num_trajectories` and `seed` must match the fine-tuning run so the teacher checkpoint is found.
The baselines from the paper use `+subexp=gt_only`, `+subexp=ic_only` and `+subexp=relational`.
The student architecture is set with `student=` (default `TFNO_small`; also `FNO`, `FNO_big`, `UNet2D`).


### SLURM
Example SLURM scripts for fine-tuning, distillation and inference are in [`slurm/`](slurm/). 
All scripts are run with plain bash and submit the jobs themselves, e.g. `bash slurm/distill.sh +subexp=trex teacher_type=L` for a single job or `bash slurm/distill_all.sh` for one job per configuration.
