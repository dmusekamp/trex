import torch
import numpy as np
import random
import os
import wandb
from scOT.model import ScOT
from omegaconf import OmegaConf, DictConfig
import hydra 
from eqdistpde.model_wrapper import PoseidonWrapper, get_model
from eqdistpde.poseidon_data_interface import get_data, PoseidonDataSet, build_poseidon_dataset_kwargs
from eqdistpde.eval import vis_traj, eval, eval_per_timestep, test_equivariance
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



def get_ood_loaders(cfg):
    """Build val and test loaders for the .out (OOD longer-horizon) variant of the dataset.
    Returns (ood_val_loader, ood_tst_loader) or (None, None) if dataset doesn't support .out."""
    ood_dataset_str = cfg.dataset + ".out"
    dataset_kwargs = build_poseidon_dataset_kwargs(cfg)
    try:
        ood_val = PoseidonDataSet(
            dataset=ood_dataset_str,
            which="val",
            data_path=cfg.data_path,
            num_trajectories=-1,
            **dataset_kwargs
        )
        ood_tst = PoseidonDataSet(
            dataset=ood_dataset_str,
            which="test",
            data_path=cfg.data_path,
            num_trajectories=-1,
            **dataset_kwargs
        )
        ood_val_loader = torch.utils.data.DataLoader(ood_val, batch_size=cfg.batch_size, shuffle=False)
        ood_tst_loader = torch.utils.data.DataLoader(ood_tst, batch_size=cfg.batch_size, shuffle=False)
        return ood_val_loader, ood_tst_loader
    except Exception as e:
        print(f"OOD dataset ({ood_dataset_str}) not available: {e}")
        return None, None


def get_teacher(cfg, dataset):
    print(dataset.time_step_size)
    ckpt_path = cfg.teacher_ckpt_path
    if ckpt_path is None:
        dataset_str = cfg.dataset.replace('.', '_')
        savename = cfg.get("teacher_savename", None)
        if savename:
            ckpt_path = f"ckpt/{cfg.teacher_type}_{dataset_str}_{cfg.num_trajectories}/{savename}/data-{cfg.seed}"
        else:
            ckpt_path = f"ckpt/{cfg.teacher_type}_{dataset_str}_{cfg.num_trajectories}/data-{cfg.seed}"
        print(ckpt_path)

    poseidon = PoseidonWrapper(ScOT.from_pretrained(ckpt_path), dt=dataset.time_step_size)
    poseidon.eval()
    poseidon.to(device)
    return poseidon

def load_model(load_best, best_ckpt_dir, student):

    if load_best:
        model_path = os.path.join(best_ckpt_dir, "best_model", "pytorch_model.bin")
    else:
        model_path = os.path.join(best_ckpt_dir, "final_model", "pytorch_model.bin")

    if os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location=device)
        state_dict.pop("_metadata", None)
        # Bypass neuralop's base_model.load_state_dict which unconditionally passes
        # assign= (requires PyTorch >= 2.1). Call nn.Module directly instead.
        torch.nn.Module.load_state_dict(student.model, state_dict, strict=True)
        print(f"Loaded  model from {model_path}")
    else:
        raise FileNotFoundError(f"No  model found at {model_path}")
    return student


@hydra.main(version_base="1.3.2", config_path="config", config_name="distill")
def main(cfg: DictConfig):

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    run = wandb.init(
        project=cfg.wandb.project,
        name=cfg.wandb.name,
        group="inf_" + cfg.wandb.group,
        config=OmegaConf.to_container(cfg)
    )

    train_dataset, train_loader, train_ic_dataset, train_ic_loader, val_dataset, val_loader, tst_dataset, tst_loader = get_data(cfg)

    student = get_model(cfg, train_dataset).to(device)
    teacher = get_teacher(cfg, val_dataset).to(device)



    # Load checkpoint directory for best model
    ckpt_dir = cfg.ckpt_path if hasattr(cfg, 'ckpt_path') else "ckpt"
    distill_mode_name = cfg.distill_mode
    dataset_str = cfg.dataset.replace('.', '_')

    save_name = getattr(cfg, "savename", distill_mode_name)
    best_ckpt_dir = os.path.join(ckpt_dir, f"{cfg.teacher_type}_{dataset_str}_{cfg.num_trajectories}/{save_name}/data-{cfg.seed}")
    
    if "trex" in distill_mode_name:
        load_best = False
    elif "ic_only" in distill_mode_name:
        load_best = False
    else:
        best_student = load_model(True, best_ckpt_dir, student)
        res_best_val = eval(0, val_loader, best_student, "student_eval", wandb_log=False, 
                            metric="student_eval/all_t/mean_over_median_relative_l1_error")

        last_student = load_model(False, best_ckpt_dir, student,
                                  )
        
        res_last_val = eval(0, val_loader, last_student, "student_eval", wandb_log=False,
                                  metric="student_eval/all_t/mean_over_median_relative_l1_error"
                            )
        if res_last_val < res_best_val:
            load_best = False
            print("Using last model (better val performance)")
        else:            
            load_best = True
            print("Using best model (better val performance)")

    student = load_model(load_best, best_ckpt_dir, student)

    
    autoreg_bef = teacher.autoregressive
    eval(0, val_loader, teacher, "teacher_val")
    teacher.autoregressive = True
    eval(0, val_loader, teacher, "teacher_val_autoreg")
    teacher.autoregressive = autoreg_bef
    
    autoreg_bef = teacher.autoregressive
    eval(0, tst_loader, teacher, "teacher_test")
    teacher.autoregressive = True
    eval(0, tst_loader, teacher, "teacher_test_autoreg")
    teacher.autoregressive = autoreg_bef
    
    if "eq_test" in cfg and cfg.eq_test:
        print("\nstudent equivariance test:")
        teacher.autoregressive = True
        test_equivariance(student, val_loader, 
                        train_dataset.channel_slice_list, suffix="student")
        print("\nteacher equivariance test:")
        test_equivariance(teacher, val_loader, 
                        train_dataset.channel_slice_list, suffix="teacher_autoreg")

        teacher.autoregressive = autoreg_bef

    
    eval(0, val_loader, student, "student_best_val")
    eval(0, tst_loader, student, "student_best_test")

    # ── Out-of-distribution evaluation (longer time horizon) ──────────────────
    ood_val_loader, ood_tst_loader = get_ood_loaders(cfg)
    if ood_val_loader is not None:
        autoreg_bef = teacher.autoregressive
        eval(0, ood_val_loader, teacher, "teacher_ood_val")
        teacher.autoregressive = True
        eval(0, ood_val_loader, teacher, "teacher_ood_val_autoreg")
        teacher.autoregressive = autoreg_bef

        autoreg_bef = teacher.autoregressive
        eval(0, ood_tst_loader, teacher, "teacher_ood_test")
        teacher.autoregressive = True
        eval(0, ood_tst_loader, teacher, "teacher_ood_test_autoreg")
        teacher.autoregressive = autoreg_bef

        eval(0, ood_val_loader, student, "student_best_ood_val")
        eval(0, ood_tst_loader, student, "student_best_ood_test")

        # per-timestep error curves for OOD (opt-in via cfg.ood_per_timestep)
        if getattr(cfg, "ood_per_timestep", False):
            autoreg_bef = teacher.autoregressive
            eval_per_timestep(0, ood_val_loader, teacher, "teacher_ood_val_per_t")
            eval_per_timestep(0, ood_tst_loader, teacher, "teacher_ood_test_per_t")
            teacher.autoregressive = True
            eval_per_timestep(0, ood_val_loader, teacher, "teacher_ood_val_autoreg_per_t")
            eval_per_timestep(0, ood_tst_loader, teacher, "teacher_ood_test_autoreg_per_t")
            teacher.autoregressive = autoreg_bef
            eval_per_timestep(0, ood_val_loader, student, "student_best_ood_val_per_t")
            eval_per_timestep(0, ood_tst_loader, student, "student_best_ood_test_per_t")
    
    
    # Create Rollout Visualizations
    val_batch = next(iter(val_loader))
    
    ic, traj, grid, time, mask = val_batch
    # traj: (B, T, C, H, W) -> take first sample -> (T, C, H, W)
    print("traj shape:", traj.shape)
    gt = traj.to(device)[0]
    pred = student.rollout(ic.to(device), traj.shape[1]-1, mask=mask.to(device), return_ic=True)[0]

    plot_path = os.path.join(best_ckpt_dir, "vis_traj_val.png")
    vis_traj(gt, pred, plot_path)
    wandb.log({"vis/val_trajectory": wandb.Image(plot_path)})
    print(f"Saved trajectory plot to {plot_path}")
    wandb.log({"vis/val_trajectory": wandb.Image(plot_path)})
    np.save(os.path.join(best_ckpt_dir, "gt_traj_val.npy"), gt.detach().cpu().numpy())
    np.save(os.path.join(best_ckpt_dir, "pred_traj_val.npy"), pred.detach().cpu().numpy())
    print(f"Saved trajectory plot to {plot_path}")

if __name__ == "__main__":
    main()