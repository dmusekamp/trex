import torch
import numpy as np
import random
import os
import wandb
from scOT.model import ScOT
from omegaconf import OmegaConf, DictConfig
import hydra 
from eqdistpde.model_wrapper import PoseidonWrapper, get_model
from eqdistpde.poseidon_data_interface import get_data
from eqdistpde.eval import num_params, eval, BestModelSaver, multistep_inference_time
from eqdistpde.batch_losses import fully_autoregressive, n_step, curriculum
from eqdistpde.trex import trex, train_ic_only
from eqdistpde.feature_based import train_feature_based
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


@hydra.main(version_base="1.3.2", config_path="config", config_name="distill")
def main(cfg: DictConfig):

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    run = wandb.init(
        project=cfg.wandb.project,
        name=cfg.wandb.name,
        group=cfg.wandb.group,
        config=OmegaConf.to_container(cfg)
    )

    train_dataset, train_loader, train_ic_dataset, train_ic_loader, val_dataset, val_loader, tst_dataset, tst_loader = get_data(cfg)


    student = get_model(cfg, train_dataset).to("cpu")
    teacher = get_teacher(cfg, val_dataset).to("cpu")
    optimizer = hydra.utils.instantiate(cfg.optimizer, params=student.parameters())
    scheduler = hydra.utils.instantiate(cfg.scheduler, optimizer=optimizer)
    autoreg_bef = teacher.autoregressive


    student = student.to(device)
    teacher = teacher.to("cpu")
    multistep_inference_time("student", val_dataset, student, 64)
    student = student.to("cpu")
    teacher = teacher.to(device)
    teacher.autoregressive = True
    multistep_inference_time("teacher_autoreg", val_dataset, teacher, 64)
    teacher.autoregressive = False
    multistep_inference_time("teacher_nonautoreg", val_dataset, teacher, 64)
    teacher.autoregressive = autoreg_bef
    student = student.to(device)

    print(f"Number of student parameters: {num_params(student)}")
    print(f"Number of teacher parameters: {num_params(teacher)}")
    log_dict = {
                "performance/params_student": num_params(student),
                "performance/params_teacher": num_params(teacher)}
    
    wandb.log(log_dict)
    
    eval(0, val_loader, teacher, "teacher_val")
    teacher.autoregressive = True
    eval(0, val_loader, teacher, "teacher_val_autoreg")
    teacher.autoregressive = autoreg_bef

    # Create checkpoint directory for best model
    ckpt_dir = cfg.ckpt_path if hasattr(cfg, 'ckpt_path') else "ckpt"
    distill_mode_name = cfg.distill_mode
    save_name = getattr(cfg, "savename", distill_mode_name)
    dataset_str = cfg.dataset.replace('.', '_')
    best_ckpt_dir = os.path.join(ckpt_dir, f"{cfg.teacher_type}_{dataset_str}_{cfg.num_trajectories}/{save_name}/data-{cfg.seed}")
    os.makedirs(best_ckpt_dir, exist_ok=True)
    saver = BestModelSaver(best_ckpt_dir)


    # train from gt data
    if cfg.distill_mode == "gt_only":
        batch_counter = 0
        for epoch in range(cfg.num_epochs):

            total_loss = 0.0
            for batch in train_loader:

                ic, traj, _, _, mask = batch
                ic = ic.to(device)
                target = traj.to(device)
                if cfg.batch_loss_mode == "n_step":
                    loss = n_step(student, ic, target, mask,
                                    train_dataset.channel_slice_list, cfg.num_steps_train)

                elif cfg.batch_loss_mode == "fully_autoregressive":
                    ic += torch.randn_like(ic) *  cfg.noise_std
                    loss = fully_autoregressive(student, ic, target, mask,
                                                train_dataset.channel_slice_list)
        
                elif cfg.batch_loss_mode == "curriculum":
                    loss = curriculum(student, ic, target, mask,
                                    train_dataset.channel_slice_list, epoch, cfg.num_epochs)

                else:
                    raise ValueError(f"Unknown training_data_mode: {cfg.batch_loss_mode}")
                

                optimizer.zero_grad()
                loss.backward()
                if cfg.get("max_grad_norm", None) is not None:
                    torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.max_grad_norm)
                optimizer.step()
                total_loss += loss.item() * len(ic)
                batch_counter += 1
            
            wandb.log({"train/loss": total_loss / len(train_dataset), "train/epoch": epoch})
            print(f"Epoch {epoch}, Loss: {total_loss / len(train_dataset)}")
            if epoch % cfg.eval_period == 0:
                saver(epoch, student, val_loader, batch_counter)
            
            scheduler.step()

    elif cfg.distill_mode.startswith("feat"):
        train_feature_based(cfg.feature_loss_weight, cfg.num_epochs, student, teacher, train_loader, train_dataset,
                        val_loader, optimizer, scheduler, saver, train_dataset.channel_slice_list, cfg.eval_period,
                        max_grad_norm=cfg.get("max_grad_norm", None))

    elif cfg.distill_mode == "ic_only":

        train_ic_only(train_loader, train_ic_dataset, train_ic_loader, train_dataset, 
                  teacher, student, optimizer, scheduler,  cfg.num_epochs, cfg.eval_period, saver, 
                  val_loader, cfg.num_trajectories, cfg.num_steps_train, regenerate_every=cfg.regenerate_every,
                  max_grad_norm=cfg.get("max_grad_norm", None))

    elif cfg.distill_mode == "trex":
        if cfg.get("save_trex_trajs", False):
            save_traj_dir = best_ckpt_dir
        else:
            save_traj_dir = None
        trex(train_loader, train_dataset, val_loader, teacher,
                  student, optimizer, scheduler, cfg.num_epochs, cfg.eval_period,
                  noise_std=cfg.noise_std, noise_steps=cfg.noise_steps, 
                  ckpt_dir=best_ckpt_dir, regenerate_every=cfg.regenerate_every,
                  orig_loss_weight=cfg.orig_loss_weight,
                  max_grad_norm=cfg.get("max_grad_norm", None),
                  n_steps=cfg.trex_n_steps, start_everywhere=cfg.start_everywhere,
                  save_traj_dir=save_traj_dir)
    else: 
        raise ValueError(f"Unknown distill_mode: {cfg.distill_mode}")
    
    autoreg_bef = teacher.autoregressive
    # final eval on test
    teacher.autoregressive = False
    eval(0, tst_loader, teacher, "teacher_test")
    teacher.autoregressive = True
    eval(0, tst_loader, teacher, "teacher_test_autoreg")
    teacher.autoregressive = autoreg_bef
    eval(0, tst_loader, student, "student_test", plot_preds=False)

    

    # Save final model
    final_save_path = os.path.join(best_ckpt_dir, "final_model")
    os.makedirs(final_save_path, exist_ok=True)
    torch.save(student.model.state_dict(), os.path.join(final_save_path, "pytorch_model.bin"))
    # Also save config if available
    if hasattr(student.model, 'config'):
        student.model.config.save_pretrained(final_save_path)
    print(f"Saved final student model to {final_save_path}")
    wandb.log({"checkpoints/final_model_path": final_save_path})


if __name__ == "__main__":
    main()
