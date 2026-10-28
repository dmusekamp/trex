import torch
import numpy as np
import wandb
from eqdistpde.batch_losses import fully_autoregressive
from eqdistpde.eval import BestModelSaver
from eqdistpde.eval import compute_poseidon_loss


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def calculate_noise(train_loader):
    # compute per-channel std over the full dataset (B, T, C, H, W) -> (1, 1, C, 1, 1)
    sum_sq = None
    sum_ = None
    count = 0
    for batch in train_loader:
        _, traj, *_ = batch
        x = traj.flatten(0, 1).float()  # (B*T, C, H, W)
        if sum_ is None:
            sum_ = x.sum(dim=(0, 2, 3))
            sum_sq = (x ** 2).sum(dim=(0, 2, 3))
        else:
            sum_ += x.sum(dim=(0, 2, 3))
            sum_sq += (x ** 2).sum(dim=(0, 2, 3))
        count += x.shape[0] * x.shape[2] * x.shape[3]
    mean = sum_ / count
    field_std = ((sum_sq / count - mean ** 2).clamp(min=0).sqrt())  # (C,)
    field_std = field_std.to(device).view(1, 1, -1, 1, 1)  # (1, 1, C, 1, 1)
    return field_std

@torch.no_grad()
def extend_rollout(teacher, train_dataset, batch_size, n_steps=100, num_train_steps=2, noise_std=0.0, 
                   noise_steps=10, start_everywhere=False, save_dir=None):
    """Simply  the teacher for a long time to get attractor data."""
    import os
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
    # get one batch of data
    trainloader_num_steps_orig = train_dataset.num_steps
    train_dataset.set_num_steps(train_dataset.max_num_time_steps)
    mask_ex = None
    if start_everywhere:
        
        mask_ex = train_dataset[0][-1] # assume not changing
        mask_ex = mask_ex.to(device)
        mask_ex = mask_ex.unsqueeze(0).repeat(batch_size,  1, 1)  # add batch  dim
        print("Using random_start loss, which allows starting anywhere in the trajectory.")
        train_dataset.set_num_steps(1)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    all_trajs = []
    all_mask = []
    all_ics = []

    field_std = calculate_noise(train_loader)

    seg_idx = 0
    for batch_idx, batch in enumerate(train_loader):
        ic, gt_traj, _, _, mask = batch
        ic = ic.to(device)
        actual_bs = ic.shape[0]
        step = 0
        while step < n_steps:
            traj = teacher.rollout(ic, num_steps=noise_steps, mask=mask, return_ic=True, mode="autoregressive")
            # save single trajectory segments for first batch only
            if save_dir is not None and batch_idx == 0:
                np.save(os.path.join(save_dir, f"segment_{seg_idx:04d}.npy"), traj[0].cpu().numpy())
                if batch_idx == 0:
                    np.save(os.path.join(save_dir, f"segment_{seg_idx:04d}_gt.npy"), gt_traj[0].cpu().numpy())
                seg_idx += 1
            # split into smaller chunks
            for start in range(0, n_steps - num_train_steps, 1):
                end = start + num_train_steps + 1
                if end > traj.shape[1]:
                    break
                all_trajs.append(traj[:, start:end].cpu())
                all_ics.append(traj[:, start:start+1].cpu()) 
                # assuming it stays constant
                if mask_ex is not None:
                    current_mask = mask_ex[:actual_bs, :num_train_steps+1]
                else:       
                    current_mask = mask[:, :num_train_steps+1]
                all_mask.append(current_mask.cpu())
            last = traj[:, -1:]  # (B, 1, C, H, W)
            ic = last + noise_std * field_std * torch.randn_like(last)
            ic[mask[:, :1]] = last[mask[:, :1]]  # don't add noise to masked regions
            step += noise_steps

    extended_traj = torch.cat(all_trajs, dim=0)
    print("Extended traj shape:", extended_traj.shape)
    extended_mask = torch.cat(all_mask, dim=0)
    extended_ics = torch.cat(all_ics, dim=0)
    extended_dataset = torch.utils.data.TensorDataset(extended_ics, extended_traj, extended_mask)
    extended_loader = torch.utils.data.DataLoader(extended_dataset,
                                                   batch_size=train_loader.batch_size, shuffle=True)
    train_dataset.set_num_steps(trainloader_num_steps_orig)
    return extended_loader


def trex(train_loader, train_dataset, val_loader, teacher,
                  student, optimizer, scheduler, num_epochs, eval_period, noise_std=0.0, noise_steps=10, 
                  ckpt_dir="ckpt", regenerate_every=None,  orig_loss_weight=0.0, n_steps=100, start_everywhere=False,
                  save_traj_dir=None, max_grad_norm=None):

    saver = BestModelSaver(ckpt_dir)

    num_steps_train_student = train_dataset.num_steps
    orig_batch_size = train_loader.batch_size
    steps_per_epoch = len(train_loader)  # based on original batch size
    ext_bs = orig_batch_size // 2 if orig_loss_weight > 0.0 else orig_batch_size

    extended_train_loader = extend_rollout(teacher, train_dataset, ext_bs, n_steps=n_steps, 
                                            noise_std=noise_std, noise_steps=noise_steps, 
                                            num_train_steps=num_steps_train_student,
                                            start_everywhere=start_everywhere,
                                            save_dir=save_traj_dir)

    gt_bs = orig_batch_size // 2 if orig_loss_weight > 0.0 else orig_batch_size
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=gt_bs, shuffle=True)

    orig_iter = iter(train_loader) if orig_loss_weight > 0.0 else None
    extended_iter = iter(extended_train_loader)
    batch_counter = 0
    for epoch in range(num_epochs):

        total_loss = 0.0
        total_loss_orig = 0.0
        if regenerate_every is not None and epoch % regenerate_every == 0 and epoch > 0:
            extended_train_loader = extend_rollout(teacher, train_dataset, ext_bs, n_steps=n_steps, noise_std=noise_std,
                                                        noise_steps=noise_steps, 
                                                        num_train_steps=num_steps_train_student,
                                                        start_everywhere=start_everywhere)
            extended_iter = iter(extended_train_loader)
            orig_iter = iter(train_loader) if orig_loss_weight > 0.0 else None

        for _ in range(steps_per_epoch):
            try:
                batch = next(extended_iter)
            except StopIteration:
                extended_iter = iter(extended_train_loader)
                batch = next(extended_iter)
            ic, traj, mask = batch
            ic = ic.to(device)
            traj = traj.to(device)
            mask = mask.to(device)

            if orig_loss_weight > 0.0:
                try:
                    orig_batch = next(orig_iter)
                except StopIteration:
                    orig_iter = iter(train_loader)
                    orig_batch = next(orig_iter)
                orig_ic, orig_traj, _, _, orig_mask = orig_batch
                orig_ic = orig_ic.to(device)
                orig_traj = orig_traj.to(device)
                orig_mask = orig_mask.to(device)

                n_ic = ic.shape[0]
                ic = torch.cat([ic, orig_ic], dim=0)
                assert orig_traj.shape[1] == traj.shape[1], f"Traj length mismatch: extended {traj.shape[1]} vs gt {orig_traj.shape[1]}"
                traj = torch.cat([traj, orig_traj], dim=0)
                mask = torch.cat([mask, orig_mask], dim=0)

                pred = student.rollout(ic, num_steps=traj.shape[1] - 1,
                                    mask=mask, return_ic=False)
                target_mask = mask[:, 1:]
                target = traj[:, 1:]
                loss = compute_poseidon_loss(pred[:n_ic], target[:n_ic], target_mask[:n_ic], 
                                            train_dataset.channel_slice_list)

                loss_orig = compute_poseidon_loss(pred[n_ic:], target[n_ic:], target_mask[n_ic:], 
                                            train_dataset.channel_slice_list)
                loss = orig_loss_weight * loss_orig + loss
                total_loss_orig += loss_orig.item() * len(orig_ic)
            else:
                loss = fully_autoregressive(student, ic, traj,  mask, train_dataset.channel_slice_list)

            optimizer.zero_grad()
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm)
            optimizer.step()
            total_loss += loss.item() * len(ic)
            batch_counter += 1

        wandb.log({"train/loss": total_loss / len(train_dataset),
                   "train/loss_orig": total_loss_orig / len(train_dataset),
                   "train/epoch": epoch})
        print(f"Epoch {epoch}, Loss: {total_loss / len(train_dataset)}")
        if epoch % eval_period == 0:
            saver(epoch, student, val_loader, batch_counter)
        
        scheduler.step()
        
def train_ic_only(train_loader, train_ic_dataset, train_ic_loader, train_dataset, 
                  teacher, student, optimizer, scheduler,  num_epochs, eval_period, saver, 
                  val_loader, num_trajectories, num_train_steps, regenerate_every=10, max_grad_norm=None):

    max_batches = len(train_loader) * num_epochs 
    num_batches = 0

    total_loss = 0.0
    batch_counter = 0
    for epoch in range(num_epochs):
        if epoch % regenerate_every == 0:
            selected_trajs = 0
            with torch.no_grad():
                all_ics = []
                all_trajs = []
                all_mask = []
                for batch in train_ic_loader:
                    ic, mask, t = batch
                    ic = ic[:num_trajectories - selected_trajs].to(device)
                    mask = mask[:num_trajectories - selected_trajs].to(device)
                    
                    # autoregressive rollout here to be the same as trex
                    traj = teacher.rollout(ic, num_steps=train_dataset.max_num_time_steps,
                                                    mask=mask, return_ic=True, mode="autoregressive" )
                    

                    for start in range(0, traj.shape[1] - num_train_steps, 1):
                        end = start + num_train_steps + 1
                        if end > traj.shape[1]:
                            break
                        all_trajs.append(traj[:, start:end].cpu())
                        all_ics.append(traj[:, start:start+1].cpu()) 
                        # assuming it stays constant
                        all_mask.append(mask[:, :num_train_steps+1].cpu())
                    selected_trajs += len(ic)
                    if selected_trajs >= num_trajectories:
                        break
                extended_traj = torch.cat(all_trajs, dim=0)
                extended_mask = torch.cat(all_mask, dim=0)
                extended_ics = torch.cat(all_ics, dim=0)
                extended_dataset = torch.utils.data.TensorDataset(extended_ics, extended_traj, extended_mask)
                extended_loader = torch.utils.data.DataLoader(extended_dataset,
                                                            batch_size=train_loader.batch_size, shuffle=True)

        for batch in extended_loader:
            ic, traj,  mask = batch
            ic = ic.to(device)
            traj = traj.to(device)
            mask = mask.to(device)
            loss = fully_autoregressive(student, ic, traj,  mask,
                        train_dataset.channel_slice_list)
            optimizer.zero_grad()
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm)
            optimizer.step()
            total_loss += loss.item() * len(ic)
            batch_counter += 1
        
        wandb.log({"train/loss": total_loss / len(train_dataset), 
                "train/loss_orig": 0, 
                "train/epoch": epoch})
        
        print(f"Epoch {epoch}, Loss: {total_loss / len(train_dataset)}")
        
        if epoch % eval_period == 0:
            saver(epoch, student, val_loader, batch_counter)
            
        scheduler.step()