import torch
import time
import torch.nn as nn
import numpy as np
import wandb
import os
from scOT.metrics import relative_lp_error
import matplotlib.pyplot as plt

from finetune_poseidon import create_predictions_plot

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def compute_poseidon_loss(prediction, labels, pixel_mask, channel_slice_list, p=1):
    prediction = prediction.flatten(0, 1)
    labels = labels.flatten(0, 1)
    pixel_mask = pixel_mask.flatten(0, 1) if pixel_mask is not None else None

    if pixel_mask is not None:
        prediction[pixel_mask] = labels[pixel_mask].type_as(prediction)
    
    loss = None

    if p == 1:
        loss_fn = nn.functional.l1_loss
    elif p == 2:
        loss_fn = nn.functional.mse_loss
    else:
        raise ValueError("p must be 1 or 2")
    if channel_slice_list is not None:
        loss = torch.mean(
            torch.stack(
                [
                    loss_fn(
                        prediction[
                            :,
                            channel_slice_list[
                                i
                            ] : channel_slice_list[
                                i + 1
                            ],
                        ],
                        labels[
                            :,
                            channel_slice_list[
                                i
                            ] : channel_slice_list[
                                i + 1
                            ],
                        ],
                    )
                    / (
                        loss_fn(
                            labels[
                                :,
                                channel_slice_list[
                                    i
                                ] : channel_slice_list[
                                    i + 1
                                ],
                            ],
                            torch.zeros_like(
                                labels[
                                    :,
                                    channel_slice_list[
                                        i
                                    ] : channel_slice_list[
                                        i + 1
                                    ],
                                ]
                            ),
                        )
                        + 1e-10
                    )
                    for i in range(
                        len(channel_slice_list) - 1
                    )
                ]
            )
        )
    else:
        loss = loss_fn(prediction, labels)
    return loss


def compute_metrics(predictions, labels, pixel_mask, channel_list, printable_channel_description):

    predictions = predictions.flatten(0, 1)
    labels = labels.flatten(0, 1)
    pixel_mask = pixel_mask.flatten(0, 1) if pixel_mask is not None else None
    if pixel_mask is not None:
        predictions[pixel_mask] = labels[pixel_mask].type_as(predictions)
    output_dim = predictions.shape[1]
    predictions = predictions.cpu().numpy()
    labels = labels.cpu().numpy()


    def get_statistics(errors):
        median_error = np.median(errors, axis=0)
        mean_error = np.mean(errors, axis=0)
        std_error = np.std(errors, axis=0)
        min_error = np.min(errors, axis=0)
        max_error = np.max(errors, axis=0)
        return {
            "median_relative_l1_error": median_error,
            "mean_relative_l1_error": mean_error,
            "std_relative_l1_error": std_error,
            "min_relative_l1_error": min_error,
            "max_relative_l1_error": max_error,
        }

    error_statistics = [
        get_statistics(
            relative_lp_error(
                predictions[:, channel_list[i] : channel_list[i + 1]],
                labels[:, channel_list[i] : channel_list[i + 1]],
                p=1,
                return_percent=False,
            )
        )
        for i in range(len(channel_list) - 1)
    ]

    if output_dim == 1:
        error_statistics = error_statistics[0]
        return error_statistics
    else:
        mean_over_means = np.mean(
            np.array(
                [stats["mean_relative_l1_error"] for stats in error_statistics]
            ),
            axis=0,
        )
        mean_over_medians = np.mean(
            np.array(
                [stats["median_relative_l1_error"] for stats in error_statistics]
            ),
            axis=0,
        )
        error_statistics_ = {
            "mean_relative_l1_error": mean_over_means,
            "mean_over_median_relative_l1_error": mean_over_medians,
        }
        for i, stats in enumerate(error_statistics):
            for key, value in stats.items():
                error_statistics_[printable_channel_description[i] + "/" + key] = (
                    value
                )
        return error_statistics_


def poseidon_loss(pred, target, mask):
    total_loss = 0
    pred[mask] = 0
    target[mask] = 0
    
    for channel in range(pred.shape[2]):
        norm = torch.sum(target[:, :, channel].abs()) + 1e-10
        diff = torch.sum((pred[:, :, channel] - target[:, :, channel]).abs())
        total_loss += diff / norm

    return total_loss / pred.shape[2]


def channel_frame_rel_l1_loss(pred, target, mask):
    pred[mask] = 0
    target[mask] = 0
    norm = torch.sum(target.abs(), dim=(-1, -2)) + 1e-10
    diff = torch.sum((pred - target).abs(), dim=(-1, -2))
    return diff / norm   


def _build_eval_result_dict(all_pred, all_target, all_mask, channel_slice_list, printable_channel_description, batch_counter=None):
    all_frame_rel_l1 = channel_frame_rel_l1_loss(all_pred.clone(), all_target.clone(), all_mask.clone())

    last_frame_rel_l1 = all_frame_rel_l1[:, -1].mean().item()
    last_frame_rel_l1_median = all_frame_rel_l1[:, -1].median().item()

    rel_l1 = all_frame_rel_l1.mean().item()
    rel_l1_median = all_frame_rel_l1[:, -1].median().item()

    res = {
        "_not_orig_frame_rel_l1_mean": all_frame_rel_l1.mean().item(),
        "_not_orig_mean_last_frame_rel_l1": last_frame_rel_l1,
        "_not_orig_median_last_frame_rel_l1": last_frame_rel_l1_median,
        "_not_orig_mean_rel_l1": rel_l1,
        "_not_orig_median_rel_l1": rel_l1_median,
    }
    if batch_counter is not None:
        res["batch_counter"] = batch_counter

    all_timestep_metrics = compute_metrics(
        all_pred,
        all_target,
        all_mask,
        channel_slice_list,
        printable_channel_description,
    )
    last_time_step_metrics = compute_metrics(
        all_pred[:, -1:],
        all_target[:, -1:],
        all_mask[:, -1:],
        channel_slice_list,
        printable_channel_description,
    )
    res.update({"all_t/" + key: all_timestep_metrics[key] for key in all_timestep_metrics})
    res.update({"last_t/" + key: last_time_step_metrics[key] for key in last_time_step_metrics})
    return res


def eval_per_timestep(epoch, dataloader, model, prefix, wandb_log=True):
    """Evaluate model and log metrics separately for each rollout timestep.
    Useful for OOD evaluation where per-step error growth is the key signal.
    Logs the same metric family as `eval`, nested under <prefix>/t<T>/...
    """

    all_pred = []
    all_target = []
    all_mask = []
    with torch.no_grad():
        for batch in dataloader:
            ic, traj, grid, time, mask = batch
            traj = traj.to(device)
            mask = mask.to(device)
            pred = model.rollout(ic.to(device), traj.shape[1] - 1, mask=mask, return_ic=False)
            target = traj[:, 1:]
            target_mask = mask
            all_pred.append(pred.cpu())
            all_target.append(target.cpu())
            all_mask.append(target_mask[:, 1:].cpu())

    all_pred   = torch.cat(all_pred,   dim=0)   # (N, T, C, H, W)
    all_target = torch.cat(all_target, dim=0)
    all_mask   = torch.cat(all_mask,   dim=0)

    T = all_pred.shape[1]
    channel_list = dataloader.dataset.channel_slice_list
    ch_desc = dataloader.dataset.printable_channel_description

    log_dict = {prefix + "/epoch": epoch}
    for t in range(T):
        metrics_t = _build_eval_result_dict(
            all_pred[:, t:t+1],
            all_target[:, t:t+1],
            all_mask[:, t:t+1],
            channel_list,
            ch_desc,
        )
        for key, value in metrics_t.items():
            log_dict[f"{prefix}/t{t+1}/{key}"] = float(value)

    print(log_dict)
    if wandb_log:
        wandb.log(log_dict)
    return log_dict


def eval(epoch, dataloader, model, prefix, metric='', plot_preds=False, wandb_log=True, batch_counter=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    total_poseidon_err = 0.0
    count = 0
    all_frame_rel_l1 = []
    all_pred = []
    all_target = []
    all_mask = []
    with torch.no_grad():
        for batch in dataloader:
            ic, traj, grid, time, mask = batch
            traj = traj.to(device)
            mask = mask.to(device)

            pred = model.rollout(ic.to(device), traj.shape[1]-1, mask=mask, return_ic=False)

            target = traj[:, 1:]   
            target_mask = mask  

            poseidon_err = poseidon_loss(pred, target, target_mask[:, 1:])
            total_poseidon_err += poseidon_err.item() * len(ic)
            count += len(ic)
            all_frame_rel_l1.append(channel_frame_rel_l1_loss(pred, target,
                                                               target_mask[:, 1:]).cpu())
            all_pred.append(pred.cpu())
            all_target.append(target.cpu())
            all_mask.append(target_mask[:, 1:].cpu())
    
    res = _build_eval_result_dict(
        torch.cat(all_pred, dim=0),
        torch.cat(all_target, dim=0),
        torch.cat(all_mask, dim=0),
        dataloader.dataset.channel_slice_list,
        dataloader.dataset.printable_channel_description,
        batch_counter=batch_counter,
    )
    r2 = {
        prefix +"/epoch": epoch,
        }
    for key in res:
        r2[prefix +"/" + key] = res[key]

    print(r2)
    if wandb_log:
        wandb.log(r2)

    if metric != '':
        return r2[metric]


def vis_traj(traj, pred_traj, filename):
    plt.figure(figsize=(10, 5))

    for c in range(traj.shape[1]):
        for j in range(traj.shape[0]):
            # Arrange predicted and ground truth in alternating rows
            plt.subplot(2 * traj.shape[1], traj.shape[0], (c * 2 * traj.shape[0] + j + 1))
            plt.imshow(pred_traj[j, c].detach().cpu().numpy())
            plt.axis("off")
            plt.subplot(2 * traj.shape[1], traj.shape[0], (c * 2 + 1) * traj.shape[0] + j + 1)
            plt.imshow(traj[j, c].detach().cpu().numpy())
            plt.axis("off")
    plt.tight_layout(pad=0, h_pad=0, w_pad=0)
    np.save(filename + "_pred.npy", pred_traj.detach().cpu().numpy())
    np.save(filename + "_gt.npy", traj.detach().cpu().numpy())
    plt.savefig(filename, bbox_inches='tight', pad_inches=0)
    plt.close()


def inference_time(dataset, model, batch_size, *, warmup_batches: int = 10, timed_batches: int | None = 50, num_steps: int | None = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    use_cuda = (device.type == "cuda")
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        pin_memory=use_cuda,
    )

    def _sync():
        if use_cuda:
            torch.cuda.synchronize()
            
    
    # Warmup (not timed)
    with torch.inference_mode():
        for i, batch in enumerate(dataloader):
            if i >= warmup_batches:
                break
            ic, traj, _, _, mask = batch
            ic = ic.to(device, non_blocking=use_cuda)
            mask = mask.to(device, non_blocking=use_cuda)
            if num_steps is not None:
                 _ = model.rollout(ic, num_steps, mask=mask, return_ic=False)
            else:
                _ = model.rollout(ic, traj.shape[1] - 1, mask=mask, return_ic=False)
        _sync()

    # Reset peak memory stats before timed loop
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    # Timed loop
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        mem_without_model = torch.cuda.memory_allocated(device)
        model.cpu()
        torch.cuda.synchronize(device)
        mem_without_model = torch.cuda.memory_allocated(device)
        model.to(device)
        torch.cuda.synchronize(device)
        model_memory_mb = (torch.cuda.memory_allocated(device) - mem_without_model) / 1024 ** 2
        torch.cuda.reset_peak_memory_stats(device)
    else:
        model_memory_mb = None
    total_seconds = 0.0
    total_samples = 0

    with torch.inference_mode():
        for i, batch in enumerate(dataloader):
            if timed_batches is not None and i >= timed_batches:
                break
            ic, traj, _, _, mask = batch
            ic = ic.to(device, non_blocking=use_cuda)
            mask = mask.to(device, non_blocking=use_cuda)

            _sync()
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            if num_steps is not None:
                 _ = model.rollout(ic, num_steps, mask=mask, return_ic=False)
            else:
                _ = model.rollout(ic, traj.shape[1] - 1, mask=mask, return_ic=False)
            _sync()
            t1 = time.perf_counter()

            total_seconds += (t1 - t0)
            total_samples += 1

    peak_memory_mb = (
        torch.cuda.max_memory_allocated(device) / 1024 ** 2 if use_cuda else None
    )

    return total_seconds / max(total_samples, 1), peak_memory_mb, model_memory_mb


def multistep_inference_time(suffix, dataset, model, batch_size,  **kwargs):
    all_inf = []
    all_mem = []
    model_mem = None
    for n_steps in range(1, dataset.max_num_time_steps + 1):
        inf_time, mem, model_memory_mb = inference_time(dataset, model, batch_size, num_steps=n_steps, **kwargs)
        print(f"Inference time for {n_steps} steps: {inf_time:.4f} seconds, peak memory: {mem} MB, model memory: {model_memory_mb} MB")
        all_inf.append(inf_time)
        all_mem.append(mem)
        if model_mem is None:
            model_mem = model_memory_mb
        log_entry = {f"performance/inference_time_{suffix}": inf_time, f"performance/inference_time_{suffix}_n_steps": n_steps}
        if mem is not None:
            log_entry[f"performance/peak_memory_{suffix}"] = mem
        if model_memory_mb is not None:
            log_entry[f"performance/model_memory_{suffix}"] = model_memory_mb
        wandb.log(log_entry)
    return all_inf, all_mem


def num_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_equivariance(model, data_loader, channel_slice_list, n_rotations=10, suffix=""):
    model.eval()
    rot_loss = []
    gt_mean_abs_errors = []
    all_equivariance_pred = []
    all_equivariance_target = []
    all_equivariance_mask = []

    def _roll_batch_samplewise(batch_tensor, shift_y, shift_x):
        return torch.stack(
            [
                torch.roll(sample, shifts=(int(dy), int(dx)), dims=(-2, -1))
                for sample, dy, dx in zip(batch_tensor, shift_y, shift_x)
            ],
            dim=0,
        )

    with torch.no_grad():
        for idx, batch in enumerate(data_loader):
            ic, traj, grid, time, mask = batch
            num_steps = traj.shape[1] - 1
            traj = traj.to(device)
            mask = mask.to(device)
            ic = ic.to(device)
            mask = mask[:, 1:]
            pred = model.rollout(ic, num_steps=num_steps, mask=mask, return_ic=False)
            valid_mask = (~mask).unsqueeze(-1).unsqueeze(-1).expand_as(pred)
            gt_diff = (pred - traj[:, 1:]).abs()
            gt_mean_abs_errors.append(gt_diff.masked_select(valid_mask).mean().item())
            H, W = ic.shape[-2], ic.shape[-1]
            for i in range(n_rotations):
                shift_y = torch.randint(0, H, (ic.shape[0],), device=ic.device)
                shift_x = torch.randint(0, W, (ic.shape[0],), device=ic.device)
                ic_shift = _roll_batch_samplewise(ic, shift_y, shift_x)
                pred_shift = model.rollout(ic_shift, num_steps=num_steps, mask=mask, return_ic=False)

                pred_shift_unrolled = _roll_batch_samplewise(pred_shift, -shift_y, -shift_x)

                diff = (pred - pred_shift_unrolled).abs()
                loss = diff.masked_select(valid_mask).mean().item()
                rot_loss.append(loss)
                all_equivariance_pred.append(pred_shift_unrolled.cpu())
                all_equivariance_target.append(pred.cpu())
                all_equivariance_mask.append(mask.cpu())
            
            if idx > 3:
                break        
    rot_loss = np.array(rot_loss).mean()
    metric_suffix = f"_{suffix}" if suffix else ""
    log_dict = {f"equivariance_test/mean_abs_error{metric_suffix}": rot_loss,
                f"equivariance_test/mean_gt_abs_error{metric_suffix}": np.mean(gt_mean_abs_errors),
                f"equivariance_test/relative_equivariance_error{metric_suffix}": rot_loss / np.mean(gt_mean_abs_errors)
                }

    equivariance_eval_res = _build_eval_result_dict(
        torch.cat(all_equivariance_pred, dim=0),
        torch.cat(all_equivariance_target, dim=0),
        torch.cat(all_equivariance_mask, dim=0),
        channel_slice_list,
        data_loader.dataset.printable_channel_description,
    )
    log_dict.update(
        {
            f"equivariance_test/{key}{metric_suffix}": value
            for key, value in equivariance_eval_res.items()
        }
    )
    wandb.log(log_dict)
    
    print(f"Equivariance test losses: {rot_loss}")
    print(f"Mean absolute error on ground truth: {np.mean(gt_mean_abs_errors)}")
    print("relative equivariance error:", rot_loss / np.mean(gt_mean_abs_errors))


class BestModelSaver:
    def __init__(self, ckpt_dir, metric="student_eval/all_t/mean_over_median_relative_l1_error"):
        self.best_loss = float("inf")
        self.best_ckpt_dir = ckpt_dir
        self.metric = metric

    def __call__(self, epoch, student, val_loader, batch_counter):
        val_loss = eval(epoch, val_loader, student, "student_eval", self.metric, batch_counter=batch_counter)
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            save_path = os.path.join(self.best_ckpt_dir, "best_model")
            os.makedirs(save_path, exist_ok=True)
            torch.save(student.model.state_dict(), os.path.join(save_path, "pytorch_model.bin"))
            if hasattr(student.model, 'config'):
                student.model.config.save_pretrained(save_path)
            print(f"Saved best model at epoch {epoch} with loss {val_loss:.6f} to {save_path}")
            wandb.log({"checkpoints/best_loss": self.best_loss, "checkpoints/best_epoch": epoch})
            return True
        return False