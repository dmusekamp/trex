import torch 
import math
from eqdistpde.eval import compute_poseidon_loss


def fully_autoregressive(model, ic, target, mask,
                          channel_slice_list):
    pred = model.rollout(ic, num_steps=target.shape[1] - 1,
                          mask=mask, return_ic=False)
    target_mask = mask[:, 1:]
    target = target[:, 1:]
    loss = compute_poseidon_loss(pred, target, target_mask, 
                                 channel_slice_list).mean()
    return loss


def curriculum(model, ic, target, mask, channel_slice_list, epoch,
                num_epochs):
    x = ic
    pred = []
    for t in range(0, target.shape[1]-1):
        x = model.rollout(x, num_steps=1, mask=mask, return_ic=False)
        pred.append(x)
        epoch_norm = epoch / num_epochs
        tstep_norm = 1/2 * (1.0 + math.tanh((epoch_norm - 0.5) / 0.2))
        tstep_ar = int(tstep_norm * target.shape[1])
        tstep_ar = min(target.shape[1], max(1, tstep_ar))
        if t >= tstep_ar:
            x = target[:, t+1:t+2]
    pred = torch.cat(pred, dim=1)
    loss = compute_poseidon_loss(pred, target[:, 1:], mask[:, 1:],
                                  channel_slice_list).mean()
    return loss

def n_step(model, ic, target, mask, channel_slice_list, num_steps):
    chunks = []
    chunk_idx = 0
    seq_len = num_steps + 1
    mask_chunks = []
    while chunk_idx + seq_len <= target.shape[1]:
        chunks.append(target[:, chunk_idx:chunk_idx+seq_len])
        mask_chunks.append(mask[:, chunk_idx:chunk_idx+seq_len])
        chunk_idx += num_steps
    target = torch.cat(chunks, dim=0)
    mask = torch.cat(mask_chunks, dim=0)
    ic = target[:,0:1]
    pred = model.rollout(ic, num_steps=target.shape[1] - 1, mask=mask, return_ic=False)
    loss = compute_poseidon_loss(pred, target[:, 1:], mask[:, 1:], 
                                 channel_slice_list).mean()
    return loss


