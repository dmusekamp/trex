from eqdistpde.eval import compute_poseidon_loss
import torch
import wandb
import math
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def relational_kd_sketch(student_features, teacher_features):
    flattened_student = student_features.flatten(0, 1).flatten(1)  # (B*T, C*H*W*...)
    flattened_teacher = teacher_features.flatten(0, 1).flatten(1)  # (B*T, C*H*W*...)
    pairwise_dist_student = F.pairwise_distance(flattened_student.unsqueeze(1), flattened_student.unsqueeze(0), p=2)  # (B*T, B*T)
    pairwise_dist_teacher = F.pairwise_distance(flattened_teacher.unsqueeze(1), flattened_teacher.unsqueeze(0), p=2)  # (B*T, B*T)
    loss = F.huber_loss(pairwise_dist_student, pairwise_dist_teacher)
    return loss


class GaussianSketch:
    
    def __init__(self, input_dim, sketch_dim):
        proj = torch.randn((input_dim, sketch_dim), device=device,) / math.sqrt(sketch_dim)
        self.proj = proj
    
    def __call__(self, x):
        return x.matmul(self.proj)

def add_teacher_features(train_loader, teacher):
    
    with torch.no_grad():
        ics = []
        trajs = []
        masks = []
        teacher_feats_all = []
        teacher_sketch = None
        for batch_idx, batch in enumerate(train_loader):
            ic, traj, _, _, mask = batch
            ic = ic.to(device)
            target = traj.to(device)

            _, teacher_feats = teacher.rollout(ic, num_steps=traj.shape[1]-1,  mask=mask.to(ic.device), return_ic=False, 
                                                            return_features=True, mode="autoregressive")
            teacher_feat_shape = teacher_feats.shape
            teacher_feats = teacher_feats.flatten(0, 1).flatten(1)  # (B*T, C*H*W*...)
            if teacher_sketch is None:
                teacher_sketch = GaussianSketch(input_dim=teacher_feats.shape[-1], sketch_dim=512)
            teacher_feats = teacher_sketch(teacher_feats)  # (B*T, sketch_dim)
            teacher_feats = teacher_feats.reshape(teacher_feat_shape[0], teacher_feat_shape[1], -1)  # (B, T, sketch_dim)            
            
            teacher_feats_all.append(teacher_feats.cpu())
            ics.append(ic.cpu())
            trajs.append(traj.cpu())
            masks.append(mask.cpu())
    teacher_feats_all = torch.cat(teacher_feats_all, dim=0)
    ics = torch.cat(ics, dim=0)
    trajs = torch.cat(trajs, dim=0)
    masks = torch.cat(masks, dim=0)
    return ics, trajs, masks, teacher_feats_all

def train_feature_based(feature_loss_weight, num_epochs, student, teacher, train_loader, train_dataset,
                        val_loader, optimizer, scheduler, saver, channel_slice_list, eval_period,
                        max_grad_norm=None):

    ics, trajs, masks, teacher_feats_all = add_teacher_features(train_loader, teacher)
    
    dataloader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(ics, trajs, masks, teacher_feats_all),
        batch_size=train_loader.batch_size,
        shuffle=True,
        num_workers=train_loader.num_workers,
        pin_memory=train_loader.pin_memory,
    )
    student_sketch = None
    batch_counter = 0
    for epoch in range(num_epochs):

        total_loss = 0.0
        total_feat_loss = 0.0
        total_loss_orig = 0.0

        for batch_idx, batch in enumerate(dataloader):
            ic, traj, mask, teacher_feats = batch
            ic = ic.to(device)
            target = traj.to(device)
            teacher_feats = teacher_feats.to(device)

            
            pred, st_feats = student.rollout(ic, num_steps=target.shape[1] - 1,
                                mask=mask.to(ic.device), return_ic=False, return_features=True)
            st_shape = st_feats.shape

            st_feats = st_feats.flatten(0, 1).flatten(1)  # (B*T, C*H*W*...)
            if student_sketch is None:
                student_sketch = GaussianSketch(input_dim=st_feats.shape[-1], sketch_dim=512)
            st_feats = student_sketch(st_feats)  # (B*T, sketch_dim)
            st_feats = st_feats.reshape(st_shape[0], st_shape[1], -1)
            
            target_mask = mask[:, 1:]
            target = target[:, 1:]
            loss = compute_poseidon_loss(pred, target, target_mask, 
                                        channel_slice_list).mean()
            total_loss_orig += loss.item() * len(ic)
            feat_loss = relational_kd_sketch(st_feats, teacher_feats)
            loss += feature_loss_weight * feat_loss
            optimizer.zero_grad()
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm)
            optimizer.step()
            total_loss += loss.item() * len(ic)
            total_feat_loss += feat_loss.item() * len(ic)
            batch_counter += 1

        
        wandb.log({"train/loss": total_loss / len(train_dataset),
                    "train/feat_loss": total_feat_loss / len(train_dataset),
                    "train/orig_loss": total_loss_orig / len(train_dataset),
                    "train/epoch": epoch})
        print(f"Epoch {epoch}, Loss: {total_loss / len(train_dataset)}", 
            f"Feat Loss: {total_feat_loss / len(train_dataset)}", 
            f"Orig Loss: {total_loss_orig / len(train_dataset)}")
        if epoch % eval_period == 0:
            saver(epoch, student, val_loader, batch_counter)

        scheduler.step()
