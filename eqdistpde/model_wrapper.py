import torch
from eqdistpde.equivariant_spectral import FNO
from eqdistpde.unet_2d import Unet2D


class PoseidonWrapper(torch.nn.Module):
    

    def __init__(self, poseidon_model, dt, autoregressive=False):
        super().__init__()
        self.model = poseidon_model
        self.autoregressive = autoregressive
        self.dt = dt


    def rollout(self, x, num_steps, mask, return_ic=False, return_features=False, mode="default"):
        """Args:
            x: (B, 1, C, H, W) initial condition
            num_steps: number of AR steps
            mask: (B, T+1, C) full per-sample, per-time, per-channel boolean mask
        """
        if mode == "default" and self.autoregressive or mode == "autoregressive":
            all_x = []
            all_feats = []
            if return_ic:
                all_x.append(x)
            for t in range(num_steps):
                prev_x = x
                x, feat = self._direct_pred(x, num_steps=1, return_ic=False,
                                                return_features=True)
                # Replace masked channels with their values from the previous input
                step_mask = mask[0, min(t, mask.shape[1] - 1)]  # (C,) — constant across time for current problems
                if step_mask.any():
                    x[:, :, step_mask] = prev_x[:, :, step_mask]
                all_x.append(x)
                if return_features:
                    all_feats.append(feat)
            pred = torch.cat(all_x, dim=1)
            if return_features:
                feats = torch.cat(all_feats, dim=1)
                return pred, feats
            return pred

        elif mode == "default" and not self.autoregressive or mode == "direct":
            return self._direct_pred(x, num_steps=num_steps, return_ic=return_ic,
                                     return_features=return_features, mask=mask)
        else:
            raise ValueError(f"Unknown rollout mode: {mode}")


    def _direct_pred(self, x, num_steps=1, return_ic=False, return_features=False, mask=None):
        final_step = num_steps + 1
        # expand t from shape (num_time,) to (batch, num_time)
        t = torch.arange(1, final_step) * self.dt
        t = t.unsqueeze(0).repeat(x.shape[0], 1).flatten()

        # per-time pixel input (will be stacked/flattened below)
        comb_input = x
        inputs_ = torch.concat([comb_input for time in range(1, final_step)], 1).flatten(0, 1)

        next_x = self.model.forward(pixel_values=inputs_, time=t,
                                    output_hidden_states=return_features, output_attentions=False)

        if return_features:
            feat = next_x.reshaped_hidden_states
            feat = feat[len(feat) // 2 + 1 ]
            feat = feat.view(x.shape[0], num_steps, *feat.shape[1:])  # b, num_steps, c, h, w
        next_x = next_x.output

        next_x = next_x.view(x.shape[0], num_steps, *next_x.shape[1:])

        if mask is not None:
            step_masks = mask
            if step_masks.shape[1] == num_steps + 1:
                step_masks = step_masks[:, 1:]

            for step_idx in range(min(num_steps, step_masks.shape[1])):
                step_mask = step_masks[:, step_idx]
                if step_mask.any():
                    next_x[:, step_idx] = torch.where(
                        step_mask.unsqueeze(-1).unsqueeze(-1),
                        x[:, 0],
                        next_x[:, step_idx],
                    )

        if return_ic:
            next_x = torch.concat([x, next_x], 1)

        if return_features:
            return next_x, feat
        
        return next_x


class FNOWithFeatures(FNO):


    def forward(self, x, output_shape=None, features=None):
        feat = None
        
        if output_shape is None:
            output_shape = [None] * self.n_layers
        elif isinstance(output_shape, tuple):
            output_shape = [None] * (self.n_layers - 1) + [output_shape]

        # append spatial pos embedding if set
        if self.positional_embedding is not None:
            x = self.positional_embedding(x)

        x = self.lifting(x)

        if self.domain_padding is not None:
            x = self.domain_padding.pad(x)

        for layer_idx in range(self.n_layers):
            x = self.fno_blocks(x, layer_idx, output_shape=output_shape[layer_idx])

        if self.domain_padding is not None:
            x = self.domain_padding.unpad(x)
        if features == "last_layer":
            feat = x

        
        x = self.projection(x)
        if features is not None:
            if feat is None:
                raise ValueError(features)
            return x, feat
        return x

class NeuralOperatorWrapper(torch.nn.Module):

    def __init__(self, model, ignore_channels_mask=None):
        super().__init__()
        self.model = model
        self.ignore_channels_mask = ignore_channels_mask

    def rollout(self, ic, num_steps, mask, return_ic=False, return_features=False, mode="default"):
        """Args:
            ic: (B, 1, C, H, W) initial condition
            num_steps: number of AR steps
            mask: (B, T+1, C) full per-sample, per-time, per-channel boolean mask
        """
        orig_ic = ic

        if self.ignore_channels_mask is not None and self.ignore_channels_mask.any():
            removed_channels = ic[:, 0, self.ignore_channels_mask]
            ic = ic[:, :, ~self.ignore_channels_mask]

        x = ic[:, 0]
        pred = []
        if return_ic:
            pred = [x]
        feats = []

        for t in range(num_steps):
            prev_x = x
            if return_features:
                delta, feat = self.model(x, features="last_layer")
                feats.append(feat)
            else:
                delta = self.model(x)

            x = delta + x
            # Apply mask: copy masked channels from previous step
            step_mask = mask[0, min(t, mask.shape[1] - 1)]
            if step_mask.any():
                x[:, step_mask] = prev_x[:, step_mask]
            pred.append(x)

        if self.ignore_channels_mask is not None and self.ignore_channels_mask.any():
            # re-insert ignored channels
            pred_with_ignored = []
            for p in pred:
                full_p = torch.zeros_like(orig_ic[:, 0])
                full_p[:, ~self.ignore_channels_mask] = p
                full_p[:, self.ignore_channels_mask] = removed_channels
                pred_with_ignored.append(full_p)
            pred = pred_with_ignored

        pred = torch.stack(pred, dim=1)

        if return_features:
            feats = torch.stack(feats, dim=1)
            return pred, feats
        return pred
    


class UNet2DWrapper(torch.nn.Module):
    """Wraps Unet2D to provide the same rollout interface as NeuralOperatorWrapper."""

    def __init__(self, model: Unet2D, ignore_channels_mask=None):
        super().__init__()
        self.model = model
        self.ignore_channels_mask = ignore_channels_mask

    def rollout(self, ic, num_steps, mask, return_ic=False, return_features=False, mode="default"):
        """Args:
            ic: (B, 1, C, H, W) initial condition
            num_steps: number of AR steps
            mask: (B, T+1, C) full per-sample, per-time, per-channel boolean mask
        """
        orig_ic = ic

        if self.ignore_channels_mask is not None and self.ignore_channels_mask.any():
            removed_channels = ic[:, 0, self.ignore_channels_mask]
            ic = ic[:, :, ~self.ignore_channels_mask]

        # ic: (B, 1, C, H, W) — Unet2D expects (B, T, C, H, W) with T=time_history=1
        x = ic  # keep the time dimension; shape (B, 1, C, H, W)
        pred = []
        if return_ic:
            pred = [x[:, 0]]
        feats = []

        for t in range(num_steps):
            prev_x = x
            # Unet2D.forward returns (B, time_future, C, H, W) or ((B,T,C,H,W), feat)
            # pass zero time so emb is always a proper tensor (no actual time conditioning)
            out = self.model(x,  return_features=return_features)
            if return_features:
                step_out, feat = out
                feats.append(feat[:, 0])
            else:
                step_out = out
            # step_out: (B, 1, C, H, W) — take first (and only) future step, predict residual
            next_frame = step_out[:, 0] + x[:, 0]  # (B, C, H, W)

            # Apply mask: copy masked channels from previous step
            step_mask = mask[0, min(t, mask.shape[1] - 1)]  # (C,)
            if step_mask.any():
                next_frame[:, step_mask] = prev_x[:, 0, step_mask]

            pred.append(next_frame)
            x = next_frame.unsqueeze(1)  # update input for next step

        if self.ignore_channels_mask is not None and self.ignore_channels_mask.any():
            pred_with_ignored = []
            for p in pred:
                full_p = torch.zeros_like(orig_ic[:, 0])
                full_p[:, ~self.ignore_channels_mask] = p
                full_p[:, self.ignore_channels_mask] = removed_channels
                pred_with_ignored.append(full_p)
            pred = pred_with_ignored

        pred = torch.stack(pred, dim=1)  # (B, num_steps, C, H, W)

        if return_features:
            feats = torch.stack(feats, dim=1)
            return pred, feats
        return pred


UNET2D_DEFAULT_CONFIG = {
    "hidden_channels": 16,
    "activation": "gelu",
    "padding_mode": "circular",
    "ch_mults": (1, 2, 2, 4),
}


def get_model(cfg, train_dataset):

    ignore_channels_mask = None
    channel_num_offset = 0
    if "incompressible" in cfg["dataset"] and "student_just_velocities" in cfg and cfg.student_just_velocities:
        ignore_channels_mask = torch.tensor([True, False, False, True], dtype=torch.bool)
        channel_num_offset = int(sum(ignore_channels_mask))

    if cfg.student == "FNO":
        operator = FNOWithFeatures(n_modes=(32, 32),
                hidden_channels=32,
                in_channels=train_dataset.input_dim - channel_num_offset,
                out_channels=train_dataset.input_dim - channel_num_offset,
                positional_embedding=None) # For equivariance!
        return NeuralOperatorWrapper(operator, ignore_channels_mask)
    
    elif cfg.student == "FNO_big":
        operator = FNOWithFeatures(n_modes=(32, 32),
                hidden_channels=48,
                in_channels=train_dataset.input_dim - channel_num_offset,
                out_channels=train_dataset.input_dim - channel_num_offset,
                positional_embedding=None) # For equivariance!
        return NeuralOperatorWrapper(operator, ignore_channels_mask)
    
    elif cfg.student == "TFNO_small":
        operator = FNOWithFeatures(n_modes=(32, 32),
                hidden_channels=32,
                in_channels=train_dataset.input_dim - channel_num_offset,
                out_channels=train_dataset.input_dim - channel_num_offset,
                factorization="Tucker",
                rank=0.1,
                n_layers=3,
                positional_embedding=None) # For equivariance!
        return NeuralOperatorWrapper(operator, ignore_channels_mask)
    
    elif cfg.student == "UNet2D":
        unet_cfg = {**UNET2D_DEFAULT_CONFIG, **(cfg.get("unet2d", {}) or {})}
        n_scalar = train_dataset.input_dim - channel_num_offset
        unet = Unet2D(
            n_input_scalar_components=n_scalar,
            n_input_vector_components=0,
            n_output_scalar_components=n_scalar,
            n_output_vector_components=0,
            time_history=1,
            time_future=1,
            **unet_cfg,
        )
        return UNet2DWrapper(unet, ignore_channels_mask)
    
    else:
        raise ValueError(f"Unknown student model type: {cfg.student}")
