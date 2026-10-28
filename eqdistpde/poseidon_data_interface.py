import torch
from scOT.problems.base import get_dataset


def build_poseidon_dataset_kwargs(cfg):
    dataset_kwargs = {}
    if "just_velocities" in cfg and cfg.just_velocities and ("incompressible" in cfg["dataset"]):
        dataset_kwargs["just_velocities"] = True
    if "mask_rho" in cfg and cfg.mask_rho and ("incompressible" in cfg["dataset"]):
        dataset_kwargs["mask_rho"] = True
    return dataset_kwargs


class PoseidonDataSet(torch.utils.data.Dataset):

    def __init__(self, dataset, which, data_path, num_trajectories=-1, seed=0, cache=False, **kwargs):
        poseidon_data = get_dataset(
            dataset=dataset,
            which=which,
            data_path=data_path,
            fix_input_to_time_step=0,
            num_trajectories=num_trajectories,
            seed=seed,
            **kwargs
        )
        
        self.poseidon_data = poseidon_data
        self.time_step_size = self.poseidon_data[1]["time"] - self.poseidon_data[0]["time"]
        self.num_trajectories = int(len(self.poseidon_data) / self.poseidon_data.max_num_time_steps)
        ex = poseidon_data[0]["labels"]
        xs = torch.linspace(0, 1, ex.shape[-1])
        ys = torch.linspace(0, 1, ex.shape[-1])

        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')  # shape: (H, W)
        self.grid = torch.stack((grid_x, grid_y), dim=-1)  # shape: (H, W, 2)
        self.channel_slice_list = poseidon_data.channel_slice_list
        self.input_dim = poseidon_data.input_dim
        self.output_dim = poseidon_data.output_dim
        self.printable_channel_description = poseidon_data.printable_channel_description
        self.resolution = self.poseidon_data.resolution
        self.max_num_time_steps = self.poseidon_data.max_num_time_steps
        
        print("data time step size", self.time_step_size, "which", which, len(self))
        
        self.cache = False
        if cache:
            trajs = []
            masks = []
            for i in range(len(self)):
                ic, traj, grid, t, mask = self[i]
                trajs.append(traj)
                masks.append(mask)
            self.trajs = torch.stack(trajs, 0)
            self.masks = torch.stack(masks, 0)
        self.cache = cache 
    def __len__(self):
        return self.num_trajectories

    def __getitem__(self, idx):
        start = self.poseidon_data.max_num_time_steps * idx
        end = self.poseidon_data.max_num_time_steps * (idx+1)
        if not self.cache:
            first = self.poseidon_data[start]
            first_data = first["pixel_values"]
            mask = []
            mask.append(first["pixel_mask"])

            traj = [first_data,]
            for i in range(start, end):
                data = self.poseidon_data[i]["labels"]
                mask.append(self.poseidon_data[i]["pixel_mask"])
                traj.append(data)
            traj = torch.stack(traj, 0)
            mask = torch.stack(mask, 0)
        else:
            traj = self.trajs[idx]
            mask = self.masks[idx]
        ic = traj[:1]
        t = torch.Tensor([i * self.time_step_size for i in range(0, end-start + 1)])

        return ic, traj, self.grid, t, mask
    

class PoseidonNStepDataSet(torch.utils.data.Dataset):

    def __init__(self, dataset, which, data_path, num_steps=None, num_trajectories=-1, seed=0, **kwargs):
        poseidon_data = PoseidonDataSet(
            dataset=dataset,
            which=which,
            data_path=data_path,
            num_trajectories=num_trajectories,
            seed=seed,
            cache=True,
            **kwargs
        )
        self.poseidon_data = poseidon_data
        self.time_step_size = self.poseidon_data.time_step_size
        print("nstep time step size", self.time_step_size, "which", which, len(self.poseidon_data), "num steps", num_steps)
        self.num_trajectories = len(self.poseidon_data)

        self.grid = self.poseidon_data.grid
        self.channel_slice_list = poseidon_data.channel_slice_list
        self.input_dim = poseidon_data.input_dim
        self.output_dim = poseidon_data.output_dim
        self.printable_channel_description = poseidon_data.printable_channel_description

        if num_steps is None:
            num_steps = poseidon_data.max_num_time_steps 
        self.num_steps = None
        self.num_sub_traj = None
        self.num_data = None
        self.set_num_steps(num_steps)
        
        self.resolution = self.poseidon_data.resolution
        self.max_num_time_steps = self.poseidon_data.max_num_time_steps

    def set_num_steps(self, num_steps):
        self.num_steps = num_steps
        # PoseidonDataSet returns T+1 states (IC + T labels).
        # time_step_idx runs 0..T-num_steps, so num_sub_traj = T - num_steps + 1
        self.num_sub_traj = self.poseidon_data.max_num_time_steps - num_steps + 1
        self.num_data = self.num_trajectories * self.num_sub_traj
    
    def __len__(self):
        return self.num_data

    def __getitem__(self, idx):
        traj_idx = idx // self.num_sub_traj
        time_step_idx = idx % self.num_sub_traj
        ic, traj, grid, t, mask = self.poseidon_data[traj_idx]
        # traj shape: (T+1, C, H, W) — slice the sub-trajectory
        start = time_step_idx
        end = time_step_idx + self.num_steps + 1
        traj = traj[start:end]
        mask = mask[start:end]
        ic = traj[:1]
        t = torch.Tensor([i * self.time_step_size for i in range(self.num_steps + 1)])
        return ic, traj, self.grid, t, mask


class PoseidonICDataSet(torch.utils.data.Dataset):
    def __init__(self, dataset, which, data_path, num_trajectories=-1, seed=0, **kwargs):
        self.poseidon_data = get_dataset(
            dataset=dataset,
            which=which,
            data_path=data_path,
            fix_input_to_time_step=0,
            num_trajectories=num_trajectories,
            seed=seed,
            **kwargs
        )
        

    def __len__(self):
        return len(self.poseidon_data) // self.poseidon_data.max_num_time_steps

    def __getitem__(self, idx):
        traj_start_idx = idx * self.poseidon_data.max_num_time_steps
        data = self.poseidon_data[traj_start_idx]
        mask = [data["pixel_mask"]]
        ic = data["pixel_values"]
        t = [0.0, ]
        for i in range(traj_start_idx, traj_start_idx + self.poseidon_data.max_num_time_steps):
            data = self.poseidon_data[i]["labels"]
            mask.append(self.poseidon_data[i]["pixel_mask"])
            t.append(self.poseidon_data[i]["time"])

        return ic.unsqueeze(0), torch.stack(mask, 0), torch.Tensor(t)


def get_data(cfg):
    dataset_kwargs = build_poseidon_dataset_kwargs(cfg)

    seed = cfg.seed 

    train_dataset = PoseidonNStepDataSet(
        dataset=cfg.dataset,
        which="train",
        data_path=cfg.data_path,
        num_trajectories=cfg.num_trajectories,
        num_steps=cfg.num_steps_train,
        seed=seed,
        **dataset_kwargs
    )
    
    train_ic_dataset = PoseidonICDataSet(
        dataset=cfg.dataset,
        which="train",
        data_path=cfg.data_path,
        num_trajectories=-1,
        **dataset_kwargs
    )
    train_ic_loader =  torch.utils.data.DataLoader(
        train_ic_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
    )
    
    val_dataset = PoseidonDataSet(
        dataset=cfg.dataset,
        which="val",
        data_path=cfg.data_path,
        num_trajectories=-1,
        **dataset_kwargs
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
    )

    tst_dataset = PoseidonDataSet(
        dataset=cfg.dataset,
        which="test",
        data_path=cfg.data_path,
        num_trajectories=-1,
        **dataset_kwargs
    )

    tst_loader = torch.utils.data.DataLoader(
        tst_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
    )

    return train_dataset, train_loader, train_ic_dataset, train_ic_loader, val_dataset, val_loader, tst_dataset, tst_loader


