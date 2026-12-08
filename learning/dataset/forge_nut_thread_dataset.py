"""Episode-local windows of published Forge NutThread state, wrench and actions."""
from copy import copy
import json
from pathlib import Path
import numpy as np
import torch
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer


class NutThreadDataset(BaseImageDataset):
    obs_keys = ("state", "ft", "ft_noisy")

    def __init__(self, directory, horizon, n_obs_steps, n_action_steps):
        root = Path(directory)
        meta = json.loads((root/"numeric_features.json").read_text())
        self.data = {k:torch.from_numpy(np.load(root / f"{src}.npy"))
                     for k,src in [(k,k) for k in self.obs_keys] + [("action","actions")]}
        self.horizon, self.n_obs_steps = horizon, n_obs_steps
        self.train_count = meta["train_episodes"]
        self.start_ep, self.count = 0, self.train_count
        steps = self.data["action"].shape[1]
        self.windows = torch.arange(1-n_obs_steps, steps-horizon+n_action_steps)[:,None] + torch.arange(horizon)
        self.windows.clamp_(0, steps-1)

    def get_normalizer(self):
        normalizer = LinearNormalizer()
        for key, data in self.data.items():
            train = data[:self.train_count].reshape(-1,data.shape[-1])
            normalizer[key] = SingleFieldLinearNormalizer.create_fit(train, mode="limits")
        return normalizer

    def get_validation_dataset(self):
        val = copy(self)
        val.start_ep = self.train_count
        val.count = len(self.data["action"]) - self.train_count
        return val

    def __len__(self):
        return self.count * len(self.windows)

    def __getitem__(self, index):
        ep, w = divmod(index, len(self.windows))
        ep += self.start_ep
        ids = self.windows[w]
        obs = {k:self.data[k][ep,ids[:self.n_obs_steps]] for k in self.obs_keys}
        return {"obs":obs, "action":self.data["action"][ep,ids]}


class NutThreadImageDataset(NutThreadDataset):
    def __init__(self, directory, horizon, n_obs_steps, n_action_steps):
        super().__init__(directory,horizon,n_obs_steps,n_action_steps)
        self.images = {k:np.load(Path(directory)/f"{k}_128.npy",mmap_mode="r")
                       for k in ("image","wrist_image")}

    def get_normalizer(self):
        from diffusion_policy.common.normalize_util import get_image_range_normalizer
        normalizer = super().get_normalizer()
        for key in self.images:
            normalizer[key] = get_image_range_normalizer()
        return normalizer

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        ep, w = divmod(index, len(self.windows))
        ids = self.windows[w,:self.n_obs_steps].numpy()
        for key, data in self.images.items():
            img = torch.from_numpy(data[self.start_ep+ep,ids]).permute(0,3,1,2)
            sample["obs"][key] = img.float()/255
        return sample
