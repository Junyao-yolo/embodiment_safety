"""Original DP sequence sampler over one shared demonstration split."""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import SequenceSampler
from diffusion_policy.common.normalize_util import get_image_range_normalizer
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from force_dp.observation import CAMERAS


class InsertionDataset(BaseImageDataset):
    def __init__(self, dataset_path, variant, horizon=16, n_obs_steps=2):
        if variant not in ('A', 'B'):
            raise ValueError(variant)
        root = Path(dataset_path)
        self.meta = json.loads((root / 'manifest.json').read_text())
        self.n_obs_steps, self.horizon = n_obs_steps, horizon
        self.obs_keys = [*CAMERAS, 'state'] + (['force_history'] if variant == 'B' else [])
        self.data = {k: np.load(root / (k + '.npy'), mmap_mode='r') for k in [*self.obs_keys, 'action']}
        self.replay = ReplayBuffer(dict(data=self.data, meta=dict(episode_ends=np.array(
            [r['offset'] + r['rows'] for r in self.meta['episodes']], dtype=np.int64))))
        self.train_mask = np.array([r['split'] == 'train' for r in self.meta['episodes']])
        self.sampler = self._sampler(self.train_mask)

    def _sampler(self, mask):
        return SequenceSampler(self.replay, sequence_length=self.horizon, episode_mask=mask,
            pad_before=self.n_obs_steps - 1, pad_after=self.horizon - self.n_obs_steps,
            key_first_k={k: self.n_obs_steps for k in self.obs_keys})

    def get_validation_dataset(self):
        result = copy.copy(self)
        result.sampler = self._sampler(~self.train_mask)
        return result

    def get_normalizer(self, **kwargs):
        ids = np.concatenate([np.arange(r['offset'], r['offset'] + r['rows'])
                              for r in self.meta['episodes'] if r['split'] == 'train'])
        norm = LinearNormalizer()
        for key, values in self.data.items():
            norm[key] = (get_image_range_normalizer() if key in CAMERAS else
                         SingleFieldLinearNormalizer.create_fit(values[ids], mode='limits'))
        return norm

    def get_all_actions(self):
        return torch.from_numpy(np.concatenate([self.data['action'][r['offset']:r['offset'] + r['rows']]
            for r in self.meta['episodes'] if r['split'] == 'train']))

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, index):
        sample = self.sampler.sample_sequence(index)
        obs = {}
        for key in self.obs_keys:
            values = sample[key][:self.n_obs_steps].astype(np.float32)
            if key in CAMERAS:
                values = values.transpose(0, 3, 1, 2) / 255
            obs[key] = torch.from_numpy(values.copy())
        return dict(obs=obs, action=torch.from_numpy(sample['action'].copy()))
