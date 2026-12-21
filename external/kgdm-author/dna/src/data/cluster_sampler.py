"""Sample batches around random anchors in Sei activity space."""

import math

import torch
from torch.utils.data import Sampler


class CoherentBatchSampler(Sampler[list[int]]):
    def __init__(self, activity: torch.Tensor, batch_size: int, tau: float,
                 seed: int = 0):
        self.activity = torch.as_tensor(activity, dtype=torch.float32).flatten().cpu()
        if not torch.isfinite(self.activity).all():
            raise ValueError("Activity keys must be finite")
        if batch_size < 1 or len(self.activity) < batch_size or tau <= 0:
            raise ValueError("Need a positive temperature and at least one full batch")
        self.batch_size, self.tau, self.seed = batch_size, tau, seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.activity) // self.batch_size

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed + self.epoch * 1009)
        self.epoch += 1
        for _ in range(len(self)):
            anchor = self.activity[torch.randint(len(self.activity), (1,), generator=rng)]
            logits = -(self.activity - anchor).abs() / self.tau
            # Conditional draws without replacement within a batch.
            weights = torch.exp(logits - logits.max())
            yield torch.multinomial(weights, self.batch_size, replacement=False,
                                    generator=rng).tolist()
