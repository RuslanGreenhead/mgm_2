"""KGDM view of the same prepared FANTOM records used by R-MGM."""

from pathlib import Path

import torch
from torch.nn import functional as F

from rmgm.dna.data import PromoterArrays, verify_prepared


class PromoterDataset(PromoterArrays):
    def __init__(self, data_dir: str | Path, split: str, rand_offset: int = 0,
                 seed: int = 0):
        verify_prepared(data_dir)
        super().__init__(data_dir, split, shift=10 if rand_offset else 0, seed=seed)

    def __getitem__(self, index: int):
        labels, signal = super().__getitem__(index)
        # Ambiguous bases have no preferred nucleotide; match the manifold's
        # uniform probability representation rather than inventing a label.
        unknown = labels == 4
        sequence = F.one_hot(labels.clamp_max(3), num_classes=4).float()
        sequence[unknown] = 0.25
        return sequence, signal
