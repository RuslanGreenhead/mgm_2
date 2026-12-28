"""Read the official CIFAR-10 Python archive without changing RGB bytes."""

import pickle
import tarfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class CIFAR10Bytes(Dataset):
    def __init__(self, archive: str | Path, split: str = "train"):
        if split not in {"train", "test"}:
            raise ValueError("split must be train or test")
        names = ([f"data_batch_{i}" for i in range(1, 6)] if split == "train"
                 else ["test_batch"])
        arrays = []
        with tarfile.open(archive, "r:gz") as tar:
            for name in names:
                member = tar.extractfile(f"cifar-10-batches-py/{name}")
                if member is None:
                    raise ValueError(f"CIFAR-10 archive lacks {name}")
                # CIFAR's official Python batches are pickle files. Use only a trusted archive.
                batch = pickle.load(member, encoding="bytes")
                arrays.append(batch[b"data"].reshape(-1, 3, 32, 32))
        images = np.concatenate(arrays)
        expected = 50000 if split == "train" else 10000
        if images.shape != (expected, 3, 32, 32) or images.dtype != np.uint8:
            raise ValueError("Unexpected CIFAR-10 image shape or dtype")
        self.images = torch.from_numpy(images.copy())

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.images[index]
