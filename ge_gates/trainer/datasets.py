"""Torch datasets (from verified phase4a_common)."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class PairDS(Dataset):
    def __init__(self, idx, C, M, y):
        self.idx = np.asarray(idx, dtype=np.int64)
        self.C, self.M = C, M
        self.y = y.astype(np.float32)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        return torch.from_numpy(self.C[j]), torch.from_numpy(self.M[j]), torch.tensor(self.y[j])


class FlatDS(Dataset):
    def __init__(self, idx, X, y):
        self.idx = np.asarray(idx, dtype=np.int64)
        self.X, self.y = X, y.astype(np.float32)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        return torch.from_numpy(self.X[j]), torch.tensor(self.y[j])
