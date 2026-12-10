"""Batch loading from the compact KGS record files, with symmetry augmentation."""

from __future__ import annotations

import queue
import threading

import numpy as np
import torch

from .go import REC_BYTES, records_features
from .model import apply_sym, sym_move_index


class RecordFile:
    def __init__(self, path: str):
        raw = np.memmap(path, dtype=np.uint8, mode="r")
        self.recs = raw.reshape(-1, REC_BYTES)

    def __len__(self) -> int:
        return len(self.recs)

    def batch(self, idx: np.ndarray):
        idx = np.sort(idx)  # friendlier to the page cache
        return records_features(self.recs[idx])


_PERMS = [sym_move_index(k).numpy() for k in range(8)]


def augment(feat: np.ndarray, moves: np.ndarray, k: int):
    """Apply symmetry k to a batch of features (B,F,19,19) and target moves."""
    f = apply_sym(torch.from_numpy(feat), k).contiguous()
    return f, torch.from_numpy(_PERMS[k][moves])


class Loader:
    """Background thread producing random augmented batches."""

    def __init__(self, rf: RecordFile, batch_size: int, seed: int = 0, prefetch: int = 8):
        self.rf, self.bs = rf, batch_size
        self.rng = np.random.default_rng(seed)
        self.q: queue.Queue = queue.Queue(maxsize=prefetch)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while True:
            idx = self.rng.integers(0, len(self.rf), size=self.bs)
            feat, moves, outcome, vmask = self.rf.batch(idx)
            k = int(self.rng.integers(0, 8))
            f, m = augment(feat, moves, k)
            self.q.put((f, m, torch.from_numpy(outcome), torch.from_numpy(vmask)))

    def __iter__(self):
        while True:
            yield self.q.get()
