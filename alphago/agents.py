"""Network evaluation and simple (search-free) agents."""

from __future__ import annotations

import numpy as np
import torch

from .go import NN, NUM_MOVES, PASS, Board, features_batch, legal_mask_batch
from .model import PolicyValueNet, apply_sym, sym_policy


def default_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


class NetEvaluator:
    """Batched inference with a random board symmetry per call (as in AlphaGo)."""

    def __init__(self, net: PolicyValueNet | str, device: str | None = None, seed: int = 0):
        device = device or default_device()
        if isinstance(net, str):
            net = PolicyValueNet.load(net, device)
        self.net = net.to(device).eval()
        self.device = device
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def evaluate(self, feats: np.ndarray, sym: int | None = None):
        """feats (B,F,19,19) -> logits (B,362) np.float32, value (B,), ownership (B,361)."""
        k = int(self.rng.integers(0, 8)) if sym is None else sym
        x = apply_sym(torch.from_numpy(feats), k).contiguous().to(self.device)
        logits, value, own = self.net(x)
        logits = sym_policy(logits.float().cpu(), k, inverse=True)
        own = sym_policy(torch.cat([own.float().cpu(), torch.zeros(len(own), 1)], 1), k,
                         inverse=True)[:, :NN]
        return logits.numpy(), value.float().cpu().numpy(), own.numpy()

    def boards(self, boards: list[Board]):
        return self.evaluate(features_batch(boards))


def masked_softmax(logits: np.ndarray, mask: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.where(mask, logits / max(temperature, 1e-6), -np.inf)
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


def play_mask(boards: list[Board]) -> np.ndarray:
    """Moves an agent may choose: legal + sensible (no own-eye filling).
    Pass is allowed only if no other move is available."""
    m = legal_mask_batch(boards, sensible=True)
    has_move = m[:, :NN].any(axis=1)
    m[:, PASS] = ~has_move
    return m


class PolicyAgent:
    """Plays directly from the policy network (no search)."""

    def __init__(self, evaluator: NetEvaluator, greedy: bool = True, temperature: float = 1.0,
                 seed: int = 0, name: str = "policy"):
        self.ev, self.greedy, self.temperature = evaluator, greedy, temperature
        self.rng = np.random.default_rng(seed)
        self.name = name

    def reset(self):
        pass

    def select_moves(self, boards: list[Board]) -> list[int]:
        logits, _, _ = self.ev.boards(boards)
        mask = play_mask(boards)
        if self.greedy:
            return [int(i) for i in np.where(mask, logits, -np.inf).argmax(1)]
        p = masked_softmax(logits, mask, self.temperature)
        return [int(self.rng.choice(NUM_MOVES, p=pi)) for pi in p]

    def genmove(self, board: Board) -> int:
        return self.select_moves([board])[0]

    def notify_move(self, move: int):
        pass


class RandomAgent:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.name = "random"

    def reset(self):
        pass

    def genmove(self, board: Board) -> int:
        m = play_mask([board])[0]
        return int(self.rng.choice(np.flatnonzero(m)))

    def notify_move(self, move: int):
        pass
