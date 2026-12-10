"""Residual policy/value network (AlphaGo-style inputs, AlphaGo Zero-style trunk).

Two heads:
  * policy: 362 logits (361 board points + pass)
  * value:  scalar in [-1, 1], expected outcome for the side to play
plus an optional ownership head (KataGo auxiliary target) used during
self-play training.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .go import N, NUM_FEATURES, NUM_MOVES


@dataclass
class NetConfig:
    blocks: int = 10
    channels: int = 128
    gpool_every: int = 3  # every k-th block gets a global-pooling bias (KataGo)
    head_channels: int = 32
    value_hidden: int = 128


class GlobalPoolBias(nn.Module):
    """Channel-wise bias computed from global mean/max pooling (KataGo)."""

    def __init__(self, c: int, cg: int):
        super().__init__()
        self.conv = nn.Conv2d(c, cg, 1, bias=False)
        self.bn = nn.BatchNorm2d(cg)
        self.fc = nn.Linear(2 * cg, c)

    def forward(self, x):
        g = F.relu(self.bn(self.conv(x)))
        pooled = torch.cat([g.mean(dim=(2, 3)), g.amax(dim=(2, 3))], dim=1)
        return x + self.fc(pooled)[:, :, None, None]


class ResBlock(nn.Module):
    def __init__(self, c: int, gpool: bool):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.gp = GlobalPoolBias(c, c // 4) if gpool else None
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        if self.gp is not None:
            y = self.gp(y)
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class PolicyValueNet(nn.Module):
    def __init__(self, cfg: NetConfig | None = None):
        super().__init__()
        cfg = cfg or NetConfig()
        self.cfg = cfg
        c = cfg.channels
        self.stem = nn.Sequential(nn.Conv2d(NUM_FEATURES, c, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(c), nn.ReLU())
        self.blocks = nn.Sequential(*[
            ResBlock(c, gpool=(cfg.gpool_every > 0 and (i + 1) % cfg.gpool_every == 0))
            for i in range(cfg.blocks)])
        h = cfg.head_channels
        # policy head (fully convolutional + pass logit from pooled features)
        self.p_conv = nn.Conv2d(c, h, 1, bias=False)
        self.p_bn = nn.BatchNorm2d(h)
        self.p_out = nn.Conv2d(h, 1, 1)
        self.p_pass = nn.Linear(2 * h, 1)
        # value head
        self.v_conv = nn.Conv2d(c, h, 1, bias=False)
        self.v_bn = nn.BatchNorm2d(h)
        self.v_fc1 = nn.Linear(2 * h, cfg.value_hidden)
        self.v_fc2 = nn.Linear(cfg.value_hidden, 1)
        self.own_out = nn.Conv2d(h, 1, 1)  # ownership (aux)

    def forward(self, x):
        t = self.blocks(self.stem(x))
        p = F.relu(self.p_bn(self.p_conv(t)))
        p_board = self.p_out(p).flatten(1)  # (B, 361)
        p_pool = torch.cat([p.mean(dim=(2, 3)), p.amax(dim=(2, 3))], dim=1)
        logits = torch.cat([p_board, self.p_pass(p_pool)], dim=1)  # (B, 362)
        v = F.relu(self.v_bn(self.v_conv(t)))
        v_pool = torch.cat([v.mean(dim=(2, 3)), v.amax(dim=(2, 3))], dim=1)
        value = torch.tanh(self.v_fc2(F.relu(self.v_fc1(v_pool)))).squeeze(1)
        own = torch.tanh(self.own_out(v)).flatten(1)  # (B, 361), side-to-play view
        return logits, value, own

    # ------------------------------------------------------------ helpers
    def save(self, path: str, **extra):
        torch.save({"cfg": asdict(self.cfg), "state": self.state_dict(), **extra}, path)

    @staticmethod
    def load(path: str, device: str | torch.device = "cpu") -> "PolicyValueNet":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = PolicyValueNet(NetConfig(**ck["cfg"]))
        net.load_state_dict(ck["state"])
        return net.to(device)


def num_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------- symmetries
def _sym_board(x: torch.Tensor, k: int) -> torch.Tensor:
    """Apply symmetry k in [0,8) to the last two (spatial) dims."""
    if k & 4:
        x = x.transpose(-1, -2)
    if k & 1:
        x = x.flip(-1)
    if k & 2:
        x = x.flip(-2)
    return x


def _inv_sym_board(x: torch.Tensor, k: int) -> torch.Tensor:
    if k & 2:
        x = x.flip(-2)
    if k & 1:
        x = x.flip(-1)
    if k & 4:
        x = x.transpose(-1, -2)
    return x


def apply_sym(feat: torch.Tensor, k: int) -> torch.Tensor:
    return _sym_board(feat, k)


def sym_policy(p: torch.Tensor, k: int, inverse: bool = False) -> torch.Tensor:
    """Transform a (B, 362) policy vector by symmetry k (or its inverse)."""
    board = p[:, : N * N].reshape(-1, N, N)
    board = _inv_sym_board(board, k) if inverse else _sym_board(board, k)
    return torch.cat([board.reshape(-1, N * N), p[:, N * N:]], dim=1)


def sym_move_index(k: int) -> torch.Tensor:
    """Permutation perm such that move m maps to perm[m] under symmetry k."""
    idx = torch.arange(N * N).reshape(1, N, N)
    # value at new location = old index -> invert to map old->new
    t = _sym_board(idx, k).reshape(-1)
    perm = torch.empty(NUM_MOVES, dtype=torch.long)
    perm[t] = torch.arange(N * N)
    perm[N * N] = N * N
    return perm
