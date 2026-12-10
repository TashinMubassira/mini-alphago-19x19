"""Build players from compact spec strings, e.g.

  random
  gnugo:10                                   GNU Go 3.8 at level 10
  policy:runs/sl/best.pt                     greedy policy network
  sample:runs/rl/final.pt                    policy network, sampling (T=1)
  mcts:p=runs/sl/best.pt,v=runs/value/best.pt,sims=400
"""

from __future__ import annotations

from .agents import NetEvaluator, PolicyAgent, RandomAgent
from .gtp import GTPPlayer, gnugo_cmd
from .mcts import MCTS, MCTSAgent


def parse_kv(s: str) -> dict[str, str]:
    return dict(kv.split("=", 1) for kv in s.split(",") if kv)


def make_player(spec: str, seed: int = 0, device: str | None = None, komi: float = 7.5):
    kind, _, rest = spec.partition(":")
    if kind == "random":
        return RandomAgent(seed)
    if kind == "gnugo":
        return GTPPlayer(gnugo_cmd(int(rest or 10), komi), name=f"gnugo-l{rest or 10}", komi=komi)
    if kind == "policy":
        return PolicyAgent(NetEvaluator(rest, device, seed), greedy=True, name=spec)
    if kind == "sample":
        return PolicyAgent(NetEvaluator(rest, device, seed), greedy=False, seed=seed, name=spec)
    if kind == "mcts":
        kv = parse_kv(rest)
        pev = NetEvaluator(kv["p"], device, seed)
        vev = NetEvaluator(kv["v"], device, seed + 1) if "v" in kv and kv["v"] != kv["p"] else None
        m = MCTS(pev, vev, c_puct=float(kv.get("c", 1.5)), prior_temp=float(kv.get("t", 1.0)),
                 leaf_batch=int(kv.get("batch", 16)), komi=komi)
        return MCTSAgent(m, sims=int(kv.get("sims", 400)), name=spec)
    raise ValueError(f"unknown player spec {spec}")
