"""Stage 2 - reinforcement learning of the policy network by self-play
(policy-gradient / REINFORCE), following AlphaGo (Silver et al. 2016):

  * the learner plays games against an opponent sampled from a pool of its
    own earlier checkpoints (prevents overfitting to the current policy);
  * the pool starts with the SL policy and gains a snapshot every
    --pool-every iterations;
  * moves are sampled from the policy; the reward is z = +1/-1 at game end;
  * update:  delta_rho  ~  (alpha / n) * sum_i sum_t  z_i * grad log p(a_t|s_t).

Every --eval-every iterations the learner plays --eval-games games against the
frozen SL policy (both sampling) to track progress.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alphago.agents import NetEvaluator  # noqa: E402
from alphago.go import BOARD_BYTES, NUM_MOVES, features_batch  # noqa: E402
from alphago.go import Board  # noqa: E402
from alphago.model import PolicyValueNet, apply_sym, sym_move_index  # noqa: E402
from alphago.selfplay import play_batch  # noqa: E402

PERMS = [sym_move_index(k) for k in range(8)]


def collect(learner_ev, opp_ev, n_games, rng):
    """Play n games learner vs opponent; return learner transitions and results."""
    learner_black = np.arange(n_games) < n_games // 2
    data = {"boards": [], "moves": [], "masks": [], "game": []}

    def player_of(g, board):
        is_black_turn = board.to_play == 1
        return "learner" if is_black_turn == learner_black[g] else "opp"

    def on_move(g, board, move, mask, key):
        if key == "learner" and mask.sum() > 1:  # skip forced moves
            data["boards"].append(board.buf.copy())
            data["moves"].append(move)
            data["masks"].append(mask.copy())
            data["game"].append(g)

    _, scores = play_batch(n_games, player_of, {"learner": learner_ev, "opp": opp_ev}, rng,
                           on_move=on_move)
    black_won = scores > 0
    learner_won = black_won == learner_black
    z = np.where(learner_won, 1.0, -1.0)
    return data, z, learner_won, scores


def policy_update(net, opt, data, z, n_games, minibatches, device, rng, clip, chunk=512):
    games = np.array(data["game"])
    order = rng.permutation(n_games)
    splits = np.array_split(order, minibatches)
    net.eval()  # BN in inference mode: same function as the one that played
    stats = []
    for gset in splits:
        sel = np.flatnonzero(np.isin(games, gset))
        if len(sel) == 0:
            continue
        opt.zero_grad(set_to_none=True)
        k = int(rng.integers(0, 8))
        perm = PERMS[k]
        inv = torch.argsort(perm)
        tot_loss, tot_nll = 0.0, 0.0
        # gradient accumulation in chunks: a 3k-position batch would not fit in 16 GB
        for c0 in range(0, len(sel), chunk):
            cs = sel[c0:c0 + chunk]
            bds = [Board(data["boards"][i]) for i in cs]
            x = apply_sym(torch.from_numpy(features_batch(bds)), k).contiguous().to(device)
            a = perm[torch.tensor([data["moves"][i] for i in cs])].to(device)
            mask = torch.from_numpy(np.stack([data["masks"][i] for i in cs]))[:, inv].to(device)
            zt = torch.tensor(z[games[cs]], dtype=torch.float32, device=device)
            logits, _, _ = net(x)
            logits = logits.masked_fill(~mask, -1e9)
            logp = F.log_softmax(logits, dim=1).gather(1, a[:, None]).squeeze(1)
            loss = -(zt * logp).sum() / len(gset)
            loss.backward()
            tot_loss += loss.item()
            tot_nll += -logp.sum().item()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
        opt.step()
        stats.append((tot_loss, gn.item(), tot_nll / len(sel)))
    s = np.array(stats)
    return {"pg_loss": float(s[:, 0].mean()), "grad_norm": float(s[:, 1].mean()),
            "nll": float(s[:, 2].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="runs/sl/best.pt")
    ap.add_argument("--out", default="runs/rl")
    ap.add_argument("--games", type=int, default=128, help="games per iteration")
    ap.add_argument("--minibatches", type=int, default=8, help="updates per iteration")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--iters", type=int, default=10**9, help="max iterations")
    ap.add_argument("--pool-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-games", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "pool").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    dev = args.device
    net = PolicyValueNet.load(args.init, dev)
    sl_ev = NetEvaluator(copy.deepcopy(net), dev, seed=1)
    opt = torch.optim.SGD(net.parameters(), lr=args.lr)
    pool = [args.init]
    learner_ev = NetEvaluator(net, dev, seed=2)
    t0 = time.time()
    it = 0
    log = open(out / "log.jsonl", "a")
    while time.time() - t0 < args.hours * 3600 and it < args.iters:
        it += 1
        t_it = time.time()
        opp_path = pool[int(rng.integers(0, len(pool)))]
        opp_ev = NetEvaluator(opp_path, dev, seed=int(rng.integers(1 << 30)))
        data, z, won, scores = collect(learner_ev, opp_ev, args.games, rng)
        t_play = time.time() - t_it
        upd = policy_update(net, opt, data, z, args.games, args.minibatches, dev, rng, args.clip)
        rec = {"iter": it, "hours": (time.time() - t0) / 3600, "opponent": Path(opp_path).name,
               "win_rate_vs_opp": float(won.mean()), "positions": len(data["moves"]),
               "avg_len": float(len(data["moves"]) * 2 / args.games),
               "play_s": round(t_play, 1), "iter_s": round(time.time() - t_it, 1), **upd}
        if it % args.pool_every == 0:
            p = out / "pool" / f"iter_{it:04d}.pt"
            net.save(str(p), iter=it)
            pool.append(str(p))
        if it % args.eval_every == 0 or it == 1:
            _, _, ewon, _ = collect(learner_ev, sl_ev, args.eval_games, rng)
            rec["win_rate_vs_sl"] = float(ewon.mean())
            net.save(str(out / "last.pt"), iter=it)
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
    net.save(str(out / "final.pt"), iter=it)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
