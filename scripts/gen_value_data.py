"""Stage 3a - generate value-network training data by self-play (AlphaGo recipe).

For each game:  U ~ Uniform{1..--max-u}
  moves 1..U-1  sampled from the SL policy
  move  U       uniformly random legal move
  moves U+1..   sampled from the RL policy until the game ends
The position s_{U+1} is stored with outcome z (side-to-play view). AlphaGo
stored only this one position per game to avoid overfitting to correlated
positions; we additionally store --extra later positions per game (marked,
so training can include or exclude them) and the final Tromp-Taylor ownership
as an auxiliary target.

Writes chunk files  <out>/chunk_XXXX.npz  with arrays:
  recs (n,128) uint8, game (n,) int64, primary (n,) bool, own (n,361) int8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alphago.agents import NetEvaluator  # noqa: E402
from alphago.go import NN, REC_BYTES  # noqa: E402
from alphago.selfplay import play_batch  # noqa: E402

_SHIFT = (np.arange(NN) & 3) * 2


def board_record(board) -> np.ndarray:
    """Pack a Board into the 128-byte record format used by go.c."""
    r = np.zeros(REC_BYTES, dtype=np.uint8)
    s = board.stones.astype(np.uint16) << _SHIFT
    packed = np.zeros(91, dtype=np.uint16)
    np.add.at(packed, np.arange(NN) >> 2, s)
    r[:91] = packed.astype(np.uint8)
    buf = board.buf
    r[91] = buf[NN]                      # to_play
    r[92:94] = buf[NN + 3:NN + 5]        # ko
    r[94:110] = buf[NN + 7:NN + 23]      # hist[8]
    r[110:112] = np.array([-1], dtype=np.int16).view(np.uint8)
    r[114:116] = buf[NN + 5:NN + 7]      # move number
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sl", default="runs/sl/best.pt")
    ap.add_argument("--rl", default="runs/rl/final.pt")
    ap.add_argument("--out", default="data/value")
    ap.add_argument("--games-per-batch", type=int, default=256)
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--max-u", type=int, default=350)
    ap.add_argument("--extra", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start_chunk = len(list(out.glob("chunk_*.npz")))
    rng = np.random.default_rng(args.seed + start_chunk)
    evs = {"sl": NetEvaluator(args.sl, args.device, seed=1),
           "rl": NetEvaluator(args.rl, args.device, seed=2)}
    t0 = time.time()
    chunk = start_chunk
    total_games = 0
    while time.time() - t0 < args.hours * 3600:
        n = args.games_per_batch
        U = rng.integers(1, args.max_u + 1, size=n)
        extra = [set((U[g] + rng.integers(1, 300, size=args.extra)).tolist()) for g in range(n)]
        recs, gids, prim, tp = [], [], [], []

        def player_of(g, board):
            t = board.move_number  # moves already played
            if t < U[g] - 1:
                return "sl"
            if t == U[g] - 1:
                return "random"
            return "rl"

        def on_move(g, board, move, mask, key):
            t = board.move_number
            if t == U[g] or t in extra[g]:
                recs.append(board_record(board))
                gids.append(g)
                prim.append(t == U[g])
                tp.append(board.to_play)

        t_b = time.time()
        boards, scores = play_batch(n, player_of, evs, rng, on_move=on_move)
        if not recs:
            continue
        recs = np.stack(recs)
        gids = np.array(gids)
        tp = np.array(tp)
        black_won = scores[gids] > 0
        z = np.where(black_won == (tp == 1), 1, -1).astype(np.int8)
        recs[:, 112] = z.view(np.uint8)
        recs[:, 113] = 1
        own_b = np.stack([b.ownership() for b in boards])  # +1 black / -1 white
        own = own_b[gids] * np.where(tp == 1, 1, -1)[:, None]
        game_ids = gids + chunk * args.games_per_batch
        np.savez_compressed(out / f"chunk_{chunk:04d}.npz", recs=recs, game=game_ids,
                            primary=np.array(prim), own=own.astype(np.int8),
                            movenum=np.array([int(r[114]) | (int(r[115]) << 8) for r in recs]))
        total_games += n
        info = {"chunk": chunk, "games": total_games, "positions": len(recs),
                "black_winrate": float((scores > 0).mean()),
                "avg_len": float(np.mean([b.move_number for b in boards])),
                "batch_s": round(time.time() - t_b, 1), "hours": (time.time() - t0) / 3600}
        print(json.dumps(info), flush=True)
        chunk += 1


if __name__ == "__main__":
    main()
