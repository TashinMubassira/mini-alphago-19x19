"""Play a match between two players and record results + SGFs.

Example:
  python scripts/match.py --a policy:runs/sl/best.pt --b gnugo:10 --games 100 --workers 6 \
      --out eval/sl_vs_gnugo

Colours alternate. Games end by two passes, resignation or --max-moves; scored
games are judged by GNU Go's `final_score` (Chinese area scoring, komi 7.5),
which removes dead stones.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def play_game(black, white, referee, max_moves: int, komi: float):
    from alphago.go import Board
    from alphago.gtp import GTPPlayer

    board = Board()
    moves: list[int] = []
    black.reset()
    white.reset()
    players = {1: black, 2: white}
    while True:
        color = board.to_play
        cur, other = players[color], players[3 - color]
        m = cur.genmove(board)
        if m == -1:
            return moves, 3 - color, "resign", f"{'W' if color == 1 else 'B'}+R"
        if not board.play(m):
            return moves, 3 - color, "illegal", f"{'W' if color == 1 else 'B'}+F"
        moves.append(m)
        if isinstance(other, GTPPlayer):
            other.play_external(m, color)
        else:
            other.notify_move(m)
        if not isinstance(cur, GTPPlayer):
            cur.notify_move(m)
        if board.game_over() or len(moves) >= max_moves:
            score = referee.final_score(moves)
            winner = 1 if score.upper().startswith("B") else 2
            return moves, winner, "score", score


def worker(args):
    wid, game_ids, a_spec, b_spec, out, max_moves, komi, device = args
    import torch

    torch.set_num_threads(1)
    from alphago import sgf
    from alphago.gtp import Referee
    from alphago.players import make_player

    pa = make_player(a_spec, seed=1000 + wid, device=device, komi=komi)
    pb = make_player(b_spec, seed=2000 + wid, device=device, komi=komi)
    ref = Referee(komi)
    results = []
    for g in game_ids:
        a_black = g % 2 == 0
        black, white = (pa, pb) if a_black else (pb, pa)
        t0 = time.time()
        moves, winner, reason, score = play_game(black, white, ref, max_moves, komi)
        a_won = (winner == 1) == a_black
        rec = {"game": g, "black": black.name, "white": white.name, "a": a_spec, "b": b_spec,
               "a_black": a_black, "winner": "B" if winner == 1 else "W", "a_won": a_won,
               "reason": reason, "score": score, "moves": len(moves),
               "seconds": round(time.time() - t0, 1)}
        text = sgf.write(moves, black.name, white.name, komi, score)
        (Path(out) / "sgf" / f"game_{g:04d}.sgf").write_text(text)
        with open(Path(out) / "results.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        results.append(rec)
    for p in (pa, pb):
        if hasattr(p, "close"):
            p.close()
    ref.close()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-moves", type=int, default=600)
    ap.add_argument("--komi", type=float, default=7.5)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "sgf").mkdir(parents=True, exist_ok=True)
    done = set()
    if (out / "results.jsonl").exists():  # resume
        done = {json.loads(line)["game"] for line in open(out / "results.jsonl")}
    todo = [g for g in range(args.games) if g not in done]
    chunks = [todo[i::args.workers] for i in range(args.workers)]
    jobs = [(i, c, args.a, args.b, str(out), args.max_moves, args.komi, args.device)
            for i, c in enumerate(chunks) if c]
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(jobs)) as pool:
        pool.map(worker, jobs)
    res = [json.loads(line) for line in open(out / "results.jsonl")]
    wins = sum(r["a_won"] for r in res)
    summary = {"a": args.a, "b": args.b, "games": len(res), "a_wins": wins,
               "a_winrate": wins / len(res)}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
