"""Elo ratings from all match results (Bradley-Terry / logistic model, as in
BayesElo), anchored like the AlphaGo paper: GNU Go 3.8 level 10 = 431 Elo
(Silver et al. 2016, Extended Data Table 6).

  python scripts/elo.py eval/*/results.jsonl --out report/elo.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

ANCHOR = ("gnugo:10", 431.0)


def fit(pairs, players, prior_sd=600.0, iters=50):
    """MAP Bradley-Terry ratings by Newton's method.

    pairs: list of (a, b, wins_of_a, games). A weak Gaussian prior (sd
    `prior_sd` Elo around 0) keeps undefeated players finite, playing the
    role of BayesElo's virtual draws.
    """
    idx = {p: k for k, p in enumerate(players)}
    n_p = len(players)
    c = np.log(10) / 400
    r = np.zeros(n_p)
    for _ in range(iters):
        g = -r / prior_sd ** 2
        H = -np.eye(n_p) / prior_sd ** 2
        for a, b, w, n in pairs:
            i, j = idx[a], idx[b]
            p = 1 / (1 + np.exp(-c * (r[i] - r[j])))
            g[i] += c * (w - n * p)
            g[j] -= c * (w - n * p)
            h = c * c * n * p * (1 - p)
            H[i, i] -= h
            H[j, j] -= h
            H[i, j] += h
            H[j, i] += h
        step = np.linalg.solve(H, g)
        r -= step
        if np.abs(step).max() < 1e-6:
            break
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--boot", type=int, default=200)
    args = ap.parse_args()

    games = []
    for f in args.files:
        for line in open(f):
            r = json.loads(line)
            games.append((r["a"], r["b"], 1 if r["a_won"] else 0))
    players = sorted({g[0] for g in games} | {g[1] for g in games})

    def agg(gs):
        d = defaultdict(lambda: [0, 0])
        for a, b, w in gs:
            d[(a, b)][0] += w
            d[(a, b)][1] += 1
        return [(a, b, w, n) for (a, b), (w, n) in d.items()]

    def rate(gs):
        r = fit(agg(gs), players)
        if ANCHOR[0] in players:
            r = r - r[players.index(ANCHOR[0])] + ANCHOR[1]
        return r

    r = rate(games)
    rng = np.random.default_rng(0)
    boots = np.array([rate([games[i] for i in rng.integers(0, len(games), len(games))])
                      for _ in range(args.boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    table = sorted(zip(players, r, lo, hi), key=lambda t: -t[1])
    print(f"{'player':70s} {'Elo':>6s}  95% CI")
    for p, e, l, h in table:
        print(f"{p:70s} {e:6.0f}  [{l:.0f}, {h:.0f}]")
    if args.out:
        json.dump([{"player": p, "elo": e, "lo": l, "hi": h} for p, e, l, h in table],
                  open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
