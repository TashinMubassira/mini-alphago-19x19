"""Move-prediction accuracy of policy networks on held-out KGS games.

Reports, for each network:
  * single-pass accuracy (identity orientation; comparable to AlphaGo's 57.0%)
  * 8-symmetry ensemble accuracy (average of the softmax over all 8 board
    rotations/reflections - a standard test-time augmentation)
  * top-1/3/5 and accuracy by game phase.

  python scripts/eval_policy.py runs/sl/best.pt runs/rl/final.pt --n 50000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alphago.data import RecordFile  # noqa: E402
from alphago.model import PolicyValueNet, apply_sym, sym_policy  # noqa: E402

PHASES = [(0, 30), (30, 100), (100, 200), (200, 1000)]


@torch.no_grad()
def run(path, val, idx, device, bs=500):
    net = PolicyValueNet.load(path, device).eval()
    single, ens, mvs, mnum = [], [], [], []
    for i in range(0, len(idx), bs):
        j = np.sort(idx[i:i + bs])
        feat, moves, _, _ = val.batch(j)
        x = torch.from_numpy(feat)
        acc = None
        for k in range(8):
            logits, _, _ = net(apply_sym(x, k).contiguous().to(device))
            p = torch.softmax(sym_policy(logits.float().cpu(), k, inverse=True), 1)
            if k == 0:
                single.append(p.topk(5, 1).indices.numpy())
            acc = p if acc is None else acc + p
        ens.append(acc.topk(5, 1).indices.numpy())
        mvs.append(moves)
        mnum.append(val.recs[j, 114].astype(int) | (val.recs[j, 115].astype(int) << 8))
    single, ens = np.concatenate(single), np.concatenate(ens)
    y, mnum = np.concatenate(mvs), np.concatenate(mnum)
    out = {}
    for name, top in [("single", single), ("ensemble8", ens)]:
        hit = top == y[:, None]
        out[name] = {"top1": float(hit[:, 0].mean()), "top3": float(hit[:, :3].any(1).mean()),
                     "top5": float(hit.any(1).mean())}
        for lo, hi in PHASES:
            s = (mnum >= lo) & (mnum < hi)
            out[name][f"top1_moves_{lo}_{hi}"] = float(hit[s, 0].mean())
    # 95% CI half-width for top-1 (binomial)
    out["n"] = int(len(y))
    out["ci95_top1"] = float(1.96 * np.sqrt(0.25 / len(y)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nets", nargs="+")
    ap.add_argument("--data", default="data/kgs/val.bin")
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--out", default="eval/policy_accuracy.json")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    val = RecordFile(args.data)
    idx = np.random.default_rng(7).choice(len(val), size=min(args.n, len(val)), replace=False)
    res = {}
    for p in args.nets:
        res[p] = run(p, val, idx, args.device)
        print(p, json.dumps(res[p]), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
