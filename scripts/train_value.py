"""Stage 3b - train the value network v(s) ~ E[z | s] on self-play positions.

Loss = MSE(v, z) + --own-weight * MSE(ownership_pred, ownership_target)
The ownership term is a KataGo-style auxiliary target that gives the network
361 supervised signals per position instead of one, which reduces the
overfitting AlphaGo reported when training on correlated positions.

Splits are by game (5% of games held out). Initialised from the SL network
(trunk transfer); --scratch trains from random weights instead.
Also reports value MSE by game phase for the trained net and for the SL
network's own (KGS-trained) value head, like Fig. 2b of the AlphaGo paper.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alphago.go import records_features  # noqa: E402
from alphago.model import NetConfig, PolicyValueNet, apply_sym  # noqa: E402

PHASES = [(0, 50), (50, 100), (100, 150), (150, 200), (200, 250), (250, 300), (300, 800)]


def load_chunks(path: str, primary_only: bool):
    files = sorted(Path(path).glob("chunk_*.npz"))
    parts = [np.load(f) for f in files]
    recs = np.concatenate([p["recs"] for p in parts])
    game = np.concatenate([p["game"] for p in parts])
    prim = np.concatenate([p["primary"] for p in parts])
    own = np.concatenate([p["own"] for p in parts])
    mnum = np.concatenate([p["movenum"] for p in parts])
    if primary_only:
        recs, game, prim, own, mnum = recs[prim], game[prim], prim[prim], own[prim], mnum[prim]
    return recs, game, own, mnum, len(files)


def batch_tensors(recs, own, idx, k, device):
    feat, _, z, _ = records_features(recs[idx])
    x = apply_sym(torch.from_numpy(feat), k).contiguous().to(device)
    o = apply_sym(torch.from_numpy(own[idx].astype(np.float32)).view(-1, 19, 19), k)
    return x, torch.from_numpy(z).to(device), o.reshape(len(idx), -1).contiguous().to(device)


@torch.no_grad()
def evaluate(net, recs, own, mnum, idx, device, bs=512):
    net.eval()
    preds, zs = [], []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        x, z, _ = batch_tensors(recs, own, j, 0, device)
        _, v, _ = net(x)
        preds.append(v.float().cpu().numpy())
        zs.append(z.cpu().numpy())
    net.train()
    p, z = np.concatenate(preds), np.concatenate(zs)
    out = {"mse": float(((p - z) ** 2).mean()), "acc": float(((p > 0) == (z > 0)).mean())}
    mn = mnum[idx]
    for lo, hi in PHASES:
        s = (mn >= lo) & (mn < hi)
        if s.sum() > 20:
            out[f"mse_{lo}_{hi}"] = float(((p[s] - z[s]) ** 2).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/value")
    ap.add_argument("--init", default="runs/sl/best.pt")
    ap.add_argument("--scratch", action="store_true")
    ap.add_argument("--out", default="runs/value")
    ap.add_argument("--primary-only", action="store_true")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--wd", type=float, default=3e-4)
    ap.add_argument("--own-weight", type=float, default=0.5)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = args.device
    recs, game, own, mnum, nchunks = load_chunks(args.data, args.primary_only)
    games = np.unique(game)
    rng = np.random.default_rng(0)
    held = set(rng.choice(games, size=max(1, len(games) // 20), replace=False).tolist())
    is_val = np.array([g in held for g in game])
    tr_idx, va_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    print(f"{nchunks} chunks, {len(games)} games, train {len(tr_idx)} / val {len(va_idx)} positions")

    if args.scratch:
        sl = PolicyValueNet.load(args.init, "cpu")
        net = PolicyValueNet(NetConfig(**sl.cfg.__dict__)).to(dev)
    else:
        net = PolicyValueNet.load(args.init, dev)
    baseline = evaluate(PolicyValueNet.load(args.init, dev), recs, own, mnum, va_idx, dev)
    print("SL value head on held-out self-play positions:", json.dumps(baseline))
    json.dump(baseline, open(out / "sl_value_baseline.json", "w"), indent=1)

    opt = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, nesterov=True,
                          weight_decay=args.wd)
    t0 = time.time()
    step = 0
    best = 9.0
    log = open(out / "log.jsonl", "w")
    budget = args.hours * 3600
    while True:
        frac = min((time.time() - t0) / budget, 1.0)
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = np.sort(rng.choice(tr_idx, size=args.batch))
        x, z, o = batch_tensors(recs, own, idx, int(rng.integers(8)), dev)
        _, v, own_pred = net(x)
        vloss = F.mse_loss(v, z)
        oloss = F.mse_loss(own_pred, o)
        loss = vloss + args.own_weight * oloss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        done = frac >= 1.0
        if step % args.eval_every == 0 or done:
            res = evaluate(net, recs, own, mnum, va_idx, dev)
            tr = evaluate(net, recs, own, mnum, tr_idx[:: max(1, len(tr_idx) // 20000)], dev)
            rec = {"step": step, "hours": (time.time() - t0) / 3600, "lr": lr,
                   "train_vloss": vloss.item(), "train_own": oloss.item(),
                   "train_mse": tr["mse"], "val": res}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if res["mse"] < best:
                best = res["mse"]
                net.save(str(out / "best.pt"), step=step, val=res)
        if done:
            net.save(str(out / "final.pt"), step=step)
            break


if __name__ == "__main__":
    main()
