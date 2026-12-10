"""Stage 1 - supervised learning of the policy network on KGS expert games.

AlphaGo (Silver et al. 2016) trained a 13-layer SL policy on 29.4M KGS
positions to 57.0% move-prediction accuracy. We train a smaller residual net
under a wall-clock budget, with an auxiliary value head on games with a
standard komi (weight --value-weight).

Learning rate follows a cosine schedule aligned to the time budget, so the run
ends annealed whatever the hardware speed. Runs are resumable (--resume).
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
from alphago.data import Loader, RecordFile  # noqa: E402
from alphago.model import NetConfig, PolicyValueNet, num_params  # noqa: E402


def evaluate(net, val: RecordFile, idx: np.ndarray, device, bs=512):
    net.eval()
    correct = top5 = n = 0
    ploss = vloss = vn = 0.0
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            feat, moves, outcome, vmask = val.batch(idx[i:i + bs])
            x = torch.from_numpy(feat).to(device)
            y = torch.from_numpy(moves).long().to(device)
            logits, v, _ = net(x)
            ploss += F.cross_entropy(logits, y, reduction="sum").item()
            correct += (logits.argmax(1) == y).sum().item()
            top5 += (logits.topk(5, dim=1).indices == y[:, None]).any(1).sum().item()
            o = torch.from_numpy(outcome).to(device)
            m = torch.from_numpy(vmask).to(device)
            vloss += (((v - o) ** 2) * m).sum().item()
            vn += m.sum().item()
            n += len(y)
    net.train()
    return {"val_acc": correct / n, "val_top5": top5 / n, "val_ploss": ploss / n,
            "val_vmse": vloss / max(vn, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kgs")
    ap.add_argument("--out", default="runs/sl")
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--channels", type=int, default=96)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--value-weight", type=float, default=0.25)
    ap.add_argument("--hours", type=float, default=10.0)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--val-size", type=int, default=20000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    train = RecordFile(f"{args.data}/train.bin")
    val = RecordFile(f"{args.data}/val.bin")
    val_idx = np.random.default_rng(123).choice(len(val), size=min(args.val_size, len(val)),
                                                replace=False)
    print(f"train positions {len(train):,}  val positions {len(val):,}")

    net = PolicyValueNet(NetConfig(blocks=args.blocks, channels=args.channels)).to(dev)
    opt = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, nesterov=True,
                          weight_decay=args.wd)
    step, elapsed_before, samples = 0, 0.0, 0
    log_path = out / "log.jsonl"
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        step, elapsed_before, samples = ck["step"], ck["elapsed"], ck["samples"]
        print(f"resumed at step {step}, {elapsed_before / 3600:.2f}h elapsed")
    print(f"params {num_params(net):,}")
    budget = args.hours * 3600
    loader = iter(Loader(train, args.batch, seed=step))
    t0 = time.time()
    last_ck = time.time()
    run_loss = run_acc = 0.0
    run_n = 0
    best = -1.0
    while True:
        elapsed = elapsed_before + time.time() - t0
        frac = min(elapsed / budget, 1.0)
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * frac))
        lr = max(lr, args.lr * 0.002)
        if frac < 0.01:  # warmup
            lr = args.lr * max(frac / 0.01, 0.05)
        for g in opt.param_groups:
            g["lr"] = lr
        feat, moves, outcome, vmask = next(loader)
        x, y = feat.to(dev, non_blocking=True), moves.long().to(dev)
        o, m = outcome.to(dev), vmask.to(dev)
        logits, v, _ = net(x)
        ploss = F.cross_entropy(logits, y)
        vloss = (((v - o) ** 2) * m).sum() / m.sum().clamp(min=1)
        loss = ploss + args.value_weight * vloss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        samples += len(y)
        if step % 50 == 0:
            run_loss += ploss.item()
            run_acc += (logits.argmax(1) == y).float().mean().item()
            run_n += 1
        done = frac >= 1.0
        if step % args.eval_every == 0 or done:
            res = evaluate(net, val, val_idx, dev)
            rec = {"step": step, "samples": samples, "hours": elapsed / 3600, "lr": lr,
                   "train_ploss": run_loss / max(run_n, 1), "train_acc": run_acc / max(run_n, 1),
                   **res}
            run_loss = run_acc = 0.0
            run_n = 0
            print(json.dumps(rec), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if res["val_acc"] > best:
                best = res["val_acc"]
                net.save(str(out / "best.pt"), step=step, **res)
        if done or time.time() - last_ck > 900:
            torch.save({"cfg": net.cfg.__dict__, "state": net.state_dict(), "opt": opt.state_dict(),
                        "step": step, "elapsed": elapsed, "samples": samples}, out / "last.pt")
            last_ck = time.time()
        if done:
            net.save(str(out / "final.pt"), step=step)
            print("finished", flush=True)
            break


if __name__ == "__main__":
    main()
