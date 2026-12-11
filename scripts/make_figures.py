"""Produce report figures from run logs (skips any figure whose inputs are missing).

  python scripts/make_figures.py  ->  report/figures/*.png
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("report/figures")
OUT.mkdir(parents=True, exist_ok=True)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"  # validated categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def jsonl(p):
    return [json.loads(line) for line in open(p)] if Path(p).exists() else []


def label_end(ax, x, y, text, color=INK):
    ax.annotate(text, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", color=color, fontsize=9)


def fig_sl():
    rows = jsonl("runs/sl/log.jsonl")
    if not rows:
        return
    x = [r["samples"] / 1e6 for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for key, c, name in [("val_top5", C2, "top-5"), ("val_acc", C1, "top-1")]:
        y = [100 * r[key] for r in rows]
        ax.plot(x, y, color=c)
        label_end(ax, x, y, f"{name}  {y[-1]:.1f}%")
    ax.axhline(57.0, color=INK2, lw=1, ls="--")
    ax.text(x[0], 57.6, "AlphaGo SL policy, top-1 (57.0%)", color=INK2, fontsize=8)
    ax.set_xlabel("training positions seen (millions)")
    ax.set_ylabel("held-out KGS move prediction (%)")
    ax.set_title("Supervised policy: move-prediction accuracy on held-out KGS games",
                 loc="left", fontsize=10)
    fig.savefig(OUT / "sl_accuracy.png")
    plt.close(fig)


def fig_rl():
    rows = [r for r in jsonl("runs/rl/log.jsonl") if "win_rate_vs_sl" in r]
    pilots = sorted(glob.glob("runs/rl_pilot_*/log.jsonl"))
    if rows:
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        x = [r["iter"] for r in rows]
        y = [100 * r["win_rate_vs_sl"] for r in rows]
        n = 64  # games per evaluation point (train_rl.py --eval-games in pipeline_fast.sh)
        err = [196 * ((v / 100) * (1 - v / 100) / n) ** 0.5 for v in y]
        ax.errorbar(x, y, yerr=err, color=C1, marker="o", ms=4, capsize=3, elinewidth=1)
        ax.axhline(50, color=INK2, lw=1, ls="--")
        ax.set_ylim(25, 80)
        ax.set_xlabel("RL iteration (128 self-play games each)")
        ax.set_ylabel("win rate vs SL policy (%)")
        ax.set_title("RL policy vs the SL policy it started from (64 sampled games per point, 95% CI)",
                     loc="left", fontsize=10)
        fig.savefig(OUT / "rl_winrate.png")
        plt.close(fig)
    if pilots:
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        for p, c in zip(pilots, [C1, C2, C3]):
            lr = Path(p).parent.name.replace("rl_pilot_", "")
            rr = [r for r in jsonl(p) if "win_rate_vs_sl" in r]
            x = [r["iter"] for r in rr]
            y = [100 * r["win_rate_vs_sl"] for r in rr]
            ax.plot(x, y, color=c, marker="o", ms=4)
            label_end(ax, x, y, f"lr={lr}")
        ax.axhline(50, color=INK2, lw=1, ls="--")
        ax.set_xlabel("RL iteration")
        ax.set_ylabel("win rate vs SL policy (%)")
        ax.set_title("RL learning-rate pilot", loc="left", fontsize=10)
        fig.savefig(OUT / "rl_pilot.png")
        plt.close(fig)


def fig_value():
    base = Path("runs/value/sl_value_baseline.json")
    rows = jsonl("runs/value/log.jsonl")
    if not (base.exists() and rows):
        return
    b = json.load(open(base))
    best = min(rows, key=lambda r: r["val"]["mse"])["val"]
    keys = [k for k in best if k.startswith("mse_")]
    labels = [k[4:].replace("_", "-") for k in keys]
    labels[-1] = labels[-1].split("-")[0] + "+"
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    xs = range(len(keys))
    for src, c, name in [(b, C2, "SL net value head (trained on KGS results)"),
                         (best, C1, "value net (trained on self-play)")]:
        y = [src.get(k, float("nan")) for k in keys]
        ax.plot(xs, y, color=c, marker="o", ms=4, label=name)
    ax.axhline(1.0, color=INK2, lw=1, ls="--")
    ax.text(len(keys) - 1, 1.03, "MSE of always predicting 0", color=INK2, fontsize=8, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(list(xs), labels)
    ax.set_xlabel("move number of the evaluated position")
    ax.set_ylabel("MSE vs game outcome")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Value prediction error on held-out self-play positions by game phase",
                 loc="left", fontsize=10)
    fig.savefig(OUT / "value_mse_by_phase.png")
    plt.close(fig)


def short(name: str) -> str:
    if name.startswith("gnugo"):
        return "GNU Go 3.8 (level 10)"
    if name == "random":
        return "random legal moves"
    kind = name.split(":")[0]
    if kind == "policy":
        return ("RL" if "/rl/" in name else "SL") + " policy (no search)"
    if kind == "mcts":
        kv = dict(x.split("=") for x in name.split(":", 1)[1].split(","))
        p = "RL" if "/rl/" in kv["p"] else "SL"
        v = "value net" if "/value/" in kv.get("v", "") else "SL value head"
        return f"MCTS {kv.get('sims', 400)} sims: {p} prior + {v}"
    return name


def fig_elo():
    p = Path("eval/elo.json")
    if not p.exists():
        return
    rows = json.load(open(p))
    rows = sorted(rows, key=lambda r: r["elo"])
    fig, ax = plt.subplots(figsize=(6.8, 0.42 * len(rows) + 1.2))
    ys = range(len(rows))
    for y, r in zip(ys, rows):
        c = INK2 if r["player"].startswith("gnugo") else C1
        ax.plot([r["lo"], r["hi"]], [y, y], color=c, lw=1.2)
        ax.plot([r["elo"]], [y], "o", color=c, ms=7, mec="white", mew=1.5)
        ax.annotate(f"{r['elo']:.0f}", (r["hi"], y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_yticks(list(ys), [short(r["player"]) for r in rows], fontsize=8)
    for elo, name in [(1148, "Fuego*"), (1298, "Pachi*")]:
        ax.axvline(elo, color=GRID, lw=1.5, ls="--", zorder=0)
        ax.text(elo, len(rows) - 0.4, name, color=INK2, fontsize=7, ha="center")
    ax.set_xlabel("Elo (anchor: GNU Go level 10 = 431, as in the AlphaGo paper); bars = 95% CI")
    ax.set_title("Playing strength of each agent", loc="left", fontsize=10)
    fig.text(0.01, -0.02, "* published ratings from AlphaGo paper (Ext. Data Table 6), for "
             "reference only; those programs were not played here.", fontsize=7, color=INK2)
    ax.grid(axis="y", visible=False)
    fig.savefig(OUT / "elo.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_sl, fig_rl, fig_value, fig_elo):
        f()
    print(sorted(str(p) for p in OUT.glob("*.png")))
