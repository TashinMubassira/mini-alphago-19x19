#!/usr/bin/env bash
# End-to-end AlphaGo pipeline driver. Each stage writes a .done marker, so
# re-running the script skips finished stages (safe to restart after a crash).
#
#   bash scripts/pipeline.sh            # full run (assumes data/kgs exists)
#
# Wall-clock budgets (hours) can be overridden through environment variables.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -W ignore"
SL_HOURS=${SL_HOURS:-9}
RL_HOURS=${RL_HOURS:-6}
VGEN_HOURS=${VGEN_HOURS:-5}
VTRAIN_HOURS=${VTRAIN_HOURS:-1.5}
PILOT_LRS=${PILOT_LRS:-"1e-4 5e-4 2e-3"}
PILOT_ITERS=${PILOT_ITERS:-30}
W=${WORKERS:-8}

stage() { [ -f "runs/.$1.done" ]; }
mark() { touch "runs/.$1.done"; echo "[$(date)] stage $1 done"; }
mkdir -p runs eval

# 0. data
if [ ! -f data/kgs/train.bin ]; then
  mkdir -p data/raw
  curl -s https://u-go.net/gamerecords/ | grep -o 'https://dl.u-go.net/gamerecords/[^"]*bz2' | sort -u > data/raw/urls.txt
  (cd data/raw && xargs -n1 -P4 curl -s -O --retry 3 < urls.txt && for f in *.tar.bz2; do tar -xjf "$f" && rm "$f"; done)
  $PY scripts/prepare_kgs.py --raw data/raw --out data/kgs
fi

# 1. supervised policy network
if ! stage sl; then
  if [ ! -f runs/sl/final.pt ]; then
    $PY scripts/train_sl.py --out runs/sl --hours "$SL_HOURS" --resume
  fi
  mark sl
fi

# 2a. RL learning-rate pilot
if ! stage rl_pilot; then
  for lr in $PILOT_LRS; do
    [ -f "runs/rl_pilot_$lr/final.pt" ] || \
      $PY scripts/train_rl.py --init runs/sl/best.pt --out "runs/rl_pilot_$lr" --lr "$lr" \
        --iters "$PILOT_ITERS" --pool-every 10 --eval-every 10
  done
  $PY - <<EOF
import json
best, score = None, -1
for lr in "$PILOT_LRS".split():
    rows = [json.loads(l) for l in open(f"runs/rl_pilot_{lr}/log.jsonl")]
    ev = [r["win_rate_vs_sl"] for r in rows if "win_rate_vs_sl" in r and r["iter"] >= 20]
    s = sum(ev) / max(len(ev), 1)
    print(f"lr={lr}: win rate vs SL (iters>=20) = {s:.3f}")
    if s > score:
        best, score = lr, s
json.dump({"best_lr": best, "score": score}, open("runs/rl_pilot.json", "w"))
print("chosen lr", best)
EOF
  mark rl_pilot
fi
RL_LR=$($PY -c "import json;print(json.load(open('runs/rl_pilot.json'))['best_lr'])")

# 2b. RL policy network
if ! stage rl; then
  $PY scripts/train_rl.py --init runs/sl/best.pt --out runs/rl --lr "$RL_LR" --hours "$RL_HOURS"
  mark rl
fi

# 3a. value-network data
if ! stage vgen; then
  $PY scripts/gen_value_data.py --sl runs/sl/best.pt --rl runs/rl/final.pt --out data/value \
    --hours "$VGEN_HOURS"
  mark vgen
fi

# 3b. value network
if ! stage value; then
  $PY scripts/train_value.py --data data/value --init runs/sl/best.pt --out runs/value \
    --hours "$VTRAIN_HOURS"
  mark value
fi

# 4. evaluation tournament
SL=runs/sl/best.pt; RL=runs/rl/final.pt; V=runs/value/best.pt
match() {  # name a b games
  if [ ! -f "eval/$1/summary.json" ]; then
    $PY scripts/match.py --a "$2" --b "$3" --games "$4" --workers "$W" --out "eval/$1"
  fi
}
match rl_vs_sl          "policy:$RL" "policy:$SL" 200
match sl_vs_gnugo       "policy:$SL" gnugo:10 100
match rl_vs_gnugo       "policy:$RL" gnugo:10 100
match mcts_vs_gnugo     "mcts:p=$SL,v=$V,sims=400" gnugo:10 100
match mcts_rlp_vs_gnugo "mcts:p=$RL,v=$V,sims=400" gnugo:10 50
match mcts_slv_vs_gnugo "mcts:p=$SL,v=$SL,sims=400" gnugo:10 50
match mcts_vs_sl        "mcts:p=$SL,v=$V,sims=400" "policy:$SL" 50
match random_vs_sl      random "policy:$SL" 20
$PY scripts/elo.py eval/*/results.jsonl --out eval/elo.json | tee eval/elo.txt
mark eval
