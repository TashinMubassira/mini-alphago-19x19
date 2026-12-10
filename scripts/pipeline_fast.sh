#!/usr/bin/env bash
# Compressed (~5 h) version of pipeline.sh used for the submitted results.
# Same stages; shorter budgets; CPU-bound GNU Go matches overlap GPU training.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -u -W ignore"
RL_LR=${RL_LR:-5e-4}
RL_HOURS=${RL_HOURS:-0.6}
VGEN_HOURS=${VGEN_HOURS:-0.6}
VTRAIN_HOURS=${VTRAIN_HOURS:-0.33}
SIMS=${SIMS:-400}
mkdir -p runs eval
log() { echo "[$(date +%H:%M:%S)] $*"; }

match() {  # name a b games workers
  [ -f "eval/$1/summary.json" ] || \
    $PY scripts/match.py --a "$2" --b "$3" --games "$4" --workers "$5" --out "eval/$1" \
      > "eval/$1.log" 2>&1
  log "match $1 done: $(cat eval/$1/summary.json 2>/dev/null)"
}

while [ ! -f runs/sl/final.pt ]; do sleep 30; done
log "SL finished"
SL=runs/sl/best.pt

# GNU Go match for the SL policy runs on the CPU while RL uses the GPU
match sl_vs_gnugo "policy:$SL" gnugo:10 40 4 &

if [ ! -f runs/rl/final.pt ]; then
  log "RL start (lr=$RL_LR, ${RL_HOURS}h)"
  $PY scripts/train_rl.py --init $SL --out runs/rl --lr "$RL_LR" --hours "$RL_HOURS" \
    --eval-every 5 --eval-games 64 --pool-every 10 > runs/rl_stdout.log 2>&1
fi
RL=runs/rl/final.pt
log "RL finished"

match rl_vs_gnugo "policy:$RL" gnugo:10 40 4 &
match rl_vs_sl "policy:$RL" "policy:$SL" 100 2 &

if [ ! -f runs/.vgen.done ]; then
  log "value data generation"
  $PY scripts/gen_value_data.py --sl $SL --rl $RL --out data/value --hours "$VGEN_HOURS" \
    --extra 7 > runs/vgen_stdout.log 2>&1 && touch runs/.vgen.done
fi
if [ ! -f runs/value/final.pt ]; then
  log "value training"
  $PY scripts/train_value.py --data data/value --init $SL --out runs/value \
    --hours "$VTRAIN_HOURS" --eval-every 300 > runs/value_stdout.log 2>&1
fi
V=runs/value/best.pt
wait  # finish the background policy matches before the GPU-heavy MCTS matches
log "MCTS evaluation"
match mcts_vs_gnugo "mcts:p=$SL,v=$V,sims=$SIMS" gnugo:10 40 8
match mcts_slv_vs_gnugo "mcts:p=$SL,v=$SL,sims=$SIMS" gnugo:10 24 8
match random_vs_sl random "policy:$SL" 10 2
$PY scripts/elo.py eval/*/results.jsonl --out eval/elo.json > eval/elo.txt 2>&1
$PY scripts/make_figures.py
log "ALL DONE"
