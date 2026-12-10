# Mini-AlphaGo: reproducing the AlphaGo pipeline on a full 19×19 board with one laptop

A from-scratch reproduction of the AlphaGo training pipeline (Silver et al., *Nature* 2016)
on the **full 19×19 board**, sized to run on a single Apple-silicon laptop (M4, 16 GB).
Inspired by Eric Jang's [AutoGo](https://github.com/ericjang/autogo) and his
[conversation with Dwarkesh Patel](https://www.dwarkesh.com/p/eric-jang).

The full write-up with results is in [`report/REPORT.md`](report/REPORT.md).

| AlphaGo stage | This repo | Script |
|---|---|---|
| SL policy network on 29.4M KGS positions (160k games) | ResNet policy+value net on **27.4M KGS positions (139k games, 6d+)** | `scripts/train_sl.py` |
| RL policy network: REINFORCE vs pool of past selves | same algorithm, smaller budget, LR chosen by pilot | `scripts/train_rl.py` |
| Value network on 30M positions, one per self-play game (SL → random move → RL) | same generation recipe, plus a KataGo-style ownership auxiliary target | `scripts/gen_value_data.py`, `scripts/train_value.py` |
| APV-MCTS with PUCT, policy priors, value-net leaf evaluation | batched PUCT MCTS with virtual loss (λ = 0, i.e. no rollouts) | `alphago/mcts.py` |
| Elo vs GnuGo / Pachi / Fuego … (BayesElo, GnuGo = 431) | matches vs **GNU Go 3.8 level 10**, Bradley–Terry Elo anchored at GnuGo = 431 | `scripts/match.py`, `scripts/elo.py` |

## Layout

```
alphago/
  csrc/go.c      C rules engine (captures, ko, suicide, Tromp-Taylor scoring) + 27 AlphaGo-style
                 input planes (liberties, captures, self-atari, ladders, history) + ladder reader
  go.py          ctypes wrapper (builds the C library automatically on first import)
  sgf.py         SGF reader/writer
  model.py       residual policy/value network with KataGo global-pooling blocks; 8 symmetries
  data.py        memory-mapped dataset of 128-byte position records + augmentation
  agents.py      network evaluator, policy-only agents
  mcts.py        batched APV-MCTS (PUCT, virtual loss, tree reuse, multi-game batching)
  selfplay.py    lock-step batched self-play between networks
  gtp.py         GTP client (GNU Go), GTP server (play the bot in Sabaki/GoGui), GNU Go referee
  players.py     build players from spec strings ("mcts:p=…,v=…,sims=400", "gnugo:10", …)
scripts/         prepare_kgs, train_sl, train_rl, gen_value_data, train_value, match, elo,
                 make_figures, gtp_engine, pipeline.sh (runs everything end to end)
tests/           unit tests: rules, ko, suicide, eyes, ladders, symmetries, records, MCTS
report/          REPORT.md and figures
```

## Reproduce

```bash
brew install gnu-go uv                       # macOS; on Linux use apt install gnugo
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch numpy matplotlib pytest
.venv/bin/python -m pytest -q tests          # 18 tests
bash scripts/pipeline.sh                     # download KGS -> SL -> RL -> value -> MCTS eval
```

Each stage writes a marker in `runs/`, so `pipeline.sh` can be re-run after an interruption.
Stage budgets are set with environment variables (`SL_HOURS`, `RL_HOURS`, `VGEN_HOURS`, …).

## Play against it

```bash
.venv/bin/python scripts/gtp_engine.py --player "mcts:p=runs/sl/best.pt,v=runs/value/best.pt,sims=800"
```
In [Sabaki](https://sabaki.yichuanshen.de/): *Engines → Manage Engines → Add*, with the path set to
`.venv/bin/python` and the arguments set to the command above.

## Data

KGS game records from players rated 7d+ (or both 6d+), from
[u-go.net/gamerecords](https://u-go.net/gamerecords/) (2001–2019, 228,849 games; handicap games
dropped, 1% of games held out by game for validation).
