# Reproducing AlphaGo on a full 19×19 board with a single laptop

**CSE 542: Big Data (Stony Brook University), bonus assignment**
Code: this repository. All numbers below come from the logs in `runs/` and `eval/`, produced by
`scripts/pipeline_fast.sh`.

## 1. Goal and summary

The assignment was to reproduce AlphaGo (Silver et al., 2016) at the regular 19×19 board size,
using Eric Jang's AutoGo project and interview as reference. AutoGo itself targets a multi-GPU
cluster (Docker workers over SSH, a C++ MCTS extension), so instead of porting it I wrote a compact
implementation of the **original AlphaGo pipeline**, sized for one Apple M4 laptop
(10 CPU cores, 16 GB RAM, integrated GPU through PyTorch MPS):

1. **SL policy network**: supervised move prediction on 27.4M positions from strong KGS games.
2. **RL policy network**: policy-gradient self-play against a pool of earlier versions of itself.
3. **Value network**: regression on game outcomes from self-play positions generated with
   AlphaGo's recipe (SL moves → one uniformly random move → RL moves until the end).
4. **Search**: asynchronous policy-and-value MCTS (PUCT selection, policy priors, value-network
   leaf evaluation, batched with virtual loss).
5. **Evaluation**: games against GNU Go 3.8 (level 10), with Elo ratings anchored exactly as in
   the AlphaGo paper (GNU Go level 10 = 431 Elo).

RESULTS_SUMMARY

The whole pipeline ran in about **five hours of wall-clock time** on the laptop. AlphaGo's ran for
weeks on 50 GPUs. The board size and every algorithmic stage are the paper's; the main reductions
are the network size (1.05M parameters, about 7× smaller than AlphaGo's) and the number of training
updates.

## 2. Data (the "big data" part)

| | AlphaGo (2016) | This work |
|---|---|---|
| Source | KGS, 6–9 dan | KGS, games with a 7d+ player or two 6d+ players ([u-go.net](https://u-go.net/gamerecords/), 2001–2019) |
| Raw games | 160,000 | 228,849 SGF files (894 MB) |
| After filtering | 29.4M positions | **27.4M training positions** (139,090 games) + 275,874 validation positions (1,412 held-out games) |

Pipeline (`scripts/prepare_kgs.py`): parse the SGFs in 8 parallel processes; drop handicap and
setup-stone games (86,839) and games shorter than 30 moves (1,508); replay every game through the
C rules engine (no illegal moves were found); and emit one fixed-size **128-byte record per
position**. Each record holds the board packed at 2 bits per point, side to move, ko point, the
last 8 moves, the expert's move, and the game result. The train/validation split is **by game**
(a hash of the file path), so no validation position comes from a training game.

All 27.4M records take 3.5 GB and are memory-mapped (`numpy.memmap`) instead of loaded into RAM.
A background thread samples random minibatches, decodes them into the 27 input planes in C (about
34,000 positions/s on one core), and applies one of the 8 board symmetries (rotations and
reflections). The full corpus is processed in **13 seconds** of wall-clock time.

## 3. Implementation

### 3.1 Rules engine and features (`alphago/csrc/go.c`)
A Go engine written in C (captures, simple ko, suicide forbidden, Tromp–Taylor area scoring,
ownership maps), called from Python through `ctypes`. It plays about 120,000 random moves per second
from a Python loop. Network inputs follow AlphaGo's hand-crafted feature planes (Extended Data
Table 2), condensed to **27 planes**:

| Planes | Feature |
|---|---|
| 0–2 | own stones, opponent stones, empty points |
| 3–10 | own / opponent stones whose group has 1, 2, 3, ≥4 liberties |
| 11–18 | locations of the last 8 moves |
| 19 | ko point |
| 20 | legal, "sensible" moves (does not fill an own eye) |
| 21–22 | capturing moves; self-atari moves (liberties after the move, via 361-bit liberty bitsets) |
| 23–24 | stones captured by a ladder; moves that start a working ladder (recursive ladder reader) |
| 25–26 | constant ones (board edge); colour to play (komi asymmetry) |

18 unit tests (`tests/`) cover captures, ko, suicide, eyes, ladders, scoring, the record
encoding, consistency of the symmetry transformations with the rules engine, and MCTS backups.

### 3.2 Network (`alphago/model.py`)
A residual tower (AlphaGo Zero style) replaces AlphaGo's plain 13-layer CNN: a 3×3 stem, then
**6 residual blocks × 96 channels**, where every third block adds a KataGo-style global-pooling
bias. Heads:
- **policy**: 362 logits (361 points plus pass)
- **value**: tanh scalar
- **ownership**: auxiliary per-point tanh, used only when training the value network

1.05M parameters. The size was chosen by benchmarking: on the M4 GPU this net trains at about 850
positions/s and runs inference at about 3,000 positions/s. A 10×128 net is 2.6× slower, which would
have meant seeing less than half the data in the time available.

### 3.3 Training stages

| Stage | AlphaGo | This work |
|---|---|---|
| SL policy | SGD, 340M steps, 50 GPUs, 3 weeks | SGD + Nesterov, batch 256, lr 0.05 with a cosine schedule fitted to a **2 h** budget, weight decay 1e-4; auxiliary value loss (weight 0.25) on standard-komi games |
| RL policy | 10,000 minibatches × 128 games; opponent pool updated every 500 iterations; REINFORCE with z = ±1 | RL_ITERS iterations × 128 games (RL_GAMES games); pool updated every 10 iterations; REINFORCE with z = ±1, 8 updates per iteration, lr 5e-4, gradient clipping 5 |
| Value data | 30M positions, one per game; U ~ unif{1,450} | VALUE_GAMES games, U ~ unif{1,350}; the s_{U+1} position plus 7 later positions per game (VALUE_POS positions) |
| Value net | trained from scratch, MSE | initialised from the SL net; MSE + 0.5 × ownership MSE; 5% of games held out |
| Search | APV-MCTS, c_puct = 5, λ = 0.5 (value net + rollouts), 40 search threads | batched PUCT MCTS, c_puct = 1.5, **λ = 0** (value net only), 400 simulations per move, 16 leaves per batch with virtual loss, tree reuse |

Self-play games are played to completion with the rules usual in Monte-Carlo Go: a player may not
fill its own eye and passes only when no other legal move exists. Games are then scored exactly
with Tromp–Taylor rules (komi 7.5). Matches against GNU Go are scored by GNU Go's own `final_score`
(Chinese rules, dead stones removed). The match runner saves an SGF of every game in
`eval/*/sgf/`.

## 4. Results

RESULTS_SECTIONS

## 5. Discussion

DISCUSSION

### Deviations from the paper and why
- **Network size and training budget** are the dominant difference: 1M parameters trained for 2
  hours, compared with about 4M parameters trained for weeks on 50 GPUs. Every other stage runs at
  the full 19×19 board size.
- **No rollout policy (λ = 0).** AlphaGo's best setting mixed value-network and rollout
  evaluations (λ = 0.5). Its value-network-only variant (λ = 0) was still rated 2177 Elo, far
  above every other program (Ext. Data Table 7). A fast rollout policy in pure Python would have
  been the bottleneck.
- **More than one value-training position per game.** AlphaGo drew 30M positions from 30M separate
  games to avoid overfitting to correlated positions. With a budget of a few thousand games, we
  take 8 positions per game and add the KataGo ownership target, which regularises the value head.
- **Residual tower with global pooling** in place of AlphaGo's plain CNN, following AlphaGo Zero
  and KataGo (Eric Jang also found ResNets work best at low budgets).

### Lessons
- **Engineering is the bottleneck, not the algorithm.** As Jang notes, the important steps are a
  correct, fast rules engine and a well-tested data path. A first smoke test exposed a
  struct-padding mismatch between the C board and its Python view (the ko field sits one byte
  later than expected), which would have silently corrupted training. The symmetry-consistency
  test (features of a transformed game must equal transformed features of the game) guards the
  augmentation, where a wrong move permutation would cause similarly silent damage.
- **Hand-crafted features buy a lot of sample efficiency.** The SL network reached 38.5%
  validation accuracy after just 56k positions (one minute of training), largely because the
  liberty, capture and ladder planes encode tactics the network would otherwise have to learn.
- **Budget by wall-clock time, not steps.** Cosine schedules defined over a time budget
  rather than a step count, resumable checkpoints, and a staged driver with completion markers
  let the run be re-planned mid-way: the budget was compressed from 30 h to 5 h after the first
  run had started, without losing any training.

## 6. Reproducing

```bash
brew install gnu-go uv
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch numpy matplotlib pytest
.venv/bin/python -m pytest -q tests
bash scripts/pipeline.sh        # full-length run (~30 h on an M4); pipeline_fast.sh = this report (~5 h)
```
Play the bot in Sabaki through GTP: `scripts/gtp_engine.py` (see the README).

## References
- D. Silver et al. *Mastering the game of Go with deep neural networks and tree search.* Nature 529 (2016).
- D. Silver et al. *Mastering the game of Go without human knowledge.* Nature 550 (2017).
- D. J. Wu. *Accelerating Self-Play Learning in Go* (KataGo), arXiv:1902.10565 (2019).
- E. Jang. AutoGo, https://github.com/ericjang/autogo, and interview with D. Patel, https://www.dwarkesh.com/p/eric-jang (2026).
- KGS game records: https://u-go.net/gamerecords/
