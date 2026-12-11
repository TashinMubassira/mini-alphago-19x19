# Reproducing AlphaGo on a full 19×19 board with a single laptop

**CSE 542: Big Data (Stony Brook University), bonus assignment**

Code: <https://github.com/TashinMubassira/mini-alphago-19x19>. All numbers below come from the logs in `runs/` and `eval/`, produced by
`scripts/pipeline_fast.sh`. The two MCTS head-to-head matches in §4.5 were run afterwards with
`scripts/match.py` (players and results are recorded in each `eval/*/summary.json`).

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

**Headline results** (all on the full 19×19 board, komi 7.5):

| Agent | Result |
|---|---|
| SL policy network, move prediction on 30,000 held-out KGS positions | **48.9%** top-1 (**49.7%** with 8-symmetry averaging), **83.1%** top-5; AlphaGo: 57.0% |
| SL policy network alone (no search) vs GNU Go 3.8 level 10 | **36 / 40 wins (90%)** |
| Full system (SL policy prior + value network + 400-simulation MCTS) vs GNU Go | **38 / 40 wins (95%)** |
| Value network vs the SL net's KGS-trained value head (held-out self-play) | MSE **0.558 vs 0.629**, winner predicted correctly in **78.7% vs 77.3%** of positions |
| RL policy vs SL policy (greedy play, 100 games) | 36 / 100: RL did **not** improve greedy play within its 27-iteration budget (see §4.3) |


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
| SL policy | SGD, 340M steps, 50 GPUs, 3 weeks | SGD + Nesterov, batch 256, lr 0.05 with a cosine schedule fitted to a **2 h** budget (16,474 steps = 4.2M positions, i.e. 15% of one epoch), weight decay 1e-4; auxiliary value loss (weight 0.25) on standard-komi games |
| RL policy | 10,000 minibatches × 128 games; opponent pool updated every 500 iterations; REINFORCE with z = ±1 | **27 iterations × 128 games (3,456 games, 30 min)**; pool updated every 10 iterations; REINFORCE with z = ±1, 8 updates per iteration, lr 5e-4, gradient clipping 5 |
| Value data | 30M positions, one per game; U ~ unif{1,450} | **7,167 games** (30 min), U ~ unif{1,350}; the s_{U+1} position plus up to 7 later positions per game (**42,589 positions**) |
| Value net | trained from scratch, MSE | initialised from the SL net; MSE + 0.5 × ownership MSE; 5% of games held out |
| Search | APV-MCTS, c_puct = 5, λ = 0.5 (value net + rollouts), 40 search threads | batched PUCT MCTS, c_puct = 1.5, **λ = 0** (value net only), 400 simulations per move, 16 leaves per batch with virtual loss, tree reuse |

Self-play games are played to completion with the rules usual in Monte-Carlo Go: a player may not
fill its own eye and passes only when no other legal move exists. Games are then scored exactly
with Tromp–Taylor rules (komi 7.5). Matches against GNU Go are scored by GNU Go's own `final_score`
(Chinese rules, dead stones removed). The match runner saves an SGF of every game in
`eval/*/sgf/`.

## 4. Results

### 4.1 Stage 1: SL policy network (move prediction)

![SL accuracy](figures/sl_accuracy.png)

Accuracy on 30,000 positions sampled from the 1,412 held-out KGS games (95% CI ±0.6 points):

| Network | top-1 | top-3 | top-5 | top-1, moves 0–29 | 30–99 | 100–199 | 200+ |
|---|---|---|---|---|---|---|---|
| SL policy, single pass | **48.9%** | 72.8% | 82.1% | 48.8% | 48.6% | 48.6% | 51.0% |
| SL policy, 8-symmetry average | **49.7%** | 73.6% | **83.1%** | 47.9% | 49.8% | 49.3% | 52.5% |
| RL policy, single pass | 48.5% | 72.6% | 81.8% | 46.7% | 48.7% | 48.2% | 50.8% |
| *AlphaGo SL policy (13 layers, 192 filters)* | *57.0%* | | | | | | |

The single-pass number is the one comparable to AlphaGo's 57.0%. The 8-symmetry average is a
standard test-time augmentation and is reported separately. The gap to AlphaGo is expected:
our network has about 4× fewer parameters and saw **4.2M training positions (15% of one epoch)**
against AlphaGo's 340M steps, and accuracy was still rising when the 2-hour budget ran out (see
the figure). The RL network predicts human moves slightly less well than the SL network it
started from (48.5% vs 48.9%), as in AlphaGo, where RL also moves the policy away from human play.

### 4.2 Playing strength without search

Each policy plays its highest-probability legal move. Each player takes Black in half of the games.

| Match | Result |
|---|---|
| SL policy vs GNU Go 3.8 (level 10) | **36 / 40 (90%)**; 18/20 as Black, 18/20 as White |
| RL policy vs GNU Go 3.8 (level 10) | 28 / 40 (70%) |
| Random legal moves vs SL policy | 0 / 10 (sanity check) |

For reference, AlphaGo's SL policy *without search* won 11% against Pachi, a much stronger
Monte-Carlo program than GNU Go (Pachi is rated 1298 Elo against GNU Go's 431 on the paper's scale).

### 4.3 Stage 2: RL policy network

![RL win rate](figures/rl_winrate.png)

During training, the RL policy's win rate against the frozen SL policy, both *sampling* moves as
in the paper, rose from 48% (iteration 1) to 58–59% (iterations 10–20). It was 53% at iteration 25,
but each point uses only 64 games, so its 95% CI is about ±12 points. In a 100-game
**greedy** head-to-head, however, the final RL policy won only **36 / 100** against the SL policy,
and it beat GNU Go less often (70% vs 90%).

Our reading: with 27 iterations (3,456 games, 0.3% of AlphaGo's 1.28M), REINFORCE improved the
policy's *sampling* distribution, mainly by removing low-probability blunders. That is what the
training objective rewards. It did not yet change the *argmax* move for the better. This is a
negative result we report as is rather than hide. It is consistent with AlphaGo's own finding
that the SL policy, not the RL policy, made the better prior for search. Silver et al. (2016)
note that the SL policy network performed better in AlphaGo than the stronger RL policy network,
presumably because humans select a diverse beam of promising moves whereas RL optimises for the
single best move. Our search therefore also uses the SL policy for priors.

### 4.4 Stage 3: value network

![value MSE by phase](figures/value_mse_by_phase.png)

Evaluated on 2,172 positions from 5% of the self-play games, held out by game:

| Move number | 0–49 | 50–99 | 100–149 | 150–199 | 200–249 | 250–299 | 300+ | all | winner predicted |
|---|---|---|---|---|---|---|---|---|---|
| SL net value head (trained on KGS results) | 1.013 | 1.056 | 0.858 | 0.884 | 0.844 | 0.706 | 0.238 | 0.629 | 77.3% |
| **Value network (self-play, this stage)** | 1.005 | 0.943 | 0.836 | 0.833 | 0.749 | 0.600 | 0.175 | **0.558** | **78.7%** |

(MSE against z ∈ {−1, +1}; predicting 0 always gives 1.0.) As in Fig. 2b of the paper, error falls
as the game progresses. The dedicated value network is better at every stage of the game, with an
11% lower overall MSE. Training MSE (0.49) is below validation MSE (0.56), the mild overfitting
expected from 7k games where AlphaGo used 30M. Opening positions are close to unpredictable for
both networks.

### 4.5 Stage 4: MCTS and Elo ratings

![Elo](figures/elo.png)

| Match (MCTS: 400 simulations per move, SL policy prior) | Result |
|---|---|
| MCTS + value network vs GNU Go | **38 / 40 (95%)**; 19/20 as Black, 19/20 as White |
| MCTS + SL value head vs GNU Go | **24 / 24 (100%)** |
| MCTS + value network vs MCTS + SL value head (head-to-head) | 11 / 20 (55%): no significant difference |
| MCTS + SL value head vs SL policy without search | **20 / 20 (100%)** |

Elo ratings from all 294 evaluation games (Bradley–Terry maximum likelihood, the model behind
BayesElo, with a weak prior; 95% bootstrap intervals), anchored like the AlphaGo paper at
**GNU Go 3.8 level 10 = 431**:

| Agent | Elo | 95% CI |
|---|---|---|
| MCTS (400 sims) + SL policy prior + SL value head | **1162** | [1019, 1415] |
| MCTS (400 sims) + SL policy prior + value network | **1142** | [934, 1469] |
| SL policy, no search | 717 | [629, 801] |
| RL policy, no search | 607 | [525, 697] |
| GNU Go 3.8, level 10 (anchor) | 431 | — |
| Random legal moves | 104 | [7, 235] |

Search adds roughly **+430 Elo** over the raw policy, and the policy network is roughly **+290 Elo**
above GNU Go. The two MCTS variants are statistically tied. Their head-to-head was 11–9 and both
nearly always beat GNU Go, so their wide intervals reflect a ceiling effect: a stronger reference
opponent (e.g. Pachi or Fuego) would be needed to separate them. On the paper's scale, Fuego was
rated 1148 and Pachi 1298 (Ext. Data Table 6). We did not play those programs, so we make no claim
of equivalence; the numbers are given only to locate the scale.

Search turns a policy that already beats GNU Go 90% of the time into one that almost never
loses. GNU Go resigned in 26 of the 38 games it lost to the main system. The SGF files of every game are in
`eval/*/sgf/` and can be replayed in any Go viewer.


## 5. Discussion

**What reproduced.** The qualitative structure of AlphaGo's results holds at 19×19 on a
laptop budget:

1. A convolutional policy trained on strong human games already plays well: 90% against GNU Go
   with no search at all.
2. A value network trained on self-play positions from the SL → random → RL recipe beats the
   value head learned from human game results at every stage of the game, and its error falls
   steadily as the game progresses (Fig. 2b of the paper).
3. Adding PUCT search on top of the networks gives the strongest agent (95–100% against GNU Go).
4. The SL policy is a better search prior than the RL policy, matching the paper's remark.

**What did not reproduce at this budget.** RL by policy gradient did not improve greedy play. AlphaGo
ran 10,000 iterations of 128 games; we ran 27. The training-time win rate (sampling) rose to about
58%, which suggests the method works but needs orders of magnitude more games. The full-length
driver (`scripts/pipeline.sh`, about 30 h on this laptop) is included for a longer run.

**Where the compute went.** About 2 h on the SL network, 0.5 h each on RL and value-data generation,
0.3 h on value training, and about 1.5 h on evaluation (294 evaluation games, 144 of them against GNU Go,
mostly run on the CPU in parallel with GPU training). Throughput on the M4 GPU: about 600 positions/s
for training and about 3,000 positions/s for batched inference.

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
- **Memory, not FLOPs, was the surprise bottleneck.** The first RL run fed all ~3,200 positions
  of a policy-gradient minibatch through the network at once. The activations exceeded the
  laptop's 16 GB of unified memory, and the OS started swapping: 663 s per iteration instead of
  ~60 s. Accumulating gradients over 512-position chunks computes the identical update and made
  RL 11× faster. The log of the failed run is kept in `runs/rl_attempt1_oom/log.jsonl`.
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
