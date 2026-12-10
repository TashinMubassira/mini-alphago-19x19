"""Batched game play between policy networks (used by RL training, value-data
generation and fast policy-vs-policy evaluation).

Games are played to completion: the only moves allowed are legal moves that do
not fill a player's own eye, and a player passes only when no such move
exists. Two consecutive passes end the game, which is then scored exactly with
Tromp-Taylor area rules (dead stones have been captured by then).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .agents import NetEvaluator, masked_softmax, play_mask
from .go import NUM_MOVES, Board, features_batch

MAX_MOVES = 722


def play_batch(n: int,
               player_of: Callable[[int, Board], str],
               evaluators: dict[str, NetEvaluator],
               rng: np.random.Generator,
               temperature: float = 1.0,
               on_move: Callable | None = None,
               komi: float = 7.5,
               max_moves: int = MAX_MOVES):
    """Play n games in lock-step.

    player_of(game, board) -> key in `evaluators`, or "random" for a uniformly
    random legal move. on_move(game, board_before, move, mask, key) is called
    before each move is played. Returns (boards, black_score_minus_komi).
    """
    boards = [Board() for _ in range(n)]
    done = np.zeros(n, dtype=bool)
    while not done.all():
        active = np.flatnonzero(~done)
        groups: dict[str, list[int]] = {}
        for g in active:
            groups.setdefault(player_of(int(g), boards[g]), []).append(int(g))
        for key, idx in groups.items():
            bds = [boards[g] for g in idx]
            mask = play_mask(bds)
            if key == "random":
                p = mask / mask.sum(1, keepdims=True)
            else:
                logits, _, _ = evaluators[key].evaluate(features_batch(bds))
                p = masked_softmax(logits, mask, temperature)
            # vectorised categorical sampling
            u = rng.random(len(idx))[:, None]
            moves = (p.cumsum(1) < u).sum(1).clip(0, NUM_MOVES - 1)
            for j, g in enumerate(idx):
                m = int(moves[j])
                if not mask[j, m]:  # numerical edge case
                    m = int(np.flatnonzero(mask[j])[-1])
                if on_move is not None:
                    on_move(g, boards[g], m, mask[j], key)
                assert boards[g].play(m)
                if boards[g].game_over() or boards[g].move_number >= max_moves:
                    done[g] = True
    scores = np.array([b.score(komi) for b in boards])
    return boards, scores
