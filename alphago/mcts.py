"""Asynchronous-policy-and-value MCTS (APV-MCTS, Silver et al. 2016), batched.

Selection uses the PUCT rule
    a* = argmax_a  Q(s,a) + c_puct * P(s,a) * sqrt(sum_b N(s,b)) / (1 + N(s,a))
where the prior P comes from the policy network and leaves are evaluated by
the value network (AlphaGo's mixing constant lambda = 0, i.e. no rollouts).
Many leaves are collected per network call using virtual loss, and several
independent trees (games) can be searched in the same call.
"""

from __future__ import annotations

import math

import numpy as np

from .agents import NetEvaluator, masked_softmax
from .go import NN, PASS, Board, features_batch, legal_mask_batch


class Node:
    __slots__ = ("board", "moves", "P", "N", "W", "children", "value", "terminal", "expanded")

    def __init__(self, board: Board):
        self.board = board
        self.expanded = False
        self.terminal = board.game_over()
        self.value = 0.0  # net value from this node's side-to-play perspective
        self.moves = self.P = self.N = self.W = None
        self.children: list | None = None

    def expand(self, priors_full: np.ndarray, mask: np.ndarray, value: float):
        self.moves = np.flatnonzero(mask)
        p = priors_full[self.moves]
        self.P = (p / p.sum()).astype(np.float32)
        self.N = np.zeros(len(self.moves), dtype=np.float32)
        self.W = np.zeros(len(self.moves), dtype=np.float32)
        self.children = [None] * len(self.moves)
        self.value = float(value)
        self.expanded = True

    @property
    def visits(self) -> float:
        return float(self.N.sum()) if self.expanded else 0.0


def terminal_value(board: Board, komi: float) -> float:
    """Tromp-Taylor result from the side-to-play's perspective."""
    s = board.score(komi)
    v = 1.0 if s > 0 else -1.0
    return v if board.to_play == 1 else -v


class MCTS:
    def __init__(self, policy_ev: NetEvaluator, value_ev: NetEvaluator | None = None,
                 c_puct: float = 1.5, prior_temp: float = 1.0, fpu_reduction: float = 0.2,
                 leaf_batch: int = 16, virtual_loss: float = 1.0, komi: float = 7.5,
                 allow_pass: bool = True):
        self.pev = policy_ev
        self.vev = value_ev  # None -> use the policy net's value head
        self.c_puct, self.prior_temp, self.fpu = c_puct, prior_temp, fpu_reduction
        self.leaf_batch, self.vl, self.komi = leaf_batch, virtual_loss, komi
        self.allow_pass = allow_pass

    # ------------------------------------------------------------ network
    def _evaluate(self, nodes: list[Node]):
        boards = [n.board for n in nodes]
        feats = features_batch(boards)
        logits, value, _ = self.pev.evaluate(feats)
        if self.vev is not None and self.vev is not self.pev:
            _, value, _ = self.vev.evaluate(feats)
        masks = legal_mask_batch(boards, sensible=True)
        no_move = ~masks[:, :NN].any(1)
        masks[:, PASS] = True if self.allow_pass else no_move
        priors = masked_softmax(logits, masks, self.prior_temp)
        for n, pr, m, v in zip(nodes, priors, masks, value):
            if not n.expanded:
                n.expand(pr, m, v)

    # ------------------------------------------------------------ search
    def _select(self, root: Node):
        path = []
        node = root
        while True:
            if node.terminal or not node.expanded:
                return path, node
            total = node.N.sum()
            q = np.where(node.N > 0, node.W / np.maximum(node.N, 1e-8), node.value - self.fpu)
            u = self.c_puct * node.P * math.sqrt(total + 1) / (1 + node.N)
            a = int(np.argmax(q + u))
            node.N[a] += self.vl
            node.W[a] -= self.vl
            path.append((node, a))
            child = node.children[a]
            if child is None:
                b = node.board.copy()
                b.play(int(node.moves[a]))
                child = Node(b)
                node.children[a] = child
            node = child

    def _backup(self, path, leaf_value: float):
        v = leaf_value  # from the leaf's side-to-play perspective
        for node, a in reversed(path):
            v = -v  # perspective of the player choosing at `node`
            node.N[a] += 1 - self.vl
            node.W[a] += v + self.vl

    def search(self, roots: list[Node], sims: int):
        """Run `sims` simulations on each root (trees may be shared across calls)."""
        need = [n for n in roots if not n.expanded and not n.terminal]
        if need:
            self._evaluate(need)
        targets = [r.visits + sims for r in roots]
        while True:
            active = [i for i, r in enumerate(roots) if r.visits < targets[i] and not r.terminal]
            if not active:
                break
            pending: list[tuple[list, Node]] = []
            for i in active:
                r = roots[i]
                k = int(min(self.leaf_batch, targets[i] - r.visits))
                for _ in range(max(k, 1)):
                    path, leaf = self._select(r)
                    pending.append((path, leaf))
            to_eval = {id(leaf): leaf for _, leaf in pending
                       if not leaf.terminal and not leaf.expanded}
            if to_eval:
                self._evaluate(list(to_eval.values()))
            for path, leaf in pending:
                v = terminal_value(leaf.board, self.komi) if leaf.terminal else leaf.value
                self._backup(path, v)

    # ------------------------------------------------------------ results
    @staticmethod
    def root_stats(root: Node):
        """(moves, visit counts, Q from root player's view, root value)."""
        n = root.N
        q = np.where(n > 0, root.W / np.maximum(n, 1e-8), 0.0)
        v = float(root.W.sum() / max(n.sum(), 1))
        return root.moves, n, q, v

    @staticmethod
    def best_move(root: Node) -> int:
        return int(root.moves[int(np.argmax(root.N))])


class MCTSAgent:
    """Plays a single game with tree reuse."""

    def __init__(self, mcts: MCTS, sims: int = 400, resign_threshold: float = -0.95,
                 resign_after: int = 100, name: str = "mcts"):
        self.mcts, self.sims = mcts, sims
        self.resign_threshold, self.resign_after = resign_threshold, resign_after
        self.root: Node | None = None
        self.name = name
        self.last_value = 0.0

    def reset(self):
        self.root = None

    def _sync_root(self, board: Board):
        if self.root is None or not np.array_equal(self.root.board.buf, board.buf):
            self.root = Node(board.copy())

    def notify_move(self, move: int):
        """Advance the tree after any move (ours or the opponent's)."""
        if self.root is None or not self.root.expanded:
            self.root = None
            return
        idx = np.flatnonzero(self.root.moves == move)
        if len(idx) and self.root.children[idx[0]] is not None:
            self.root = self.root.children[idx[0]]
        else:
            self.root = None

    def genmove(self, board: Board) -> int:
        """Returns a move index, or -1 to resign."""
        self._sync_root(board)
        self.mcts.search([self.root], self.sims)
        _, _, _, v = MCTS.root_stats(self.root)
        self.last_value = v
        if board.move_number >= self.resign_after and v < self.resign_threshold:
            return -1
        return MCTS.best_move(self.root)
