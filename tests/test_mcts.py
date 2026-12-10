import numpy as np

from alphago.agents import NetEvaluator
from alphago.go import NN, NUM_FEATURES, PASS, Board, from_gtp
from alphago.mcts import MCTS, MCTSAgent, Node, terminal_value
from alphago.model import NetConfig, PolicyValueNet


class ScoreEvaluator:
    """Flat policy (tests use optimistic FPU so every child gets explored); value = tanh(Tromp-Taylor margin / 5) for side to play.
    Reconstructs the score from the feature planes (own/opp/empty)."""

    def evaluate(self, feats):
        own = feats[:, 0].reshape(len(feats), -1).sum(1)
        opp = feats[:, 1].reshape(len(feats), -1).sum(1)
        v = np.tanh((own - opp) / 5.0).astype(np.float32)
        return np.zeros((len(feats), NN + 1), np.float32), v, None


def test_visit_counts_add_up():
    net = PolicyValueNet(NetConfig(blocks=1, channels=8))
    m = MCTS(NetEvaluator(net, device="cpu"), leaf_batch=8)
    roots = [Node(Board()), Node(Board())]
    m.search(roots, 64)
    for r in roots:
        assert r.visits == 64
        assert (r.N >= 0).all()


def test_finds_capture():
    b = Board()
    for mv in ["A2", "A1", "B2", "B1", "C2", "C1", "D2", "D1", "E2", "E1", "F2", "F1"]:
        assert b.play(from_gtp(mv))
    # Black to play: G1 captures six white stones
    agent = MCTSAgent(MCTS(ScoreEvaluator(), leaf_batch=8, c_puct=1.5, fpu_reduction=-1.0), sims=800)
    assert agent.genmove(b) == from_gtp("G1")


def test_terminal_value_perspective():
    b = Board()
    b.play(from_gtp("K10"))
    b.play(PASS)
    b.play(PASS)  # black passes -> game over, black owns board, white to play
    assert b.game_over() and b.to_play == 2
    assert terminal_value(b, 7.5) == -1.0


def test_pass_backup_wins():
    b = Board()
    b.play(from_gtp("K10"))
    b.play(PASS)  # black to play; passing ends the game with a black win
    m = MCTS(ScoreEvaluator(), leaf_batch=4, fpu_reduction=-1.0)
    root = Node(b)
    m.search([root], 1200)
    moves, n, q, v = MCTS.root_stats(root)
    i = int(np.flatnonzero(moves == PASS)[0])
    assert np.isclose(q[i], 1.0)
    assert MCTS.best_move(root) == PASS
