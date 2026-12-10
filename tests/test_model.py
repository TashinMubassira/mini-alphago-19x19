import numpy as np
import torch

from alphago.data import augment
from alphago.go import NN, PASS, Board, encode_game, records_features
from alphago.model import NetConfig, PolicyValueNet, sym_move_index, sym_policy


def test_symmetry_matches_engine():
    """Features of a transformed game == transformed features of the game."""
    rng = np.random.default_rng(0)
    b = Board()
    moves = []
    for _ in range(60):
        cand = np.flatnonzero(b.legal_mask(sensible=True)[:NN])
        m = int(rng.choice(cand))
        moves.append(m)
        b.play(m)
    feat, mv, _, _ = records_features(encode_game(moves, 1, 1))
    for k in range(8):
        perm = sym_move_index(k).numpy()
        sym_moves = [int(perm[m]) for m in moves]
        feat_k, mv_k, _, _ = records_features(encode_game(sym_moves, 1, 1))
        f_aug, m_aug = augment(feat, mv, k)
        assert np.array_equal(f_aug.numpy(), feat_k), k
        assert np.array_equal(m_aug.numpy(), mv_k), k
        assert perm[PASS] == PASS


def test_sym_policy_inverse():
    p = torch.randn(3, NN + 1)
    for k in range(8):
        assert torch.allclose(sym_policy(sym_policy(p, k), k, inverse=True), p)


def test_net_shapes():
    net = PolicyValueNet(NetConfig(blocks=2, channels=16)).eval()
    x = torch.zeros(4, 27, 19, 19)
    logits, v, own = net(x)
    assert logits.shape == (4, NN + 1) and v.shape == (4,) and own.shape == (4, NN)
