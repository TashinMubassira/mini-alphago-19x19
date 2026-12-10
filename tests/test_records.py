import sys
from pathlib import Path

import numpy as np

from alphago.go import NN, Board, encode_game

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gen_value_data import board_record  # noqa: E402


def test_board_record_matches_c_encoder():
    rng = np.random.default_rng(3)
    b = Board()
    moves = []
    for _ in range(80):
        m = int(rng.choice(np.flatnonzero(b.legal_mask(sensible=True)[:NN])))
        moves.append(m)
        b.play(m)
    moves.append(int(rng.choice(np.flatnonzero(b.legal_mask(sensible=True)[:NN]))))
    c_rec = encode_game(moves, 0, 0)[-1]  # record of the position before the last move
    py_rec = board_record(b)
    for lo, hi in [(0, 110), (114, 116)]:  # board, to_play, ko, history, move number
        assert np.array_equal(c_rec[lo:hi], py_rec[lo:hi]), (lo, hi)
