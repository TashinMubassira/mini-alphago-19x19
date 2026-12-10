import numpy as np

from alphago.go import (
    BLACK, N, NN, PASS, WHITE, Board, encode_game, from_gtp, records_features, from_sgf, to_gtp,
)


def setup(black: list[str], white: list[str], to_play: int = BLACK) -> Board:
    """Build a position by alternating moves (inserting passes as needed)."""
    b = Board()
    bl, wl = list(black), list(white)
    while bl or wl:
        if b.to_play == BLACK:
            assert b.play(from_gtp(bl.pop(0)) if bl else PASS)
        else:
            assert b.play(from_gtp(wl.pop(0)) if wl else PASS)
    if b.to_play != to_play:
        b.play(PASS)
    b.buf[NN + 1] = 0  # reset pass counter
    return b


def test_coords_roundtrip():
    for m in range(NN + 1):
        assert from_gtp(to_gtp(m)) == m
    assert from_sgf("aa") == 0 and from_sgf("ss") == NN - 1 and from_sgf("") == PASS


def test_single_capture_and_ko():
    # Classic ko shape around E5/F5
    b = setup(black=["D5", "E6", "E4", "F5"], white=["G5", "F6", "F4", "A1"], to_play=WHITE)
    # White captures nothing yet; set up so black stone F5 can be captured at E5
    assert b.play(from_gtp("E5"))  # white plays E5 -> captures F5? (F5 has libs at G? no)
    s = b.stones
    assert s[from_gtp("F5")] == 0, "F5 should be captured"
    assert b.ko == from_gtp("F5")
    assert not b.play(from_gtp("F5")), "immediate ko recapture is illegal"
    assert b.play(from_gtp("Q16"))  # ko threat
    assert b.play(from_gtp("Q4"))
    assert b.play(from_gtp("F5")), "recapture allowed after a move elsewhere"


def test_suicide_illegal():
    b = setup(black=["A2", "B1"], white=["T19"], to_play=WHITE)
    assert not b.play(from_gtp("A1"))
    assert b.legal_mask()[from_gtp("A1")] == 0
    assert b.stones[from_gtp("A1")] == 0


def test_capture_group():
    b = setup(black=["A2", "B2", "C1"], white=["A1", "B1"], to_play=BLACK)
    # white group A1-B1 has no liberties left except none -> already captured?
    # The last black move C1 captured them.
    assert b.stones[from_gtp("A1")] == 0 and b.stones[from_gtp("B1")] == 0


def test_score_empty_and_simple():
    b = Board()
    assert b.score(komi=0) == 0
    b.play(from_gtp("K10"))
    assert b.score(komi=0) == NN  # black owns everything
    assert b.score(komi=7.5) == NN - 7.5


def test_eye_not_sensible():
    b = setup(black=["A2", "B1", "B2"], white=["T19", "T18", "T17"], to_play=BLACK)
    legal = b.legal_mask(sensible=False)
    sens = b.legal_mask(sensible=True)
    a1 = from_gtp("A1")
    assert legal[a1] and not sens[a1]


def test_features_basic():
    b = setup(black=["D4"], white=["Q16"], to_play=BLACK)
    f = b.features()
    assert f.shape == (27, N, N)
    d4 = divmod(from_gtp("D4"), N)
    q16 = divmod(from_gtp("Q16"), N)
    assert f[0][d4] == 1 and f[1][q16] == 1  # own / opponent
    assert f[6][d4] == 1  # own group with >=4 liberties
    assert f[11][q16] == 1  # last move
    assert f[25].sum() == NN and f[26].sum() == NN  # ones, black to play


def test_ladder_feature():
    # White D4 with black C4, D3: two liberties but no ladder (escapes to 3 libs).
    b = setup(black=["C4", "D3"], white=["D4"], to_play=BLACK)
    assert b.features()[24].sum() == 0
    # Adding black E5 makes the ladder work.
    b = setup(black=["C4", "D3", "E5"], white=["D4"], to_play=BLACK)
    f = b.features()
    ladder_moves = {to_gtp(r * N + c) for r, c in zip(*np.nonzero(f[24]))}
    assert "D5" in ladder_moves
    # After black D5 the white stone is in atari and marked as ladder-captured.
    assert b.play(from_gtp("D5"))
    b.play(PASS)  # give the move back to white (defender)
    f = b.features()
    assert f[23][divmod(from_gtp("D4"), N)] == 1


def test_encode_game_records():
    moves = [from_gtp(m) for m in ["D4", "Q16", "D16", "Q4"]]
    recs = encode_game(moves, winner=BLACK, flags=1)
    feat, mv, outcome, vmask = records_features(recs)
    assert list(mv) == moves
    assert list(outcome) == [1, -1, 1, -1]
    assert vmask.all()
    assert feat[2, 0].sum() == 1 and feat[2, 1].sum() == 1  # black to play: D4 own, Q16 opp
    assert encode_game([from_gtp("D4"), from_gtp("D4")], winner=0, flags=0) is None


def test_random_games_consistency():
    rng = np.random.default_rng(0)
    for _ in range(20):
        b = Board()
        for _ in range(600):
            mask = b.legal_mask(sensible=True)
            cand = np.flatnonzero(mask[:NN])
            if len(cand) == 0:
                assert b.play(PASS)
                if b.game_over():
                    break
                continue
            # every move the mask allows must be playable
            for m in rng.choice(cand, size=min(5, len(cand)), replace=False):
                assert b.copy().play(int(m))
            assert b.play(int(rng.choice(cand)))
        stones = b.stones
        assert ((stones >= 0) & (stones <= 2)).all()
        assert abs(b.score(komi=0)) <= NN
