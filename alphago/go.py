"""Thin ctypes wrapper around the C Go engine (alphago/csrc/go.c).

Boards are stored as raw bytes in numpy uint8 arrays of shape (n, BOARD_BYTES)
so that batches of boards can be handed to C without copying.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

N = 19
NN = N * N
PASS = NN
NUM_MOVES = NN + 1
BLACK, WHITE = 1, 2
REC_BYTES = 128

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "csrc" / "go.c"
_LIB = _HERE / "csrc" / ("libgo.dylib" if sys.platform == "darwin" else "libgo.so")


def build(force: bool = False) -> None:
    if not force and _LIB.exists() and _LIB.stat().st_mtime >= _SRC.stat().st_mtime:
        return
    cc = os.environ.get("CC", "cc")
    cmd = [cc, "-O3", "-march=native", "-shared", "-fPIC", "-std=c99", "-o", str(_LIB), str(_SRC)]
    subprocess.check_call(cmd)


build()
_lib = ctypes.CDLL(str(_LIB))
BOARD_BYTES = _lib.go_board_bytes()
NUM_FEATURES = _lib.go_num_features()

_P = ctypes.c_void_p
_lib.go_init.argtypes = [_P]
_lib.go_play.argtypes = [_P, ctypes.c_int]
_lib.go_play.restype = ctypes.c_int
_lib.go_features.argtypes = [_P, ctypes.c_int, _P]
_lib.go_legal_mask.argtypes = [_P, ctypes.c_int, ctypes.c_int, _P]
_lib.go_play_batch.argtypes = [_P, ctypes.c_int, _P, _P]
_lib.go_score.argtypes = [_P]
_lib.go_score.restype = ctypes.c_float
_lib.go_ownership.argtypes = [_P, _P]
_lib.go_records_features.argtypes = [_P, ctypes.c_int, _P, _P, _P, _P]
_lib.go_encode_game.argtypes = [_P, ctypes.c_int, ctypes.c_int, ctypes.c_int, _P]
_lib.go_encode_game.restype = ctypes.c_int
_lib.go_record_to_board.argtypes = [_P, _P]

# Byte offsets inside the C Board struct
_OFF_TO_PLAY = NN
_OFF_PASSES = NN + 1
_OFF_KO = NN + 3  # int16 aligned (one padding byte after `passes`)


def _ptr(a: np.ndarray) -> int:
    assert a.flags["C_CONTIGUOUS"]
    return a.ctypes.data


class Board:
    """A single Go position (thin object over the C struct)."""

    __slots__ = ("buf",)

    def __init__(self, buf: np.ndarray | None = None):
        if buf is None:
            buf = np.zeros(BOARD_BYTES, dtype=np.uint8)
            _lib.go_init(_ptr(buf))
        self.buf = buf

    def copy(self) -> "Board":
        return Board(self.buf.copy())

    def play(self, move: int) -> bool:
        return _lib.go_play(_ptr(self.buf), int(move)) == 0

    @property
    def stones(self) -> np.ndarray:
        return self.buf[:NN].view(np.int8)

    @property
    def to_play(self) -> int:
        return int(self.buf[_OFF_TO_PLAY])

    @property
    def passes(self) -> int:
        return int(self.buf[_OFF_PASSES])

    @property
    def ko(self) -> int:
        return int(self.buf[_OFF_KO : _OFF_KO + 2].view(np.int16)[0])

    @property
    def move_number(self) -> int:
        return int(self.buf[_OFF_KO + 2 : _OFF_KO + 4].view(np.int16)[0])

    @property
    def last_move(self) -> int:
        return int(self.buf[_OFF_KO + 4 : _OFF_KO + 6].view(np.int16)[0])

    def legal_mask(self, sensible: bool = False) -> np.ndarray:
        out = np.zeros(NUM_MOVES, dtype=np.uint8)
        _lib.go_legal_mask(_ptr(self.buf), 1, int(sensible), _ptr(out))
        return out.astype(bool)

    def features(self) -> np.ndarray:
        out = np.zeros((NUM_FEATURES, N, N), dtype=np.float32)
        _lib.go_features(_ptr(self.buf), 1, _ptr(out))
        return out

    def score(self, komi: float = 7.5) -> float:
        """Tromp-Taylor score from Black's perspective (positive = Black wins)."""
        return float(_lib.go_score(_ptr(self.buf))) - komi

    def ownership(self) -> np.ndarray:
        out = np.zeros(NN, dtype=np.int8)
        _lib.go_ownership(_ptr(self.buf), _ptr(out))
        return out

    def game_over(self) -> bool:
        return self.passes >= 2

    def __str__(self) -> str:
        sym = {0: ".", 1: "X", 2: "O"}
        cols = "ABCDEFGHJKLMNOPQRST"
        s = self.stones
        lines = ["   " + " ".join(cols)]
        for r in range(N):
            row = " ".join(sym[int(s[r * N + c])] for c in range(N))
            lines.append(f"{N - r:2d} {row}")
        return "\n".join(lines)


class BoardBatch:
    """Many boards stored contiguously for batched C calls."""

    def __init__(self, n: int):
        self.buf = np.zeros((n, BOARD_BYTES), dtype=np.uint8)
        for i in range(n):
            _lib.go_init(_ptr(self.buf[i]))

    def __len__(self) -> int:
        return len(self.buf)

    def board(self, i: int) -> Board:
        return Board(self.buf[i])  # view, shares memory

    def features(self, idx: np.ndarray | None = None) -> np.ndarray:
        b = self.buf if idx is None else np.ascontiguousarray(self.buf[idx])
        out = np.zeros((len(b), NUM_FEATURES, N, N), dtype=np.float32)
        _lib.go_features(_ptr(b), len(b), _ptr(out))
        return out

    def legal_mask(self, sensible: bool = False, idx: np.ndarray | None = None) -> np.ndarray:
        b = self.buf if idx is None else np.ascontiguousarray(self.buf[idx])
        out = np.zeros((len(b), NUM_MOVES), dtype=np.uint8)
        _lib.go_legal_mask(_ptr(b), len(b), int(sensible), _ptr(out))
        return out.astype(bool)


def features_batch(boards: list[Board]) -> np.ndarray:
    buf = np.stack([b.buf for b in boards])
    out = np.zeros((len(boards), NUM_FEATURES, N, N), dtype=np.float32)
    _lib.go_features(_ptr(buf), len(buf), _ptr(out))
    return out


def legal_mask_batch(boards: list[Board], sensible: bool = False) -> np.ndarray:
    buf = np.stack([b.buf for b in boards])
    out = np.zeros((len(boards), NUM_MOVES), dtype=np.uint8)
    _lib.go_legal_mask(_ptr(buf), len(buf), int(sensible), _ptr(out))
    return out.astype(bool)


def encode_game(moves: list[int], winner: int, flags: int) -> np.ndarray | None:
    """Replay a game and return (len(moves), REC_BYTES) records, or None if illegal."""
    mv = np.asarray(moves, dtype=np.int32)
    out = np.zeros((len(mv), REC_BYTES), dtype=np.uint8)
    n = _lib.go_encode_game(_ptr(mv), len(mv), winner, flags, _ptr(out))
    if n < 0:
        return None
    return out


def records_features(recs: np.ndarray):
    """Decode records -> (features, target move, outcome, value mask)."""
    recs = np.ascontiguousarray(recs)
    n = len(recs)
    feat = np.zeros((n, NUM_FEATURES, N, N), dtype=np.float32)
    moves = np.zeros(n, dtype=np.int32)
    outcome = np.zeros(n, dtype=np.float32)
    vmask = np.zeros(n, dtype=np.float32)
    _lib.go_records_features(_ptr(recs), n, _ptr(feat), _ptr(moves), _ptr(outcome), _ptr(vmask))
    return feat, moves, outcome, vmask


def record_to_board(rec: np.ndarray) -> Board:
    b = Board()
    _lib.go_record_to_board(_ptr(np.ascontiguousarray(rec)), _ptr(b.buf))
    return b


# ---------------------------------------------------------------- coordinates
COLS = "ABCDEFGHJKLMNOPQRST"


def to_gtp(move: int) -> str:
    if move == PASS:
        return "pass"
    r, c = divmod(move, N)
    return f"{COLS[c]}{N - r}"


def from_gtp(s: str) -> int:
    s = s.strip().upper()
    if s in ("PASS", ""):
        return PASS
    c = COLS.index(s[0])
    r = N - int(s[1:])
    return r * N + c


def from_sgf(s: str) -> int:
    if s == "" or s == "tt":
        return PASS
    c = ord(s[0]) - ord("a")
    r = ord(s[1]) - ord("a")
    if not (0 <= c < N and 0 <= r < N):
        return PASS
    return r * N + c


def to_sgf(move: int) -> str:
    if move == PASS:
        return ""
    r, c = divmod(move, N)
    return chr(ord("a") + c) + chr(ord("a") + r)
