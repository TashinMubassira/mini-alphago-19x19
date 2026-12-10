"""Minimal SGF reader/writer for 19x19 game records (main line only)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .go import BLACK, PASS, WHITE, from_sgf, to_sgf

_PROP = re.compile(r"([A-Z]{1,2})((?:\[(?:[^\]\\]|\\.)*\]\s*)+)")
_VAL = re.compile(r"\[((?:[^\]\\]|\\.)*)\]")
_MOVE = re.compile(r";\s*([BW])\[([a-t]{0,2})\]")


@dataclass
class Game:
    size: int = 19
    komi: float = 0.0
    handicap: int = 0
    has_setup: bool = False
    winner: int = 0  # BLACK, WHITE or 0
    result: str = ""
    black_rank: str = ""
    white_rank: str = ""
    moves: list[int] = field(default_factory=list)  # alternating, passes inserted


def parse(text: str) -> Game:
    g = Game()
    head_end = text.find(";", text.find(";") + 1)
    header = text if head_end < 0 else text[:head_end]
    for key, vals in _PROP.findall(header):
        v = _VAL.findall(vals)
        val = v[0] if v else ""
        if key == "SZ":
            try:
                g.size = int(val)
            except ValueError:
                g.size = -1
        elif key == "KM":
            try:
                g.komi = float(val)
            except ValueError:
                pass
        elif key == "HA":
            try:
                g.handicap = int(val)
            except ValueError:
                pass
        elif key in ("AB", "AW"):
            g.has_setup = True
        elif key == "RE":
            g.result = val
            if val.upper().startswith("B+"):
                g.winner = BLACK
            elif val.upper().startswith("W+"):
                g.winner = WHITE
        elif key == "BR":
            g.black_rank = val
        elif key == "WR":
            g.white_rank = val
    expected = BLACK
    for color, coord in _MOVE.findall(text):
        c = BLACK if color == "B" else WHITE
        if c != expected:  # same colour twice in a row -> implicit pass
            g.moves.append(PASS)
            expected = 3 - expected
        g.moves.append(from_sgf(coord) if coord != "tt" else PASS)
        expected = 3 - expected
    return g


def write(moves: list[int], black: str, white: str, komi: float, result: str,
          comment: str = "") -> str:
    out = [f"(;GM[1]FF[4]SZ[19]KM[{komi}]RU[Chinese]PB[{black}]PW[{white}]RE[{result}]"]
    if comment:
        out.append(f"C[{comment}]")
    color = "B"
    for m in moves:
        out.append(f";{color}[{to_sgf(m) if m != PASS else ''}]")
        color = "W" if color == "B" else "B"
    out.append(")")
    return "".join(out)
