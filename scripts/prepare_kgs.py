"""Convert the KGS high-dan SGF archive into compact position records.

Output (in --out):
  train.bin / val.bin   uint8 arrays of 128-byte records (see go.c)
  stats.json            dataset statistics

Games are split into train/val *by game* (hash of file path) so that the
validation set contains no positions from training games.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alphago import sgf  # noqa: E402
from alphago.go import REC_BYTES, encode_game  # noqa: E402


def process(path: str):
    try:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return path, None, "read_error"
    g = sgf.parse(text)
    if g.size != 19:
        return path, None, "not_19x19"
    if g.handicap > 0 or g.has_setup:
        return path, None, "handicap"
    if len(g.moves) < 30:
        return path, None, "too_short"
    flags = 1 if (g.winner and 5.0 <= g.komi <= 8.0) else 0
    recs = encode_game(g.moves, g.winner, flags)
    if recs is None:
        return path, None, "illegal_move"
    return path, recs, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/kgs")
    ap.add_argument("--val-frac", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    files = sorted(str(p) for p in Path(args.raw).rglob("*.sgf"))
    print(f"{len(files)} SGF files")
    os.makedirs(args.out, exist_ok=True)
    ftrain = open(Path(args.out) / "train.bin", "wb")
    fval = open(Path(args.out) / "val.bin", "wb")
    stats = {"files": len(files), "reasons": {}, "train_positions": 0, "val_positions": 0,
             "train_games": 0, "val_games": 0, "value_positions": 0}
    with Pool(args.workers) as pool:
        for i, (path, recs, why) in enumerate(pool.imap_unordered(process, files, chunksize=256)):
            stats["reasons"][why] = stats["reasons"].get(why, 0) + 1
            if recs is None:
                continue
            h = int(hashlib.md5(path.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            split = "val" if h < args.val_frac else "train"
            (fval if split == "val" else ftrain).write(recs.tobytes())
            stats[f"{split}_positions"] += len(recs)
            stats[f"{split}_games"] += 1
            stats["value_positions"] += int((recs[:, 113] & 1).sum())
            if i % 20000 == 0:
                print(i, stats, flush=True)
    ftrain.close()
    fval.close()
    assert stats["train_positions"] * REC_BYTES == os.path.getsize(Path(args.out) / "train.bin")
    print(json.dumps(stats, indent=1))
    json.dump(stats, open(Path(args.out) / "stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
