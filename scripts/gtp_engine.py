"""GTP front-end: play against the bot in Sabaki, GoGui, Lizzie, etc.

  python scripts/gtp_engine.py --player "mcts:p=runs/sl/best.pt,v=runs/value/best.pt,sims=800"

In Sabaki: Engines > Manage Engines > Add, path = <repo>/.venv/bin/python,
arguments = scripts/gtp_engine.py --player ...
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alphago.gtp import serve  # noqa: E402
from alphago.players import make_player  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--player", default="mcts:p=runs/sl/best.pt,v=runs/value/best.pt,sims=800")
ap.add_argument("--name", default="MiniAlphaGo")
args = ap.parse_args()
serve(make_player(args.player), name=args.name)
