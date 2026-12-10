"""GTP (Go Text Protocol): a client for external engines (GNU Go) and a server
exposing our agents, so the bot can be used from Sabaki / GoGui / KGS clients."""

from __future__ import annotations

import subprocess
import sys

from .go import PASS, Board, from_gtp, to_gtp


class GTPClient:
    def __init__(self, cmd: list[str]):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def send(self, command: str) -> str:
        self.p.stdin.write(command + "\n")
        self.p.stdin.flush()
        lines = []
        while True:
            line = self.p.stdout.readline()
            if line == "":
                raise RuntimeError(f"GTP engine died on: {command}")
            if line.strip() == "" and lines:
                break
            if line.strip() == "":
                continue
            lines.append(line.strip())
        resp = " ".join(lines)
        if resp.startswith("?"):
            raise RuntimeError(f"GTP error for '{command}': {resp}")
        return resp[1:].strip()

    def close(self):
        try:
            self.send("quit")
        except Exception:
            pass
        self.p.kill()


def gnugo_cmd(level: int = 10, komi: float = 7.5) -> list[str]:
    return ["gnugo", "--mode", "gtp", "--level", str(level), "--chinese-rules",
            "--komi", str(komi), "--boardsize", "19"]


class GTPPlayer:
    """Wraps an external GTP engine with the same interface as our agents."""

    def __init__(self, cmd: list[str], name: str, komi: float = 7.5):
        self.cmd, self.name, self.komi = cmd, name, komi
        self.c: GTPClient | None = None

    def reset(self):
        if self.c is None:
            self.c = GTPClient(self.cmd)
        self.c.send("boardsize 19")
        self.c.send("clear_board")
        self.c.send(f"komi {self.komi}")

    def genmove(self, board: Board) -> int:
        color = "b" if board.to_play == 1 else "w"
        r = self.c.send(f"genmove {color}").lower()
        if r == "resign":
            return -1
        return from_gtp(r)

    def notify_move(self, move: int, color: int | None = None):
        pass  # handled by play_external

    def play_external(self, move: int, color: int):
        c = "b" if color == 1 else "w"
        self.c.send(f"play {c} {to_gtp(move)}")

    def close(self):
        if self.c:
            self.c.close()


class Referee:
    """Scores finished games with GNU Go's dead-stone analysis (Chinese rules)."""

    def __init__(self, komi: float = 7.5):
        self.c = GTPClient(gnugo_cmd(level=1, komi=komi))
        self.komi = komi

    def final_score(self, moves: list[int]) -> str:
        self.c.send("boardsize 19")
        self.c.send("clear_board")
        self.c.send(f"komi {self.komi}")
        color = 1
        for m in moves:
            self.c.send(f"play {'b' if color == 1 else 'w'} {to_gtp(m)}")
            color = 3 - color
        return self.c.send("final_score")

    def close(self):
        self.c.close()


# --------------------------------------------------------------------- server
def serve(agent, name: str = "MiniAlphaGo", komi: float = 7.5):
    """Run a GTP server on stdin/stdout around one of our agents."""
    board = Board()
    commands = ["protocol_version", "name", "version", "known_command", "list_commands",
                "boardsize", "clear_board", "komi", "play", "genmove", "showboard", "quit",
                "final_score"]

    def reply(ok: bool, msg: str = "", cid: str = ""):
        sys.stdout.write(("=" if ok else "?") + cid + (" " + msg if msg else "") + "\n\n")
        sys.stdout.flush()

    agent.reset()
    for line in sys.stdin:
        parts = line.strip().split()
        if not parts:
            continue
        cid = ""
        if parts[0].isdigit():
            cid, parts = parts[0], parts[1:]
        cmd, args = parts[0].lower(), parts[1:]
        try:
            if cmd == "protocol_version":
                reply(True, "2", cid)
            elif cmd == "name":
                reply(True, name, cid)
            elif cmd == "version":
                reply(True, "1.0", cid)
            elif cmd == "known_command":
                reply(True, "true" if args and args[0] in commands else "false", cid)
            elif cmd == "list_commands":
                reply(True, "\n".join(commands), cid)
            elif cmd == "boardsize":
                reply(args[0] == "19", "" if args[0] == "19" else "only 19x19 supported", cid)
            elif cmd == "clear_board":
                board = Board()
                agent.reset()
                reply(True, "", cid)
            elif cmd == "komi":
                komi = float(args[0])
                if hasattr(agent, "mcts"):
                    agent.mcts.komi = komi
                reply(True, "", cid)
            elif cmd == "play":
                color = 1 if args[0].lower().startswith("b") else 2
                m = from_gtp(args[1])
                if board.to_play != color:
                    board.play(PASS)
                    agent.notify_move(PASS)
                if not board.play(m):
                    reply(False, "illegal move", cid)
                    continue
                agent.notify_move(m)
                reply(True, "", cid)
            elif cmd == "genmove":
                color = 1 if args[0].lower().startswith("b") else 2
                if board.to_play != color:
                    board.play(PASS)
                    agent.notify_move(PASS)
                m = agent.genmove(board)
                if m < 0:
                    reply(True, "resign", cid)
                    continue
                board.play(m)
                agent.notify_move(m)
                reply(True, to_gtp(m), cid)
            elif cmd == "showboard":
                reply(True, "\n" + str(board), cid)
            elif cmd == "final_score":
                s = board.score(getattr(getattr(agent, "mcts", None), "komi", komi))
                reply(True, f"B+{s:.1f}" if s > 0 else f"W+{-s:.1f}", cid)
            elif cmd == "quit":
                reply(True, "", cid)
                return
            else:
                reply(False, "unknown command", cid)
        except Exception as e:  # keep the server alive
            reply(False, str(e), cid)
