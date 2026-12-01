"""Run one of the MCP servers under a tool-call budget that all servers of a session share.

    python budget.py --max-calls 20 --counter /tmp/s/calls aiops.monitoring.server --data-dir D

Each tool call takes one from a counter in a file that the session's servers
share (under a lock). Once the budget is spent, a call is refused with a tool
error that tells the model to answer, so the prompt's "at most N tool calls" is
enforced rather than only asked for. The wrapper patches
``aiops.mcp_support.call``, through which every tool runs, before the server
module loads, and leaves the tools' code alone (so ``tools_version`` doesn't
change). It is run as a file, not a module, so that it works with the code of
any agent version on ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import fcntl
import runpy
import sys
from collections.abc import Callable
from pathlib import Path

REFUSAL = ("The tool-call budget of {limit} calls is used up. Give your answer now, from "
           "what you have found.")


def take(counter: Path, limit: int) -> bool:
    """Count one call; False (and nothing counted) when ``limit`` calls were already made."""
    with open(counter, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        used = int(f.read().strip() or 0)
        if used >= limit:
            return False
        f.seek(0)
        f.truncate()
        f.write(str(used + 1))
        return True


def budgeted(call: Callable[..., str], counter: Path, limit: int,
             refuse: Callable[[str], Exception]) -> Callable[..., str]:
    """``call`` (``mcp_support.call``), counting each call against the shared budget."""
    def counted(method, **kwargs):
        if not take(counter, limit):
            raise refuse(REFUSAL.format(limit=limit))
        return call(method, **kwargs)
    return counted


def main(argv: list[str] | None = None) -> None:
    here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != here]  # not aiops/agent/
    parser = argparse.ArgumentParser(prog="budget.py")
    parser.add_argument("--max-calls", type=int, required=True)
    parser.add_argument("--counter", type=Path, required=True)
    parser.add_argument("module", help="the server module, e.g. aiops.monitoring.server")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="the server's own arguments")
    args = parser.parse_args(argv)

    import aiops.mcp_support as support

    support.call = budgeted(support.call, args.counter, args.max_calls, support.ToolError)
    sys.argv = [args.module, *args.args]
    runpy.run_module(args.module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
