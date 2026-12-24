"""``--query-file``: the single-query transport that never passes through a shell.

Split out of ``hermes_cli/main.py``.
"""

import sys
from math import isfinite

from hermes_cli.stream_json import stream_json_requested


def _read_query_file(args) -> None:
    """--query-file: read the single query from a file (or stdin via '-').

    Callers never have to shell-quote message bodies — this is the transport
    the Bot Mode DM protocol uses; interpolating arbitrary text into a
    double-quoted shell argument truncates on quotes and executes $(...)
    (see bots/roster_probe.py).
    """
    _qfile = getattr(args, "query_file", None)
    if not _qfile:
        return
    if args.query:
        # argparse's mutually-exclusive group catches the normal CLI path;
        # this guards programmatic callers that fill the namespace directly.
        print("Error: -q/--query and --query-file are mutually exclusive", file=sys.stderr)
        sys.exit(2)
    try:
        if _qfile == "-":
            args.query = sys.stdin.read()
        else:
            with open(_qfile, "r", encoding="utf-8-sig", errors="replace") as _fh:
                args.query = _fh.read()
    except OSError as _e:
        print(f"Error: cannot read --query-file {_qfile}: {_e}", file=sys.stderr)
        sys.exit(2)
    if not (args.query or "").strip():
        print(f"Error: --query-file {_qfile} is empty", file=sys.stderr)
        sys.exit(2)


def query_launch(args, *, bypass: bool) -> tuple[bool, bool]:
    """A fresh classic CLI query owns the job. Resume and transport clients cannot opt in."""
    transport = stream_json_requested(args) or bypass
    if not getattr(args, "unattended", False):
        return transport, False
    budget = getattr(args, "run_budget", None)
    has_query = (getattr(args, "query", None) or "").strip() or getattr(args, "query_file", None)
    incompatible = any(getattr(args, key, None) for key in ("resume", "continue_last", "tui", "source"))
    if transport or incompatible or not has_query or budget is None or not isfinite(budget) or budget <= 0:
        print("--unattended requires a fresh -q/--query-file and a finite positive --run-budget "
              "on the classic CLI.", file=sys.stderr)
        sys.exit(2)
    return False, True
