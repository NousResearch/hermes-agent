"""``--query-file`` and ``--stdin``: prompt text that never passes through a shell.

Split out of ``hermes_cli/main.py``.
"""

import os
import stat
import sys


class StdinPromptError(ValueError):
    """``--stdin`` cannot be honoured; the message is the usage error to print (exit 2)."""


def _unread_stdin() -> bool:
    """Whether bytes are waiting on a piped or redirected stdin, without consuming any of them."""
    try:
        fd = sys.stdin.fileno()
        mode = os.fstat(fd).st_mode
        if stat.S_ISREG(mode):
            return os.fstat(fd).st_size > os.lseek(fd, 0, os.SEEK_CUR)
        if not (stat.S_ISFIFO(mode) or (sys.platform != "win32" and stat.S_ISSOCK(mode))):
            return False  # a terminal or /dev/null (Node's spawn hands its children a socket)
        if sys.platform == "win32":
            import _winapi
            import msvcrt
            return _winapi.PeekNamedPipe(msvcrt.get_osfhandle(fd), 0)[0] > 0
        import array
        import fcntl
        import termios
        waiting = array.array("i", [0])
        fcntl.ioctl(fd, termios.FIONREAD, waiting)
        return waiting[0] > 0
    except (AttributeError, OSError, ValueError):  # stdin closed, replaced, or not peekable
        return False


def apply_stdin(args) -> None:
    """``--stdin``: append the piped input to the ``-z`` / ``-q`` prompt.

    Without the flag stdin stays unread: in ``while read f; do hermes -z "... $f"; done`` it is the
    LOOP's input, and a parent may hold a pipe open forever. Input left waiting is named on stderr
    instead of silently missing from the answer.
    """
    field = "oneshot" if isinstance(getattr(args, "oneshot", None), str) else "query"
    prompt = getattr(args, field, None)
    if not getattr(args, "read_stdin", False):
        if prompt and getattr(args, "query_file", None) != "-" and _unread_stdin():
            print("Note: the input piped to hermes was not sent to the model. Add --stdin to include it "
                  "(or redirect < /dev/null to hide this note).", file=sys.stderr)
        return
    if getattr(args, "query_file", None) == "-":
        raise StdinPromptError("--stdin and --query-file - both read stdin; use one of them")
    if not prompt:
        raise StdinPromptError("--stdin adds piped input to a prompt: pass one with -z, -q or --query-file")
    if sys.stdin is None or sys.stdin.isatty():
        raise StdinPromptError("--stdin needs piped or redirected input, for example: git diff | hermes -z \"review this\" --stdin")
    try:
        text = sys.stdin.buffer.read().decode("utf-8-sig", errors="replace")
    except (OSError, ValueError) as exc:
        raise StdinPromptError(f"cannot read stdin: {exc}") from exc
    if not text.strip():
        raise StdinPromptError("--stdin got no input")
    # Someone else's diff or log: an @file: / @url: in it must not attach anything. The prompt's own still do.
    from agent.context_references import inert_references
    text = inert_references(text)
    end = "" if text.endswith("\n") else "\n"
    setattr(args, field, f"{prompt}\n\n<stdin>\n{text}{end}</stdin>")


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


def read_prompt_input(args) -> None:
    """Classic chat's prompt sources (``--query-file``, then ``--stdin``); a usage error exits 2."""
    _read_query_file(args)
    try:
        apply_stdin(args)
    except StdinPromptError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)
