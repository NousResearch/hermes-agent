"""``hermes chat`` session-argument steps split out of ``hermes_cli.main``: ``--in DIR``, ``--resume
@claude/@codex`` imports, and recreating a removed ``--tui -w`` worktree a resumed session needs (N8)."""

import os
import sys
from collections.abc import Callable


def apply_in_dir(args) -> None:
    """--in DIR: chdir first so workspace-scoped lookups key off DIR; pins the session there."""
    in_dir = getattr(args, "in_dir", None)
    if not in_dir:
        return
    # Git Bash / MSYS hands us POSIX-style paths (`--in ~` → `/c/Users/x`);
    # translate drive-root spellings to native Windows form. No-op elsewhere.
    from terminal_backends.local import _msys_to_windows_path

    _target_dir = os.path.abspath(os.path.expanduser(_msys_to_windows_path(in_dir)))
    if not os.path.isdir(_target_dir):
        print(f"Error: --in directory not found: {in_dir}")
        sys.exit(1)
    try:
        os.chdir(_target_dir)
    except OSError as e:
        print(f"Error: cannot enter --in directory {in_dir}: {e}")
        sys.exit(1)
    # Every cwd consumer (resolve_agent_cwd -> Codex app-server thread cwd, the
    # terminal tool, context-file discovery) prefers TERMINAL_CWD over the process
    # cwd, so a value inherited from a parent surface, the shell or .env outlives
    # this chdir and re-homes the session in the old directory (#106220). Refresh
    # it. An unset variable stays unset: the backends then derive from the new
    # process cwd (local exports it at cli import, docker mounts it, ssh and
    # container backends keep their own remote/sandbox default).
    if os.environ.get("TERMINAL_CWD", "").strip():
        from hermes_cli.terminal_env import claim_session_cwd
        claim_session_cwd(_target_dir)
    args.no_restore_cwd = True


def _quoted_title(session_id: str) -> str:
    from hermes_constants import get_hermes_home
    from persistence_assembly import open_persistence_reader
    with open_persistence_reader(get_hermes_home()) as store:
        row = store.sessions.summary(session_id)
    return f'"{(row and (row.session.title or row.preview)) or session_id}"'


def offer_past_open_chat(args, next_chat: Callable[[frozenset[str]], str | None]) -> None:
    """Bare ``-c`` / ``--resume latest`` found a chat another terminal holds: name it and ask whether to
    open the next chat or this one here too (as ``/resume`` allows). Without a terminal the refusal that
    follows stands, with the command for the next chat. *next_chat* is the MRU lookup past open ids."""
    from hermes_cli.active_sessions import active_session_registry_snapshot, shared_session_ids
    try:
        open_ids = frozenset(str(entry.get("session_id") or "") for entry in active_session_registry_snapshot())
    except (OSError, ValueError, RuntimeError):  # the claim that follows reports an unreadable registry
        return
    if args.resume not in open_ids:
        return
    other = next_chat(open_ids)
    busy = f"Your latest chat, {_quoted_title(args.resume)}, is open in another terminal."
    if (not (sys.stdin.isatty() and sys.stdout.isatty())
            or getattr(args, "quiet", False) or getattr(args, "oneshot_exit", False)):
        hint = f" To continue the one before it, {_quoted_title(other)}: hermes --resume {other}" if other else ""
        print(busy + hint, file=sys.stderr)
        return
    from hermes_cli.curses_ui import flush_stdin
    print(f"{busy}\n  1. Open it here too (the other terminal will not show what you send here)")
    if other:
        print(f"  2. Open the one before it, {_quoted_title(other)}")
    flush_stdin()  # keys typed while Hermes started are not an answer
    try:
        print(f"Choose {'1 or 2' if other else '1'}, or press Enter to cancel: ", end="", flush=True)
        reply = input().strip()
    except (EOFError, KeyboardInterrupt):
        reply = ""
    if reply == "1":
        shared_session_ids.add(args.resume)
    elif reply == "2" and other:
        args.resume = other
    else:
        sys.exit(1)


def import_foreign_resume(args) -> None:
    """--resume @claude / @codex: import a foreign session and resume it."""
    _resume_foreign = getattr(args, "resume", None)
    if not (isinstance(_resume_foreign, str) and _resume_foreign.strip().lower() in ("@claude", "@codex")):
        return
    from hermes_cli.foreign_sessions import import_foreign_session, pick_foreign_session

    _picked = pick_foreign_session(_resume_foreign.strip().lower().lstrip("@"))
    if _picked is None:
        sys.exit(1)
    try:
        _imported_id = import_foreign_session(_picked.source, _picked.path)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    print(f"✓ Imported as {_imported_id} — resuming it now.")
    print(f"  (later: hermes --resume {_imported_id})")
    args.resume = _imported_id


def recreate_resumed_tui_worktree(args) -> None:
    """A resumed session whose frozen cwd is a ``-w`` / ``--tui -w`` tree that quit removed gets that
    tree back before attaching, or the owner refuses every turn ``workspace_unavailable`` (N8)."""
    if not getattr(args, "resume", None) or getattr(args, "worktree", False):
        return
    from hermes_cli.session_worktree import restore
    tree = restore(args.resume)
    if tree:
        print(f"↪ recreated the session's worktree: {tree}")
