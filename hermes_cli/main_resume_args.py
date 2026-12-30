"""``hermes chat`` session-argument steps split out of ``hermes_cli.main``: ``--in DIR``, ``--resume
@claude/@codex`` imports, and recreating a removed ``--tui -w`` worktree a resumed session needs (N8)."""

import contextlib
import os
import sys
from typing import Optional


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


def resolve_session(name_or_id: str, *, creating: bool = False) -> Optional[str]:
    """Resolve a session title, ID or printed short id to a session ID (None if nothing, or more than one, matches).

    A compression root is followed forward to its latest continuation so an
    old root ID (exit summary, notes) resumes at the live tip. ``creating``: a miss makes a session with
    this title, so a name that only looks like the banner's short id stays a title.
    """
    from hermes_cli.main import _session_db
    from hermes_cli.session_listing import short_id_matches
    from persistence.core.errors import STORE_FAILURES
    with _session_db() as db:
        store = db.persistence
        # Exact session ID first, then title (with auto-latest for lineage).
        session = store.sessions.get(name_or_id)
        resolved_id = session.session_id if session else store.sessions.resolve_by_title(name_or_id)
        if not resolved_id and (name_or_id.startswith("local-") or not creating):
            matches = short_id_matches(store.sessions, name_or_id)
            resolved_id = matches[0] if len(matches) == 1 else None
        if resolved_id:
            # Project forward through compression chain so resumes land on
            # the live tip instead of a dead compressed parent.
            with contextlib.suppress(*STORE_FAILURES):
                resolved_id = store.lineage.tip(resolved_id) or resolved_id
        return resolved_id
    return None


def several_matches_notice(name) -> Optional[str]:
    """The list of sessions a short id names when there is more than one, instead of "not found"."""
    from hermes_cli.main import _session_db
    from hermes_cli.session_listing import several_matches, short_id_matches
    with _session_db() as db:
        matches = short_id_matches(db.persistence.sessions, name)
        return several_matches(name, matches) if len(matches) > 1 else None
    return None


def exit_on_several_matches(name) -> None:
    if notice := several_matches_notice(name):
        print(notice, file=sys.stderr)
        sys.exit(1)
