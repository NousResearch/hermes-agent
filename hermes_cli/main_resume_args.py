"""``hermes chat`` session-argument steps split out of ``hermes_cli.main``: ``--in DIR``, ``--resume
@claude/@codex`` imports, recreating a removed ``--tui -w`` worktree a resumed session needs (N8), the
read-only session reads a resume starts from, and the check that keeps a resume out of another profile's
session (#157267)."""

import contextlib
import os
import sys
from datetime import datetime
from pathlib import Path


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


@contextlib.contextmanager
def session_reader(home):
    """Yield main's read-only session reads over a storage interface reader on ``home``'s store, or None
    when it cannot open (lazy imports, so test patches on ``persistence_assembly`` intercept). Every caller is a
    lookup (last session, title → id, recorded cwd), so it never opens a writer beside the one the CLI opens a
    moment later. Open failures yield None and any error raised by the ``with`` body is swallowed: callers fall
    through to their ``return None``."""
    reader, handles = None, contextlib.ExitStack()
    try:
        from persistence_assembly import open_persistence_reader

        store = handles.enter_context(open_persistence_reader(home))
        store.ready()
        # Gateway rows the CLI/TUI created are labelled ``local``; source-scoped lookups read main's labels.
        from hermes_cli.gateway_session_store import SurfaceLabelReader

        reader = SurfaceLabelReader(store)
    # health: allow BLE001 S110 -- fail-soft resume lookups: no store must never fail a launch
    except Exception:
        pass
    try:
        yield reader  # body errors (incl. AttributeError on a None reader) are swallowed
    # health: allow BLE001 S110 -- a lookup body must not break the resume step it decorates
    except Exception:
        pass
    finally:
        handles.close()


def _profile_stores(active_home: Path) -> tuple[str | None, list[tuple[str, Path]]]:
    """``(active, others)``: the active profile's name (None when its home is no listed profile) and
    ``(name, home)`` for every other profile that has a session store. A pure read: nothing here may create a
    profile home (#94590)."""
    from hermes_cli.profiles import get_profile_dir, list_profile_names
    from persistence_assembly import profile_scope, store_exists

    active = Path(active_home).expanduser().resolve(strict=False)
    active_name, others = None, []
    for name in list_profile_names():
        home = get_profile_dir(name)
        if home.expanduser().resolve(strict=False) == active:
            active_name = name
        elif store_exists(profile_scope(home=home)):
            others.append((name, home))
    return active_name, others


def _read(home: Path, read):
    """``read(reader)`` over another profile's store, or None when that store cannot be opened or answered: a
    sibling's missing, busy or older-schema store must not block this profile's resume."""
    from hermes_cli.gateway_session_store import SurfaceLabelReader
    from persistence import STORE_FAILURES
    from persistence_assembly import open_persistence_reader

    try:
        with open_persistence_reader(home) as store:
            store.ready()
            return read(SurfaceLabelReader(store))
    except (*STORE_FAILURES, OSError, RuntimeError, ValueError):
        return None


def _newest_in(reader, source: str | list[str], workspace_key: str) -> dict | None:
    """The workspace's MRU session row ``reader`` holds for ``source`` (``"cli"`` is the CLI family, as in
    ``main._resolve_last_session``). None when that store has none here."""
    if source == "cli":
        from agent.session_source import CLI_FAMILY_SOURCES

        source = sorted(CLI_FAMILY_SOURCES)
    rows = reader.search_sessions(source=source, limit=1, workspace_key=workspace_key, skip_launch_stubs=True)
    return rows[0] if rows else None


def _profile_newest(home: Path, workspace_key: str, sources: tuple[str, ...]) -> dict | None:
    """The session ``sources`` would resume in this workspace from the store at ``home``: the first source that
    has one there answers, the order the active lookup takes."""
    for source in sources:
        row = _read(home, lambda reader: _newest_in(reader, source, workspace_key))
        if row is not None:
            return row
    return None


def _foreign_newest(others, workspace_key: str, sources: tuple[str, ...]) -> tuple[str, float, str] | None:
    """``(profile, last_active, title)`` of the newest session any other profile holds in ``workspace_key``."""
    candidates = (
        (profile, row["last_active"] or 0.0, str(row.get("title") or ""))
        for profile, home in others
        if (row := _profile_newest(home, workspace_key, sources)) is not None
    )
    return max(candidates, key=lambda candidate: candidate[1], default=None)


def _active_facts(db, session_id, workspace_key: str, sources: tuple[str, ...]) -> tuple[float | None, bool, str] | None:
    """``(last_active, is this workspace's newest, title)`` for the session the bare resume picked, ``(None,
    False, "")`` when it picked none; None when the active store cannot describe the picked session."""
    if not session_id:
        return (None, False, "")
    session = db.persistence.sessions.get(session_id)
    if session is None:
        return None
    newest_here = any(
        (_newest_in(db, source, workspace_key) or {}).get("id") == session_id for source in sources
    )
    return (db.persistence.sessions.last_active(session_id), newest_here, str(session.title or ""))


def _session_line(profile: str, last_active, title: str) -> str:
    when = datetime.fromtimestamp(last_active).strftime("%Y-%m-%d %H:%M") if last_active else "time unknown"
    return f"  {profile:<12} {when}  {title}".rstrip()


def _refuse(session_id, active_name: str | None, active: tuple, newest: tuple) -> None:
    """Say why the bare resume stops, show both sessions, and give the commands that end the ambiguity."""
    me = f"profile '{active_name}'" if active_name else "this profile"
    if active[1]:
        problem = f"profile '{newest[0]}' holds a newer session in this workspace than {me}"
    else:
        problem = f"profile '{newest[0]}' holds the newest session in this workspace; {me} has none here"
    print(f"Not resuming automatically: {problem}.", file=sys.stderr)
    if active[1]:
        print(_session_line(active_name or "this profile", active[0], active[2]), file=sys.stderr)
    print(_session_line(newest[0], newest[1], newest[2]), file=sys.stderr)
    print(f"Continue the {newest[0]} session with:  hermes -p {newest[0]} -c", file=sys.stderr)
    if active[0] is not None:
        with_flag = f"-p {active_name} " if active_name else ""
        print(f"Or keep using {me}:  hermes {with_flag}--resume {session_id}", file=sys.stderr)
    sys.exit(1)


def refuse_foreign_workspace(
    session_id, workspace_key, active_home, sources: tuple[str, ...], *, pinned: bool,
) -> None:
    """A bare ``-c`` / ``--resume latest`` never picks a profile's store silently (#157267).

    Sessions are stored per profile and the MRU lookup reads the active profile's store only, so on a
    workspace two profiles worked in, a resume run without ``-p`` would continue the active profile's task
    although the workspace's newest session belongs to another one. When another profile holds that newest
    session, this names it and exits 1. ``pinned`` is the user's own choice for this launch (``-p``, or a
    ``HERMES_HOME`` that already named a profile dir) and is not second-guessed. A sticky ``active_profile``
    only decides which profile a bare launch resolves in, so its store is checked like the default one."""
    if pinned or workspace_key is None:
        return
    active_name, others = _profile_stores(active_home)
    if not others:
        return
    newest = _foreign_newest(others, workspace_key, sources)
    if newest is None:
        return
    active = None
    with session_reader(active_home) as db:
        active = _active_facts(db, session_id, workspace_key, sources)
    if active is None:
        return
    active_is_newest = active[1] and active[0] is not None and newest[1] <= active[0]
    if not active_is_newest:
        _refuse(session_id, active_name, active, newest)


def _find(reader, name_or_id: str) -> str | None:
    session = reader.persistence.sessions.get(name_or_id)
    return session.session_id if session else reader.persistence.sessions.resolve_by_title(name_or_id)


def refuse_foreign_target(name_or_id: str, active_home: Path) -> None:
    """``-c <name>`` / ``--resume <id>`` matched nothing in the active profile's store. When another profile
    holds that session, name it and exit 1 instead of reporting a session that does not exist (#157267)."""
    holders = [
        (profile, found)
        for profile, home in _profile_stores(active_home)[1]
        if (found := _read(home, lambda reader: _find(reader, name_or_id)))
    ]
    for profile, _ in holders:
        print(
            f"Session '{name_or_id}' belongs to profile '{profile}'. "
            f"Resume it with: hermes -p {profile} --resume '{name_or_id}'",
            file=sys.stderr,
        )
    if holders:
        sys.exit(1)
