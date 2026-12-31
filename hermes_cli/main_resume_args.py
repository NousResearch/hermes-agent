"""``hermes chat`` session-argument steps split out of ``hermes_cli.main``: unquoted session names and the
message after them (``hermes -r <session> what changed?``), ``--in DIR``, ``--resume @claude/@codex`` imports, and recreating a removed ``--tui -w`` worktree a resumed session needs (N8)."""

import os
import sys
from typing import Optional


class SessionWords(str):
    """Unquoted words after ``-r``/``-c``, joined. ``words`` keeps them apart so a message can be told from
    the name; a name quoted as one argument is a plain ``str`` and is never split."""

    words: tuple[str, ...] = ()


def coalesce_session_name_args(argv: list) -> list:
    """Join unquoted words after -c/--continue and -r/--resume into one value: ``hermes -c Pokemon Agent
    Dev`` → ``['-c', 'Pokemon Agent Dev']``, up to the next flag or known top-level subcommand. A subcommand's
    name is an ordinary word after ``chat`` and once the words before it name a session
    (``hermes -r <id> update the tests``)."""
    subcommands = {
        "chat", "model", "gateway", "setup", "whatsapp", "whatsapp-cloud", "login", "logout",
        "auth", "status", "cron", "doctor", "config", "pairing", "skills", "tools", "mcp",
        "sessions", "insights", "update", "uninstall", "profile", "dashboard", "serve", "webapp",
        "desktop", "gui", "claw", "plugins", "security", "acp", "webhook", "peer",
        "memory", "dump", "debug", "backup", "import", "completion", "logs", "usage",
    }
    from hermes_cli._parser import SESSION_FLAGS as session_flags
    if session_flags.intersection(argv):  # the active memory provider registers ``hermes <name>``
        from plugins.memory import active_memory_provider_commands
        subcommands |= active_memory_provider_commands()

    result: list = []
    i = 0
    while i < len(argv):
        token = argv[i]
        result.append(token)
        i += 1
        if token not in session_flags:
            continue
        plain = "chat" in result  # chat takes no subcommand: every word is the name or the message
        words: list = []
        while i < len(argv) and not argv[i].startswith("-"):
            if argv[i] in subcommands and not plain:
                split = split_session_words(words, latest=token in ("-r", "--resume"))
                # ``-r <id> chat -q hi`` still names the chat command; ``-r <id> chat about it`` is a message.
                command = argv[i] == "chat" and (i + 1 == len(argv) or argv[i + 1].startswith("-"))
                if split is None or (command and not split[1]):
                    break
                plain = True
            words.append(argv[i])
            i += 1
        if len(words) > 1:
            joined = SessionWords(" ".join(words))
            joined.words = tuple(words)
            result.append(joined)
        else:
            result.extend(words)
    return result


def split_session_words(words, *, latest: bool) -> Optional[tuple[str, str]]:
    """``(target, message)`` at the longest leading run of *words* that names a session (*latest*: or is a
    ``--resume`` keyword); the message is empty when all of them do. None when no run does."""
    from hermes_cli.main import _session_db, session_id_in
    if not words:
        return None
    with _session_db() as db:
        for end in range(len(words), 0, -1):
            target = " ".join(words[:end])
            if (latest and target.lower() in ("latest", "@claude", "@codex")) or (
                    db is not None and session_id_in(db.persistence, target)):
                return target, " ".join(words[end:])
    return None


def apply_resume_message(args) -> None:
    """Move the message after ``--resume``/``--continue <session>`` into ``args.query``, as ``-q`` sets it. Not
    for a launch that already has a prompt, nor ``--create-if-missing`` (its name may not exist yet)."""
    if any(getattr(args, name, None) for name in ("query", "query_file", "oneshot", "create_if_missing")):
        return
    for name in ("resume", "continue_last"):
        value = getattr(args, name, None)
        if not isinstance(value, SessionWords):
            continue
        split = split_session_words(value.words, latest=name == "resume")
        if split and split[1]:
            setattr(args, name, split[0])
            args.query = split[1]
        return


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
