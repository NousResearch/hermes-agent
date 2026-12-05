"""Which git worktrees a conversation and its subagents work in.

The session row stores one ``cwd`` (where the chat started), and a delegated child's row stores the
same repo root: nothing follows a ``cd``, a ``workdir`` or a ``git -C``. A session that fans out to
twenty subagents, each in its own ``.worktrees/<lane>`` checkout, therefore looks like one branch.

Each terminal / ``write_file`` / ``patch`` call names directories (the command's ``workdir`` or the
directory the terminal's last ``cd`` left it in, the directory the command ended in, ``git -C``
operands, the edited file's folder). Their
git toplevel (the nearest ancestor holding a ``.git`` entry, so a linked worktree is its own row)
is recorded once per lane on the delegation tree's ROOT session, under the ``_worktrees`` key of its
``model_config``: a compression rotation copies that key to the continuation, and writes land on the
live tip. One root row answers "every branch this conversation touched" without a scan for children.

Local terminal backend only: a container or remote path cannot be resolved from this host. Nothing here
touches the system prompt or tool schemas; the record is read by ``session.worktrees``.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

MODEL_CONFIG_KEY = "_worktrees"
# A conversation's record stays bounded: past this many (path, lane) rows new ones are dropped.
MAX_ENTRIES = 200
_GOAL_CHARS = 160
_SHELL_BREAKS = frozenset({";", "&&", "||", "|", "&", "(", ")", "\n"})

# Root agent → its in-memory record. One lock for every tree: a write only happens on a NEW row,
# and twenty children of one parent must not race each other's read-modify-write.
_lock = threading.Lock()


def git_toplevel(path: str) -> Optional[str]:
    """The checkout *path* belongs to: the nearest ancestor (itself included) with a ``.git`` entry, a
    directory for a main checkout and a file for a linked worktree. None outside any checkout."""
    try:
        current = Path(os.path.realpath(os.path.expanduser(path)))
    except (OSError, ValueError):
        return None
    if not current.is_dir():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return str(candidate)
    return None


def _git_dir(root: str) -> Path:
    """Checkout *root*'s own git dir: ``.git`` itself, or the ``gitdir: <path>`` a linked worktree's
    ``.git`` file points at. Raises ``OSError`` / ``ValueError`` when unreadable."""
    marker = Path(root) / ".git"
    if not marker.is_file():
        return marker
    pointer = marker.read_text(encoding="utf-8-sig").strip()
    if not pointer.startswith("gitdir:"):
        raise ValueError(f"not a gitdir pointer: {marker}")
    git_dir = Path(pointer[len("gitdir:"):].strip())
    return git_dir if git_dir.is_absolute() else (Path(root) / git_dir).resolve()


def head_branch(root: str) -> Optional[str]:
    """The branch checked out in checkout *root*, read from its ``HEAD`` file; None when detached
    or unreadable."""
    try:
        head = (_git_dir(root) / "HEAD").read_text(encoding="utf-8-sig").strip()
    except (OSError, ValueError):
        return None
    prefix = "ref: refs/heads/"
    return head[len(prefix):] if head.startswith(prefix) else None


def main_checkout(root: str) -> str:
    """The main checkout *root* is a linked worktree of (its ``commondir``'s parent), else *root*:
    every worktree of one repository shares its remote, so one PR lookup answers them all."""
    try:
        git_dir = _git_dir(root)
        common = (git_dir / "commondir").read_text(encoding="utf-8-sig").strip()
    except (OSError, ValueError):
        return root
    common_dir = Path(common) if os.path.isabs(common) else (git_dir / common).resolve()
    return str(common_dir.parent) if common_dir.name == ".git" else root


def _git_c_operands(command: str) -> list[str]:
    """``git -C <dir>`` operands of every ``git`` invocation that begins a shell word."""
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:  # unbalanced quotes: the command never ran as written
        return []
    found, index = [], 0
    while index < len(tokens):
        if tokens[index] != "git":
            index += 1
            continue
        index += 1
        while index < len(tokens) and tokens[index].startswith("-") and tokens[index] not in _SHELL_BREAKS:
            if tokens[index] == "-C" and index + 1 < len(tokens):
                found.append(tokens[index + 1])
                index += 1
            index += 1
    return found


def _resolve(raw: Any, base: Optional[str]) -> Optional[str]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    path = os.path.expanduser(raw.strip())
    if not os.path.isabs(path):
        if not base:
            return None
        path = os.path.join(base, path)
    return path


def _finished_in(result: Any) -> Optional[str]:
    """The directory a terminal command ended in when it changed directory (the result's ``cwd``)."""
    if not isinstance(result, str) or not result.startswith("{"):
        return None
    try:
        moved = json.loads(result).get("cwd")
    except (ValueError, AttributeError):
        return None
    return moved if isinstance(moved, str) and moved else None


def _terminal_dirs(args: dict, cwd: Optional[str], result: Any) -> list[str]:
    base = _resolve(args.get("workdir"), cwd) or cwd
    # A ``cd`` under a per-command ``workdir`` never moves the session's cwd record: the result says where it went.
    dirs = [path for path in (base, _finished_in(result)) if path]
    command = args.get("command")
    if isinstance(command, str) and "git" in command:
        dirs.extend(filter(None, (_resolve(operand, base) for operand in _git_c_operands(command))))
    return dirs


def _file_dirs(args: dict, cwd: Optional[str], _result: Any) -> list[str]:
    path = _resolve(args.get("path"), cwd)
    return [os.path.dirname(path)] if path else []


_DIRS_BY_TOOL: dict[str, Callable[[dict, Optional[str], Any], list[str]]] = {
    "terminal": _terminal_dirs, "write_file": _file_dirs, "patch": _file_dirs,
}


def _root_agent(agent: Any) -> Any:
    """The delegation tree's top agent (``_delegate_parent_ref`` hops); None when a parent is gone."""
    current, seen = agent, set()
    while id(current) not in seen:
        seen.add(id(current))
        ref = getattr(current, "_delegate_parent_ref", None)
        if ref is None:
            return current
        parent = ref() if callable(ref) else None
        if parent is None:
            return None
        current = parent
    return current


def _lane(agent: Any, root: Any) -> tuple[Optional[str], Optional[str]]:
    """``(subagent_id, goal)`` of the lane making the call; ``(None, None)`` for the root session."""
    if agent is root:
        return None, None
    resume = getattr(agent, "_delegate_resume", None)
    goal = resume.get("goal") if isinstance(resume, dict) else None
    goal = " ".join(goal.split())[:_GOAL_CHARS] if isinstance(goal, str) and goal.strip() else None
    sub = getattr(agent, "_subagent_id", None)
    return (sub if isinstance(sub, str) and sub else None), goal


def _store_ops(root: Any):
    """``(read(session_id), write(session_id, value))`` over the root agent's own store, or None."""
    from agent.agent_init_session import agent_interface
    store = agent_interface(root)
    if store is not None:
        return (lambda sid: store.sessions.get_model_config_value(sid, MODEL_CONFIG_KEY),
                lambda sid, value: store.sessions.patch_model_config_at_tip(sid, {MODEL_CONFIG_KEY: value}))
    db = getattr(root, "_session_db", None)
    read, patch = getattr(db, "get_session_model_config_value", None), getattr(db, "patch_session_model_config", None)
    if not callable(patch):
        return None
    return ((lambda sid: read(sid, MODEL_CONFIG_KEY)) if callable(read) else (lambda _sid: None),
            lambda sid, value: patch(sid, {MODEL_CONFIG_KEY: value}))


def stored_entries(value: Any) -> list[dict]:
    """The well-formed rows of a stored ``_worktrees`` value."""
    if not isinstance(value, list):
        return []
    return [row for row in value if isinstance(row, dict) and isinstance(row.get("path"), str) and row["path"]]


def _record(root: Any, rows: Iterable[dict]) -> None:
    session_id = getattr(root, "session_id", None)
    if not session_id or getattr(root, "_persist_disabled", False):
        return
    ops = _store_ops(root)
    if ops is None:
        return
    read, write = ops
    with _lock:
        state = getattr(root, "_session_worktrees", None)
        if state is None or state[0] != session_id:
            # First touch for this session id (a resumed chat keeps what it recorded before).
            state = (session_id, stored_entries(read(session_id)))
        known = {(row["path"], row.get("subagent_id")) for row in state[1]}
        fresh = [row for row in rows if (row["path"], row.get("subagent_id")) not in known]
        entries = (state[1] + fresh)[:MAX_ENTRIES]
        if len(entries) > len(state[1]):
            write(session_id, entries)  # a failed write keeps the old state, so the next call retries
        root._session_worktrees = (session_id, entries)


def note_tool_call(agent: Any, tool_name: str, args: Any, task_id: Optional[str], result: Any = None) -> None:
    """Record the checkouts a finished terminal / file-edit call worked in (see the module doc)."""
    dirs_for = _DIRS_BY_TOOL.get(tool_name)
    if dirs_for is None or not isinstance(args, dict):
        return
    try:
        from terminal_backends.lifecycle import get_active_env
        if getattr(get_active_env(task_id or ""), "env_type", None) != "local":
            return
        from tools.terminal_tool import tool_session_cwd
        roots = {root for root in map(git_toplevel, dirs_for(args, tool_session_cwd(task_id), result)) if root}
        if not roots:
            return
        tree_root = _root_agent(agent)
        if tree_root is None:
            return
        sub, goal = _lane(agent, tree_root)
        _record(tree_root, [{"path": root, "subagent_id": sub, "goal": goal} for root in sorted(roots)])
    except Exception:  # health: allow BLE001 -- bookkeeping after the tool already ran: never fail the turn
        logger.debug("session worktree record failed", exc_info=True)
