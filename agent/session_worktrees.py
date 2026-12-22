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

A call made from an ``execute_code`` script records like the same call made directly: the turn loop binds
the calling agent for its tool's dispatch (``recording_nested_calls``) and the sandbox bridge reports each
call it runs (``note_nested_tool_call``).

Local terminal backend only: a container or remote path cannot be resolved from this host. Nothing here
touches the system prompt or tool schemas; the record is read by ``session.worktrees``.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

from persistence.workers.vocabulary import WORKTREES_MODEL_CONFIG_KEY

logger = logging.getLogger(__name__)

# A conversation's record stays bounded: past this many (path, lane) rows new ones are dropped.
MAX_ENTRIES = 200
_GOAL_CHARS = 160
_SHELL_BREAKS = frozenset({";", "&&", "||", "|", "&", "(", ")", "\n"})
# Git's global options whose value is the next word (``git -c k=v -C <dir>``): skipped, not read as the subcommand.
_GIT_VALUE_OPTIONS = frozenset({"-c", "--git-dir", "--work-tree", "--namespace", "--config-env", "--super-prefix",
                                "--exec-path", "--list-cmds"})

# Root agent → its in-memory record. One lock for every tree: a write only happens on a NEW row,
# and twenty children of one parent must not race each other's read-modify-write.
_lock = threading.Lock()

# The agent whose tool call is running: the sandbox bridge's nested calls are recorded for it.
_calling_agent: ContextVar[Any] = ContextVar("session_worktrees_calling_agent", default=None)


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


def _registered_checkout(common_dir: Path, folders: Iterable[str]) -> Optional[str]:
    """A separate git dir has no backlink to its checkout. Only a main checkout's
    .git file points directly there; a linked tree points to its own worktrees/<id>."""
    for folder in folders:
        top = git_toplevel(folder)
        if top and (Path(top) / ".git").is_file():
            try:
                if _git_dir(top).resolve() == common_dir:
                    return top
            except (OSError, ValueError, RuntimeError):
                continue
    return None


def main_checkout(root: str, *, folders: Iterable[str] = ()) -> str:
    """Main checkout for a linked worktree, else *root*. Prefer an explicit checkout
    pointer over inferring the checkout from the name of the metadata directory."""
    try:
        git_dir = _git_dir(root)
        common = (git_dir / "commondir").read_text(encoding="utf-8-sig").strip()
        common_dir = (git_dir / common).resolve()
    except (OSError, ValueError, RuntimeError):
        return root
    registered = _registered_checkout(common_dir, folders)
    if registered:
        return registered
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
            elif tokens[index] in _GIT_VALUE_OPTIONS:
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
    return os.path.normpath(path)


def _finished_in(result: Any) -> Optional[str]:
    """The directory a terminal command ended in when it changed directory (the result's ``cwd``)."""
    if not isinstance(result, str) or not result.startswith("{"):
        return None
    try:
        moved = json.loads(result).get("cwd")
    except (ValueError, AttributeError):
        return None
    return moved if isinstance(moved, str) and moved else None


def _git_c_dir(operand: str, bases: list[str]) -> Optional[str]:
    """A ``git -C`` operand as a directory: an absolute one as is; a relative one against the first of
    *bases* (where the command ended, then where it started) under which it names a directory, since a
    ``cd`` earlier in the command may have moved it."""
    candidates = [path for path in (_resolve(operand, base) for base in bases) if path]
    return next((path for path in candidates if os.path.isdir(path)), None)


def _terminal_dirs(args: dict, cwd: Optional[str], result: Any) -> list[str]:
    """In the order the command used them: where it started, its ``git -C`` operands, where it ended."""
    base = _resolve(args.get("workdir"), cwd) or cwd
    # A ``cd`` under a per-command ``workdir`` never moves the session's cwd record: the result says where it went.
    finished = _finished_in(result)
    dirs = [base] if base else []
    command = args.get("command")
    if isinstance(command, str) and "git" in command:
        bases = [path for path in (finished, base) if path]
        dirs.extend(filter(None, (_git_c_dir(operand, bases) for operand in _git_c_operands(command))))
    return [*dirs, finished] if finished else dirs


def _file_dirs(tool_name: str, args: dict, cwd: Optional[str], result: Any) -> list[str]:
    """The folders of every file the edit landed in (a V4A patch can touch several), else of its targets."""
    from agent.tool_dispatch_helpers import _extract_landed_file_mutation_paths
    paths = (_resolve(raw, cwd) for raw in _extract_landed_file_mutation_paths(tool_name, args, result))
    return [os.path.dirname(path) for path in paths if path]


_DIRS_BY_TOOL: dict[str, Callable[[dict, Optional[str], Any], list[str]]] = {
    "terminal": _terminal_dirs, "write_file": partial(_file_dirs, "write_file"), "patch": partial(_file_dirs, "patch"),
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
        return (lambda sid: store.sessions.get_model_config_value(sid, WORKTREES_MODEL_CONFIG_KEY),
                lambda sid, value: store.sessions.patch_model_config_at_tip(sid, {WORKTREES_MODEL_CONFIG_KEY: value}))
    db = getattr(root, "_session_db", None)
    read, patch = getattr(db, "get_session_model_config_value", None), getattr(db, "patch_session_model_config", None)
    if not callable(patch):
        return None
    return ((lambda sid: read(sid, WORKTREES_MODEL_CONFIG_KEY)) if callable(read) else (lambda _sid: None),
            lambda sid, value: patch(sid, {WORKTREES_MODEL_CONFIG_KEY: value}))


def stored_entries(value: Any) -> list[dict]:
    """The well-formed rows of a stored ``_worktrees`` value."""
    if not isinstance(value, list):
        return []
    return [row for row in value if isinstance(row, dict) and isinstance(row.get("path"), str) and row["path"]]


def _merge(entries: list[dict], rows: list[dict]) -> list[dict]:
    """*entries* with *rows* added, and a lane's row moved to the end when the lane comes back to a checkout it
    left: a lane's LAST row is the checkout it works in now (the Desktop labels a subagent from it)."""
    merged = list(entries)
    for row in rows:
        key = (row["path"], row.get("subagent_id"))
        index = next((i for i, known in enumerate(merged) if (known["path"], known.get("subagent_id")) == key), None)
        lane_last = next((i for i in range(len(merged) - 1, -1, -1)
                          if merged[i].get("subagent_id") == key[1]), None)
        if index is None:
            if len(merged) < MAX_ENTRIES:
                merged.append(row)
        elif key[1] is not None and index != lane_last:
            merged.append(merged.pop(index))
    return merged


def _record(root: Any, rows: list[dict]) -> None:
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
        entries = _merge(state[1], rows)
        if entries != state[1]:
            write(session_id, entries)  # a failed write keeps the old state, so the next call retries
        root._session_worktrees = (session_id, entries)


@contextmanager
def recording_nested_calls(agent: Any) -> Iterator[None]:
    """Bind *agent* as the caller of the tool dispatched in this block (and of the calls it makes)."""
    token = _calling_agent.set(agent)
    try:
        yield
    finally:
        _calling_agent.reset(token)


def note_nested_tool_call(tool_name: str, args: Any, task_id: Optional[str], result: Any) -> None:
    """Record a call an ``execute_code`` script made, for the agent whose ``execute_code`` is running."""
    agent = _calling_agent.get()
    if agent is not None:
        note_tool_call(agent, tool_name, args, task_id, result)


def note_tool_call(agent: Any, tool_name: str, args: Any, task_id: Optional[str], result: Any = None) -> None:
    """Record the checkouts a finished terminal / file-edit call worked in (see the module doc), in the
    order it used them: a lane's last row is where it works now."""
    dirs_for = _DIRS_BY_TOOL.get(tool_name)
    if dirs_for is None or not isinstance(args, dict):
        return
    try:
        from terminal_backends.lifecycle import get_active_env
        from tools.user_device.descriptor import remote_device_name
        if getattr(get_active_env(task_id or ""), "env_type", None) != "local" or remote_device_name(args):
            return  # a ``device`` call names that machine's folders
        from tools.terminal_tool import tool_session_cwd
        used = [root for root in map(git_toplevel, dirs_for(args, tool_session_cwd(task_id), result)) if root]
        # Each checkout once, at its LAST use.
        roots = list(dict.fromkeys(reversed(used)))[::-1]
        if not roots:
            return
        tree_root = _root_agent(agent)
        if tree_root is None:
            return
        sub, goal = _lane(agent, tree_root)
        _record(tree_root, [{"path": root, "subagent_id": sub, "goal": goal} for root in roots])
    except Exception:  # health: allow BLE001 -- bookkeeping after the tool already ran: never fail the turn
        logger.debug("session worktree record failed", exc_info=True)
