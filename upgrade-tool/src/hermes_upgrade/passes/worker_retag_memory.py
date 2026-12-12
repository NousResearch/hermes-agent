"""Read-only S01 evidence; no fact here proves that a dispatcher swept a prefix."""

import re
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib import envfile, sqlitex
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine

RECEIPT = "kanban_worker_source_retagged:"
_BACKSLASH = RELEASES[RELEASES.index("0.21.6"):]


@dataclass(frozen=True, slots=True)
class Memory:
    """The dispatcher and its callback are not selected offline."""


type State = PassState[Memory]


def _pin(home: HomeView, machine: Machine, target: str) -> str:
    if not home.is_file(".env"):
        return ""
    try:
        pin = next((b.resolved for b in reversed(tuple(envfile.bindings(home.read_bytes(".env"), target)))
                    if b.name == "HERMES_KANBAN_WORKSPACES_ROOT" and b.resolved is not None), None)
    except (OSError, UnicodeError):
        return ""
    if not isinstance(pin, str) or not pin.strip():
        return ""
    parsed = PureWindowsPath if machine.family == "win32" else PurePosixPath
    expanded = machine.expand_user(str(parsed(pin.strip())))
    return expanded.rstrip("/\\") if expanded is not None else ""


def _receipts(db: sqlite3.Connection) -> dict[str, object]:
    if not {"key", "value"} <= sqlitex.columns(db, "state_meta").keys():
        return {}
    return {key[len(RECEIPT):]: value for key, value in db.execute("SELECT key,value FROM state_meta")
            if isinstance(key, str) and key.startswith(RECEIPT) and len(key) > len(RECEIPT)}


def _escape_like(prefix: str) -> str:
    return prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _matches(db: sqlite3.Connection, cwd: str, prefix: str, wide: bool) -> bool:
    escaped = _escape_like(prefix)
    terms = "? = ? OR ? LIKE ? ESCAPE '\\'"
    args = (cwd, prefix, cwd, escaped + "/%")
    if wide:
        terms += " OR ? LIKE ? ESCAPE '\\'"
        args += (cwd, escaped + "\\\\%")
    return bool(db.execute(f"SELECT {terms}", args).fetchone()[0])


def uncertain_workers(ctx: StepContext) -> Iterator[str]:
    home = ctx.home
    try:
        if not home.store_exists("state.db"):
            return
        db = home.store_reader("state.db")
        if not {"id", "source", "cwd"} <= sqlitex.columns(db, "sessions").keys():
            return
        receipts = _receipts(db)
        pin = _pin(home, Machine.current(), ctx.target)
        prefix = ctx.root.location("kanban/boards").rstrip("/\\")
        # Fold the fixed prefix as SQLite LIKE does, never the normalized slug.
        board = re.compile(r"(?i:" + re.escape(prefix) + r"[/\\])([a-z0-9][a-z0-9_-]{0,63})[/\\]"
                           r"(?i:workspaces)(?=$|[/\\])", re.ASCII)
        known = {ctx.root.location("kanban/workspaces").rstrip("/\\"), pin} - {""}
        known.update(ctx.root.location(child + "/workspaces") for child in ctx.root.glob("kanban/boards/*")
                     if re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", child.rsplit("/", 1)[-1]))
        for sid, cwd in db.execute("SELECT id,cwd FROM sessions WHERE source='cli' AND typeof(cwd)='text'"):
            candidates = known
            if match := board.match(cwd):
                candidates = known | {ctx.root.location(f"kanban/boards/{match[1]}/workspaces")}
            if any(receipts.get(p) != "1" and _matches(db, cwd, p, ctx.target in _BACKSLASH)
                   for p in candidates):
                yield sid
    except (sqlite3.Error, OSError):
        return
