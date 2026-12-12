"""Bound originating identities; an offline open has no live registration input."""

from dataclasses import dataclass
from sqlite3 import Connection

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Identity:
    task_id: str
    platform: str
    chat_id: str
    thread_id: str | None = None
    user_id: str | None = None
    user_id_alt: str | None = None
    notifier_profile: str | None = None

    @property
    def key(self) -> tuple[str, str, str, str]:
        return self.task_id, self.platform, self.chat_id, self.thread_id or ""


@dataclass(frozen=True, slots=True)
class Memory:
    registration: Identity | None = None


type State = PassState[Memory]

# Copied from hermes-agent v2026.9.21 hermes_cli/kanban_db_notify.py:119-141;
# changes: only fill-only columns take part, no subscribe/insert.
KEY = "task_id = ? AND platform = ? AND chat_id = ? AND thread_id = ?"


def blanks(db: Connection, columns: tuple[str, ...]) -> tuple[str, ...]:
    present = sqlitex.columns(db, "kanban_notify_subs")
    if not {"task_id", "platform", "chat_id", "thread_id"} <= present.keys():
        return ()
    return tuple(c for c in columns if c in present)


def missing(column: str) -> str:
    quoted = sqlitex.q(column)
    return f"({quoted} IS NULL OR {quoted} = '')"


def fills(db: Connection, state: State, columns: tuple[str, ...]) -> list[tuple[str, str]]:
    if (registration := state.extra.registration) is None:
        return []
    return [
        (c, value)
        for c in blanks(db, columns)
        if (value := getattr(registration, c))
        and db.execute(
            f"SELECT 1 FROM kanban_notify_subs WHERE {KEY} AND {missing(c)}", registration.key
        ).fetchone()
    ]


def update(db: Connection, state: State, columns: tuple[str, ...]) -> None:
    if (registration := state.extra.registration) is not None:
        for column, value in fills(db, state, columns):
            db.execute(
                f"UPDATE kanban_notify_subs SET {sqlitex.q(column)} = ? WHERE {KEY} AND {missing(column)}",
                (value, *registration.key),
            )
