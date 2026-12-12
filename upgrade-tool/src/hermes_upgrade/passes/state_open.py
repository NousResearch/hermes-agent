"""Writable SessionDB open, including its regenerable reference cache and post-commit work."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress

from ruamel.yaml.error import YAMLError

from hermes_upgrade.engine.api import Hold, HomeView, StepContext, UpgradeError
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.lib.writers import Image, config
from hermes_upgrade.passes.api import Binding, Group, Member, Settings
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.state_open_memory import CACHE, JournalPolicy, Memory, version
from hermes_upgrade.routines import (
    fts_align_word_source,
    fts_finish_rebuild,
    fts_narrow_update_triggers,
    fts_reconcile_search_schema,
    fts_retire_cjk,
    fts_stamp_layout,
    messages_null_active,
    messages_refusal_tail,
    messages_uid_backfill,
    routing_heal_primary_key,
    sessions_duplicate_titles,
    state_declared_schema,
    state_file_generation,
    state_file_mode,
    state_fresh_version,
    state_journal_mode,
    state_rung_30,
    state_rung_33,
    state_title_unique,
    state_usage_primary_key,
    state_version_advance,
)
from hermes_upgrade.routines.state_journal_mode import safe

VARIANTS = (
    *state_file_mode.VARIANTS,
    *state_journal_mode.VARIANTS,
    *state_declared_schema.VARIANTS,
    *fts_retire_cjk.VARIANTS,
    *routing_heal_primary_key.VARIANTS,
    *state_usage_primary_key.VARIANTS,
    *messages_null_active.VARIANTS,
    *fts_reconcile_search_schema.VARIANTS,
    *state_fresh_version.VARIANTS,
    *state_rung_33.VARIANTS,
    *messages_uid_backfill.VARIANTS,
    *state_rung_30.VARIANTS,
    *state_version_advance.VARIANTS,
    *state_title_unique.VARIANTS,
    *sessions_duplicate_titles.VARIANTS,
    *fts_align_word_source.VARIANTS,
    *fts_narrow_update_triggers.VARIANTS,
    *fts_stamp_layout.VARIANTS,
    *messages_refusal_tail.VARIANTS,
    *state_file_generation.VARIANTS,
    *fts_finish_rebuild.VARIANTS,
)


# Each span ends at the cited boundary. Local savepoints implement per-chat and per-batch writes.
GROUPS = {
    "0.23.1": (
        Group(
            "state-file-mode/before",
            "state-declared-schema/base",
            "autocommit",
            "v0.23.1:hermes_state_schema.py:915",
        ),
        Group("fts-retire-cjk", "fts-retire-cjk", "atomic", "v0.23.1:hermes_state_fts.py:184-195"),
        Group(
            "state-declared-schema/columns",
            "state-declared-schema/columns",
            "autocommit",
            "v0.23.1:hermes_state_schema.py:926",
        ),
        Group(
            "routing-heal-primary-key",
            "routing-heal-primary-key",
            "atomic",
            "v0.23.1:hermes_state_schema.py:793-799,827",
        ),
        Group(
            "state-usage-primary-key",
            "state-usage-primary-key",
            "atomic",
            "v0.23.1:hermes_state_schema.py:793-799,864",
            Settings(False, "v0.23.1:hermes_state_schema.py:862-895"),
        ),
        Group(
            "state-declared-schema/deferred",
            "state-version-advance",
            "autocommit",
            "v0.23.1:hermes_state_schema.py:985",
        ),
        Group(
            "state-title-unique/attempt",
            "state-title-unique/retry",
            "atomic",
            "v0.23.1:hermes_state_schema.py:1226-1231",
        ),
        Group(
            "fts-align-word-source",
            "fts-stamp-layout/initial",
            "autocommit",
            "v0.23.1:hermes_state_schema.py:986-994",
        ),
        Group("messages-refusal-tail", "state-file-generation", "autocommit", "v0.23.1:hermes_state.py:724"),
        Group(
            "fts-finish-rebuild",
            "fts-stamp-layout/reprobe",
            "autocommit",
            "v0.23.1:hermes_state_search.py:381-434",
        ),
    )
}


# Copied from hermes-agent v0.23.1 hermes_state_wal.py:157-184,193-235,303-340; changes:
# overlay config and machine facts; Q04 preserves an existing rollback DB when policy is unknown.
def _wal(ctx: StepContext, member: Member, machine: Machine, *, existing: bool) -> JournalPolicy:
    home = member.home
    try:
        data = config.load(ctx.target, home.read_bytes("config.yaml")) if home.is_file("config.yaml") else {}
    except ValueError, YAMLError, OSError:
        return "unknown"
    database = data.get("database")
    raw = database.get("journal_mode") if isinstance(database, dict) else None
    if isinstance(raw, str) and raw.strip().lower() == "delete":
        return "delete"
    if not safe(machine.sqlite_version):
        return "vulnerable"
    mount = machine.mount_type(home.location(member.key))
    if mount in {
        "virtiofs",
        "fuse.virtiofs",
        "9p",
        "9p2000",
        "9p2000.l",
        "9p2000.u",
    }:
        return "cross-vm"
    if (existing and (not isinstance(raw, str) or raw.strip().lower() != "wal")) or (
        machine.family == "linux" and not mount
    ):
        return "unknown"
    return "wal"


# Copied from hermes-agent v0.23.1 hermes_state_dbfile.py:648-652; changes: bounded signature-only read.
def _invalid(home: HomeView) -> bool:
    return home.store_exists("state.db") and not home.read_prefix("state.db", 20).startswith(
        b"SQLite format 3"
    )


def _unrecoverable(home: HomeView) -> str | None:
    if not home.exists("state.db"):
        return None
    try:
        if not home.store_exists("state.db"):
            return "state.db is not a regular store."
        if _invalid(home):
            if home.info("state.db", follow_symlinks=False).kind != "file":
                return "Cannot safely quarantine a linked store."
            return None
        db = home.store_reader("state.db")
        db.execute("SELECT count(*) FROM sqlite_master").fetchone()
        version(db)
    except sqlite3.DatabaseError as error:
        # v0.23.1:hermes_state.py:710-722 closes its writer and reopens after promoting a
        # checked repair snapshot. HomeView cannot detach/reopen a tracked staged family,
        # in particular when copying/checkpointing its WAL fails during the initial open.
        if "malformed database schema" in str(error).lower():
            return "Malformed state.db schema; snapshot repair unavailable, original family retained."
        return "Cannot establish a readable state.db schema; original family retained."
    except (OSError, UpgradeError):
        return "Cannot establish a readable state.db schema; original family retained."
    return None


HOLDS: tuple[Hold, ...] = (Hold("Q01", _unrecoverable),)


# Copied from hermes-agent v0.23.1 hermes_state_dbfile.py:696-730; changes: reserve the whole family.
def _quarantine(home: HomeView, machine: Machine) -> None:
    kind = "notadb" if any(home.read_prefix("state.db", 100)) else "zeroed"
    stamp = machine.now().astimezone(machine.local_zone).strftime("%Y%m%d-%H%M%S")
    stem = f"state.db.{kind}-{stamp}-{machine.pid}"
    suffixes = ("", "-wal", "-shm")
    dest = stem + ".bak"
    n = 0
    while any(home.exists(dest + suffix) for suffix in suffixes):
        n += 1
        dest = f"{stem}-{n}.bak"
    for suffix in suffixes:
        if home.exists("state.db" + suffix):
            home.move("state.db" + suffix, dest + suffix)


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:688-699; changes: use overlay reads.
def _cached_tables(home: HomeView) -> dict[str, dict[str, str]] | None:
    with suppress(Exception):  # Derived cache I/O and decoding are best-effort.
        if home.is_file(CACHE):
            return state_declared_schema.cached_tables(home.read_bytes(CACHE))
    return None


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:722-728; changes: stage overlay image.
def _save_cache(home: HomeView, image: Image) -> None:
    with suppress(Exception):  # A cache write failure must not fail the state.db open.
        home.write_bytes(CACHE, image.data)
        if image.mode is not None:
            home.chmod(CACHE, image.mode)


def _writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    if _cached_tables(member.home) is None:
        yield Member(member.home, CACHE)
    for suffix in ("-wal", "-shm"):
        if member.home.exists(member.key + suffix):
            yield Member(member.home, member.key + suffix)


def _weights(ctx: StepContext, member: Member) -> dict[str, int]:
    home = member.home
    if not home.store_exists(member.key) or _invalid(home):
        return {}
    db = home.store_reader(member.key)

    def count(table: str) -> int:
        return (
            db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            if sqlitex.table_exists(db, table)
            else 0
        )

    messages = count("messages")
    return {
        "messages-uid-backfill": messages,
        "messages-refusal-tail": count("sessions"),
        "fts-finish-rebuild": messages,
    }


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    home, key = member.home, member.key
    exists = home.store_exists(key)
    header = home.read_prefix(key, 20) if exists else b""
    if exists and not header.startswith(b"SQLite format 3"):
        if write:
            _quarantine(home, machine)
        exists = False
    if not write and not exists:
        with closing(sqlite3.connect(":memory:")) as empty:
            yield empty, Memory(None, cache_miss=True)
        return
    family = tuple(home.info(key + suffix, follow_symlinks=False) for suffix in ("", "-wal", "-shm"))
    private = machine.platform.posix_modes and (
        not family[0] or any(info and info.kind == "file" and info.mode != 0o600 for info in family)
    )
    policy = _wal(ctx, member, machine, existing=exists)
    inherited_wal = header[18:20] == b"\x02\x02"
    wal = policy == "wal" and not inherited_wal
    # Stage a mode-only replacement before SQLite consumes the family. If the main
    # is byte-identical the engine elides its sidecar tombstones, not these mode edits.
    if write and private:
        for suffix, info in zip(("-wal", "-shm"), family[1:], strict=True):
            if info and info.kind == "file" and info.mode != 0o600:
                home.writable(key + suffix).chmod(0o600)
    db = home.store(key) if write else home.store_reader(key)
    tables = _cached_tables(home)
    if write and policy == "unknown" and not inherited_wal:
        ctx.owe("state-journal-mode", "Q04: Journal policy unknown; retained the persistent mode.")
    memory = Memory(
        version(db),
        cache_miss=tables is None,
        fts5=machine.fts5,
        trigram=machine.trigram,
        enable_wal=wal,
        journal_policy=policy,
        needs_mode=private,
        schema_cache=tables,
        save_schema_cache=(lambda image: _save_cache(home, image)) if write else None,
    )
    yield db, memory


BINDING = Binding(
    open_work,
    settings={"0.23.1": Settings(True, "v0.23.1:hermes_state.py:814-816")},
    admit=lambda db, state: state.extra.original_version is None or 25 <= state.extra.original_version <= 33,
    writes=_writes,
    groups=GROUPS,
    weights=_weights,
)
