"""Writable SessionDB open, its reference cache and post-commit work.

Early pre-open quarantine, on a readable existing regular store:

* 0.20.1: nonempty, first up to 100 bytes all NUL (v2026.8.13
  hermes_state.py:2954-2981, hermes_cli/backup.py:372-396).
* 0.20.2: same (v2026.8.16 hermes_state.py:3351-3378, hermes_cli/backup.py:419-443).
* 0.20.3/.4/.5: same (v2026.8.16.2/v2026.8.18/v2026.8.19
  hermes_state.py:3383-3410, hermes_cli/backup.py:419-443).
* 0.20.6: same (v2026.8.27 hermes_state.py:4328-4355, hermes_cli/backup.py:439-463).
* 0.21.0: empty or first up to 100 bytes all NUL (v2026.8.31
  hermes_state.py:4975-5000, hermes_cli/backup.py:439-475).
* 0.21.1: same (v2026.9.7 hermes_state.py:489-508,568-588,
  hermes_state_dbfile.py:168-194, hermes_cli/backup.py:322-342).
* 0.21.2/.3: any prefix not starting with b"SQLite format 3", including empty
  (v2026.9.11 hermes_state.py:588-609, hermes_state_dbfile.py:441-474;
  v2026.9.14 hermes_state.py:652-673, hermes_state_dbfile.py:569-602).

A contradictory state.db stamp (Q06, reported through Q01) refuses the entire release pair
when it is in the root, leaving even healthy profiles unchanged.
"""

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, suppress
from functools import partial

from ruamel.yaml.error import YAMLError

from hermes_upgrade.engine.api import Hold, HomeView, StepContext, UpgradeError
from hermes_upgrade.lib import envfile, sqlitex
from hermes_upgrade.lib.writers import Image, config
from hermes_upgrade.passes.api import Binding, Group, Member, NoticePredicate, PassState, Settings, Variant
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.plan import NOTICES as NOTICE_ROWS
from hermes_upgrade.passes.state_open_memory import (
    CACHE,
    InvalidVersion,
    JournalPolicy,
    Memory,
    OpenAttempt,
    present,
    retains_cjk,
    version,
)
from hermes_upgrade.passes.worker_retag_memory import uncertain_workers
from hermes_upgrade.routines import (
    early_search,
    fts_align_word_source,
    fts_finish_cjk_rebuild,
    fts_finish_rebuild,
    fts_narrow_update_triggers,
    fts_reconcile_cjk,
    fts_reconcile_search_schema,
    fts_retire_cjk,
    fts_stamp_layout,
    messages_null_active,
    messages_refusal_tail,
    messages_uid_backfill,
    routing_heal_primary_key,
    sessions_duplicate_titles,
    sessions_reset_delegate_heal,
    state_declared_schema,
    state_file_generation,
    state_file_mode,
    state_fresh_version,
    state_journal_mode,
    state_rung_30,
    state_rung_33,
    state_rung_34,
    state_rung_35,
    state_title_unique,
    state_usage_primary_key,
    state_version_advance,
)
from hermes_upgrade.routines.state_journal_mode import safe

VARIANTS = (
    Variant("fts-bound-tool-output", "0.21.1", early_search.bound_pending, run=early_search.bound),
    Variant("fts-bound-tool-output", "0.21.2", early_search.bound_pending, run=early_search.bound),
    Variant(
        "fts-reconcile-search-schema", "0.21.2", early_search.floor.search_pending,
        phases={"detach": early_search.floor.detach, "ensure": early_search.reconcile_212},
    ),
    Variant("state-rung-30", "0.21.1", early_search.rung_pending, run=early_search.rung),
    Variant("fts-finish-rebuild", "0.21.1", early_search.floor.finish_pending, run=early_search.finish,
            deviations=(fts_finish_rebuild.RUNG_30_TRIGRAM,)),
    Variant("fts-finish-rebuild", "0.21.2", early_search.floor.finish_pending, run=early_search.finish,
            deviations=(fts_finish_rebuild.RUNG_30_TRIGRAM,)),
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
    *state_rung_34.VARIANTS,
    *state_rung_35.VARIANTS,
    *messages_uid_backfill.VARIANTS,
    *state_rung_30.VARIANTS,
    *state_version_advance.VARIANTS,
    *state_title_unique.VARIANTS,
    *sessions_duplicate_titles.VARIANTS,
    *sessions_reset_delegate_heal.VARIANTS,
    *fts_align_word_source.VARIANTS,
    *fts_narrow_update_triggers.VARIANTS,
    *fts_stamp_layout.VARIANTS,
    *messages_refusal_tail.VARIANTS,
    *state_file_generation.VARIANTS,
    *fts_finish_rebuild.VARIANTS,
    *fts_reconcile_cjk.VARIANTS,
    *fts_finish_cjk_rebuild.VARIANTS,
)


FLOOR_TARGETS = ("0.20.1", "0.20.2", "0.20.3", "0.20.4", "0.20.5", "0.20.6", "0.21.0")
EARLY_30 = ("0.21.1", "0.21.2", "0.21.3")
_FLOOR_GROUPS = (
    Group(
        "state-journal-mode", "routing-heal-primary-key", "autocommit",
        "v2026.8.13:hermes_state_schema.py:785",
    ),
    Group(
        "state-usage-primary-key", "state-usage-primary-key", "autocommit",
        "v2026.8.13:hermes_state_schema.py:704-768",
        Settings(False, "v2026.8.13:hermes_state_schema.py:704"),
    ),
    Group("state-declared-schema/deferred", "fts-finish-cjk-rebuild", "autocommit",
          "v2026.8.13:hermes_state_schema.py:809-1248"),
)


# Each span ends at the cited boundary. Local savepoints implement per-chat and per-batch writes.
GROUPS: dict[str, tuple[Group, ...]] = {
    **dict.fromkeys(EARLY_30[:2], _FLOOR_GROUPS),
    "0.21.3": (Group("state-file-mode/before", "state-file-mode/sidecars", "autocommit",
                     "v2026.9.14:hermes_state.py:218-274"),
               Group("state-declared-schema/base", "routing-heal-primary-key", "autocommit",
                     "v2026.9.14:hermes_state_schema.py:881-908"), *_FLOOR_GROUPS[1:]),
    **dict.fromkeys(FLOOR_TARGETS[1:], _FLOOR_GROUPS),
    "0.20.1": (
        Group(
            "state-journal-mode", "routing-heal-primary-key", "autocommit",
            "v2026.8.13:hermes_state_schema.py:785-797",
        ),
        Group(
            "state-usage-primary-key", "state-usage-primary-key", "autocommit",
            "v2026.8.13:hermes_state_schema.py:704-768",
            Settings(False, "v2026.8.13:hermes_state_schema.py:704"),
        ),
        Group("state-declared-schema/deferred", "fts-finish-cjk-rebuild", "autocommit",
              "v2026.8.13:hermes_state_schema.py:809-1248"),
    ),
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
            "autocommit",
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


# Copied from hermes-agent v0.23.2 hermes_state_schema.py:962-1032; changes: reuse unchanged groups.
GROUPS["0.23.2"] = (
    *GROUPS["0.23.1"][:5],
    Group(
        "sessions-reset-delegate-heal",
        "state-version-advance",
        "autocommit",
        "v0.23.2:hermes_state_schema.py:979-1032",
    ),
    *GROUPS["0.23.1"][6:],
)


# The three targets share the same state-open slot sequence; realignment owns its savepoint.
for _target in ("0.23.3", "0.23.4", "0.23.5"):
    GROUPS[_target] = GROUPS["0.23.2"]
# The three tags have identical schema-open bodies and use an autocommit writer.
for _target in ("0.22.6", "0.22.7", "0.23.0"):
    _schema = f"v{_target}:hermes_state_schema.py"
    GROUPS[_target] = (
        Group("state-file-mode/before", "state-declared-schema/columns", "autocommit", f"{_schema}:956-959"),
        Group("routing-heal-primary-key", "routing-heal-primary-key", "atomic", f"{_schema}:834-840,868"),
        Group(
            "state-usage-primary-key", "state-usage-primary-key", "atomic", f"{_schema}:834-840,903-936",
            Settings(False, f"{_schema}:903-936"),
        ),
        Group(
            "state-declared-schema/deferred",
            "state-version-advance",
            "autocommit",
            f"{_schema}:975-1018,1137",
        ),
        Group("state-title-unique/attempt", "state-title-unique/retry", "autocommit", f"{_schema}:1210-1243"),
        Group("fts-align-word-source", "fts-stamp-layout/initial", "autocommit", f"{_schema}:1020-1024"),
        Group(
            "state-file-generation", "fts-stamp-layout/reprobe", "autocommit",
            f"v{_target}:hermes_state.py:833-834; v{_target}:hermes_state_search.py:399-479",
        ),
    )


GROUPS["0.23.6"] = GROUPS["0.23.2"]
GROUPS["1.0.0"] = GROUPS["0.23.6"]
GROUPS["1.0.1"] = GROUPS["1.0.0"]
GROUPS["1.0.2"] = GROUPS["1.0.0"]
# These targets use the same schema-open body as 0.22.6, but the worker still claims 500-ID windows.
for _target in ("0.22.3", "0.22.4", "0.22.5"):
    GROUPS[_target] = (
        *GROUPS["0.22.6"][:-1],
        Group(
            "state-file-generation", "fts-stamp-layout/reprobe", "autocommit",
            f"v{_target}:hermes_state.py:724; v{_target}:hermes_state_search.py:305-377",
        ),
    )


GROUPS["0.22.1"] = (
    *GROUPS["0.22.3"][:3],
    Group("state-declared-schema/deferred", "state-version-advance", "autocommit",
          "v0.22.1:hermes_state_schema.py:958-999,1090-1111"),
    Group("state-title-unique/attempt", "state-title-unique/retry", "atomic",
          "v0.22.1:hermes_state_schema.py:1172-1215"),
    Group("fts-align-word-source", "fts-narrow-update-triggers", "autocommit",
          "v0.22.1:hermes_state_schema.py:1002-1006,1217-1282"),
    Group("state-file-generation", "fts-finish-cjk-rebuild", "autocommit",
          "v0.22.1:hermes_state.py:714; v0.22.1:hermes_state_search.py:305-377"),
)


GROUPS.update(dict.fromkeys(("0.21.6", "0.21.7", "0.22.0", "0.22.2"), GROUPS["0.22.1"]))


# Old title repair and retry are separate autocommitted statements; a failed retry does not undo the repair.
for _target, _tag in (("0.21.4", "v2026.9.21"), ("0.21.5", "v2026.9.24")):
    GROUPS[_target] = (
        *GROUPS["0.22.1"][:4],
        Group("state-title-unique/attempt", "state-title-unique/retry", "autocommit",
              f"{_tag}:hermes_state_schema.py:1136-1162"),
        *GROUPS["0.22.1"][5:],
    )


# Copied from hermes-agent v0.22.1 hermes_state_wal.py:157-167; changes: staged journal leaf only.
def _managed_journal_leaf(target: str, machine: Machine, raw: object) -> object:
    if (image := machine.managed_file("config.yaml")) is not None:
        with suppress(ValueError, OSError, YAMLError):
            database = config.load(target, image).get("database")
            if isinstance(database, dict) and "journal_mode" in database:
                return database["journal_mode"]
    return raw


# Original: a selected external config backend cannot resolve a journal-mode leaf offline.
def _offline_journal_config(home: HomeView) -> bool:
    if not home.is_file(".env"):
        return True
    try:
        value = envfile.parse(envfile.decode_input(home.read_bytes(".env"), repair=False)[0]).get(
            "HERMES_CONFIG_BACKEND"
        )
    except (OSError, ValueError):
        return False
    return value is None or value.strip().lower() in ("", "file")


# Copied from hermes-agent v0.23.1 hermes_state_wal.py:157-184,193-235,303-340; changes:
# overlay config and machine facts; Q04 preserves an existing rollback DB when policy is unknown.
# On 0.23.2 see hermes_state_wal.py:195-231,404-409 for the unconfigured network branch.
def _wal(ctx: StepContext, member: Member, machine: Machine, *, existing: bool) -> JournalPolicy:
    home = member.home
    read_failed = False
    try:
        data = config.load(ctx.target, home.read_bytes("config.yaml")) if home.is_file("config.yaml") else {}
    except ValueError, YAMLError, OSError:
        read_failed = True
        data = {}
    database = data.get("database")
    raw = database.get("journal_mode") if isinstance(database, dict) else None
    if ctx.target in {"0.21.4", "0.21.5"}:
        if not _offline_journal_config(home):
            return "unknown"
        raw = _managed_journal_leaf(ctx.target, machine, raw)
    if ctx.target in {"0.21.6", "0.21.7", "0.22.0", "0.22.2"}:
        if not _offline_journal_config(home):
            return "unknown"
        raw = _managed_journal_leaf(ctx.target, machine, raw)
    if ctx.target == "0.22.1":
        if not _offline_journal_config(home):
            return "unknown"
        raw = _managed_journal_leaf(ctx.target, machine, raw)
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
    if retains_cjk(ctx.target):
        return "wal"
    if ctx.target != "0.23.1" and mount in state_journal_mode.NETWORK_MOUNTS:
        return "wal" if read_failed or isinstance(raw, str) else "network"
    return "wal"


# Copied from hermes-agent v0.23.1 hermes_state_dbfile.py:648-652; changes: bounded signature-only read.
def _invalid(home: HomeView) -> bool:
    return home.store_exists("state.db") and not home.read_prefix("state.db", 100).startswith(
        b"SQLite format 3"
    )


# Original: reject a regular store with no read bits before trying its header or SQLite.
def _unreadable_store(home: HomeView) -> bool:
    info = home.info("state.db")
    return info is not None and info.kind == "file" and info.mode is not None and not info.mode & 0o444


_FAMILY = ("state.db", "state.db-wal", "state.db-shm")


# Copied from hermes-agent v0.23.2 hermes_state.py:291-315,834-842 (also v2026.9.14 hermes_state.py:
# 218-274, v1.0.2 persistence/sqlite/_holder.py:187-202,571-579: chmod 0600) and v2026.8.13
# hermes_state.py:1763-1805 (0.20.1-0.21.2: add u+rw when not readable and writable); changes: only
# the owned regular members without owner read, which the engine must read to stage or judge. The
# engine stages these chmods before the Q01 holds (Hold.repairs) and journals the live owner-read
# grant before the first read, so the open and its settlement run on the repaired family inside the
# pair; rollback restores the modes. Readable read-only members are a separate gap (S7R-07).
def _repairs(home: HomeView, *, target: str) -> dict[str, int]:
    repairs = {}
    for rel in _FAMILY:
        info = home.info(rel, follow_symlinks=False)
        if (info is not None and info.kind == "file" and info.mode is not None
                and info.owned_by_effective_user and not info.mode & 0o400):
            repairs[rel] = info.mode | 0o600 if target in (*FLOOR_TARGETS, *EARLY_30[:2]) else 0o600
    return repairs


_UNREADABLE_STATE = "Cannot establish a readable state.db schema; original family retained."


# Original: name a family member only when its stored mode establishes that it cannot be read here:
# owned without owner read (the repair did not take effect), or another owner's without group and
# other read. Otherwise the plain Q01 text (group membership and ACLs are not stored facts).
def _unreadable(home: HomeView) -> str:
    for rel in (*_FAMILY, "state.db-journal"):
        info = home.info(rel, follow_symlinks=False)
        if info is None or info.kind != "file" or info.mode is None or info.owned_by_effective_user is None:
            continue
        if info.owned_by_effective_user and not info.mode & 0o400:
            return (f"{_UNREADABLE_STATE} {rel} has no owner read (mode {info.mode:03o}); restore it"
                    f" (chmod u+rw {rel}) and rerun.")
        if not info.owned_by_effective_user and not info.mode & 0o044:
            return (f"{_UNREADABLE_STATE} {rel} belongs to another user and is not readable here"
                    f" (mode {info.mode:03o}); its owner must make it readable, then rerun.")
    return _UNREADABLE_STATE


def _unrecoverable(home: HomeView, *, checked_header: bool = False) -> str | None:
    if not home.exists("state.db"):
        return None
    try:
        if not home.store_exists("state.db"):
            return "state.db is not a regular store."
        if _unreadable_store(home):
            return _unreadable(home)
        if not checked_header and _invalid(home):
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
    except InvalidVersion as error:
        return f"{error} Nothing was changed."
    except PermissionError:
        return _unreadable(home)
    except OSError, UpgradeError:
        return _UNREADABLE_STATE
    return None


# The catalogue activates this notice only through the last target carrying native CJK (0.23.0).
_CJK_NOTICE = "state-fts-retired-tokenizer"


# Copied from hermes-agent v0.23.0 hermes_state_search.py:425-475; changes: inspect durable claim only.
def _pending_cjk(home: HomeView) -> bool:
    try:
        if not home.store_exists("state.db") or _invalid(home):
            return False
        return fts_finish_cjk_rebuild.claim_status(home.store_reader("state.db")) == "viable"
    except sqlite3.DatabaseError, OSError, UpgradeError:
        return False


def _save_round(db: sqlite3.Connection, state: PassState[Memory], stopped: bool) -> None:
    # The notice reader cannot tell a pre-existing stale marker from one this open wrote.
    if state.extra.native_detached and not present(db, "fts_cjk_rebuild_high_water"):
        _, _, _, _, kind, message = NOTICE_ROWS[_CJK_NOTICE]
        state.ctx.owe(kind, message)
    # The file is withheld whatever a slot caught: the release opens the store all the same.
    if state.extra.cache_leaf_withheld and not stopped:
        state.notice("state-schema-umask-cache", after_caught=True)


# Owner ruling S7R-01/S7R-03 = B: the bounded umask differences (Q09, Q08) each give one notice.
_STORE_MODE_NOTICE = "state-schema-umask-store-mode"


# Original: the release's own file creation keeps no owner read under this umask (Q09).
def _store_mode_differs(machine: Machine) -> bool:
    return machine.platform.posix_modes and not machine.created_mode(0o644) & 0o400


# Original: mkstemp's 0600 keeps no owner read under this umask, so no leaf is written (Q08).
def _cache_leaf_differs(machine: Machine) -> bool:
    return machine.platform.posix_modes and not _leaf_mode(machine) & 0o400


# Original: the umask keeps a leaf from the pair only where the release's suppressed mkstemp would
# write one: owner write and search on cache/ (existing, or as its own mkdir creates it under the
# umask), and its final os.replace onto schema_columns.json can succeed. An unwritable directory
# (0500), a new 000 directory (umask 0777), a cache path that is not a directory or a destination
# the rename cannot replace gets no leaf from the release either, so no notice (owner ruling
# S7R-03 = B).
def _cache_leaf_suppressed(home: HomeView, machine: Machine) -> bool:
    if not _cache_leaf_differs(machine):
        return False
    access, _, owned = _cache_directory(home, machine)
    return access is not None and access & 0o3 == 0o3 and _cache_leaf_replaceable(home, machine, owned)


# Copied from hermes-agent v0.23.2 hermes_state_schema.py:723-729; changes: no I/O. Whether the
# tagged os.replace(tmp, cache_path) can replace what is at the leaf, from stored facts: rename(2)
# of a file onto a directory fails (EISDIR) for every user, and in a sticky cache/ an unprivileged
# process may not replace another user's entry in a directory it does not own (EPERM). A symlink
# (whatever it points at) or any other entry is replaced itself, as is an absent leaf. The probe
# serves only the notice: the release treats the cache as best-effort (v0.23.2
# hermes_state_schema.py:691-700,723-730), so a leaf that cannot be inspected (EACCES, EIO, ...)
# leaves the destination unproven: no notice, and never a failure of the open (S7R-03a).
def _cache_leaf_replaceable(home: HomeView, machine: Machine, cache_owned: bool | None) -> bool:
    try:
        entry = home.info(CACHE, follow_symlinks=False)
    except OSError:
        return False
    if entry is None:
        return True
    if entry.kind == "dir":
        return False
    if machine.user_id == 0:
        return True
    cache = home.info("cache")
    sticky = cache is not None and cache.mode is not None and cache.mode & 0o1000
    return not (sticky and cache_owned is not True and entry.owned_by_effective_user is not True)


def _owe_notice(ctx: StepContext, notice: str) -> None:
    _, _, _, _, kind, message = NOTICE_ROWS[notice]
    ctx.owe(kind, message)


def _fresh_store_mode_notice(home: HomeView) -> bool:
    return _store_mode_differs(Machine.current()) and not home.exists("state.db")


# The cache notice has no predicate (PASSES.md §4 trigger save-result): only a committed open
# that suppresses the tagged leaf write gives it (_cache_leaf_suppressed, from the open itself),
# never a skipped rerun.
NOTICES = {
    _CJK_NOTICE: NoticePredicate(applies=_pending_cjk),
    _STORE_MODE_NOTICE: NoticePredicate(applies=_fresh_store_mode_notice),
}


# Whole-home preflight guards vary by target; link refusal entered in 0.23.2.
# Original: the early holder admitted only zeroed prefixes; from 0.21.2 it admits any invalid header.
def _quarantine_kind(target: str, header: bytes) -> str | None:
    if header.startswith(b"SQLite format 3"):
        return None
    if target not in (*FLOOR_TARGETS, "0.21.1"):
        return "notadb" if any(header) else "zeroed"
    if (header or target in ("0.21.0", "0.21.1")) and not any(header):
        return "zeroed"
    return None


# Original: retain headerless bytes the tagged pre-open predicate does not admit.
def _floor_hold(home: HomeView, *, target: str) -> str | None:
    if home.store_exists("state.db"):
        if _unreadable_store(home):
            return _unreadable(home)
        try:
            header = home.read_prefix("state.db", 100)
        except PermissionError:
            return _unreadable(home)
        except OSError:
            return _UNREADABLE_STATE  # a failed look: the hold's answer, never a rolled back pair
        if _quarantine_kind(target, header):
            return None
        if not header.startswith(b"SQLite format 3"):
            return "Cannot open headerless state.db; original family retained." if header else None
        return _unrecoverable(home, checked_header=True)
    return _unrecoverable(home)


# Original: the release checks the invalid header before its writable-file policy.
def _refuse_links(home: HomeView) -> str | None:
    try:
        return None if _unreadable_store(home) or _invalid(home) else state_file_mode.refuse_links(home)
    except OSError:
        return None  # The following Q01 readability hold owns this diagnostic.


# Original: a member the release repairs before opening is judged only after that repair. In a
# transaction the engine has staged it (Hold.repairs) and the view shows the repaired mode; without
# one (plan) the original cannot be read yet and the hold is not claimed.
def _repaired_first(check: Callable[[HomeView], str | None], target: str) -> Callable[[HomeView], str | None]:
    def applies(home: HomeView) -> str | None:
        # The engine's rule for a database behind a link comes before any read, repair or quarantine.
        if fault := home.linked_store_fault("state.db"):
            return f"state.db: {fault}."
        return None if _repairs(home, target=target) else check(home)

    return applies


def _holds(target: str, *checks: tuple[str, Callable[[HomeView], str | None]]) -> tuple[Hold, ...]:
    repairs = partial(_repairs, target=target)
    # The repairs belong to the store this pass opens: a state.db newer than the target is
    # skipped for level and keeps its mode (DESIGN.md:56-63).
    return tuple(Hold(hold_id, _repaired_first(check, target), repairs, datum="state.db")
                 for hold_id, check in checks)


_LATER = (
    "0.21.4", "0.21.5", "0.21.6", "0.21.7", "0.22.0", "0.22.1", "0.22.2", "0.22.3", "0.22.4", "0.22.5",
    "0.22.6", "0.22.7", "0.23.0", "0.23.1",
)
_LINKED = ("0.23.2", "0.23.3", "0.23.4", "0.23.5", "0.23.6", "1.0.0", "1.0.1")
HOLDS = {
    **{
        target: _holds(target, ("Q01", partial(_floor_hold, target=target)))
        for target in (*FLOOR_TARGETS, *EARLY_30)
    },
    **{target: _holds(target, ("Q01", _unrecoverable)) for target in _LATER},
    **{target: _holds(target, ("Q01-links", _refuse_links), ("Q01", _unrecoverable)) for target in _LINKED},
    # Copied from hermes-agent v1.0.2 persistence/sqlite/_holder.py:457-469; changes: admit no raw repair.
    # The tagged _handle_quarantine_if_invalid at 524-544 still uses the headerless backup path above.
    # A malformed catalog instead needs a backed-up repair and reopen the overlay cannot yet express.
    "1.0.2": _holds("1.0.2", ("Q01-links", _refuse_links), ("Q01", _unrecoverable)),
}


# Copied from hermes-agent v0.23.1 hermes_state_dbfile.py:696-730; changes: reserve the whole family.
def _quarantine(home: HomeView, machine: Machine, kind: str) -> str:
    stamp = machine.now().astimezone(machine.local_zone).strftime("%Y%m%d-%H%M%S")
    stem = f"state.db.{kind}-{stamp}-{machine.pid}"
    suffixes = ("", "-wal", "-shm")
    dest = stem + ".bak"
    n = 0
    reserved = (*suffixes, "-journal")
    while any(home.info(dest + suffix, follow_symlinks=False) is not None for suffix in reserved):
        n += 1
        dest = f"{stem}-{n}.bak"
    for suffix in suffixes:
        if home.exists("state.db" + suffix):
            home.move("state.db" + suffix, dest + suffix)
    return dest


# Original: the callers continue fresh only after the staged move succeeds.
def _quarantine_and_report(ctx: StepContext, home: HomeView, machine: Machine, kind: str) -> None:
    backup = _quarantine(home, machine, kind)
    ctx.owe("damaged", f"Q01: Replaced damaged state.db with a fresh session database; saved as {backup}.")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:688-699; changes: use overlay reads.
def _cached_tables(home: HomeView, target: str) -> dict[str, dict[str, str]] | None:
    with suppress(Exception):  # Derived cache I/O and decoding are best-effort.
        if home.is_file(CACHE):
            schema = state_declared_schema.SCHEMAS[target]
            return state_declared_schema.cached_tables(home.read_bytes(CACHE), schema)
    return None


# Original: what the tagged cache write (v0.23.0 hermes_state_schema.py:763-769) achieves here,
# decided from stored permission bits before any write: "write" (mkstemp can create the file),
# "mkdir" (only the directory the release's mkdir creates remains) or None (nothing is published).
# mkstemp needs write and search on the directory; its failure is suppressed by the release.
def _cache_outcome(home: HomeView, machine: Machine) -> tuple[str | None, int | None]:
    if not machine.platform.posix_modes:
        return "write", None
    if not _leaf_mode(machine) & 0o400:
        # mkstemp would leave a file its owner cannot read (umask with 0o400); the engine reads
        # every stage back before publishing it, so no such file is written (Q08).
        return None, None
    access, mode, owned = _cache_directory(home, machine)
    if access is None:
        return "write", None  # Not a usable directory: the existing best-effort path decides.
    if access & 0o3 != 0o3:
        # The engine moves a new directory into place (owner write) and lists it (owner read):
        # only such a directory is published; 000, 0400 and 0500 are not created (Q08).
        return ("mkdir" if mode is not None and access & 0o6 == 0o6 else None), mode
    if not access & 0o4 and (mode is not None or owned is not True):
        # Writable but unlistable: a NEW such directory (owner 0o300) is not created (Q08). In an
        # existing one the release writes the file (owner ruling S7R-04 = A); the engine syncs the
        # rename there under a journaled temporary owner-read grant, which needs the directory to
        # be the user's own. Another user's such directory is left as found (Q08).
        return None, mode
    return "write", mode


# Original: the release's access to cache/ for its mkstemp, from stored permission bits: (owner-class
# access bits, mode of the directory its own mkdir would create, owned by the effective user), or
# no access when the path is not a directory.
def _cache_directory(home: HomeView, machine: Machine) -> tuple[int | None, int | None, bool | None]:
    if home.info("cache", follow_symlinks=False) is None:
        mode = machine.created_mode(0o777)
        return mode >> 6 & 0o7, mode, True  # The release's own mkdir: owned by its process.
    info = home.info("cache")
    if info is None or info.kind != "dir" or info.mode is None:
        return None, None, None
    # Group membership is not a stored fact: a directory owned by someone else counts by
    # its "other" bits only, so an uncertain write is never attempted.
    owned = info.owned_by_effective_user
    return (info.mode & 0o7 if owned is False else info.mode >> 6 & 0o7), None, owned


# Copied from hermes-agent v0.23.0 hermes_state_schema.py:763-769; changes: no I/O. mkstemp creates
# 0600 under the process umask and the release never chmods it.
def _leaf_mode(machine: Machine) -> int:
    return machine.created_mode(0o600)


# Original: a failed write must not leave the original link tombstoned. Prepare the replacement of a
# link at a private overlay name first, just as the release writes a temporary sibling.
def _cache_stage(home: HomeView) -> str:
    entry = home.info(CACHE, follow_symlinks=False)
    if entry is None or entry.kind != "symlink":
        return CACHE
    suffix = 0
    while home.info(stage := f"{CACHE}.upgrade-{suffix}.json", follow_symlinks=False) is not None:
        suffix += 1
    return stage


# Copied from hermes-agent v0.23.0 hermes_state_schema.py:763-769; changes: staged leaf replacement,
# the outcome of the suppressed mkstemp decided from stored permission bits (_cache_outcome).
def _save_cache(home: HomeView, machine: Machine, image: Image) -> bool:
    outcome, mode = _cache_outcome(home, machine)
    if outcome != "write":
        if outcome == "mkdir" and mode is not None:
            home.mkdir("cache")
            home.chmod("cache", mode)
        return False
    leaf = _leaf_mode(machine) if machine.platform.posix_modes else image.mode
    stage = _cache_stage(home)
    try:
        undo = home.savepoint(stage)
    except OSError:
        return False
    try:
        home.write_bytes(stage, image.data)
        if leaf is not None:
            home.chmod(stage, leaf)
    except Exception:  # The tagged writer leaves the database open on cache faults.
        undo()
        return False
    if stage != CACHE:
        home.remove(CACHE)
        home.move(stage, CACHE)
    if mode is not None:
        with suppress(Exception):  # Derived cache I/O is best-effort.
            home.chmod("cache", mode)
    return True


# Keep ended best-effort work out of later settlement rounds of the same invocation.
def _open_attempt(_ctx: StepContext, _member: Member, _machine: Machine) -> OpenAttempt:
    return OpenAttempt()


# Later data is never touched: a newer derived cache is neither work nor a dependency.
def _cache_eligible(ctx: StepContext, home: HomeView) -> bool:
    return not ctx.evidence.later_than(home.id, CACHE, ctx.target)


def _writes(ctx: StepContext, member: Member) -> Iterator[Member]:
    if _cache_eligible(ctx, member.home) and _cached_tables(member.home, ctx.target) is None:
        # The directory the release's mkdir makes, the file, and the name a linked file is replaced through.
        yield Member(member.home, "cache")
        yield Member(member.home, CACHE)
        with suppress(OSError, ValueError):  # A leaf nobody can inspect is not replaced through a sibling.
            if (stage := _cache_stage(member.home)) != CACHE:
                yield Member(member.home, stage)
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
    if ctx.target in (*FLOOR_TARGETS, *EARLY_30, "0.21.4", "0.21.5"):
        return {"fts-finish-rebuild": messages}
    if retains_cjk(ctx.target):
        return {"messages-uid-backfill": messages, "fts-finish-rebuild": messages}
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
    if not write and _repairs(home, target=ctx.target):
        # Outside a transaction (plan) the release's owner-read repair is not applied yet, so the
        # store cannot be read; the pair repairs it at least (in a transaction the view shows the
        # staged repair and this branch is not taken).
        with closing(sqlite3.connect(":memory:")) as empty:
            yield empty, Memory(None, cache_miss=True)
        return
    if ctx.target in (*FLOOR_TARGETS, *EARLY_30):
        with _floor_work(ctx, member, write, machine) as work:
            yield work
        return
    exists = home.store_exists(key)
    # A failed look is the Q01 hold's answer, which keeps state.db from every pass. One that fails only
    # here ends the pair: later passes would otherwise write a database this release did not open.
    header = home.read_prefix(key, 100) if exists else b""
    kind = _quarantine_kind(ctx.target, header) if exists else None
    if (
        kind is None
        and not retains_cjk(ctx.target)
        and ctx.target != "0.23.1"
        and (refusal := state_file_mode.refuse_links(home))
    ):
        # Fail closed even when a caller bypasses the migration's read-only hold.
        raise UpgradeError(refusal)
    if kind:
        if write:
            _quarantine_and_report(ctx, home, machine, kind)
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
        # Beside an absent or empty main SQLite unlinks a nonempty -wal unread: nothing to tighten.
        unlinked = home.store_remnants(key)
        for suffix, info in zip(("-wal", "-shm"), family[1:], strict=True):
            if info and info.kind == "file" and info.mode != 0o600 and suffix not in unlinked:
                home.chmod(key + suffix, 0o600)  # first, as the release: it also admits the copy
                home.writable(key + suffix)
    db = home.store(key) if write else home.store_reader(key)
    cache_eligible = _cache_eligible(ctx, home)
    tables = _cached_tables(home, ctx.target) if cache_eligible else None
    withheld = write and cache_eligible and tables is None and _cache_leaf_suppressed(home, machine)
    memory = Memory(
        version(db),
        cache_miss=tables is None and cache_eligible and _cache_outcome(home, machine)[0] is not None,
        schema_sql=state_declared_schema.SCHEMAS[ctx.target],
        fts5=machine.fts5,
        trigram=machine.trigram,
        enable_wal=wal,
        journal_policy=policy,
        needs_mode=private,
        schema_cache=tables,
        save_schema_cache=partial(_save_cache, home, machine) if write and cache_eligible else None,
        uncertain_workers=partial(uncertain_workers, ctx),
        cache_leaf_withheld=withheld,
    )
    yield db, memory


# Copied from hermes-agent v2026.8.13 hermes_state.py:2983-3003; changes: no I/O. The holder lets
# sqlite3.connect create the main (SQLite's default 0644 under the umask) and never chmods it.
# Declared deviation (Q09): the engine reads every stage back while settling, verifying and
# fingerprinting it, so a creation mode without owner read (umask with 0o400) gains owner read.
def _fresh_floor_mode(machine: Machine) -> int:
    return machine.created_mode(0o644) | 0o400


# Copied from hermes-agent v2026.8.13 hermes_state.py:2988-3001; changes: staged SQLite connection.
@contextmanager
def _floor_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine,
) -> Iterator[tuple[sqlite3.Connection, Memory]]:
    home, key = member.home, member.key
    exists = home.store_exists(key)
    # A failed look is the Q01 hold's answer, which keeps state.db from every pass. One that fails only
    # here ends the pair: later passes would otherwise write a database this release did not open.
    header = home.read_prefix(key, 100) if exists else b""
    if exists and (kind := _quarantine_kind(ctx.target, header)):
        if write:
            _quarantine_and_report(ctx, home, machine, kind)
        exists = False
        header = b""
    if not exists and not write:
        with closing(sqlite3.connect(":memory:")) as empty:
            yield empty, Memory(None, cache_miss=True)
        return
    data = {}
    with suppress(ValueError, OSError, YAMLError):
        if home.is_file("config.yaml"):
            data = config.load(ctx.target, home.read_bytes("config.yaml"))
    database = data.get("database")
    raw = database.get("journal_mode") if isinstance(database, dict) else None
    policy: JournalPolicy = "wal"
    if isinstance(raw, str) and raw.strip().lower() == "delete":
        policy = "delete"
    elif not safe(machine.sqlite_version):
        policy = "vulnerable"
    elif ctx.target == "0.21.3" and machine.mount_type(home.location(key)) in {
        "virtiofs", "fuse.virtiofs", "9p", "9p2000", "9p2000.l", "9p2000.u",
    }:
        policy = "cross-vm"
    private = False
    if ctx.target == "0.21.3" and machine.platform.posix_modes:
        private = not exists
        for suffix in (s for s in ("", "-wal", "-shm") if s not in home.store_remnants(key)):
            path = key + suffix
            info = home.info(path, follow_symlinks=False)
            if info and info.kind == "file" and info.mode != 0o600:
                if suffix and write:
                    home.chmod(path, 0o600)  # first, as the release: it also admits the copy
                    home.writable(path)
                private = True
    db = home.store(key) if write else home.store_reader(key)
    eligible = _cache_eligible(ctx, home)
    tables = _cached_tables(home, ctx.target) if eligible else None
    withheld = write and eligible and tables is None and _cache_leaf_suppressed(home, machine)
    if write and not exists and machine.platform.posix_modes:
        home.chmod(key, _fresh_floor_mode(machine))
        if ctx.target != "0.21.3" and _store_mode_differs(machine):
            _owe_notice(ctx, _STORE_MODE_NOTICE)
    save_cache = partial(_save_cache, home, machine) if write and eligible else None
    main = home.info(key, follow_symlinks=False) if private else None
    yield db, Memory(
        version(db),
        cache_miss=eligible and tables is None and _cache_outcome(home, machine)[0] is not None,
        fts5=machine.fts5,
        trigram=machine.trigram,
        enable_wal=policy == "wal" and header[18:20] != b"\x02\x02", journal_policy=policy,
        needs_mode=main is not None and main.kind == "file",
        schema_cache=tables,
        save_schema_cache=save_cache,
        cache_leaf_withheld=withheld,
    )


# Forward targets admit their current stamp for declaration repairs but never reopen a closed rung.
_FORWARD_STAMPS = {"0.23.6": 34, "1.0.0": 35, "1.0.1": 35, "1.0.2": 35}
_EARLY_STAMPS = dict.fromkeys(EARLY_30, 30) | dict.fromkeys(FLOOR_TARGETS[1:], 26) | {"0.20.1": 25}


def _admit(db: sqlite3.Connection, state: PassState[Memory]) -> bool:
    stamp = state.extra.original_version
    if state.target in _EARLY_STAMPS:
        return stamp is None or 25 <= stamp <= _EARLY_STAMPS[state.target]
    return stamp is None or 25 <= stamp <= _FORWARD_STAMPS.get(state.target, 33)


BINDING = Binding(
    open_work,
    settings={
        "0.21.1": Settings(True, "v2026.9.7:hermes_state.py:601"),
        "0.21.2": Settings(True, "v2026.9.11:hermes_state.py:627"),
        "0.21.3": Settings(True, "v2026.9.14:hermes_state.py:694"),
        "0.20.2": Settings(True, "v2026.8.16:hermes_state.py:3398"),
        **dict.fromkeys(("0.20.3", "0.20.4", "0.20.5"), Settings(True, "v2026.8.16.2:hermes_state.py:3430")),
        "0.20.6": Settings(True, "v2026.8.27:hermes_state.py:4375"),
        "0.21.0": Settings(True, "v2026.8.31:hermes_state.py:5020"),
        "0.20.1": Settings(True, "v2026.8.13:hermes_state.py:2998-3001"),
        "0.21.4": Settings(True, "v2026.9.21:hermes_state.py:762"),
        "0.21.5": Settings(True, "v2026.9.24:hermes_state.py:774"),
        **dict.fromkeys(("0.21.6", "0.21.7"), Settings(True, "v0.21.6:hermes_state.py:807")),
        **dict.fromkeys(("0.22.0", "0.22.2"), Settings(True, "v0.22.2:hermes_state.py:806")),
        "0.22.1": Settings(True, "v0.22.1:hermes_state.py:806"),
        "0.23.1": Settings(True, "v0.23.1:hermes_state.py:814-816"),
        "1.0.1": Settings(True, "v1.0.1:persistence/sqlite/_holder.py:563-565"),
        "1.0.2": Settings(True, "v1.0.2:persistence/sqlite/_holder.py:563-565"),
        "1.0.0": Settings(True, "v1.0.0:persistence/sqlite/_holder.py:560-562"),
        "0.23.6": Settings(True, "v0.23.3:persistence/sqlite/_holder.py:541-543"),
        "0.23.2": Settings(True, "v0.23.2:hermes_state.py:826-828"),
        **dict.fromkeys(
            ("0.23.3", "0.23.4", "0.23.5"), Settings(True, "v0.23.3:persistence/sqlite/_holder.py:541-543")
        ),
        **dict.fromkeys(("0.22.3", "0.22.4", "0.22.5"), Settings(True, "v0.22.3:hermes_state.py:816")),
        "0.22.6": Settings(True, "v0.22.6:hermes_state.py:818"),
        "0.22.7": Settings(True, "v0.22.7:hermes_state.py:818"),
        "0.23.0": Settings(True, "v0.23.0:hermes_state.py:818"),
    },
    admit=_admit,
    writes=_writes,
    invocation=_open_attempt,
    save=_save_round,
    result_notice_ids=("state-schema-umask-cache",),
    groups=GROUPS,
    weights=_weights,
)
