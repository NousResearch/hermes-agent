"""One read-only inventory per home, shared by all migration predicates."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, suppress
from dataclasses import replace
from functools import cached_property, partial
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import yaml

from hermes_upgrade.detect import shapes as s
from hermes_upgrade.detect.catalog import unrecognised
from hermes_upgrade.detect.files import file_shape, files
from hermes_upgrade.detect.stores import (
    AUTHORITY,
    CORE,
    LADDERS,
    POLICY,
    TRANSCRIPT,
    AmbiguousStamp,
    BadStamp,
    Schema,
)
from hermes_upgrade.engine.api import HomeView, Marker, StoreFamilyError
from hermes_upgrade.engine.home import SIDECARS, View, family_members, reader, regular_member

# StoreFamilyError: a family member the engine refuses to read (for example a sidecar link out of the home).
_BAD = (OSError, sqlite3.Error, ValueError, TypeError, RecursionError, OverflowError, yaml.YAMLError,
        StoreFamilyError)
_SQL_TARGETS = set(CORE) | set(AUTHORITY) | set(POLICY) | set(TRANSCRIPT) | {"0.21.4"}
for _ladder in LADDERS.values():
    _SQL_TARGETS.update(_ladder)


class Scan(View):
    """Never pass an in-home probe directory to SQLite, even on a hot WAL."""

    @cached_property
    def inventory(self) -> dict[str, s.Shape]:
        return _inventory(self)


def _store(home: HomeView, path: str, kind: str) -> dict[str, s.Shape]:
    """Date a store without treating foreign objects as release witnesses."""
    def inspect(db: sqlite3.Connection) -> dict[str, s.Shape]:
        schema = Schema(db)
        hosted = kind in (s.STATE, s.SHARED)
        try:
            shape = schema.main(kind) if hosted else schema.ordinary(kind)
        except AmbiguousStamp:
            shape = s.Shape(status="ambiguous-stamp")
        except BadStamp:
            shape = s.Shape()
        extras = unrecognised(kind, schema.sql)
        rows = {}
        if kind == s.STATE:
            rows.update(schema.ancillary_stamps(path))
        if hosted:
            # Keep rows already established if a later independent hosted probe fails.
            with suppress(*_BAD):
                rows.update(schema.hosted(path, check_missing=bool(extras)))
        if shape.status not in ('older', 'newer', 'ambiguous-stamp'):
            statuses = {row.status for row in rows.values()}
            if 'newer' in statuses:
                shape = s.Shape(status='newer')
            elif 'ambiguous-stamp' in statuses:
                shape = s.Shape(status='ambiguous-stamp')
        # A feature-only state file has no core session stamp.
        requires_stamp = kind in (s.METRICS, s.VERIFY) or (
            kind == s.STATE and (schema.has('sessions messages') or 'schema_version' in schema.sql)
        )
        if extras and requires_stamp and shape.status not in ('older', 'newer', 'ambiguous-stamp'):
            with suppress(*_BAD):
                stamp = schema.main_stamp(kind)
                if stamp is None:
                    shape = s.Shape(status='unrecognised')
                elif (level := schema.stamp_level(kind, stamp)) and not shape.proves(level):
                    shape = s.dated(level, (*shape.milestones, level))
        for key, row in rows.items():
            if row.status == 'unrecognised':
                rows[key] = replace(row, unrecognised_objects=extras)
        return {path: replace(shape, unrecognised_objects=extras), **rows}

    if kind == s.BOARD:
        _board_entries(home, path)
    # Ordinary engine views recover inside .upgrade. During detection redirect
    # only hot originals to a disposable private sibling, never an overlay.
    if isinstance(home, View) and home.overlay is None:
        # Fence the whole family before choosing the probe path: a refused link or member raises
        # here, and no size probe follows a member link.
        home.admit_store(path)
        main = home.home.resolve(path)
        if regular_member(main, path) is None:
            raise FileNotFoundError(path)
        family = family_members(main, path)
        if any(member.stat().st_size for suffix, member in family.items() if suffix != "-shm"):
            # Resolve against the installation, not the physical profile:
            # a profile may itself be a symlink to another directory.
            root = home.work.parent if home.work.name == ".upgrade" else home.work
            if root.parent == root:
                raise ValueError("no external probe location")
            with (TemporaryDirectory(dir=root.parent) as tmp,
                  closing(reader(main, Path(tmp), label=path, members=family)) as db):
                return inspect(db)
    return inspect(home.store_reader(path))


def _board_entries(home: HomeView, path: str) -> None:
    """Board evidence admits only regular members: no leaf link, even inside the home.

    docs/catalogue/kanban.md §1: before any board reader opens a family, each present
    main, -wal, -shm and -journal entry is a regular file and no component resolves outside.
    """
    if isinstance(home, View):
        home._store_path(path, fenced=True)  # components of the main stay in scope
    for suffix in ("", *SIDECARS):
        entry = home.info(path + suffix, follow_symlinks=False)
        if entry is not None and entry.kind != "file":
            raise StoreFamilyError(path + suffix, "out-of-scope")


def _stores(home: HomeView, custom: str | None) -> Iterator[tuple[str, str]]:
    yield s.STATE, s.STATE
    for path in LADDERS:
        if path != s.BOARD:
            yield path, path
    if custom:
        name = custom.removeprefix("$HERMES_HOME/").removeprefix("${HERMES_HOME}/")
        p = PurePosixPath(name)
        if p.is_absolute() and p.is_relative_to(home.location()):
            p = p.relative_to(home.location())
        if not p.is_absolute() and ".." not in p.parts and str(p) not in LADDERS and str(p) != s.STATE:
            yield str(p), s.MEMORY
    yield s.SHARED, s.SHARED
    if home.is_root:
        yield s.BOARD, s.BOARD
        with suppress(*_BAD):
            for path in home.glob("kanban/boards/*/kanban.db"):
                if path != "kanban/boards/default/kanban.db":
                    yield path, s.BOARD


def _inventory(home: HomeView) -> dict[str, s.Shape]:
    result = {}
    custom = None
    for path in (s.CONFIG, s.CACHE, *files(home)):
        try:
            if not home.exists(path):
                continue
            if not home.is_file(path):
                result[path] = s.Shape()
            elif path == s.CONFIG:
                result[path], custom = s.config(home.read_text(path))
            elif path == s.CACHE:
                result[path] = s.cache(home.read_text(path))
            else:
                result[path] = file_shape(home, path)
        except _BAD:
            result[path] = s.Shape()
    for path, kind in _stores(home, custom):
        try:
            if not home.exists(path):
                continue
            if not home.is_file(path):
                result[path] = s.Shape()
            else:
                result.update(_store(home, path, kind))
        except _BAD:
            result[path] = s.Shape()
    return result


def _present(path: str, target: str, home: HomeView) -> bool:
    if isinstance(home, Scan):
        return home.inventory.get(path, s.Shape()).proves(target)
    try:
        if not home.is_file(path):
            return False
        text = home.read_text(path)
        return (s.config(text)[0] if path == s.CONFIG else s.cache(text)).proves(target)
    except _BAD:
        return False


def _members(target: str, home: HomeView) -> Iterator[str]:
    # Membership is independent: a board, dormant execution ledger or room
    # without this shape is never included on the strength of another one.
    inventory = home.inventory if isinstance(home, Scan) else _inventory(home)
    for path, shape in inventory.items():
        if path not in (s.CONFIG, s.CACHE) and target in shape.milestones and shape.proves(target):
            yield path


def markers(target: str) -> tuple[Marker, ...]:
    result = []
    if target in s.STAMPS:
        result.append(
            Marker(
                "config",
                f"Config rung {s.STAMPS[target]} and compatible structure",
                "each-home",
                partial(_present, s.CONFIG, target),
                s.CONFIG,
            )
        )
    if target in s.HASHES:
        result.append(
            Marker(
                "columns",
                f"Schema cache from {target} or later",
                "each-home",
                partial(_present, s.CACHE, target),
                s.CACHE,
            )
        )
    if target in _SQL_TARGETS or target in {"0.20.4", "0.21.3", "0.22.5", "0.23.4", "1.0.1"}:
        result.append(
            Marker(
                "members",
                f"Store, projection and optional file shapes introduced in {target}",
                "each-home",
                members=partial(_members, target),
            )
        )
    return tuple(result)
