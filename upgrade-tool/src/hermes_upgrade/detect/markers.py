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
from hermes_upgrade.detect.stores import AUTHORITY, CORE, LADDERS, POLICY, TRANSCRIPT, AmbiguousStamp, Schema
from hermes_upgrade.engine.api import HomeView, Marker
from hermes_upgrade.engine.home import View, reader

_BAD = (OSError, sqlite3.Error, ValueError, TypeError, RecursionError, OverflowError, yaml.YAMLError)
_SQL_TARGETS = set(CORE) | set(AUTHORITY) | set(POLICY) | set(TRANSCRIPT) | {"0.21.4"}
for _ladder in LADDERS.values():
    _SQL_TARGETS.update(_ladder)


class Scan(View):
    """Never pass an in-home probe directory to SQLite, even on a hot WAL."""

    @cached_property
    def inventory(self) -> dict[str, s.Shape]:
        return _inventory(self)


def _store(home: HomeView, path: str, kind: str) -> dict[str, s.Shape]:
    def inspect(db: sqlite3.Connection) -> dict[str, s.Shape]:
        schema = Schema(db)
        hosted = kind in (s.STATE, s.SHARED)
        try:
            shape = schema.main(kind) if hosted else schema.ordinary(kind)
        except AmbiguousStamp:
            shape = s.Shape(status="ambiguous-stamp")
        rows = dict(schema.hosted(path)) if hosted else {}
        if any(row.status == "ambiguous-stamp" for row in rows.values()):
            shape = s.Shape(status="ambiguous-stamp")
        elif shape.status != "ambiguous-stamp" and any(row.status == "newer" for row in rows.values()):
            shape = s.Shape(status="newer")
        return {path: replace(shape, unrecognised_objects=unrecognised(kind, schema.sql)), **rows}

    # Ordinary engine views recover inside .upgrade. During detection redirect
    # only hot originals to a disposable private sibling, never an overlay.
    if isinstance(home, View) and home.overlay is None:
        main = home.home.resolve(path)
        if any(f.exists() and f.stat().st_size for f in (Path(f"{main}-wal"), Path(f"{main}-journal"))):
            # Resolve against the installation, not the physical profile:
            # a profile may itself be a symlink to another directory.
            root = home.work.parent if home.work.name == ".upgrade" else home.work
            if root.parent == root:
                raise ValueError("no external probe location")
            with TemporaryDirectory(dir=root.parent) as tmp, closing(reader(main, Path(tmp))) as db:
                return inspect(db)
    return inspect(home.store_reader(path))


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
    if home.is_root:
        yield s.SHARED, s.SHARED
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
