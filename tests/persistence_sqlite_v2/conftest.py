"""Shared plumbing of the sqlite-v2 provider tests: the statement-registration audit and the stub gate.

Registration audit: every statement a module of ``persistence.sqlite_v2`` executes through the holder's
``TrackedConnection`` (``statement_counting``, installed here for the whole test process) must be declared with
``sql_registry.declare``. A statement observer, registered for the whole test process, finds the frame that issued each
counted statement (the first frame outside ``_holder`` and ``statement_counting``); when that frame
belongs to the provider package (``migrate`` excepted, it reads the legacy schema) and the statement text is not
registered, the statement is recorded, and the autouse ``_sql_registration_audit`` fixture fails the test that ran it.
Statements a test issues itself (seeding, raw probes) come from test frames and are not repository SQL.

Stub gate: a domain case runs only once the provider modules it exercises are implemented; ``require_implemented``
skips it, naming the modules, while any of them still carries ``__stub__ = True``.

Store fixtures: ``store``, and the ``v2``/``legacy`` pair; a module that needs a differently opened store defines its own.
"""

from __future__ import annotations

import importlib
import re
import sys
import threading
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest

import persistence_assembly
# the package import declares every module's statements
from persistence.sqlite_v2 import _holder, _registry, sql_registry
from persistence.sqlite_v2._backend import SQLiteV2Backend
from tests.persistence_sqlite_v2 import statement_counting

PACKAGE = "persistence.sqlite_v2"
_HOLDER_MODULE = f"{PACKAGE}._holder"
_EXEMPT_PREFIX = f"{PACKAGE}.migrate"
_COUNTING_MODULES = frozenset({_HOLDER_MODULE, statement_counting.__name__})


#: The provider's connection layouts: the main file and the files attached to it, by schema name.
LAYOUTS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("state.db", (("pj", "projections.db"), ("pl", "payloads.db"))),
    ("projections.db", (("st", "state.db"), ("pl", "payloads.db"))),
    ("payloads.db", (("st", "state.db"), ("pj", "projections.db"))),
)

_LITERAL_OR_COMMENT = re.compile(r"'(?:[^']|'')*'|--[^\n]*|/\*.*?(?:\*/|$)", re.DOTALL)


def without_comments(sql: str) -> str:
    """``sql`` with each comment replaced by a space (as SQLite reads it); string literals are kept."""
    return _LITERAL_OR_COMMENT.sub(lambda m: m.group(0) if m.group(0).startswith("'") else " ", sql)


def without_literals(sql: str) -> str:
    """``sql`` with string literals blanked to ``''`` and comments to a space, so text inside either is not read as
    SQL."""
    return _LITERAL_OR_COMMENT.sub(lambda m: "''" if m.group(0).startswith("'") else " ", sql)


def null_params(sql: str) -> Any:
    """NULL for every parameter of ``sql``: named (``:name``, ``@name``, ``$name``) or positional (``?``, ``?NNN``)."""
    named = re.findall(r"(?<![:\w])[:@$]([A-Za-z_]\w*)", without_literals(sql))
    if named:
        return {name: None for name in named}
    largest = 0                                  # a bare ? takes one past the largest index assigned before it
    for number in re.findall(r"\?(\d*)", without_literals(sql)):
        largest = max(largest, int(number)) if number else largest + 1
    return (None,) * largest


@dataclass(frozen=True)
class UnregisteredStatement:
    """One executed repository statement the registry does not hold: the issuing module and line, and its text."""

    module: str
    line: int
    sql: str

    def __str__(self) -> str:
        return f"{self.module}:{self.line}: {self.sql[:200]!r}"


_lock = threading.Lock()
_unregistered: list[UnregisteredStatement] = []


def issuing_frame(start: Any) -> Optional[Any]:
    """The first frame from ``start`` outward that is not the holder's or the counting factory's own code: the code
    that ran the statement."""
    frame = start
    while frame is not None and frame.f_globals.get("__name__") in _COUNTING_MODULES:
        frame = frame.f_back
    return frame


def is_provider_module(name: Optional[str]) -> bool:
    """Whether ``name`` is a module of the provider package whose statements the audit holds to the registry."""
    return bool(name) and (name == PACKAGE or name.startswith(PACKAGE + ".")) and not (
        name == _EXEMPT_PREFIX or name.startswith(_EXEMPT_PREFIX + "."))


def _audit(_holder_obj: Any, sql: str, _many: bool) -> None:
    frame = issuing_frame(sys._getframe(1))
    if frame is None:
        return
    module = frame.f_globals.get("__name__")
    if module is None or not is_provider_module(module) or sql_registry.is_registered(sql):
        return
    with _lock:
        _unregistered.append(UnregisteredStatement(module, frame.f_lineno, sql.strip()))


statement_counting.install()
statement_counting.add_statement_observer(_audit)


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark every test of this directory ``requires_wal``: where SQLite has the WAL-reset bug a sqlite-v2 store refuses
    to open, and the root conftest skips the marked tests with that reason."""
    for item in items:
        if Path(__file__).parent in item.path.parents:
            item.add_marker(pytest.mark.requires_wal)


def drain_unregistered() -> list[UnregisteredStatement]:
    """The unregistered repository statements recorded since the last drain (the audit's own test reads them)."""
    with _lock:
        found = list(_unregistered)
        _unregistered.clear()
    return found


@pytest.fixture(autouse=True)
def _sql_registration_audit():
    drain_unregistered()
    yield
    found = drain_unregistered()
    if found:
        pytest.fail("repository SQL executed without sql_registry.declare:\n  "
                    + "\n  ".join(str(entry) for entry in found), pytrace=False)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Any]:
    """A sqlite-v2 store handle over a fresh profile home, opened."""
    home = tmp_path / "home"
    home.mkdir()
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    handle = backend.open(scope)
    handle.ready()
    try:
        yield handle
    finally:
        backend.close()
        _registry.close_all()


@pytest.fixture
def v2(tmp_path: Path) -> Iterator[Any]:
    """A sqlite-v2 store handle in its own home, so a case can hold it beside ``legacy``."""
    home = tmp_path / "v2"
    home.mkdir()
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    handle = backend.open(scope)
    handle.ready()
    try:
        yield handle
    finally:
        backend.close()


@pytest.fixture
def legacy(tmp_path: Path) -> Iterator[Any]:
    """A handle over a fresh profile home on the default provider."""
    home = tmp_path / "legacy"
    home.mkdir()
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as handle:
        yield handle


def provider_module(name: str, source: str) -> types.ModuleType:
    """A synthetic module named ``name`` (in the provider package) running ``source``: its frames read as repository
    code's, so a test can drive the audit and the budget trace the way an implementation would."""
    module = types.ModuleType(name)
    exec(compile(source, f"<{name}>", "exec"), module.__dict__)
    return module


def stubbed(*modules: str) -> tuple[str, ...]:
    """The modules of ``modules`` (names relative to the provider package) that still carry ``__stub__ = True``."""
    out = []
    for name in modules:
        module = importlib.import_module(f"{PACKAGE}.{name}")
        if getattr(module, "__stub__", False):
            out.append(name)
    return tuple(out)


def require_implemented(*modules: str) -> None:
    """Skip the calling case while any of ``modules`` (relative to the provider package) is still a stub."""
    pending = stubbed(*modules)
    if pending:
        pytest.skip("sqlite-v2 stub module(s) not implemented yet: " + ", ".join(pending))
