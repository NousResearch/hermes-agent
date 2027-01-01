#!/usr/bin/env python3
"""Fail when code outside the storage layer imports the SQLite backend.

Callers reach storage through the contracts in ``persistence/`` and the doors in
``persistence_assembly.py`` (``open_persistence``, ``open_persistence_reader``,
``open_store_admin``). Only those two places name ``persistence.sqlite``; tests may reach
into the backend they test.

Flags, in every Python file outside ``persistence/``, ``persistence_assembly.py`` and any
``tests`` directory: ``import persistence.sqlite...``, ``from persistence.sqlite... import``,
``from persistence import sqlite`` (alone or among other names, in any layout) and
``importlib.import_module("persistence.sqlite...")`` (or ``__import__``) with a literal name.
A name built at run time is not caught.

``_ALLOWED`` maps a file to the reason it may import the backend. An entry whose file is gone
is reported so it can be dropped.

Inside the backend (``persistence/sqlite/``) a store reads only beside its own profile folder, so
the guard also flags each import or attribute read of a process or task home reader
(``_HOME_READERS``) that ``_HOME_READS`` does not list for that file with its reason, and every
import of the ``hermes_state`` stand-in. A listed read no longer present is reported so its entry
can be dropped.

The same files may not reach state.db around the contracts either (``state_db_access_lines``): a
function fails when it opens a SQLite connection and names state.db, when it runs SQL on a state.db
table on a connection not known to target another database, or when it reads ``sqlite_master`` in a
file that names state.db. A function whose every connection names another database passes; a
connection whose target the function does not name counts as state.db.
The table names come from the ``CREATE`` statements in ``persistence/sqlite/`` plus
``_RUNTIME_TABLES``, with the standard library only. Eval and rig harnesses (``_HARNESS_DIRS``) are
not checked. ``state_db_access_allowlist.tsv`` lists the files that keep such access for now, one
``path<TAB>reason`` line each; a listed file that no longer offends fails the full run. The advisory
code-health rule HX015 (``scripts/code_health/py_rules_sqlite.py``) judges ``sqlite3.connect``
targets separately, for whether the connection is tracked.

Run: python scripts/ci/check_backend_imports.py [--root DIR]
Exit 1 on any violation, 0 when clean.
"""

from __future__ import annotations

import argparse
import ast
import functools
import os
import re
from collections.abc import Iterable
from pathlib import Path

_BACKEND = "persistence.sqlite"
_OWNERS = ("persistence/", "persistence_assembly.py")
_SKIP_DIRS = {".git", ".venv", "venv", ".hermes-runtime", "node_modules", "__pycache__", "tests"}
_ALLOWED: dict[str, str] = {
    "hermes_state_loop_guard.py": "the debug loop guard wraps the backend holder's two choke points",
}
_BACKEND_DIR = "persistence/sqlite"
_HOME_READERS = frozenset({
    "get_hermes_home", "get_hermes_home_override", "get_process_hermes_home", "profile_cli_selector",
    "display_hermes_home", "get_default_hermes_root", "load_config_readonly",
})
_HOME_READS: dict[tuple[str, str], str] = {
    ("persistence/sqlite/conversation/_store/sessions.py", "get_default_hermes_root"):
        "the owner name the store stamps: default for the install root, the profile name under <root>/profiles",
    ("persistence/sqlite/admin/_reconcile.py", "get_default_hermes_root"):
        "the repair command the reconciler prints targets the install the operator's shell resolves",
    ("persistence/sqlite/_state/holders.py", "profile_cli_selector"):
        "the held-store refusal's -p guidance names the process's active profile",
    ("persistence/sqlite/_state/repair.py", "profile_cli_selector"):
        "the exhausted-repair error's -p guidance names the process's active profile",
    ("persistence/sqlite/_state/repair.py", "get_hermes_home"): "the writability preflight checks the process home",
    ("persistence/sqlite/_backend.py", "get_hermes_home"):
        "a store's open binds its own profile folder as the home only when it differs from the current one",
}


def _names_backend(name: str | None) -> bool:
    return bool(name) and (name == _BACKEND or name.startswith(_BACKEND + "."))


def backend_import_lines(source: str, *, tree: ast.Module | None = None) -> list[int]:
    """Line numbers of the backend imports in ``source``."""
    if tree is None:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(_names_backend(alias.name) for alias in node.names):
                lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if _names_backend(node.module) or (
                    node.module == "persistence" and any(alias.name == "sqlite" for alias in node.names)):
                lines.append(node.lineno)
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            first = node.args[0]
            if (called in ("import_module", "__import__") and isinstance(first, ast.Constant)
                    and isinstance(first.value, str) and _names_backend(first.value)):
                lines.append(node.lineno)
    return sorted(set(lines))


def _scan_backend_import_file(
    rel: str, path: Path, *, read_text=None, parse_ast=None
) -> list[tuple[str, int]]:
    try:
        source = read_text(path) if read_text is not None else path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return []
    if source is None or "sqlite" not in source:
        return []
    tree = parse_ast(path) if parse_ast is not None else None
    return [(rel, line) for line in backend_import_lines(source, tree=tree)]


def find_backend_imports(
    root: Path, *, paths: Iterable[str] | None = None, read_text=None, parse_ast=None
) -> list[tuple[str, int]]:
    """``(path, line)`` of every backend import outside the storage layer, allowed files excepted."""
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"repository root is not a directory: {root}")
    offenders = []
    if paths is not None:
        for raw in sorted({p.replace("\\", "/") for p in paths}):
            if not raw.endswith(".py") or raw.startswith(_OWNERS) or raw in _ALLOWED:
                continue
            if _SKIP_DIRS.intersection(Path(raw).parts[:-1]):
                continue
            path = root / raw
            if path.is_file():
                offenders.extend(_scan_backend_import_file(raw, path, read_text=read_text, parse_ast=parse_ast))
        return offenders
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if name not in _SKIP_DIRS)
        for name in sorted(filenames):
            if not name.endswith(".py"):
                continue
            path = Path(directory) / name
            rel = path.relative_to(root).as_posix()
            if rel.startswith(_OWNERS) or rel in _ALLOWED:
                continue
            offenders.extend(_scan_backend_import_file(rel, path, read_text=read_text, parse_ast=parse_ast))
    return offenders


def home_read_lines(source: str, *, tree: ast.Module | None = None) -> list[tuple[int, str]]:
    """``(line, name)`` of each home reader ``source`` imports or reads as an attribute, and ``(line, "hermes_state")``
    of each import of the stand-in."""
    if tree is None:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {(node.lineno, "hermes_state") for alias in node.names if alias.name.startswith("hermes_state")}
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and (node.module or "").startswith("hermes_state"):
                found.add((node.lineno, "hermes_state"))
            found |= {(node.lineno, alias.name) for alias in node.names if alias.name in _HOME_READERS}
        elif isinstance(node, ast.Attribute) and node.attr in _HOME_READERS:
            found.add((node.lineno, node.attr))
    return sorted(found)


def find_backend_home_reads(root: Path, *, read_text=None, parse_ast=None) -> tuple[list[tuple[str, int, str]], set[tuple[str, str]]]:
    """``(path, line, name)`` of every unlisted home read and stand-in import in the backend, and the listed reads
    present."""
    root = root.resolve()
    offenders, listed = [], set()
    for path in sorted((root / _BACKEND_DIR).rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        try:
            source = read_text(path) if read_text is not None else path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            continue
        if source is None:
            continue
        tree = parse_ast(path) if parse_ast is not None else None
        for line, name in home_read_lines(source, tree=tree):
            if (rel, name) in _HOME_READS:
                listed.add((rel, name))
            else:
                offenders.append((rel, line, name))
    return offenders, listed


_REPO = Path(__file__).resolve().parents[2]
_STATE_ALLOWLIST = "scripts/ci/state_db_access_allowlist.tsv"
_STORAGE_DOC = "https://hermes-agent.nousresearch.com/docs/developer-guide/session-storage#making-storage-changes"
# Eval and rig harnesses inspect a store from outside on purpose: they are not moved onto the contracts.
_HARNESS_DIRS = ("evals/", "scripts/desktop_rig/")
# Tables whose CREATE statement builds the name at run time, which the literal scan cannot read, and SQLite's own
# AUTOINCREMENT table. tests/scripts/test_check_backend_imports.py fails when a fresh store creates a table the scan
# and this set both miss.
_RUNTIME_TABLES = frozenset({
    "hosted_room_driver_tasks", "hosted_room_driver_tasks_next", "hosted_room_work_records_invalid",
    "hosted_room_work_records_source", "sessions_change_journal", "sqlite_sequence", "telegram_dm_topic_bindings",
    "telegram_dm_topic_mode",
})
# DDL in the backend that runs on a scratch database, not state.db: the recover probe in admin/_lost_and_found.py.
_NOT_STATE_TABLES = frozenset({"t"})
_CONNECTORS = frozenset({"connect_tracked", "_connect_tracked_db", "open_db"})
_SQLITE_MODULES = frozenset({"sqlite3", "sqlite_support", "sqlite_util"})
_RUNNERS = frozenset({"execute", "executemany", "executescript"})
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_STATE_DB = re.compile(r"\bstate\.db\b")
_OTHER_DB = re.compile(r"^:memory:$|\.(?:db|sqlite3?)\b")
# A path helper named for its database (``kanban_db_path``). ``gateway.hosted_rooms.default_db_path`` is not one: it
# returns the storage layer's shared ``shared-state.db``.
_OTHER_DB_MAKER = re.compile(r"^(?!default_db_path$).*(?<!state)_db_path$")
_DDL = re.compile(r"\bCREATE\s+(TEMP\s+|TEMPORARY\s+)?(?:VIRTUAL\s+)?(?:TABLE|VIEW)\s+(?:IF\s+NOT\s+EXISTS\s+)?"
                  r"([^\s(]+)(\s+USING\s+fts5\b)?", re.IGNORECASE)
_FTS5_SHADOWS = ("_data", "_idx", "_content", "_docsize", "_config")
_SQL_START = re.compile(r"\s*(?:SELECT|INSERT|UPDATE|DELETE|REPLACE|CREATE|DROP|ALTER|WITH|PRAGMA)\b", re.IGNORECASE)
_SQL_TARGET = re.compile(
    r"(?:\b(?:FROM|INTO|UPDATE|JOIN|TABLE)\s+(?:OR\s+\w+\s+)?(?:IF\s+(?:NOT\s+)?EXISTS\s+)?|\bPRAGMA\s+\w+\s*\(\s*)"
    r"(?:[\"'`\[]?main[\"'`\]]?\.)?[\"'`\[]?([A-Za-z_]\w*)", re.IGNORECASE)
# sqlite_sequence belongs to every SQLite database using AUTOINCREMENT.
# Only a SELECT of one literal non-state table's sequence is unambiguous here.
_SCOPED_SEQUENCE_READ = re.compile(
    r"\(\s*SELECT\s+seq\s+FROM\s+sqlite_sequence\s+WHERE\s+name\s*=\s*'([a-z_]\w*)'\s*\)",
    re.IGNORECASE,
)
_SCHEMA_TABLE = re.compile(r"\bsqlite_(?:master|schema)\b", re.IGNORECASE)
_MAY_TOUCH_SQLITE = re.compile(r"\.execute(?:many|script)?\s*\(|sqlite|connect_tracked")
_RULES = {
    "state-db-connect": "opens a SQLite connection in a function that names state.db",
    "state-db-sql": "runs SQL on a state.db table on a connection not known to be another database",
    "state-db-schema-read": "reads sqlite_master in a file that names state.db",
}


def _module_strings(tree: ast.Module) -> dict[str, list[tuple[int, str]]]:
    """Module-level names bound to a string, or to a tuple or list of strings."""
    found: dict[str, list[tuple[int, str]]] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        items = value.elts if isinstance(value, (ast.Tuple, ast.List)) else [value]
        texts = [(item.lineno, item.value) for item in items
                 if isinstance(item, ast.Constant) and isinstance(item.value, str)]
        for target in targets:
            if isinstance(target, ast.Name) and texts:
                found[target.id] = texts
    return found


def _strings(nodes: list[ast.AST], consts: dict[str, list[tuple[int, str]]]) -> list[tuple[int, str]]:
    """``(line, text)`` of each string in ``nodes`` other than a docstring: literals, f-strings with module constants
    filled in (any other field reads ``{}``), and module constants named directly."""
    docstrings = {id(node.value) for node in nodes if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)}
    fstring_parts = {id(part) for node in nodes if isinstance(node, ast.JoinedStr)
                     for part in ast.walk(node) if part is not node}
    out: list[tuple[int, str]] = []
    for node in nodes:
        if id(node) in docstrings or id(node) in fstring_parts:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.append((node.lineno, node.value))
        elif isinstance(node, ast.JoinedStr):
            text = ""
            for part in node.values:
                if isinstance(part, ast.Constant):
                    text += str(part.value)
                else:
                    name = getattr(getattr(part, "value", None), "id", None)
                    text += consts[name][0][1] if name in consts else "{}"
            out.append((node.lineno, text))
        elif isinstance(node, ast.Name) and node.id in consts:
            out.extend(consts[node.id])
    return out


def _ddl_root(root: Path) -> Path:
    """The tree whose backend names the tables: ``root`` when it holds the backend, else this repository."""
    root = root.resolve()
    return root if (root / _BACKEND_DIR).is_dir() else _REPO


@functools.cache
def state_db_tables(root: Path = _REPO) -> frozenset[str]:
    """The state.db table and view names: every ``CREATE TABLE`` or ``CREATE VIEW`` in a string literal under
    ``persistence/sqlite/``, plus ``_RUNTIME_TABLES``. Standard library only, so the lint job runs it without the
    runtime dependencies."""
    names = set(_RUNTIME_TABLES)
    for path in sorted((root / _BACKEND_DIR).rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue
        for _, text in _strings(list(ast.walk(tree)), _module_strings(tree)):
            for temp, written, fts5 in _DDL.findall(text):
                name = written.strip("\"`[]").lower()
                if temp or name.startswith("temp.") or not re.fullmatch(r"(?:main\.)?\w+", name):
                    continue
                name = name.split(".")[-1]
                names.add(name)
                if fts5:
                    names.update(name + suffix for suffix in _FTS5_SHADOWS)
    return frozenset(names - _NOT_STATE_TABLES)


@functools.cache
def table_constants(root: Path = _REPO) -> dict[str, list[tuple[int, str]]]:
    """Module-level constants under ``persistence/`` whose value is a state.db table name (``SESSION_CHANGE_JOURNAL``),
    so an f-string elsewhere that interpolates one by name reads as that table."""
    tables = state_db_tables(root)
    found: dict[str, list[tuple[int, str]]] = {}
    for path in sorted((root / "persistence").rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue
        for name, texts in _module_strings(tree).items():
            if len(texts) == 1 and texts[0][1].lower() in tables:
                found[name] = texts
    return found


def _own_nodes(body: list[ast.stmt]) -> Iterable[ast.AST]:
    """Every node of ``body`` outside the functions it defines."""
    stack: list[ast.AST] = [node for node in body if not isinstance(node, _FUNCTIONS)]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(child for child in ast.iter_child_nodes(node) if not isinstance(child, _FUNCTIONS))


def _connect_names(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Names bound to the SQLite modules, and names bound to a connect function, by this file's imports."""
    modules, connectors = set(_SQLITE_MODULES), set(_CONNECTORS)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.asname or alias.name for alias in node.names
                        if alias.name.split(".")[-1] in _SQLITE_MODULES}
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in _SQLITE_MODULES:
                    modules.add(alias.asname or alias.name)
                elif alias.name in _CONNECTORS or (
                        (node.module or "").split(".")[-1] in _SQLITE_MODULES and alias.name == "connect"):
                    connectors.add(alias.asname or alias.name)
    return modules, connectors


def _is_connect(call: ast.Call, modules: set[str], connectors: set[str]) -> bool:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id in connectors
    if isinstance(func, ast.Attribute):
        if func.attr in _CONNECTORS:
            return True
        return func.attr == "connect" and isinstance(func.value, ast.Name) and func.value.id in modules
    return False


def _is_lookup(node: ast.AST) -> bool:
    """A ``get``/``getenv`` call with a default: its literal is only a fallback, never the target."""
    return (isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None)) in ("get", "getenv")
            and len(node.args) + len(node.keywords) >= 2)


def _targets_another_database(call: ast.Call) -> bool:
    """True when the connect's path names a database that is not state.db (a ``kanban.db`` literal, ``:memory:``,
    a ``kanban_db_path()`` maker). A path chosen at run time (``or``, ``if``, a lookup with a default such as
    ``os.getenv(key, default)``) or not named at all is not."""
    target = call.args[0] if call.args else next((kw.value for kw in call.keywords if kw.arg in {"database", "path"}), None)
    if target is None or any(isinstance(node, (ast.BoolOp, ast.IfExp)) or _is_lookup(node) for node in ast.walk(target)):
        return False
    texts = [node.value for node in ast.walk(target) if isinstance(node, ast.Constant) and isinstance(node.value, str)]
    if any(_STATE_DB.search(text) for text in texts):
        return False
    makers = [getattr(node.func, "attr", getattr(node.func, "id", "")) for node in ast.walk(target)
              if isinstance(node, ast.Call)]
    return any(_OTHER_DB.search(text) for text in texts) or any(_OTHER_DB_MAKER.search(name) for name in makers)


def _sql_tables(text: str, tables: frozenset[str]) -> list[str]:
    if not (_SQL_START.match(text) or ("SELECT" in text and "FROM" in text)):
        return []
    text = _SCOPED_SEQUENCE_READ.sub(
        lambda match: match[0] if match[1].lower() in tables else "()", text)
    return [name.lower() for name in _SQL_TARGET.findall(text) if name.lower() in tables]


def state_db_access_lines(
    source: str, tables: frozenset[str], *, tree: ast.Module | None = None,
    table_names: dict[str, list[tuple[int, str]]] | None = None,
) -> list[tuple[int, str]]:
    """``(line, rule)`` of each function in ``source`` that reaches state.db around the contracts (``_RULES``).

    Judged per function, and never on one whose every connect names another database: a connect in a function that
    names state.db (a ``state.db`` string, a ``state_db`` name or ``store_location``); else SQL on a state.db table;
    else a ``sqlite_master`` read in a file that names state.db. A connection whose target the function does not
    name (a parameter, an attribute) counts as state.db, so a miss fails rather than passes. ``table_names`` maps
    constants defined elsewhere (``table_constants``) to the table they name."""
    if tree is None:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []
    modules, connectors = _connect_names(tree)
    consts = {**(table_names or {}), **_module_strings(tree)}
    file_names_state = any(_STATE_DB.search(text) for _, text in _strings(list(ast.walk(tree)), consts))
    scopes: list[list[ast.AST]] = [list(_own_nodes(tree.body))]
    for func in ast.walk(tree):
        if isinstance(func, _FUNCTIONS):
            scopes.append([*_own_nodes(func.body), *ast.walk(func.args)])
    found = set()
    for nodes in scopes:
        calls = [node for node in nodes if isinstance(node, ast.Call)]
        connects = [call for call in calls if _is_connect(call, modules, connectors)]
        runs = [call for call in calls if isinstance(call.func, ast.Attribute) and call.func.attr in _RUNNERS]
        if not connects and not runs:
            continue
        if connects and all(_targets_another_database(call) for call in connects):
            continue
        texts = sorted(_strings(nodes, consts))
        names = {getattr(node, "id", None) or getattr(node, "attr", None) or getattr(node, "arg", None) for node in nodes}
        if connects and (any(_STATE_DB.search(text) for _, text in texts)
                         or any(name and ("state_db" in name.lower() or name == "store_location") for name in names)):
            found.add((min(call.lineno for call in connects), "state-db-connect"))
            continue
        hit = next(((line, table) for line, text in texts for table in _sql_tables(text, tables)), None)
        if hit:
            found.add((hit[0], f"state-db-sql ({hit[1]})"))
        elif file_names_state:
            line = next((line for line, text in texts if _SCHEMA_TABLE.search(text)), None)
            if line is not None:
                found.add((line, "state-db-schema-read"))
    return sorted(found)


def _policed(rel: str) -> bool:
    return (rel.endswith(".py") and not rel.startswith(_OWNERS) and not rel.startswith(_HARNESS_DIRS)
            and not _SKIP_DIRS.intersection(Path(rel).parts[:-1]))


def find_state_db_access(
    root: Path, *, paths: Iterable[str] | None = None, read_text=None, parse_ast=None
) -> list[tuple[str, int, str]]:
    """``(path, line, rule)`` of every function outside the storage layer and the harnesses that reaches state.db,
    allowlisted files included."""
    root = root.resolve()
    if paths is not None:
        rels = sorted({p.replace("\\", "/") for p in paths})
    else:
        rels = []
        for directory, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = sorted(name for name in dirnames if name not in _SKIP_DIRS)
            rels.extend((Path(directory) / name).relative_to(root).as_posix() for name in sorted(filenames))
    found = []
    for rel in rels:
        path = root / rel
        if not _policed(rel) or not path.is_file():
            continue
        try:
            source = read_text(path) if read_text is not None else path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            continue
        if source is None or not _MAY_TOUCH_SQLITE.search(source):
            continue
        tree = parse_ast(path) if parse_ast is not None else None
        ddl_root = _ddl_root(root)
        found.extend((rel, line, rule) for line, rule in state_db_access_lines(
            source, state_db_tables(ddl_root), tree=tree, table_names=table_constants(ddl_root)))
    return found


def load_state_db_allowlist(root: Path) -> tuple[dict[str, str], list[str]]:
    """The allowlist's ``path -> reason`` entries, and an error per line with no path, no reason or a repeated path."""
    path = root / _STATE_ALLOWLIST
    entries: dict[str, str] = {}
    errors: list[str] = []
    if not path.is_file():
        return entries, errors
    for number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        rel, _, reason = raw.partition("\t")
        rel, reason = rel.strip(), reason.strip()
        if not rel:
            errors.append(f"  {_STATE_ALLOWLIST}:{number}: no path before the tab")
        elif not reason:
            errors.append(f"  {_STATE_ALLOWLIST}:{number} {rel}: no reason after the tab")
        elif rel in entries:
            errors.append(f"  {_STATE_ALLOWLIST}:{number} {rel}: listed twice")
        else:
            entries[rel] = reason
    return entries, errors


def _state_db_errors(root: Path, *, paths, read_text, parse_ast) -> list[str]:
    """Error lines of the state.db access rule, each block ending with the guide link."""
    allowed, errors = load_state_db_allowlist(root)
    lines = [f"::error::{_STATE_ALLOWLIST} has lines it cannot use", *errors] if errors else []
    found = find_state_db_access(root, paths=paths, read_text=read_text, parse_ast=parse_ast)
    offenders = [(rel, line, rule) for rel, line, rule in found if rel not in allowed]
    if offenders:
        lines += ["::error::state.db is reached outside the storage layer",
                  *(f"  {rel}:{line} {rule}: {_RULES[rule.split(' ')[0]]}" for rel, line, rule in offenders),
                  "Read and write state.db through persistence_assembly and the contracts in persistence/; a"
                  " missing verb is added to the contract, not opened around it."]
    if paths is None:
        offending = {rel for rel, _, _ in found}
        stale = [rel for rel in sorted(allowed) if rel not in offending]
        if stale:
            lines += [f"::error::{_STATE_ALLOWLIST} lists files that no longer reach state.db",
                      *(f"  {rel}" for rel in stale), "Drop their lines."]
    if lines:
        lines.append(f"See Making storage changes: {_STORAGE_DOC}")
    return lines


def run_check(
    root: Path, *, paths: Iterable[str] | None = None, read_text=None, parse_ast=None
) -> tuple[int, str]:
    if paths is not None:
        paths = list(paths)
    offenders = find_backend_imports(root, paths=paths, read_text=read_text, parse_ast=parse_ast)
    lines: list[str] = []
    if paths is None:
        home_reads, listed = find_backend_home_reads(root, read_text=read_text, parse_ast=parse_ast)
        for rel in sorted(_ALLOWED):
            if not (root / rel).exists():
                lines.append(
                    f"note: {rel} is gone; drop its entry from _ALLOWED in scripts/ci/check_backend_imports.py"
                )
        if (root / _BACKEND_DIR).is_dir():
            for rel, name in sorted(set(_HOME_READS) - listed):
                lines.append(
                    f"note: {rel} no longer reads {name}; drop its entry from _HOME_READS in "
                    "scripts/ci/check_backend_imports.py"
                )
    else:
        home_reads = []
        for raw in sorted({p.replace("\\", "/") for p in paths}):
            if not raw.startswith(_BACKEND_DIR + "/") or not raw.endswith(".py"):
                continue
            path = root / raw
            if not path.is_file():
                continue
            try:
                source = read_text(path) if read_text is not None else path.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError):
                continue
            if source is None:
                continue
            tree = parse_ast(path) if parse_ast is not None else None
            for line, name in home_read_lines(source, tree=tree):
                if (raw, name) not in _HOME_READS:
                    home_reads.append((raw, line, name))
    if offenders:
        lines.append(f"::error::{_BACKEND} is imported outside the storage layer")
        lines.extend(f"  {rel}:{line}" for rel, line in offenders)
        lines.append("Open storage through persistence_assembly (open_persistence, open_persistence_reader,"
                     " open_store_admin) and use the contracts in persistence/.")
    if home_reads:
        lines.append("::error::the SQLite backend reads the process or task home, or imports hermes_state, where "
                     "_HOME_READS lists no reason")
        lines.extend(f"  {rel}:{line} {name}" for rel, line, name in home_reads)
        lines.append("A store reads beside its own profile folder (its ProfileScope); a process-home read the backend"
                     " needs goes in _HOME_READS with its reason.")
    try:
        state_errors = _state_db_errors(root, paths=paths, read_text=read_text, parse_ast=parse_ast)
    except OSError as exc:
        state_errors = [f"::error::the state.db access check could not run: {exc}", f"See Making storage changes: {_STORAGE_DOC}"]
    lines.extend(state_errors)
    if offenders or home_reads or state_errors:
        return 1, "\n".join(lines)
    lines.append(f"No {_BACKEND} imports outside persistence/ and persistence_assembly.py, no unlisted home read in it,"
                 " and no unlisted state.db access outside it.")
    return 0, "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reject imports of the SQLite backend outside the storage layer.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2],
                        help="repository root to inspect (default: this checkout)")
    args = parser.parse_args(argv)
    try:
        rc, output = run_check(args.root)
    except ValueError as exc:
        parser.error(str(exc))
    print(output)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
