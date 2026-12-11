"""Structural boundaries that an individual pass fixture cannot enforce."""

import ast
import re
from pathlib import Path

import pytest

from hermes_upgrade.passes import plan

ROOT = Path(plan.__file__).resolve().parents[1]
FORBIDDEN = {
    "os.name",
    "os.environ",
    "os.getenv",
    "os.getpid",
    "os.getuid",
    "sys.platform",
    "datetime.datetime.now",
    "datetime.datetime.utcnow",
    "datetime.datetime.today",
    "datetime.date.today",
    "sqlite3.sqlite_version",
    "sqlite3.sqlite_version_info",
    "platform",
    "time",
    "socket",
    "getpass",
    "uuid",
    "secrets",
    "random",
    "hermes_upgrade.lib.writers.Platform.current",
}
TX = re.compile(r"(?i)(?:^|;)\s*(BEGIN|COMMIT|END TRANSACTION|ROLLBACK|SAVEPOINT|RELEASE)\b")


def exports(package: str) -> set[str]:
    tree = ast.parse((ROOT / "routines" / package / "__init__.py").read_text(encoding="utf-8"))
    names = {"VARIANTS"}
    for node in tree.body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__":
            names.update(ast.literal_eval(node.value))
    return names


def violations(source: str, routine: bool) -> list[str]:
    tree = ast.parse(source)
    aliases = {}
    errors = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for item in node.names:
                origin = (
                    node.module + "." if isinstance(node, ast.ImportFrom) and node.module else ""
                ) + item.name
                aliases[item.asname or item.name.split(".")[0]] = (
                    origin if item.asname or isinstance(node, ast.ImportFrom) else item.name.split(".")[0]
                )
                if origin in FORBIDDEN or origin.split(".")[0] in FORBIDDEN:
                    errors.append(origin)
                if not routine and origin.startswith("hermes_upgrade.routines."):
                    package, *rest = origin.split(".")[2:]
                    public = exports(package)
                    if rest and (len(rest) != 1 or rest[0] not in public):
                        errors.append(origin)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Name, ast.Attribute)):
            raw = ast.unparse(node)
            first, sep, last = raw.partition(".")
            name = aliases.get(first, first) + sep + last
            if (name in FORBIDDEN and "." in name) or (
                routine and name.endswith((".transaction", ".commit", ".rollback"))
            ):
                errors.append(name)
            if routine and name.endswith(".executescript"):
                errors.append(name)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "/proc/" in node.value:
                errors.append("/proc")
            if (
                routine
                and node.value != ast.get_docstring(tree, clean=False)
                and (match := TX.search(node.value))
            ):
                errors.append(match[1])
    return errors


def test_function_provenance():
    errors = []
    for path in (ROOT / "routines").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            note = lines[first - 2].strip() if first > 1 else ""
            if not re.fullmatch(
                r"# (Original: .+|Copied from hermes-agent \S+ \S+:\d+-\d+; changes: .+)", note
            ):
                errors.append(f"{path}:{first} {node.name}")
    assert not errors


def test_boundaries():
    errors = {}
    for area in ("passes", "routines"):
        for path in (ROOT / area).rglob("*.py"):
            if path == ROOT / "passes/machine.py":
                continue
            if found := violations(path.read_text(encoding="utf-8"), area == "routines"):
                errors[str(path.relative_to(ROOT))] = found
    assert not errors


@pytest.mark.parametrize(
    "bad",
    [
        "db.execute('BEGIN IMMEDIATE')",
        "db.execute('ROLLBACK TO leaked')",
        "db.commit()",
        "from os import name as n\nprint(n)",
        "import datetime as dt\ndt.datetime.now()",
        "from uuid import uuid4",
        "open('/proc/self/mountinfo')",
    ],
)
def test_forbidden_examples(bad: str):
    assert violations(bad, True)
