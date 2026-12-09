#!/usr/bin/env python3
"""Fail when a ``.env`` file is parsed by anything outside ``hermes_cli/dotenv_parser.py``.

Every ``.env`` reader in Hermes must go through ``hermes_cli.dotenv_parser`` (directly or via
``hermes_cli.env_loader.resolve_profile_dotenv`` / ``resolve_home_dotenv`` / ``agent.secret_scope``)
so launch and routed profiles agree on tokenization, UTF-8 BOM/latin-1 decoding,
``home_runs_elsewhere`` gating, and profile-isolated ``${VAR}`` expansion.

Flags, in the scanned core Python trees:

* ``import dotenv`` / ``import dotenv.*``
* ``from dotenv import ...`` / ``from dotenv.* import ...``
* Dynamic imports ``__import__("dotenv"...)`` / ``importlib.import_module("dotenv"...)``
* Direct bare calls to ``dotenv_values(...)`` / ``load_dotenv(...)`` / ``DotEnv(...)`` or
  attribute calls on any imported ``dotenv`` alias (avoids false positives on unrelated
  ``decoder.parse_stream(...)`` methods).

Suppress a justified non-parser sentinel with ``# dotenv-reader: ok — <why>`` on the line
(a marker without a reason after the dash does not suppress).

Usage: python3 scripts/check_dotenv_readers.py [paths...]
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from hermes_agent.compat.paths import current_path

EXCLUDED_TOP_DIRS = frozenset({
    ".git", ".github", ".venv", ".mypy_cache", ".pytest_cache", ".ruff_cache", "__pycache__",
    "benchmarks", "build", "desktop", "dist", "docker", "docs", "environments", "evals",
    "examples", "node_modules", "optional-skills", "scripts", "skills", "tests",
    "tinker-atropos", "ui", "venv", "website",
})
ALLOWED_FILES = {ROOT / current_path("hermes_cli/dotenv_parser.py")}
SUPPRESS_RE = re.compile(r"# dotenv-reader: ok\s*(?:—|--?)\s*\S")
BARE_BANNED_CALLS = frozenset({"dotenv_values", "load_dotenv", "DotEnv"})
DOTENV_ATTR_CALLS = frozenset({"dotenv_values", "load_dotenv", "DotEnv", "parse_stream", "parse_variables"})


def _is_dotenv_mod(name: str) -> bool:
    return name == "dotenv" or name.startswith("dotenv.")


def _dynamic_dotenv_import(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name) and node.func.id == "__import__":
        callee = "__import__"
    elif isinstance(node.func, ast.Attribute) and node.func.attr == "import_module":
        callee = "import_module"
    else:
        return None
    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
        if _is_dotenv_mod(node.args[0].value):
            return f"{callee}({node.args[0].value!r})"
    return None


def _check_call(
    node: ast.Call, rel: Path, dotenv_modules: set[str], dotenv_symbols: set[str],
) -> str | None:
    dyn = _dynamic_dotenv_import(node)
    if dyn is not None:
        return (
            f"{rel}:{node.lineno}: dynamic `{dyn}` — route .env reads "
            "through hermes_cli.dotenv_parser (or env_loader.resolve_profile_dotenv)"
        )
    if isinstance(node.func, ast.Name) and (node.func.id in BARE_BANNED_CALLS or node.func.id in dotenv_symbols):
        return (
            f"{rel}:{node.lineno}: direct `{node.func.id}(...)` call — route .env reads "
            "through hermes_cli.dotenv_parser (or env_loader.resolve_profile_dotenv)"
        )
    if (
        isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in dotenv_modules
        and node.func.attr in DOTENV_ATTR_CALLS
    ):
        return (
            f"{rel}:{node.lineno}: direct `{node.func.value.id}.{node.func.attr}(...)` call — "
            "route .env reads through hermes_cli.dotenv_parser (or env_loader.resolve_profile_dotenv)"
        )
    return None


def scan_file(path: Path) -> list[str]:
    if path.resolve() in {p.resolve() for p in ALLOWED_FILES}:
        return []
    try:
        src = path.read_text(encoding="utf-8-sig")
    except OSError:
        return []
    if "dotenv" not in src and not any(name in src for name in BARE_BANNED_CALLS):
        return []
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError:
        return []

    lines = src.splitlines()

    def suppressed(lineno: int) -> bool:
        return 1 <= lineno <= len(lines) and bool(SUPPRESS_RE.search(lines[lineno - 1]))

    try:
        rel = path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        rel = path

    dotenv_modules: set[str] = {"dotenv"}
    dotenv_symbols: set[str] = set()
    findings: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_dotenv_mod(alias.name):
                    dotenv_modules.add(alias.asname or alias.name.split(".")[0])
                    if not suppressed(node.lineno):
                        findings.append(
                            f"{rel}:{node.lineno}: direct `import {alias.name}` — route .env reads "
                            "through hermes_cli.dotenv_parser (or env_loader.resolve_profile_dotenv)"
                        )
        elif isinstance(node, ast.ImportFrom) and _is_dotenv_mod(node.module or ""):
            for alias in node.names:
                dotenv_symbols.add(alias.asname or alias.name)
            if not suppressed(node.lineno):
                names = ", ".join(a.name for a in node.names)
                findings.append(
                    f"{rel}:{node.lineno}: direct `from {node.module} import {names}` — route .env reads "
                    "through hermes_cli.dotenv_parser (or env_loader.resolve_profile_dotenv)"
                )
        elif isinstance(node, ast.Call) and not suppressed(node.lineno):
            hit = _check_call(node, rel, dotenv_modules, dotenv_symbols)
            if hit is not None:
                findings.append(hit)
    return findings


def _iter_repo_python_files() -> list[Path]:
    """All core runtime ``*.py`` files under ROOT (covers ``hermes_agent/`` and future packages)."""
    paths: list[Path] = []
    for entry in sorted(ROOT.iterdir()):
        if entry.name.startswith(".") or entry.name in EXCLUDED_TOP_DIRS:
            continue
        if entry.is_file() and entry.suffix == ".py":
            paths.append(entry)
        elif entry.is_dir():
            for py in sorted(entry.rglob("*.py")):
                if not any(part in EXCLUDED_TOP_DIRS or part.startswith(".") for part in py.relative_to(ROOT).parts[:-1]):
                    paths.append(py)
    return paths


def _iter_python_files(targets: list[str]) -> tuple[list[Path], list[str]]:
    if not targets:
        return _iter_repo_python_files(), []
    paths: list[Path] = []
    missing: list[str] = []
    for item in targets:
        p = Path(item)
        if not p.is_absolute():
            p = ROOT / current_path(item)
        if p.is_file():
            if p.suffix == ".py":
                paths.append(p)
        elif p.is_dir():
            paths.extend(sorted(p.rglob("*.py")))
        else:
            missing.append(item)
    return paths, missing


def main(argv: list[str]) -> int:
    paths, missing = _iter_python_files(argv)
    if missing:
        for item in missing:
            print(f"check_dotenv_readers: missing scan target: {item}", file=sys.stderr)
        return 1
    findings: list[str] = []
    for path in paths:
        findings.extend(scan_file(path))
    if findings:
        for line in findings:
            print(line, file=sys.stderr)
        print(
            f"\ncheck_dotenv_readers: {len(findings)} violation(s). "
            "Use hermes_cli.dotenv_parser / env_loader.resolve_profile_dotenv, or tag a "
            "justified non-parser sentinel with `# dotenv-reader: ok — <reason>`.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
