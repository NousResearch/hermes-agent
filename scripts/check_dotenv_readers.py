#!/usr/bin/env python3
"""Fail when a ``.env`` file is parsed by anything outside ``hermes_cli/dotenv_parser.py``.

Every ``.env`` reader in Hermes must go through ``hermes_cli.dotenv_parser`` (directly or via
``hermes_cli.env_loader.resolve_profile_dotenv`` / ``resolve_home_dotenv`` / ``agent.secret_scope``)
so launch and routed profiles agree on tokenization, UTF-8 BOM/latin-1 decoding,
``home_runs_elsewhere`` gating, and profile-isolated ``${VAR}`` expansion.

Flags, in the scanned core Python trees:

* ``import dotenv`` / ``import dotenv.*``
* ``from dotenv import ...`` / ``from dotenv.* import ...``
* Direct calls to ``dotenv_values(...)``, ``load_dotenv(...)``, ``DotEnv(...)``,
  ``parse_stream(...)``, or ``parse_variables(...)``.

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

DEFAULT_TREES = (
    "hermes_cli", "agent", "gateway", "tui_gateway", "cron", "plugins", "tools", "browser",
    "speech", "approval", "bots", "terminal_backends", "acp_adapter", "pm",
    "cli.py", "utils", "hermes_constants.py", "hermes_logging.py", "hermes_time.py",
    "run_agent.py", "model_tools.py", "batch_runner.py",
)
ALLOWED_FILES = {ROOT / current_path("hermes_cli/dotenv_parser.py")}
SUPPRESS_RE = re.compile(r"# dotenv-reader: ok\s*(?:—|--?)\s*\S")
BANNED_CALLS = frozenset({"dotenv_values", "load_dotenv", "DotEnv", "parse_stream", "parse_variables"})


def _call_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def scan_file(path: Path) -> list[str]:
    if path.resolve() in {p.resolve() for p in ALLOWED_FILES}:
        return []
    try:
        src = path.read_text(encoding="utf-8-sig")
    except OSError:
        return []
    if "dotenv" not in src and not any(name in src for name in BANNED_CALLS):
        return []
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError:
        return []

    lines = src.splitlines()

    def suppressed(lineno: int) -> bool:
        if 1 <= lineno <= len(lines):
            return bool(SUPPRESS_RE.search(lines[lineno - 1]))
        return False

    try:
        rel = path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        rel = path

    findings: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "dotenv" or alias.name.startswith("dotenv."):
                    if not suppressed(node.lineno):
                        findings.append(
                            f"{rel}:{node.lineno}: direct `import {alias.name}` — route .env reads "
                            f"through hermes_cli.dotenv_parser (or env_loader.resolve_profile_dotenv)"
                        )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "dotenv" or mod.startswith("dotenv."):
                if not suppressed(node.lineno):
                    names = ", ".join(a.name for a in node.names)
                    findings.append(
                        f"{rel}:{node.lineno}: direct `from {mod} import {names}` — route .env reads "
                        f"through hermes_cli.dotenv_parser (or env_loader.resolve_profile_dotenv)"
                    )
        elif isinstance(node, ast.Call):
            name = _call_name(node)
            if name in BANNED_CALLS and not suppressed(node.lineno):
                findings.append(
                    f"{rel}:{node.lineno}: direct `{name}(...)` call — route .env reads "
                    f"through hermes_cli.dotenv_parser (or env_loader.resolve_profile_dotenv)"
                )
    return findings


def _iter_python_files(targets: list[str]) -> list[Path]:
    paths: list[Path] = []
    for item in targets:
        p = Path(item)
        if not p.is_absolute():
            p = ROOT / current_path(item)
        if p.is_file() and p.suffix == ".py":
            paths.append(p)
        elif p.is_dir():
            paths.extend(sorted(p.rglob("*.py")))
    return paths


def main(argv: list[str]) -> int:
    targets = argv if argv else list(DEFAULT_TREES)
    findings: list[str] = []
    for path in _iter_python_files(targets):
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
