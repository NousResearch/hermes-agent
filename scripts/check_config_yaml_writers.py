#!/usr/bin/env python3
"""Fail when a ``config.yaml`` is written by anything but the comment-preserving writer.

Every writer of ``~/.hermes/config.yaml`` (and ``profiles/*/config.yaml``) must go through
``hermes_cli.config.atomic_config_write`` (safe) or ``atomic_config_replace`` (explicit full-state)
→ ``utils.atomic_roundtrip_yaml_save`` (ruamel
round-trip). A PyYAML dump (``yaml.dump`` / ``yaml.safe_dump`` / ``utils.atomic_yaml_write``)
of a config path re-serialises the parsed dict and destroys every user comment — the #92554
class, which regressed several times because each new writer picked the plain dumper again.

Flags, in the scanned trees:

* a call to ``atomic_yaml_write`` / ``yaml.dump`` / ``yaml.safe_dump`` / ``safe_dump`` whose
  first argument names a config path (``config_path``, ``cfg_path``, ``config.yaml``,
  ``get_config_path()``, ``_active_config_path()``, ``live_path``);
* ``<config path>.write_text(... dump(...) ...)``;
* any ``yaml.dump`` / ``yaml.safe_dump`` / ``atomic_yaml_write`` call inside ``hermes_cli/config.py``
  or ``hermes_cli/config_*.py`` (the config system has exactly one on-disk primitive).

Suppress a true false positive with ``# config-writer: ok — <why>`` on the call's line.

Usage: python3 scripts/check_config_yaml_writers.py [paths...]
"""
from __future__ import annotations

import ast
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from hermes_agent.compat.paths import current_path, original_path
DEFAULT_TREES = ("hermes_cli", "agent", "gateway", "tui_gateway", "cron", "awareness", "plugins", "tools", "browser", "speech", "approval", "bots", "terminal_backends", "cli.py", "utils")
# The config writer module and the on-disk primitive it wraps.
ALLOWED_FILES = {ROOT / current_path("utils/files.py")}
DUMPERS = {"atomic_yaml_write", "safe_dump", "dump"}
CONFIG_PATH_RE = re.compile(
    r"config_path|cfg_path|config\.yaml|get_config_path\(\)|_active_config_path\(\)|\blive_path\b")
_CONFIG_PATH_NEEDLES = ("config_path", "cfg_path", "config.yaml", "live_path")
CONFIG_MODULE_RE = re.compile(r"^hermes_cli/config(_[a-z_]+)?\.py$")
SUPPRESS = "# config-writer: ok"


def _may_contain_config_write(src: str, in_config_module: bool) -> bool:
    haystack = src if src.isascii() else unicodedata.normalize("NFKD", src)
    if "dump" not in haystack and "atomic_yaml_write" not in haystack:
        return False
    return in_config_module or any(needle in haystack for needle in _CONFIG_PATH_NEEDLES)


def _func_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _is_yaml_dump(call: ast.Call, src: str) -> bool:
    name = _func_name(call.func)
    if name == "atomic_yaml_write":
        return True
    if name in ("safe_dump", "dump"):
        # ``yaml.dump`` / ``yaml.safe_dump`` / ``yaml_rt.dump``; plain ``json.dump`` is not YAML.
        receiver = ast.get_source_segment(src, call.func.value) if isinstance(call.func, ast.Attribute) else ""
        return "yaml" in (receiver or "").lower() or name == "safe_dump"
    return False


def scan_file(path: Path, *, src: str | None = None, tree: ast.Module | None = None) -> list[str]:
    if src is None:
        src = path.read_text(encoding="utf-8-sig")
    rel = path.relative_to(ROOT).as_posix()
    in_config_module = bool(CONFIG_MODULE_RE.match(original_path(rel)))
    if not _may_contain_config_write(src, in_config_module):
        return []
    if tree is None:
        try:
            tree = ast.parse(src)
        except SyntaxError:
            return []
    lines = src.splitlines()
    problems: list[str] = []

    def flag(node: ast.Call, why: str) -> None:
        line = lines[node.lineno - 1]
        if SUPPRESS in line:
            return
        problems.append(
            f"{rel}:{node.lineno}: {why} — route it through the hermes_cli.config writer seam")

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if _is_yaml_dump(node, src):
            if in_config_module:
                flag(node, "PyYAML dump inside the config system")
                continue
            first = ast.get_source_segment(src, node.args[0]) if node.args else ""
            if first and CONFIG_PATH_RE.search(first):
                flag(node, f"PyYAML dump of a config path ({first})")
        elif _func_name(node.func) == "write_text" and isinstance(node.func, ast.Attribute):
            receiver = ast.get_source_segment(src, node.func.value) or ""
            body = ast.get_source_segment(src, node) or ""
            if CONFIG_PATH_RE.search(receiver) and "dump(" in body:
                flag(node, f"write_text of a YAML dump onto a config path ({receiver})")
    return problems


def run_check(
    argv: list[str] | None = None,
    *,
    read_text=None,
    parse_ast=None,
) -> tuple[int, str]:
    targets = [ROOT / a for a in (argv or [])] or [ROOT / current_path(t) for t in DEFAULT_TREES]
    files: list[Path] = []
    for t in targets:
        if t.is_dir():
            files.extend(p for p in t.rglob("*.py") if "node_modules" not in p.parts)
        elif t.suffix == ".py" and t.exists():
            files.append(t)
        elif not t.exists():
            return 2, f"{t} does not exist: a scan target that moved would be skipped in silence"
    problems: list[str] = []
    for f in sorted(set(files)):
        if f.resolve() in ALLOWED_FILES:
            continue
        src = read_text(f) if read_text is not None else f.read_text(encoding="utf-8-sig")
        rel = f.relative_to(ROOT).as_posix()
        in_config_module = bool(CONFIG_MODULE_RE.match(original_path(rel)))
        if not _may_contain_config_write(src, in_config_module):
            continue
        tree = parse_ast(f) if parse_ast is not None else None
        problems.extend(scan_file(f, src=src, tree=tree))
    if problems:
        lines = ["config.yaml must only be written through the comment-preserving writer:", *(f"  {p}" for p in problems)]
        return 1, "\n".join(lines)
    return 0, f"check_config_yaml_writers: OK ({len(files)} files)"


def main(argv: list[str]) -> int:
    rc, output = run_check(argv)
    print(output, file=sys.stderr if rc != 0 else sys.stdout)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
