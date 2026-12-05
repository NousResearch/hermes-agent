#!/usr/bin/env python3
"""Mechanical contracts for the always-on instruction files (AGENTS.md) and code shape.

Every check here replaces a prose rule that a reader had to remember. The prose can
then shrink to a pointer at the check name.

Checks
  size            AGENTS.md is delivered by agent/subdirectory_hints.py with a hard
                  32k-char ceiling (head/tail truncation past it). A doc larger than
                  the ceiling cannot be fully read, so the cap is enforced, not advised.
                  Area docs are additionally ratcheted against a baseline: they may shrink,
                  never grow.
  paths           Every backticked repo path in an AGENTS.md must resolve (file, dir, or
                  unique basename). Catches the "moved a symbol, left 23 stale docs" class.
  symbols         Backticked `name()` / `name` symbols that look first-party must exist in
                  the tree. Advisory: external API names are reported but do not fail.
  filesize        A .py file over 2,000 lines may not grow past its baseline (+2%). New
                  files may not be born over the limit. Grandfathered offenders are listed.
  elif-ladder     No if/elif chain of >= 4 branches comparing one expression to literals
                  (dispatch belongs in a table).
  argv-substring  No `"literal" in <cmdline-ish name>` process-identity inference.
  hermes-literal  No new `~/.hermes` path literal in core dirs; existing offenders are
                  baselined by file.

Usage
    python scripts/ci/check_agent_docs.py [--root .] [--baseline PATH] [--strict]
                                         [--json out.json] [--write-baseline]
Exit 0 advisory, 1 with --strict on any failure.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

HINT_CHAR_CAP = 32_000          # agent/subdirectory_hints.py::_MAX_HINT_CHARS
MAX_FILE_LINES = 2_000          # AGENTS.md "Don't recreate god files"
FILE_GROWTH_ALLOWANCE = 0.02    # a grandfathered file may not grow more than 2%
MAX_ELIF_BRANCHES = 4           # "No if/elif ladders >= 4 branches"
CORE_DIRS = ("agent", "gateway", "hermes_cli", "tools", "plugins", "cron",
             "tui_gateway", "acp_adapter", "hermes_platform", "hermes")
SKIP_PARTS = {"node_modules", "venv", ".venv", "__pycache__", ".git", "dist", "build",
              "optional-skills", "evals"}
BACKTICK = re.compile(r"`([^`\n]{2,160})`")
PATHISH = re.compile(r"^[\w./-]+/[\w./-]*\w\.\w+$|^[\w.-]+\.(py|ts|tsx|js|mjs|json|ya?ml|toml|sh|md|ps1)$")
SYMBOLISH = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)(\(\))?$")
ARGV_NAMES = re.compile(r"(cmdline|cmd_line|argv)$", re.I)
PATH_FUNCS = {"Path", "expanduser", "join", "open", "exists", "is_dir", "is_file",
              "resolve", "absolute", "PurePath", "PosixPath", "WindowsPath"}


def iter_agents_docs(root: Path) -> list[Path]:
    docs = [root / "AGENTS.md"]
    docs += sorted(p for p in root.glob("*/AGENTS.md"))
    docs += sorted(p for p in root.glob("*/*/AGENTS.md"))
    return [p for p in docs
            if p.exists() and not any(part in SKIP_PARTS for part in p.relative_to(root).parts)]


def python_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for d in CORE_DIRS:
        base = root / d
        if not base.is_dir():
            continue
        for p in base.rglob("*.py"):
            if not any(part in SKIP_PARTS for part in p.parts):
                out.append(p)
    return out


def load_baseline(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def check_size(docs: list[Path], root: Path, baseline: dict) -> list[dict]:
    findings = []
    base = baseline.get("agents_md_chars", {})
    for doc in docs:
        rel = doc.relative_to(root).as_posix()
        n = len(doc.read_text(encoding="utf-8", errors="replace"))
        if n > HINT_CHAR_CAP:
            findings.append({"check": "size", "path": rel, "value": n,
                             "detail": f"{n} chars > {HINT_CHAR_CAP} delivery cap "
                                       f"(the tail never reaches the model)"})
        prev = base.get(rel)
        if prev is not None and n > prev:
            findings.append({"check": "size-growth", "path": rel, "value": n,
                             "detail": f"grew {prev} -> {n} chars (ratchet: shrink only)"})
    return findings


def resolve_path(root: Path, doc: Path, token: str, all_paths: list[str]) -> bool:
    t = token.strip().strip("()")
    if t.startswith(("http://", "https://", "~", "/")):
        return True
    if any(ch in t for ch in "*<>{}$") or "…" in t or "..." in t:
        return True  # prose placeholder, not a path claim
    if "._" in t or t.startswith(("HERMES_", "your_", "references/")) \
            or any(seg.startswith("your_") for seg in t.split("/")):
        return True  # symbol / env-rooted runtime path / template name / skill-relative ref
    if "/" not in t:
        # bare filename: a claim only if the repo has a file of that name
        return True
    if (root / t).exists() or (doc.parent / t).exists():
        return True
    if any(p.endswith("/" + t.lstrip("./")) for p in all_paths):
        return True
    parent = (root / t).parent
    if parent.is_dir() and any(parent.glob(Path(t).name)):
        return True
    return False


def collect_defined_names(root: Path) -> set[str]:
    """Every identifier the tree defines, for the advisory symbol check."""
    names: set[str] = set()
    for d in CORE_DIRS + ("tests", "scripts"):
        base = root / d
        if not base.is_dir():
            continue
        for p in base.rglob("*.py"):
            if any(part in SKIP_PARTS for part in p.parts):
                continue
            try:
                tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(node.name)
                elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    names.add(node.id)
                elif isinstance(node, ast.arg):
                    names.add(node.arg)
                elif isinstance(node, ast.Attribute):
                    names.add(node.attr)
    return names


def check_paths(docs: list[Path], root: Path) -> tuple[list[dict], list[dict]]:
    all_paths: list[str] = []
    defined_names = collect_defined_names(root)
    for d in CORE_DIRS + ("tests", "scripts", "skills", "website", "apps", "ui-tui"):
        base = root / d
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if p.is_file() and not any(part in SKIP_PARTS for part in p.parts):
                all_paths.append(p.relative_to(root).as_posix())
    findings, advisory = [], []
    for doc in docs:
        rel = doc.relative_to(root).as_posix()
        for lineno, line in enumerate(doc.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if line.lstrip().startswith(("```", "|")):
                continue
            for token in BACKTICK.findall(line):
                if PATHISH.search(token) and not resolve_path(root, doc, token, all_paths):
                    findings.append({"check": "paths", "path": rel, "line": lineno,
                                     "detail": f"`{token}` does not resolve"})
                elif token.endswith("()") and SYMBOLISH.match(token):
                    name = token[:-2].split(".")[-1]
                    if len(name) > 3 and name not in defined_names:
                        advisory.append({"check": "symbols", "path": rel, "line": lineno,
                                         "detail": f"`{token}` is not defined anywhere in the tree"})
    return findings, advisory


def check_file_size(root: Path, files: list[Path], baseline: dict) -> list[dict]:
    findings = []
    base = baseline.get("file_lines", {})
    for p in files:
        rel = p.relative_to(root).as_posix()
        try:
            n = sum(1 for _ in p.open("rb"))
        except OSError:
            continue
        prev = base.get(rel)
        if prev is None and n > MAX_FILE_LINES:
            findings.append({"check": "filesize", "path": rel, "value": n,
                             "detail": f"new file is {n} lines (> {MAX_FILE_LINES}); split before merging"})
        elif prev is not None and n > max(MAX_FILE_LINES, int(prev * (1 + FILE_GROWTH_ALLOWANCE))):
            findings.append({"check": "filesize", "path": rel, "value": n,
                             "detail": f"{prev} -> {n} lines; grandfathered files may not grow"})
    return findings


def _ladder_count(p: Path) -> tuple[int, int]:
    """(number of literal-key ladders, first ladder line) for one file."""
    try:
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return 0, 0
    heads = []
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        parent = parents.get(id(node))
        if isinstance(parent, ast.If) and len(parent.orelse) == 1 and parent.orelse[0] is node:
            continue  # continuation of a chain already measured at its head
        branches, cur = 1, node
        while len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
            branches += 1
            cur = cur.orelse[0]
        if branches >= MAX_ELIF_BRANCHES and _literal_chain(node):
            heads.append(node.lineno)
    heads.sort()
    return len(heads), (heads[0] if heads else 0)


def check_elif(root: Path, files: list[Path], baseline: dict) -> list[dict]:
    """Report only new ladders: the per-file count is ratcheted against the baseline."""
    findings = []
    known = baseline.get("elif_ladders", {})
    for p in files:
        rel = p.relative_to(root).as_posix()
        count, first = _ladder_count(p)
        prev = known.get(rel, 0)
        if count > prev:
            findings.append({"check": "elif-ladder", "path": rel, "line": first,
                             "detail": f"{count} literal-key ladder(s), baseline {prev}; use a table"})
    return findings


def _cmp_key(node: ast.If) -> set[str]:
    t = node.test
    if not isinstance(t, ast.Compare) or len(t.ops) != 1:
        return set()
    if not isinstance(t.ops[0], (ast.Eq, ast.NotEq)):
        return set()
    sides = [t.left, t.comparators[0]]
    if any(isinstance(s, ast.Constant) and isinstance(s.value, str) for s in sides):
        return {ast.dump(t.left)}
    return set()


def _literal_chain(node: ast.If) -> bool:
    keys, cur = set(), node
    while True:
        keys |= _cmp_key(cur)
        if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
            cur = cur.orelse[0]
        else:
            break
    return len(keys) == 1


def check_argv(root: Path, files: list[Path], baseline: dict) -> list[dict]:
    """Only foreign-process cmdlines, and only non-flag literals: that is the bug class.

    `'--flag' in sys.argv` is own-process argument parsing, not identity inference.
    Existing offenders are baselined so the check fails only on new ones.
    """
    known = set(baseline.get("argv_substrings", []))
    findings = []
    pat = re.compile(r'"([^"\-][^"]{2,})"\s+(?:not\s+)?in\s+([A-Za-z_][\w.]*)')
    for p in files:
        rel = p.relative_to(root).as_posix()
        for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            for m in pat.finditer(line):
                var = m.group(2).split(".")[-1]
                if re.fullmatch(r"(cmdline|cmd_line)", var, re.I):
                    key = f"{rel}::{m.group(1)}"
                    if key not in known:
                        findings.append({"check": "argv-substring", "path": rel, "line": lineno,
                                         "detail": f'substring identity `{m.group(1)!r} in {m.group(2)}`; '
                                                   f"use the canonical matcher"})
    return findings


def _argv_keys(root: Path, files: list[Path]) -> list[str]:
    pat = re.compile(r'"([^"\-][^"]{2,})"\s+(?:not\s+)?in\s+([A-Za-z_][\w.]*)')
    keys = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lstrip().startswith("#"):
                continue
            for m in pat.finditer(line):
                if re.fullmatch(r"(cmdline|cmd_line)", m.group(2).split(".")[-1], re.I):
                    keys.append(f"{rel}::{m.group(1)}")
    return sorted(set(keys))


def _test_source_reads(root: Path) -> list[str]:
    """tests/** lines that read a source file's TEXT (shape tests, not behaviour tests)."""
    hits = []
    tests_dir = root / "tests"
    if not tests_dir.is_dir():
        return hits
    pat = re.compile(r"(read_text\(|\.read\(\)|open\()")
    src = re.compile(r"[\"'][^\"']*\.(py|ts|tsx|js|jsx)[\"']")
    for p in tests_dir.rglob("*.py"):
        if any(part in SKIP_PARTS for part in p.parts):
            continue
        for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            if pat.search(line) and src.search(line):
                hits.append(f"{p.relative_to(root).as_posix()}:{lineno}")
    return hits


def check_test_source_reads(root: Path, baseline: dict) -> list[dict]:
    known = set(baseline.get("test_source_reads", []))
    findings = []
    for hit in _test_source_reads(root):
        if hit not in known:
            path, line = hit.rsplit(":", 1)
            findings.append({"check": "test-source-read", "path": path, "line": int(line),
                             "detail": "reads source TEXT; extract the logic into a pure function "
                                       "and test that instead"})
    return findings


def check_hermes_literal(root: Path, files: list[Path], baseline: dict) -> list[dict]:
    """Only flag literals used to BUILD a path, not prose, errors, or comparisons."""
    known = set(baseline.get("hermes_literal_files", []))
    findings = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        hits: list[int] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else (
                func.attr if isinstance(func, ast.Attribute) else "")
            if name not in PATH_FUNCS:
                continue
            for arg in [*node.args, *(kw.value for kw in node.keywords)]:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) \
                        and "~/.hermes" in arg.value:
                    hits.append(arg.lineno)
        if hits and rel not in known:
            findings.append({"check": "hermes-literal", "path": rel, "line": min(hits),
                             "detail": "new `~/.hermes` path literal; use get_hermes_home() "
                                       "or add the file to the baseline with a reason"})
    return findings


def build_baseline(docs: list[Path], files: list[Path], root: Path) -> dict:
    return {
        "agents_md_chars": {d.relative_to(root).as_posix(): len(d.read_text(encoding="utf-8", errors="replace"))
                            for d in docs},
        "file_lines": {p.relative_to(root).as_posix(): sum(1 for _ in p.open("rb"))
                       for p in files
                       if sum(1 for _ in p.open("rb")) > MAX_FILE_LINES},
        "hermes_literal_files": sorted({f["path"] for f in check_hermes_literal(root, files, {})}),
        "elif_ladders": {p.relative_to(root).as_posix(): _ladder_count(p)[0]
                         for p in files if _ladder_count(p)[0]},
        "argv_substrings": _argv_keys(root, files),
        "test_source_reads": _test_source_reads(root),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--baseline", default="scripts/ci/agent_docs_baseline.json")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--json", default="")
    ap.add_argument("--write-baseline", action="store_true")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    baseline_path = Path(args.baseline)
    if not baseline_path.is_absolute():
        baseline_path = root / baseline_path
    docs = iter_agents_docs(root)
    files = python_files(root)

    if args.write_baseline:
        baseline_path.write_text(json.dumps(build_baseline(docs, files, root), indent=2) + "\n")
        print(f"wrote {baseline_path}")
        return 0

    baseline = load_baseline(baseline_path)
    findings, advisory = [], []
    findings += check_size(docs, root, baseline)
    p_find, p_adv = check_paths(docs, root)
    findings += p_find
    advisory += p_adv
    findings += check_file_size(root, files, baseline)
    findings += check_elif(root, files, baseline)
    findings += check_argv(root, files, baseline)
    findings += check_test_source_reads(root, baseline)
    findings += check_hermes_literal(root, files, baseline)

    report = {
        "docs": len(docs),
        "python_files": len(files),
        "findings": findings,
        "advisory": advisory,
        "by_check": {},
    }
    for f in findings:
        report["by_check"][f["check"]] = report["by_check"].get(f["check"], 0) + 1
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))

    for f in findings:
        loc = f'{f["path"]}:{f["line"]}' if f.get("line") else f["path"]
        print(f'FAIL [{f["check"]}] {loc}  {f["detail"]}')
    print(f"\n{len(docs)} AGENTS.md, {len(files)} py files, {len(findings)} findings, "
          f'{len(advisory)} advisory')
    return 1 if (args.strict and findings) else 0


if __name__ == "__main__":
    sys.exit(main())
