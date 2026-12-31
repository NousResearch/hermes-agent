"""Measure a set of files in one tree (a revision or the working tree)."""

from __future__ import annotations

import ast
import codecs
import io
import json
import re
import tempfile
import tokenize
import warnings
from pathlib import Path

from hermes_agent.compat.paths import original_path
from scripts.code_health import py_rules, py_structure
from scripts.code_health.config import (
    REDUNDANT_WAIVER,
    RULES,
    RULES_BY_ID,
    in_scope,
    rule_applies,
    rule_applies_after_a_move,
)
from scripts.code_health.gitio import read_source
from scripts.code_health.model import FileMeasure, Unit
from scripts.code_health.report import waived_rules, without_waiver
from scripts.code_health.ruff_runner import run_ruff
from scripts.code_health.ts_measure import measure_ts

_PATTERNS_FILE = Path("scripts/ci/profile_scope_patterns.json")


def _regex_rules(repo: Path) -> list[tuple[str, re.Pattern[str], re.Pattern[str] | None]]:
    data = json.loads((repo / _PATTERNS_FILE).read_text(encoding="utf-8-sig"))
    by_id = {p["id"]: p for p in data["patterns"]}
    out = []
    for rule in RULES:
        if rule.source != "regex":
            continue
        pat = by_id[rule.pattern_id]
        path_re = re.compile(pat["path_regex"]) if pat.get("path_regex") else None
        out.append((rule.id, re.compile(pat["pattern_regex"]), path_re))
    return out


def _own_complexity(fm: FileMeasure, cc_by_line: dict[int, int]) -> None:
    """Ruff's C901 for a function includes every nested def; subtract the direct children so
    each function carries only its own branches (nested defs are separate units)."""
    full = {q: cc_by_line[u.line] for q, u in fm.units.items() if u.line in cc_by_line}
    own = dict(full)
    for qual, unit in fm.units.items():
        if unit.parent in own and qual in full:
            own[unit.parent] -= full[qual]
    for qual, value in own.items():
        fm.units[qual].metrics["CC"] = value


def _python_comments(text: str) -> dict[int, str]:
    comments: dict[int, str] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                comments[tok.start[0]] = comments.get(tok.start[0], "") + tok.string
    except (tokenize.TokenError, SyntaxError):
        pass  # unparseable source has no AST findings to waive either
    return comments


def _physical_lines(text: str) -> list[str]:
    """``text`` split where Python, ruff and an editor split it. ``str.splitlines`` also breaks on form
    feeds and U+2028, which shifts every later line number."""
    lines = re.split(r"\r\n|\r|\n", text)
    return lines if lines[-1] else lines[:-1]


# Characters str.splitlines() breaks on; never blanked, so the blanked text keeps its line numbers.
_LINE_BREAKS = frozenset("\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029")


def _string_statements(tree: ast.Module):
    """Docstrings and other bare string statements: prose, never executed."""
    for node in ast.walk(tree):
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            yield node


def _executable_lines(text: str, tree: ast.Module) -> list[str]:
    """``_physical_lines(text)`` with comments and string statements blanked out.

    The profile regex rules describe operations (`env = os.environ.copy()`), so a comment or a
    docstring that mentions one must not count as doing it. String literals inside code stay:
    `os.getenv("DISCORD_TOKEN")` is matched by its argument.
    """
    rows = [list(line) for line in io.StringIO(text).readlines()]  # ast/tokenize line numbering

    def blank(line: int, start: int, end: int | None = None) -> None:
        row = rows[line - 1]
        for col in range(start, len(row) if end is None else end):
            if row[col] not in _LINE_BREAKS:
                row[col] = " "

    def char_col(line: int, byte_col: int) -> int:  # ast columns are UTF-8 byte offsets
        return len("".join(rows[line - 1]).encode("utf-8")[:byte_col].decode("utf-8", "ignore"))

    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                blank(tok.start[0], tok.start[1], tok.end[1])
    except (tokenize.TokenError, SyntaxError):
        return _physical_lines(text)  # fail closed: every line stays visible to the rules
    for node in _string_statements(tree):
        last = node.end_lineno or node.lineno
        end = char_col(last, node.end_col_offset or 0)
        if last == node.lineno:
            blank(node.lineno, char_col(node.lineno, node.col_offset), end)
            continue
        blank(node.lineno, char_col(node.lineno, node.col_offset))
        for line in range(node.lineno + 1, last):
            blank(line, 0)
        blank(last, 0, end)
    return _physical_lines("".join("".join(row) for row in rows))


# Each rule's own directive, naming no code: beside code, and the forms that cover a whole file from a line
# of their own. The other way round (`# noqa` alone on a line, `# ruff: noqa` beside code) suppresses nothing.
_NO_CODE = r"(?=\s*$|\s+[^\s:\[])"  # `noqa : F401` and `ignore [rule]` name one, `noqa-like` is a word
_BLANKET = {"PGH003": r"#\s*(?:type:|pyright:|ty\s*:)\s*ignore" + _NO_CODE, "PGH004": r"#\s*(?i:noqa)" + _NO_CODE}
_BLANKET_FILE = {"PGH003": r"#\s*(?:type:|ty\s*:)\s*ignore(?:\s*$|\s+[#(-])", "PGH004": r"#\s*(?:ruff|flake8)\s*:\s*(?i:noqa)" + _NO_CODE}
# What may stand before it: the other kind of suppression, with nothing else said. A second one of the same kind
# is prose, because the tool has already taken the first.
_BEFORE = {"PGH003": r"(?:#\s*(?i:noqa)(?:\s*:\s*[A-Z]+\d+(?:[,\s]+[A-Z]+\d+)*)?\s*)?",
           "PGH004": r"(?:#\s*(?:type|pyright|ty):\s*ignore(?:\s*\[[^\]]*\])?\s*)*"}


def _suppresses(fm: FileMeasure, code: str, line: int) -> bool:
    """Whether the comment on ``line`` opens with the blanket suppression ``code`` is about. Ruff's own rules
    of these names also report prose that mentions one; here a directive that follows prose is let through."""
    comment = fm.comments.get(line, "")
    if fm.code_line(line):
        return bool(re.match(_BEFORE[code] + _BLANKET[code], comment))
    # Type checkers honour the file-wide form above the first code only.
    return bool(re.match(_BLANKET_FILE[code], comment)) and (
        code == "PGH004" or not any(fm.code_line(n) for n in range(1, line)))


def _declares_encoding(text: str) -> bool:
    """Whether Python reads this source in an encoding other than UTF-8."""
    head = "".join(line + "\n" for line in text.split("\n", 2)[:2]).encode("utf-8", "surrogatepass")
    encoding = tokenize.detect_encoding(io.BytesIO(head).readline)[0]
    return codecs.lookup(encoding).name not in ("utf-8", "utf-8-sig")


def redundant_waivers(fm: FileMeasure, applies) -> list[tuple[int, str]]:
    """(line, rule) of each one-rule allow comment whose rule judges this file and has no hit in it.

    Narrow on purpose, because a tool may fix these unattended. Editing the comment cannot change
    the program, and with no hit in the file no finding loses its waiver. Left alone: a rule that hits
    elsewhere in the file (the comment may only be misplaced), a rule out of scope here, a comment naming
    several rules, a file that declares another encoding or holds inline metadata (``# /// script``, whose
    comments are data), a reason that reads as a directive once it stands alone (``noqa``), a size metric, and HX002, whose verdict depends on the base revision's names.
    """
    if _declares_encoding("\n".join(fm.lines[:2])) or any(c.startswith("# /// ") for c in fm.comments.values()):
        return []
    hit_rules = {hit.rule for hit in fm.hits}
    named = ((line, waived_rules(comment)[0]) for line, comment in fm.comments.items())
    return [(line, rules[0]) for line, rules in named
            if len(rules) == 1 and rules[0] in RULES_BY_ID and rules[0] not in hit_rules and rules[0] != "HX002"
            and applies(RULES_BY_ID[rules[0]], fm.path) and without_waiver(fm.comments[line]) is not None]


class Measurer:
    def __init__(self, repo: Path, ruff: list[str], known_env: set[str],
                 first_party: frozenset[str]) -> None:
        self.repo = repo
        self.ruff = ruff
        self.ctx = py_rules.Ctx(known_env=known_env, first_party=first_party)
        self.regex_rules = _regex_rules(repo)

    def measure(self, tree: str | None, paths: list[str]) -> dict[str, FileMeasure]:
        return self._measure(tree, paths, rule_applies)

    def measure_base(self, tree: str | None, paths: list[str]) -> dict[str, FileMeasure]:
        """The base side of a comparison: hits are counted outside a rule's ``include`` scope too
        (``rule_applies_after_a_move``)."""
        return self._measure(tree, paths, rule_applies_after_a_move)

    def _measure(self, tree: str | None, paths: list[str], applies) -> dict[str, FileMeasure]:
        contents, unreadable = {}, {}
        for path in paths:
            source = read_source(self.repo, tree, path) if in_scope(path) else None
            if source:
                contents[path] = source[0]
                if source[1] and in_scope(path) == "py":
                    unreadable[path] = source[1]
        for path in unreadable:
            del contents[path]
        failed = {path: FileMeasure(path, error=f"Python cannot read it: {why}") for path, why in unreadable.items()}
        if tree is not None:
            return {**self._measure_copies(contents, applies), **failed}
        # Ruff reads UTF-8 only, so a file in another declared encoding gets a decoded copy.
        recoded = {path: text for path, text in contents.items() if _declares_encoding(text)}
        in_place = {path: text for path, text in contents.items() if path not in recoded}
        return {**self._measure_in(self.repo, in_place, applies), **self._measure_copies(recoded, applies), **failed}

    def _measure_copies(self, contents: dict[str, str], applies) -> dict[str, FileMeasure]:
        with tempfile.TemporaryDirectory(prefix="code-health-") as tmp:
            root = Path(tmp)
            for path, text in contents.items():
                dest = root / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                # newline="": the blob's own line endings, so ruff's line numbers match the
                # AST's (Windows text mode would turn a CRLF blob into CR CR LF).
                dest.write_text(text, encoding="utf-8", newline="")
            return self._measure_in(root, contents, applies)

    def _measure_in(self, root: Path, contents: dict[str, str], applies) -> dict[str, FileMeasure]:
        result = {path: FileMeasure(path, lines=text.splitlines()) for path, text in contents.items()}
        py = sorted(p for p in contents if in_scope(p) == "py")
        ts = sorted(p for p in contents if in_scope(p) == "ts")
        ruff_out = run_ruff(self.ruff, root, py) if py else {}
        for path in py:
            self._python(result[path], contents[path], ruff_out.get(path), applies)
        ts_out = measure_ts(self.repo, root, ts) if ts else {}
        for path in ts:
            self._typescript(result[path], ts_out.get(path))
        return result

    def _python(self, fm: FileMeasure, text: str, ruff_file, applies) -> None:
        fm.lines = _physical_lines(text)
        fm.metrics["FILE_LINES"] = len(fm.lines)
        fm.comments = _python_comments(text)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(text)
                rules_tree = py_rules.canonical_tree(ast.parse(text))
        except SyntaxError as exc:
            fm.error = f"does not parse: {exc.msg} (line {exc.lineno})"
            return
        scopes = py_structure.measure_structure(fm, tree)
        if ruff_file is None or ruff_file.errors:
            fm.error = "ruff could not measure it: " + "; ".join((ruff_file.errors if ruff_file else ["no result"])[:3])
        else:
            _own_complexity(fm, ruff_file.cc_by_line)
            for code, row in ruff_file.hits:
                if code in RULES_BY_ID and applies(RULES_BY_ID[code], fm.path):
                    fm.add_hit(code, scopes.scope(row), row)
        for rule_id, checker in py_rules.CHECKERS.items():
            if applies(RULES_BY_ID[rule_id], fm.path):
                for row in sorted(set(checker(rules_tree, self.ctx))):
                    fm.add_hit(rule_id, scopes.scope(row), row)
        for code in _BLANKET:
            for row in fm.comments if applies(RULES_BY_ID[code], fm.path) else ():
                if _suppresses(fm, code, row):
                    # Told apart by line, not by the code beside them, which a rename may change.
                    fm.add_hit(code, scopes.scope(row), row, code)
        self._regex(fm, scopes, text, tree, applies)
        if fm.error is None:  # without ruff's hits every ruff waiver would look redundant
            for row, rule_id in redundant_waivers(fm, applies):
                fm.add_hit(REDUNDANT_WAIVER, scopes.scope(row), row, f"{rule_id} {fm.comments[row]}")

    def _regex(self, fm: FileMeasure, scopes, text: str, tree: ast.Module, applies) -> None:
        code_lines: list[str] | None = None
        for rule_id, pattern, path_re in self.regex_rules:
            if not applies(RULES_BY_ID[rule_id], fm.path):
                continue
            if path_re and not path_re.search(original_path(fm.path)):
                continue
            if code_lines is None:
                code_lines = _executable_lines(text, tree)
            for index, line in enumerate(code_lines, start=1):
                if pattern.search(line):
                    fm.add_hit(rule_id, scopes.scope(index), index)

    @staticmethod
    def _typescript(fm: FileMeasure, data: dict | None) -> None:
        fm.metrics["FILE_LINES"] = len(fm.lines)
        if data is None or "error" in data:
            fm.error = (data or {}).get("error", "the TypeScript measurer returned nothing for it")
            return
        fm.comments = {line: text for line, text in data.get("comments", [])}
        for unit in data.get("units", []):
            fm.units[unit["q"]] = Unit(
                qualname=unit["q"],
                line=unit["line"],
                metrics={"CC": unit["cc"], "FUNC_LINES": unit["lines"], "NESTING": unit["nesting"]},
                body_hash=unit["hash"],
                end_line=unit.get("end"),
            )
