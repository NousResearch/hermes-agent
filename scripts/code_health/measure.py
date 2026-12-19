"""Measure a set of files in one tree (a revision or the working tree)."""

from __future__ import annotations

import ast
import io
import tokenize
import json
import re
import tempfile
import warnings
from pathlib import Path

from hermes_agent.compat.paths import original_path
from scripts.code_health import py_rules, py_structure
from scripts.code_health.config import RULES, RULES_BY_ID, in_scope, rule_applies, rule_applies_after_a_move
from scripts.code_health.gitio import read_files
from scripts.code_health.model import FileMeasure, Unit
from scripts.code_health.py_ast import tree_index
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


def _scan_python_comments(text: str) -> tuple[dict[int, str], list[tuple[int, int, int]] | None]:
    """Return ``(comments_by_line, comment_spans)`` in one tokenize pass.

    ``comment_spans`` is ``None`` when tokenization fails so ``_executable_lines`` fails closed.
    """
    if "#" not in text:
        return {}, []
    comments: dict[int, str] = {}
    spans: list[tuple[int, int, int]] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                line_no = tok.start[0]
                comments[line_no] = comments.get(line_no, "") + tok.string
                spans.append((line_no, tok.start[1], tok.end[1]))
    except (tokenize.TokenError, SyntaxError):
        return comments, None  # unparseable source has no AST findings to waive either
    return comments, spans


# Characters str.splitlines() breaks on; never blanked, so the blanked text keeps its line numbers.
_LINE_BREAKS = frozenset("\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029")
_EXOTIC_BREAKS = ("\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029")


def _blank_span(line: str, start: int, end: int | None = None) -> str:
    stop = len(line) if end is None else end
    if stop <= start:
        return line
    if end is None:
        while stop > start and line[stop - 1] in _LINE_BREAKS:
            stop -= 1
    segment = line[start:stop]
    if "\n" in segment or "\r" in segment or any(ch in segment for ch in _EXOTIC_BREAKS):
        blanked = "".join(ch if ch in _LINE_BREAKS else " " for ch in segment)
    else:
        blanked = " " * (stop - start)
    return line[:start] + blanked + line[stop:]


def _char_col(line: str, byte_col: int) -> int:
    # ast columns are UTF-8 byte offsets; ASCII lines match 1:1.
    if line.isascii():
        return byte_col
    return len(line.encode("utf-8")[:byte_col].decode("utf-8", "ignore"))


def _executable_lines(
    text: str,
    tree: ast.Module,
    comment_spans: list[tuple[int, int, int]] | None,
) -> list[str]:
    """``text.splitlines()`` with comments and string statements blanked out.

    The profile regex rules describe operations (`env = os.environ.copy()`), so a comment or a
    docstring that mentions one must not count as doing it. String literals inside code stay:
    `os.getenv("DISCORD_TOKEN")` is matched by its argument.
    """
    if comment_spans is None:
        return text.splitlines()  # fail closed: every line stays visible to the rules
    orig_lines = io.StringIO(text).readlines()  # ast/tokenize line numbering
    lines = list(orig_lines)
    for line_no, start, end in comment_spans:
        lines[line_no - 1] = _blank_span(lines[line_no - 1], start, end)
    for node in tree_index(tree).str_stmts:
        last = node.end_lineno or node.lineno
        end = _char_col(orig_lines[last - 1], node.end_col_offset or 0)
        start = _char_col(orig_lines[node.lineno - 1], node.col_offset)
        if last == node.lineno:
            lines[node.lineno - 1] = _blank_span(lines[node.lineno - 1], start, end)
            continue
        lines[node.lineno - 1] = _blank_span(lines[node.lineno - 1], start)
        for line_no in range(node.lineno + 1, last):
            lines[line_no - 1] = _blank_span(lines[line_no - 1], 0)
        lines[last - 1] = _blank_span(lines[last - 1], 0, end)
    return "".join(lines).splitlines()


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
        scoped = [path for path in paths if in_scope(path)]
        contents = read_files(self.repo, tree, scoped)
        if tree is None:
            return self._measure_in(self.repo, contents, applies)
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
        fm.metrics["FILE_LINES"] = len(fm.lines)
        fm.comments, comment_spans = _scan_python_comments(text)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(text)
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
        active_ast = [(rule_id, checker) for rule_id, checker in py_rules.CHECKERS.items()
                      if applies(RULES_BY_ID[rule_id], fm.path)]
        if active_ast:
            rules_tree = py_rules.canonical_tree(tree)
            for rule_id, checker in active_ast:
                for row in sorted(set(checker(rules_tree, self.ctx))):
                    fm.add_hit(rule_id, scopes.scope(row), row)
        else:
            rules_tree = tree
        self._regex(fm, scopes, text, rules_tree, applies, comment_spans)

    def _regex(
        self,
        fm: FileMeasure,
        scopes,
        text: str,
        tree: ast.Module,
        applies,
        comment_spans: list[tuple[int, int, int]] | None,
    ) -> None:
        code_lines: list[str] | None = None
        for rule_id, pattern, path_re in self.regex_rules:
            if not applies(RULES_BY_ID[rule_id], fm.path):
                continue
            if path_re and not path_re.search(original_path(fm.path)):
                continue
            if code_lines is None:
                code_lines = _executable_lines(text, tree, comment_spans)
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
