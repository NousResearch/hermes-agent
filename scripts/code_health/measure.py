"""Measure a set of files in one tree (a revision or the working tree)."""

from __future__ import annotations

import ast
import gc
import io
import json
import multiprocessing
import re
import signal
import sys
import tempfile
import threading
import tokenize
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from hermes_agent.compat.paths import original_path
from scripts.code_health import py_rules, py_structure
from scripts.code_health.config import (
    RULES,
    RULES_BY_ID,
    in_scope,
    rule_applies,
    rule_applies_after_a_move,
)
from scripts.code_health.gitio import read_files
from scripts.code_health.guard_runner import available_cpus
from scripts.code_health.model import FileMeasure, Unit
from scripts.code_health.py_ast import tree_index
from scripts.code_health.ruff_runner import RuffFile, run_ruff
from scripts.code_health.ts_measure import measure_ts, resolve_typescript

_PATTERNS_FILE = Path("scripts/ci/profile_scope_patterns.json")
_FORK_MIN_PY = 24
_FORK_TIMEOUT_S = 900.0
_MAX_PY_WORKERS = 12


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


@dataclass
class _Side:
    root: Path
    contents: dict[str, str]
    applies: Callable
    py: list[str]
    ts: list[str]


_PyTask = tuple[int, str, str, Callable]
_LocalHit = tuple[str, str, int]
_PyResult = tuple[int, str, FileMeasure, py_structure.ScopeIndex | None, list[_LocalHit]]
_FORK_TASKS: list[_PyTask] = []
_FORK_CTX: py_rules.Ctx | None = None
_FORK_REGEX: list[tuple[str, re.Pattern[str], re.Pattern[str] | None]] = []


def _can_fork_parallel(py_count: int) -> bool:
    # Restrict fork to Linux: Windows lacks fork, and macOS frameworks can crash after fork().
    if py_count < _FORK_MIN_PY or not sys.platform.startswith("linux") or available_cpus() <= 1:
        return False
    # Never fork from a multi-threaded process (e.g. inside pytest or a threaded caller).
    if threading.active_count() > 1:
        return False
    return "fork" in multiprocessing.get_all_start_methods()


def _python_local(
    path: str,
    text: str,
    ctx: py_rules.Ctx,
    regex_rules: list[tuple[str, re.Pattern[str], re.Pattern[str] | None]],
    applies: Callable,
) -> tuple[FileMeasure, py_structure.ScopeIndex | None, list[_LocalHit]]:
    fm = FileMeasure(path, lines=text.splitlines())
    fm.metrics["FILE_LINES"] = len(fm.lines)
    fm.comments, comment_spans = _scan_python_comments(text)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(text)
    except SyntaxError as exc:
        fm.error = f"does not parse: {exc.msg} (line {exc.lineno})"
        return fm, None, []
    scopes = py_structure.measure_structure(fm, tree)
    local_hits: list[_LocalHit] = []
    active_ast = [(rule_id, checker) for rule_id, checker in py_rules.CHECKERS.items()
                  if applies(RULES_BY_ID[rule_id], fm.path)]
    if active_ast:
        rules_tree = py_rules.canonical_tree(tree)
        for rule_id, checker in active_ast:
            for row in sorted(set(checker(rules_tree, ctx))):
                local_hits.append((rule_id, scopes.scope(row), row))
    else:
        rules_tree = tree
    _collect_regex_hits(fm.path, scopes, text, rules_tree, regex_rules, applies, comment_spans, local_hits)
    return fm, scopes, local_hits


def _collect_regex_hits(
    path: str,
    scopes: py_structure.ScopeIndex,
    text: str,
    tree: ast.Module,
    regex_rules: list[tuple[str, re.Pattern[str], re.Pattern[str] | None]],
    applies: Callable,
    comment_spans: list[tuple[int, int, int]] | None,
    out: list[_LocalHit],
) -> None:
    code_lines: list[str] | None = None
    for rule_id, pattern, path_re in regex_rules:
        if not applies(RULES_BY_ID[rule_id], path):
            continue
        if path_re and not path_re.search(original_path(path)):
            continue
        if code_lines is None:
            code_lines = _executable_lines(text, tree, comment_spans)
        for index, line in enumerate(code_lines, start=1):
            if pattern.search(line):
                out.append((rule_id, scopes.scope(index), index))


def _attach_ruff(
    fm: FileMeasure,
    scopes: py_structure.ScopeIndex | None,
    local_hits: list[_LocalHit],
    ruff_file: RuffFile | None,
    applies: Callable,
) -> None:
    if scopes is None:
        return
    if ruff_file is None or ruff_file.errors:
        fm.error = "ruff could not measure it: " + "; ".join((ruff_file.errors if ruff_file else ["no result"])[:3])
    else:
        _own_complexity(fm, ruff_file.cc_by_line)
        for code, row in ruff_file.hits:
            if code in RULES_BY_ID and applies(RULES_BY_ID[code], fm.path):
                fm.add_hit(code, scopes.scope(row), row)
    # Record AST and regex hits after ruff hits to preserve original insertion order.
    for rule_id, scope, row in local_hits:
        fm.add_hit(rule_id, scope, row)


def _fork_worker_init() -> None:
    # Short-lived forked worker: let the parent handle Ctrl-C cleanly and skip cyclic GC before exit.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    gc.disable()


def _fork_py_worker(task_idx: int) -> _PyResult:
    assert _FORK_CTX is not None
    side_idx, path, text, applies = _FORK_TASKS[task_idx]
    fm, scopes, local_hits = _python_local(path, text, _FORK_CTX, _FORK_REGEX, applies)
    # Parent already holds the source text; drop lines before pickling back over the pipe.
    fm.lines = []
    return side_idx, path, fm, scopes, local_hits


def _materialize(stack: ExitStack, repo: Path, tree: str | None, contents: dict[str, str]) -> Path:
    if tree is None:
        return repo
    tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="code-health-"))
    root = Path(tmp)
    for path, text in contents.items():
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        # newline="": the blob's own line endings, so ruff's line numbers match the
        # AST's (Windows text mode would turn a CRLF blob into CR CR LF).
        dest.write_text(text, encoding="utf-8", newline="")
    return root


def _base_applies(active_rules: set[str] | frozenset[str] | None) -> Callable:
    if active_rules is None:
        return rule_applies_after_a_move

    def applies(rule, path: str) -> bool:
        return rule.id in active_rules and rule_applies_after_a_move(rule, path)

    return applies


class Measurer:
    def __init__(self, repo: Path, ruff: list[str], known_env: set[str],
                 first_party: frozenset[str], *, ts_dir: Path | None = None) -> None:
        self.repo = repo
        self.ruff = ruff
        self.ctx = py_rules.Ctx(known_env=known_env, first_party=first_party)
        self.regex_rules = _regex_rules(repo)
        self.ts_dir = ts_dir

    def measure(self, tree: str | None, paths: list[str]) -> dict[str, FileMeasure]:
        return self._measure(tree, paths, rule_applies)

    def measure_pair(
        self,
        base: str | None,
        base_paths: list[str],
        head: str | None,
        head_paths: list[str],
        *,
        active_rules: set[str] | frozenset[str] | None = None,
    ) -> tuple[dict[str, FileMeasure], dict[str, FileMeasure]]:
        """Measure base and head together so ruff, TypeScript, and Python AST work overlap."""
        scoped_base = [path for path in base_paths if in_scope(path)]
        scoped_head = [path for path in head_paths if in_scope(path)]
        if scoped_base and scoped_head and (base is not None or head is not None):
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_base = pool.submit(read_files, self.repo, base, scoped_base)
                f_head = pool.submit(read_files, self.repo, head, scoped_head)
                base_contents, head_contents = f_base.result(), f_head.result()
        else:
            base_contents = read_files(self.repo, base, scoped_base)
            head_contents = read_files(self.repo, head, scoped_head)
        with ExitStack() as stack:
            base_root = _materialize(stack, self.repo, base, base_contents)
            head_root = _materialize(stack, self.repo, head, head_contents)
            sides = [
                self._make_side(base_root, base_contents, _base_applies(active_rules)),
                self._make_side(head_root, head_contents, rule_applies),
            ]
            results = self._measure_sides(sides)
            return results[0], results[1]

    def _measure(self, tree: str | None, paths: list[str], applies: Callable) -> dict[str, FileMeasure]:
        scoped = [path for path in paths if in_scope(path)]
        contents = read_files(self.repo, tree, scoped)
        with ExitStack() as stack:
            root = _materialize(stack, self.repo, tree, contents)
            return self._measure_sides([self._make_side(root, contents, applies)])[0]

    @staticmethod
    def _make_side(root: Path, contents: dict[str, str], applies: Callable) -> _Side:
        py = sorted(p for p in contents if in_scope(p) == "py")
        ts = sorted(p for p in contents if in_scope(p) == "ts")
        return _Side(root=root, contents=contents, applies=applies, py=py, ts=ts)

    def _measure_sides(self, sides: list[_Side]) -> list[dict[str, FileMeasure]]:
        # Resolve TypeScript once before parallel workers or threads so npm cache install never races.
        resolved_ts = self.ts_dir
        if resolved_ts is None and any(side.ts for side in sides):
            resolved_ts = resolve_typescript(self.repo)
            self.ts_dir = resolved_ts

        py_tasks: list[_PyTask] = [
            (idx, path, side.contents[path], side.applies)
            for idx, side in enumerate(sides)
            for path in side.py
        ]
        # Largest files first so multi-core pools fill all CPUs at t=0 (LPT scheduling).
        py_tasks.sort(key=lambda item: (-len(item[2]), item[0], item[1]))

        ext_jobs: list[tuple[str, int, Path, list[str]]] = []
        for idx, side in enumerate(sides):
            if side.py:
                ext_jobs.append(("ruff", idx, side.root, side.py))
            if side.ts:
                ext_jobs.append(("ts", idx, side.root, side.ts))

        ts_sides = sum(1 for side in sides if side.ts)

        def _exec_ext(job: tuple[str, int, Path, list[str]]) -> tuple[str, int, dict]:
            kind, side_idx, root, paths = job
            if kind == "ruff":
                return kind, side_idx, run_ruff(self.ruff, root, paths)
            return kind, side_idx, measure_ts(self.repo, root, paths, ts_dir=resolved_ts, ts_sides=ts_sides)

        ruff_outs: dict[int, dict[str, RuffFile]] = {}
        ts_outs: dict[int, dict[str, dict]] = {}
        py_results: list[_PyResult]

        if _can_fork_parallel(len(py_tasks)):
            py_results = self._run_forked(py_tasks, ext_jobs, _exec_ext, ruff_outs, ts_outs)
            for side_idx, path, fm, _, _ in py_results:
                fm.lines = sides[side_idx].contents[path].splitlines()
        else:
            py_results = self._run_threaded(py_tasks, ext_jobs, _exec_ext, ruff_outs, ts_outs)

        out: list[dict[str, FileMeasure]] = [{} for _ in sides]
        for side_idx, path, fm, scopes, local_hits in py_results:
            side = sides[side_idx]
            _attach_ruff(fm, scopes, local_hits, ruff_outs.get(side_idx, {}).get(path), side.applies)
            out[side_idx][path] = fm
        for side_idx, side in enumerate(sides):
            ts_data = ts_outs.get(side_idx, {})
            for path in side.ts:
                fm = FileMeasure(path, lines=side.contents[path].splitlines())
                self._typescript(fm, ts_data.get(path))
                out[side_idx][path] = fm
        return out

    def _run_forked(
        self,
        py_tasks: list[_PyTask],
        ext_jobs: list[tuple[str, int, Path, list[str]]],
        exec_ext: Callable,
        ruff_outs: dict[int, dict[str, RuffFile]],
        ts_outs: dict[int, dict[str, dict]],
    ) -> list[_PyResult]:
        global _FORK_TASKS, _FORK_CTX, _FORK_REGEX
        _FORK_TASKS, _FORK_CTX, _FORK_REGEX = py_tasks, self.ctx, self.regex_rules
        workers = min(available_cpus(), _MAX_PY_WORKERS, max(2, len(py_tasks) // 4))
        chunksize = max(1, len(py_tasks) // (workers * 6))
        ctx = multiprocessing.get_context("fork")
        try:
            # ProcessPoolExecutor spawns all workers on submit and never respawns a dead worker,
            # avoiding the multiprocessing.Pool deadlock where a respawned worker inherits open
            # ruff/node pipe fds. BrokenProcessPool subclasses RuntimeError (exit 2 in cli.py).
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=ctx, initializer=_fork_worker_init
            ) as pool:
                try:
                    result_iter = pool.map(
                        _fork_py_worker, range(len(py_tasks)), timeout=_FORK_TIMEOUT_S, chunksize=chunksize
                    )
                    if ext_jobs:
                        with ThreadPoolExecutor(max_workers=len(ext_jobs)) as ext_pool:
                            for kind, side_idx, data in ext_pool.map(exec_ext, ext_jobs):
                                (ruff_outs if kind == "ruff" else ts_outs)[side_idx] = data
                    return list(result_iter)
                except BaseException as exc:
                    # __exit__ calls shutdown(wait=True); terminate workers so a timeout, tool
                    # failure, or Ctrl-C returns immediately instead of waiting on wedged workers.
                    terminate_workers = getattr(pool, "terminate_workers", None)
                    if callable(terminate_workers):
                        terminate_workers()
                    else:
                        for proc in list((getattr(pool, "_processes", None) or {}).values()):
                            proc.terminate()
                    if isinstance(exc, TimeoutError):
                        raise RuntimeError(
                            f"Python worker pool timed out after {_FORK_TIMEOUT_S:.0f}s"
                        ) from exc
                    raise
        finally:
            _FORK_TASKS, _FORK_CTX, _FORK_REGEX = [], None, []

    def _run_threaded(
        self,
        py_tasks: list[_PyTask],
        ext_jobs: list[tuple[str, int, Path, list[str]]],
        exec_ext: Callable,
        ruff_outs: dict[int, dict[str, RuffFile]],
        ts_outs: dict[int, dict[str, dict]],
    ) -> list[_PyResult]:
        if not ext_jobs:
            return [
                (side_idx, path, *_python_local(path, text, self.ctx, self.regex_rules, applies))
                for side_idx, path, text, applies in py_tasks
            ]
        with ThreadPoolExecutor(max_workers=len(ext_jobs)) as ext_pool:
            futures = [ext_pool.submit(exec_ext, job) for job in ext_jobs]
            py_results = [
                (side_idx, path, *_python_local(path, text, self.ctx, self.regex_rules, applies))
                for side_idx, path, text, applies in py_tasks
            ]
            for fut in futures:
                kind, side_idx, data = fut.result()
                (ruff_outs if kind == "ruff" else ts_outs)[side_idx] = data
            return py_results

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
