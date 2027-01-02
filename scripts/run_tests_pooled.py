"""Pooled persistent-worker batching for ``scripts/run_tests_parallel.py``.

Groups unit-test files into bounded multi-file pytest subprocesses so Python
startup and conftest imports are amortized across ~25-30 files while keeping
isolation guarantees intact:

* **Pytest 9.1.1 CLI-order fix:** Every batch sorts its CLI paths deepest-first
  (``(-rel.count("/"), rel)``), so a shallower or root ``tests/test_*.py`` path
  never precedes a deeper subdirectory file and pytest never drops a
  subdirectory ``conftest.py``.
* **Strict quarantine:** Process-signal/hang files (``ISOLATED_FILES``) and
  files that import or call ``importlib.reload`` (including ``from importlib
  import reload``, aliased imports, and ``getattr(importlib, "reload")``) or
  ``_reset_modules`` run in isolated per-file subprocesses.
* **Exact per-file durations:** Each pooled worker writes a lightweight JSON
  report (``HERMES_TEST_POOLED_REPORT``, read by ``tests/_fixtures/pooled_hooks.py``)
  so ``test_durations.json`` stays accurate for LPT slicing and timeout scaling.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import Future
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from scripts.run_tests import slots
from scripts.run_tests.evidence import TAIL_LINES, collected_nothing, tail

# Strictly ratcheted quarantine: tests that send process-group signals, spawn
# interactive TTY loops, or intentionally wedge the interpreter in a pooled run.
ISOLATED_FILES: frozenset[str] = frozenset({
    "tests/agent/test_review_engine.py",
    "tests/agent/test_shell_hooks_tree_kill.py",
    "tests/gateway/test_restart_drain.py",
    "tests/hermes_cli/test_cli_output.py",
    "tests/hermes_cli/test_update_pause_step_interruptions.py",
    "tests/hermes_cli/test_update_wedged_gateway.py",
})

DEFAULT_BATCH_SIZE = 30
DEFAULT_MAX_BATCH_SECONDS = 90.0
DEFAULT_SOLO_THRESHOLD_SECONDS = 25.0


@dataclass(frozen=True)
class FileOutcome:
    """Single-file result emitted into ``run_tests_parallel.py``'s shared collector."""

    file: Path
    rc: int
    output: str
    summary: dict[str, int]
    wall_s: float


def _rel_posix(path: Path, repo_root: Path) -> str:
    try:
        return path.relative_to(repo_root).as_posix()
    except ValueError:
        return path.as_posix()


def _is_killed_or_timed_out(rc: int) -> bool:
    """True for signal kills or watchdog timeout (never retried)."""
    return rc < 0 or rc == 124 or rc > 128


_RELOAD_FALLBACK_RE = re.compile(
    r"\bimportlib\.reload\s*\("
    r"|\bfrom\s+importlib\s+import\s*\([^)]*\breload\b"
    r"|\bfrom\s+importlib\s+import\b[^\n;]*\breload\b"
    r"|\bgetattr\s*\(\s*importlib\s*,\s*['\"]reload['\"]"
    r"|\b_reset_modules\s*\("
)


def _uses_module_reload(text: str) -> bool:
    """Detect module-reloading patterns across importlib forms and _reset_modules."""
    if "reload" not in text and "_reset_modules" not in text:
        return False
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return bool(_RELOAD_FALLBACK_RE.search(text))

    importlib_aliases: set[str] = {"importlib"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib":
                    importlib_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "importlib":
            if any(alias.name in ("reload", "*") for alias in node.names):
                return True

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Attribute):
            if fn.attr == "_reset_modules":
                return True
            if fn.attr == "reload" and isinstance(fn.value, ast.Name) and fn.value.id in importlib_aliases:
                return True
        elif isinstance(fn, ast.Name):
            if fn.id == "_reset_modules":
                return True
            if (
                fn.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in importlib_aliases
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "reload"
            ):
                return True
    return False


def needs_isolation(path: Path, repo_root: Path) -> bool:
    """True when *path* must run in its own subprocess rather than a pooled batch."""
    rel = _rel_posix(path, repo_root)
    if rel in ISOLATED_FILES:
        return True
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return False
    return _uses_module_reload(text)


def sort_batch_for_pytest(batch: list[Path], repo_root: Path) -> list[Path]:
    """Order CLI paths deepest-first so pytest 9.1.1 never drops subdir conftests."""
    return sorted(batch, key=lambda p: (-_rel_posix(p, repo_root).count("/"), _rel_posix(p, repo_root)))


def _dir_affinity_key(path: Path, repo_root: Path) -> str:
    rel = _rel_posix(path, repo_root)
    parts = rel.split("/")
    return "/".join(parts[:2]) if len(parts) >= 3 else parts[0]


def plan_pooled_batches(
    files: list[Path],
    durations: dict[str, float],
    repo_root: Path,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_batch_seconds: float = DEFAULT_MAX_BATCH_SECONDS,
    solo_threshold_seconds: float = DEFAULT_SOLO_THRESHOLD_SECONDS,
) -> tuple[list[Path], list[list[Path]]]:
    """Split *files* into ``(isolated_files, pooled_batches)``.

    Normal files are grouped by top-level directory affinity, packed into
    bounded batches, sorted deepest-first inside each batch, and ordered
    longest-estimated-duration first for dynamic work-stealing.
    """
    isolated: list[Path] = []
    poolable: list[Path] = []
    for f in files:
        if needs_isolation(f, repo_root):
            isolated.append(f)
        else:
            poolable.append(f)

    def _est(p: Path) -> float:
        return float(durations.get(_rel_posix(p, repo_root), 0.6))

    batches: list[tuple[float, list[Path]]] = []
    by_group: dict[str, list[Path]] = {}
    for f in poolable:
        est = _est(f)
        if est >= solo_threshold_seconds:
            batches.append((est, [f]))
        else:
            by_group.setdefault(_dir_affinity_key(f, repo_root), []).append(f)

    cap = max(1, int(batch_size))
    for group_files in by_group.values():
        group_files.sort(key=lambda p: (-_est(p), _rel_posix(p, repo_root)))
        cur: list[Path] = []
        cur_est = 0.0
        for f in group_files:
            est = _est(f)
            if cur and (len(cur) >= cap or cur_est + est > max_batch_seconds):
                batches.append((cur_est, sort_batch_for_pytest(cur, repo_root)))
                cur, cur_est = [], 0.0
            cur.append(f)
            cur_est += est
        if cur:
            batches.append((cur_est, sort_batch_for_pytest(cur, repo_root)))

    batches.sort(key=lambda pair: (-pair[0], _rel_posix(pair[1][0], repo_root)))
    isolated.sort(key=lambda p: (-_est(p), _rel_posix(p, repo_root)))
    return isolated, [b for _, b in batches]


def _start_pooled_subprocess(
    cmd: list[str],
    repo_root: Path,
    env: dict[str, str],
) -> tuple[subprocess.Popen[str], int | None]:
    popen_kwargs: dict[str, Any] = {
        "cwd": str(repo_root),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "env": env,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **popen_kwargs)
    pgid: int | None = None
    if os.name != "nt":
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = None
    return proc, pgid


def _load_batch_report(report_file: Path) -> dict[str, dict[str, Any]]:
    if not report_file.is_file():
        return {}
    try:
        raw = json.loads(report_file.read_text(encoding="utf-8-sig"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def _run_one_batch(
    runner_mod: Any,
    batch: list[Path],
    pytest_args: list[str],
    repo_root: Path,
    batch_timeout: float,
    shuffle_seed: str | None,
    *,
    junit_out: list[str] | None = None,
) -> tuple[list[Path], int, str, dict[str, dict[str, Any]], float]:
    """Execute one pooled batch of test files in a dedicated pytest subprocess."""
    scratch_root = runner_mod._runner_scratch_root()
    temproot = tempfile.mkdtemp(prefix="p-", dir=scratch_root)
    report_file = Path(temproot) / "pooled-report.json"
    junit_path = Path(temproot) / "junit.xml" if junit_out is not None else None
    env = os.environ.copy()
    env["PYTEST_DEBUG_TEMPROOT"] = temproot
    env["TMPDIR"] = temproot
    env[slots.WORKER_SLOT_ENV] = "1"
    env["HERMES_TEST_POOLED_REPORT"] = str(report_file)
    # The runner's own knob: tests never see it (start_pytest drops it per file too),
    # or a test driving run_tests_launch in-process starts a real fork server.
    env.pop("HERMES_TEST_FORKSERVER", None)
    if shuffle_seed:
        env["HERMES_TEST_SHUFFLE_SEED"] = shuffle_seed
    else:
        env.pop("HERMES_TEST_SHUFFLE_SEED", None)

    has_junit = any(tok == "--junitxml" or tok.startswith("--junitxml=") for tok in pytest_args)
    effective_args = (
        [*pytest_args, f"--junitxml={junit_path}"]
        if junit_path is not None and not has_junit
        else pytest_args
    )
    rel_args = [_rel_posix(p, repo_root) for p in batch]
    cmd = [sys.executable, "-m", "pytest", *effective_args, *rel_args]
    proc: subprocess.Popen[str] | None = None
    pgid: int | None = None
    # One pool slot per pooled pytest process, as the per-file path takes (run_tests_parallel).
    with slots.worker_slot(os.getcwd()):
        t0 = time.monotonic()
        try:
            proc, pgid = _start_pooled_subprocess(cmd, repo_root, env)
            try:
                output, _ = proc.communicate(timeout=batch_timeout)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                runner_mod._kill_tree(proc, pgid=pgid)
                try:
                    output, _ = proc.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    output = "(pooled batch timeout exceeded; output unavailable)"
                rc = 124
                output = f"(pooled batch {batch_timeout:.0f}s exceeded; process tree SIGKILL'd)\n{output}"
            except BaseException:
                runner_mod._kill_tree(proc, pgid=pgid)
                raise
            else:
                runner_mod._kill_tree(proc, pgid=pgid)
        finally:
            report = _load_batch_report(report_file)
            if proc is not None and proc.returncode == 5 and not report:
                report = _load_batch_report(Path(temproot) / "quarantine-empty.json")
            if junit_out is not None and junit_path is not None and junit_path.is_file():
                try:
                    junit_out.append(junit_path.read_text(encoding="utf-8-sig", errors="replace"))
                except OSError:
                    junit_out.append("")
            runner_mod._kill_detached_leftovers(temproot)
            runner_mod._rmtree_force(temproot)

    wall = time.monotonic() - t0
    if rc == 5:
        rc = 0
    return batch, rc, output, report, wall


def _entry_to_summary(entry: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for key in ("passed", "failed", "skipped", "errors", "xfailed", "xpassed", "collect_error", "quarantine_empty"):
        val = int(entry.get(key, 0) or 0)
        if val:
            out[key] = val
    return out


def _entry_failed(entry: dict[str, Any]) -> bool:
    return bool(
        entry.get("failed")
        or entry.get("errors")
        or entry.get("collect_error")
        or entry.get("failed_nodeids")
    )


def _entry_unfinished(entry: dict[str, Any]) -> bool:
    collected = int(entry.get("collected", 0) or 0)
    if collected <= 0:
        return False
    completed = sum(
        int(entry.get(k, 0) or 0)
        for k in ("passed", "failed", "errors", "skipped", "xfailed", "xpassed")
    )
    return completed < collected


def _split_batch_outcomes(
    runner_mod: Any,
    batch: list[Path],
    rc: int,
    output: str,
    report: dict[str, dict[str, Any]],
    wall: float,
    repo_root: Path,
) -> tuple[list[FileOutcome], list[Path]]:
    """Classify batch files into ``(clean_passed, needs_check_or_failed)``."""
    passed_rows: list[FileOutcome] = []
    failed_files: list[Path] = []
    if report:
        for fpath in batch:
            rel = _rel_posix(fpath, repo_root)
            ent = report.get(rel)
            if ent is None:
                if rc == 0:
                    passed_rows.append(FileOutcome(fpath, 0, "", {}, wall / max(1, len(batch))))
                else:
                    failed_files.append(fpath)
            elif _entry_failed(ent) or (rc != 0 and _entry_unfinished(ent)):
                failed_files.append(fpath)
            else:
                passed_rows.append(
                    FileOutcome(fpath, 0, "", _entry_to_summary(ent), float(ent.get("duration_s", 0.0)))
                )
        if rc != 0 and not failed_files:
            # Session exited non-zero after every file's reported tests passed (e.g.
            # session-teardown error): drop clean rows so no file is counted twice.
            return [], list(batch)
        return passed_rows, failed_files

    parsed = runner_mod._parse_pytest_summary(output)
    per_file_wall = wall / max(1, len(batch))
    if rc == 0:
        for idx, fpath in enumerate(batch):
            passed_rows.append(FileOutcome(fpath, 0, "", parsed if idx == 0 else {}, per_file_wall))
        return passed_rows, []
    return [], list(batch)


def _fully_deselected_batch(passed: list[FileOutcome], failed: list[Path], rc: int) -> bool:
    """True when a clean batch exited 0 yet not one file in it collected a test."""
    return (
        rc == 0 and not failed and bool(passed)
        and all(collected_nothing(row.summary) for row in passed)
    )


def _batch_evidence(batch: list[Path], output: str) -> str:
    """One bounded diagnostic for a whole deselected batch.

    The header costs one line, so the tail keeps ``TAIL_LINES - 1``: the main
    runner tails this string again and must not drop the header.
    """
    return f"(pooled batch of {len(batch)} files)\n{tail(output, TAIL_LINES - 1)}"


def _handle_failed_batch_files(
    runner_mod: Any,
    failed_files: list[Path],
    batch_rc: int,
    batch_output: str,
    batch_report: dict[str, dict[str, Any]],
    batch_wall: float,
    pytest_passthrough: list[str],
    repo_root: Path,
    args: Any,
    timeout_durations: dict[str, float],
    strict_pooled: bool,
    *,
    batch_junit_xml: str = "",
) -> list[FileOutcome]:
    """Fail immediately on kills/timeouts/strict/zero-retries, else retry solo."""
    junit_collector = getattr(args, "junit_collector", None)
    killed = _is_killed_or_timed_out(batch_rc)
    if killed or args.file_retries <= 0 or strict_pooled:
        if junit_collector is not None and batch_junit_xml:
            from scripts.ci.junit_collector import filter_junit_xml_for_files

            failed_rels = {_rel_posix(f, repo_root) for f in failed_files}
            junit_collector.add_xml(filter_junit_xml_for_files(batch_junit_xml, failed_rels))
        results: list[FileOutcome] = []
        for fpath in failed_files:
            rel = _rel_posix(fpath, repo_root)
            ent = batch_report.get(rel, {})
            summary = _entry_to_summary(ent) if ent else runner_mod._parse_pytest_summary(batch_output)
            if killed:
                summary["crashed"] = 1
            elif not summary.get("failed") and not summary.get("errors"):
                summary["failed"] = 1
            if junit_collector is not None and not batch_junit_xml:
                summary["no_report"] = 1
            results.append(
                FileOutcome(
                    fpath,
                    batch_rc if batch_rc != 0 else 1,
                    batch_output,
                    summary,
                    float(ent.get("duration_s", batch_wall)),
                )
            )
        return results

    # Consume 1 retry on the failed pooled attempt; pass remaining budget solo.
    remaining_retries = max(0, int(args.file_retries) - 1)
    results = []
    for fpath in failed_files:
        ft = runner_mod._effective_file_timeout(fpath, repo_root, args.file_timeout, timeout_durations)
        if junit_collector is not None:
            from scripts.ci.junit_collector import JUnitCollector, filter_junit_xml_for_files

            solo_collector = JUnitCollector()
            _, solo_rc, solo_out, solo_summary, solo_wall = runner_mod._run_one_file(
                fpath, pytest_passthrough, repo_root, ft, remaining_retries,
                junit_collector=solo_collector,
            )
            rel = _rel_posix(fpath, repo_root)
            if batch_junit_xml:
                first_xml = filter_junit_xml_for_files(batch_junit_xml, {rel})
                junit_collector.add_retry_healed(first_xml, solo_collector.to_xml(), default_file=rel)
            else:
                junit_collector.add_cases(solo_collector.snapshot_cases())
        else:
            _, solo_rc, solo_out, solo_summary, solo_wall = runner_mod._run_one_file(
                fpath, pytest_passthrough, repo_root, ft, remaining_retries,
            )
        if solo_rc == 0:
            with runner_mod._flaky_lock:
                runner_mod._FLAKY_RESULTS.append((
                    fpath,
                    f"--- Pooled batch failed (rc={batch_rc}); isolated solo retry PASSED ---\n{batch_output[-2500:]}\n",
                ))
            results.append(FileOutcome(fpath, 0, solo_out, solo_summary, solo_wall))
        else:
            results.append(FileOutcome(fpath, solo_rc, solo_out, solo_summary, solo_wall))
    return results


def _worker_crash_outcomes(targets: list[Path], exc: BaseException) -> list[FileOutcome]:
    msg = f"pooled worker crashed before pytest completed: {exc!r}\n"
    return [FileOutcome(f, 1, msg, {"failed": 1, "crashed": 1}, 0.0) for f in targets]


def execute_pooled_work(
    runner_mod: Any,
    files: list[Path],
    args: Any,
    pytest_passthrough: list[str],
    repo_root: Path,
    on_file_result: Callable[[Path, int, str, dict[str, int], float], None],
) -> None:
    """Run *files* in pooled batches + isolated quarantine and emit outcomes to *on_file_result*."""
    durations = runner_mod._load_durations(repo_root)
    batch_size = getattr(args, "batch_size", None) or DEFAULT_BATCH_SIZE
    shuffle_raw = getattr(args, "shuffle", None)
    shuffle_seed = str(shuffle_raw) if shuffle_raw else None
    strict_pooled = bool(getattr(args, "strict_pooled", False))

    isolated, batches = plan_pooled_batches(files, durations, repo_root, batch_size=batch_size)
    print(
        f"Pooled mode: {len(batches)} batches ({len(files) - len(isolated)} files, batch_size={batch_size}) "
        f"+ {len(isolated)} isolated files with -j {args.jobs}"
        + (f" (shuffle={shuffle_seed})" if shuffle_seed else ""),
        flush=True,
    )

    junit_collector = getattr(args, "junit_collector", None)

    def _exec_batch(batch: list[Path]) -> list[FileOutcome]:
        try:
            est_sum = sum(float(durations.get(_rel_posix(p, repo_root), 1.0)) for p in batch)
            batch_timeout = max(float(args.file_timeout), est_sum * 3.0 + 180.0)
            if junit_collector is not None:
                batch_junit: list[str] = []
                _, rc, out, report, wall = _run_one_batch(
                    runner_mod, batch, pytest_passthrough, repo_root, batch_timeout, shuffle_seed,
                    junit_out=batch_junit,
                )
                batch_xml = batch_junit[0] if batch_junit else ""
            else:
                _, rc, out, report, wall = _run_one_batch(
                    runner_mod, batch, pytest_passthrough, repo_root, batch_timeout, shuffle_seed,
                )
                batch_xml = ""
            passed_rows, failed_files = _split_batch_outcomes(runner_mod, batch, rc, out, report, wall, repo_root)
            if _fully_deselected_batch(passed_rows, failed_files, rc):
                passed_rows[0] = replace(passed_rows[0], output=_batch_evidence(batch, out))
            if junit_collector is not None and batch_xml:
                if not failed_files:
                    junit_collector.add_xml(batch_xml)
                else:
                    from scripts.ci.junit_collector import filter_junit_xml_for_files

                    failed_rels = {_rel_posix(f, repo_root) for f in failed_files}
                    junit_collector.add_xml(filter_junit_xml_for_files(batch_xml, failed_rels, invert=True))
            rows = list(passed_rows)
            if failed_files:
                rows.extend(
                    _handle_failed_batch_files(
                        runner_mod, failed_files, rc, out, report, wall,
                        pytest_passthrough, repo_root, args, durations, strict_pooled,
                        batch_junit_xml=batch_xml,
                    )
                )
            return rows
        except Exception as exc:  # health: allow BLE001 -- worker boundary records batch failure for every file
            return _worker_crash_outcomes(batch, exc)

    def _exec_isolated(fpath: Path) -> list[FileOutcome]:
        try:
            ft = runner_mod._effective_file_timeout(fpath, repo_root, args.file_timeout, durations)
            if junit_collector is not None:
                _, rc, out, summary, wall = runner_mod._run_one_file(
                    fpath, pytest_passthrough, repo_root, ft, args.file_retries,
                    junit_collector=junit_collector,
                )
            else:
                _, rc, out, summary, wall = runner_mod._run_one_file(
                    fpath, pytest_passthrough, repo_root, ft, args.file_retries,
                )
            return [FileOutcome(fpath, rc, out, summary, wall)]
        except Exception as exc:  # health: allow BLE001 -- worker boundary records isolated-file failure
            return _worker_crash_outcomes([fpath], exc)

    def _on_done(targets: list[Path], fut: Future[list[FileOutcome]]) -> None:
        try:
            rows = fut.result()
        except Exception as exc:  # health: allow BLE001 -- callback boundary records every batch file as failed
            rows = _worker_crash_outcomes(targets, exc)
        for row in rows:
            on_file_result(row.file, row.rc, row.output, row.summary, row.wall_s)

    work: list[tuple[float, str, Any, list[Path]]] = []
    for f in isolated:
        work.append((float(durations.get(_rel_posix(f, repo_root), 1.0)), "iso", f, [f]))
    for b in batches:
        est = sum(float(durations.get(_rel_posix(p, repo_root), 0.6)) for p in b)
        work.append((est, "batch", b, b))
    work.sort(key=lambda item: -item[0])

    with slots.executor(args.jobs) as pool:
        futs: list[tuple[list[Path], Future[list[FileOutcome]]]] = []
        for _, kind, payload, targets in work:
            fut = pool.submit(_exec_isolated if kind == "iso" else _exec_batch, payload)
            fut.add_done_callback(slots.unless_stopped(lambda f, t=targets: _on_done(t, f)))
            futs.append((targets, fut))
        for _, fut in futs:
            fut.result()
