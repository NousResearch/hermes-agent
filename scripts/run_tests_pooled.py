"""Pooled persistent-worker batching for ``scripts/run_tests_parallel.py``.

Groups unit-test files into bounded multi-file pytest subprocesses so Python
startup and conftest imports are amortized across ~25-30 files while keeping
isolation guarantees intact:

* **Pytest 9.1.1 CLI-order fix:** Every batch sorts its CLI paths deepest-first
  (``(-rel.count("/"), rel)``), so a shallower or root ``tests/test_*.py`` path
  never precedes a deeper subdirectory file and pytest never drops a
  subdirectory ``conftest.py``.
* **Strict quarantine:** Process-signal/hang files (``ISOLATED_FILES``) and
  files calling ``importlib.reload(`` / ``_reset_modules(`` run in isolated
  per-file subprocesses.
* **Exact per-file durations:** Each pooled worker writes a lightweight JSON
  report (``HERMES_TEST_POOLED_REPORT``, read by ``tests/_fixtures/pooled_hooks.py``)
  so ``test_durations.json`` stays accurate for LPT slicing and timeout scaling.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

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
DEFAULT_MAX_BATCH_SECONDS = 35.0
DEFAULT_SOLO_THRESHOLD_SECONDS = 25.0


def _rel_posix(path: Path, repo_root: Path) -> str:
    try:
        return path.relative_to(repo_root).as_posix()
    except ValueError:
        return path.as_posix()


def needs_isolation(path: Path, repo_root: Path) -> bool:
    """True when *path* must run in its own subprocess rather than a pooled batch."""
    rel = _rel_posix(path, repo_root)
    if rel in ISOLATED_FILES:
        return True
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return False
    return ("importlib.reload(" in text) or ("_reset_modules(" in text)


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
) -> tuple[list[Path], int, str, dict[str, dict[str, Any]], float]:
    """Execute one pooled batch of test files in a dedicated pytest subprocess."""
    scratch_root = runner_mod._runner_scratch_root()
    temproot = tempfile.mkdtemp(prefix="p-", dir=scratch_root)
    report_file = Path(temproot) / "pooled-report.json"
    env = os.environ.copy()
    env["PYTEST_DEBUG_TEMPROOT"] = temproot
    env["TMPDIR"] = temproot
    env["HERMES_TEST_POOLED_REPORT"] = str(report_file)
    if shuffle_seed:
        env["HERMES_TEST_SHUFFLE_SEED"] = shuffle_seed
    else:
        env.pop("HERMES_TEST_SHUFFLE_SEED", None)

    rel_args = [_rel_posix(p, repo_root) for p in batch]
    cmd = [sys.executable, "-m", "pytest", *pytest_args, *rel_args]
    t0 = time.monotonic()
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
        runner_mod._kill_detached_leftovers(temproot)
        runner_mod._rmtree_force(temproot)

    wall = time.monotonic() - t0
    if rc == 5:
        rc = 0
    return batch, rc, output, report, wall


def _entry_to_summary(entry: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for key in ("passed", "failed", "skipped", "errors", "xfailed", "xpassed", "collect_error"):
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


def _split_batch_outcomes(
    runner_mod: Any,
    batch: list[Path],
    rc: int,
    output: str,
    report: dict[str, dict[str, Any]],
    wall: float,
    repo_root: Path,
) -> tuple[list[tuple[Path, dict[str, int], float]], list[Path]]:
    """Classify batch files into ``(clean_passed, needs_check_or_failed)``."""
    passed_rows: list[tuple[Path, dict[str, int], float]] = []
    failed_files: list[Path] = []
    if report:
        for fpath in batch:
            rel = _rel_posix(fpath, repo_root)
            ent = report.get(rel)
            if ent is None:
                if rc == 0:
                    passed_rows.append((fpath, {}, wall / max(1, len(batch))))
                else:
                    failed_files.append(fpath)
            elif _entry_failed(ent):
                failed_files.append(fpath)
            else:
                passed_rows.append((fpath, _entry_to_summary(ent), float(ent.get("duration_s", 0.0))))
        if rc != 0 and not failed_files:
            failed_files = list(batch)
        return passed_rows, failed_files

    parsed = runner_mod._parse_pytest_summary(output)
    per_file_wall = wall / max(1, len(batch))
    if rc == 0:
        for idx, fpath in enumerate(batch):
            passed_rows.append((fpath, parsed if idx == 0 else {}, per_file_wall))
        return passed_rows, []
    return [], list(batch)


def _record_file_result(
    state: dict[str, Any],
    runner_mod: Any,
    fpath: Path,
    rc: int,
    output: str,
    summary: dict[str, int],
    dur_s: float,
    repo_root: Path,
    pytest_passthrough: list[str],
    test_counts: dict[Path, int],
    approx_total_tests: int,
) -> None:
    state["files_done"] += 1
    state["tests_done"] += test_counts.get(fpath, 0)
    state["tests_passed"] += summary.get("passed", 0)
    state["tests_failed"] += summary.get("failed", 0)
    state["tests_skipped"] += summary.get("skipped", 0)
    if summary.get("skipped", 0):
        state["skipped_files"].append((fpath, summary["skipped"]))
    state["tests_errored"] += summary.get("errors", 0)
    state["files_crashed"] += summary.get("crashed", 0)
    state["tests_collected"] += sum(
        summary.get(k, 0) for k in ("passed", "failed", "skipped", "errors", "xfailed", "xpassed")
    )
    state["file_times"].append((fpath, dur_s))
    if rc != 0:
        state["failures"].append((fpath, output, summary))
    runner_mod._print_progress(
        state["tests_done"],
        approx_total_tests,
        fpath,
        rc,
        dur_s,
        repo_root,
        state["tests_passed"],
        state["tests_failed"],
        test_counts,
        file_summary=summary,
        subproc_wall=dur_s,
    )
    if rc != 0:
        runner_mod._print_inline_failure(fpath, output, repo_root, pytest_passthrough)


def _handle_failed_batch_files(
    runner_mod: Any,
    failed_files: list[Path],
    batch_output: str,
    batch_report: dict[str, dict[str, Any]],
    batch_wall: float,
    pytest_passthrough: list[str],
    repo_root: Path,
    args: Any,
    timeout_durations: dict[str, float],
    strict_pooled: bool,
) -> list[tuple[Path, int, str, dict[str, int], float]]:
    """Either fail immediately (strict / no retries) or isolate each failing file."""
    results: list[tuple[Path, int, str, dict[str, int], float]] = []
    if args.file_retries <= 0 or strict_pooled:
        for fpath in failed_files:
            rel = _rel_posix(fpath, repo_root)
            ent = batch_report.get(rel, {})
            summary = _entry_to_summary(ent) if ent else runner_mod._parse_pytest_summary(batch_output)
            if not summary.get("failed") and not summary.get("errors"):
                summary["failed"] = 1
            results.append((fpath, 1, batch_output, summary, float(ent.get("duration_s", batch_wall))))
        return results

    for fpath in failed_files:
        ft = runner_mod._effective_file_timeout(fpath, repo_root, args.file_timeout, timeout_durations)
        _, solo_rc, solo_out, solo_summary, solo_wall = runner_mod._run_one_file(
            fpath, pytest_passthrough, repo_root, ft, 0,
        )
        if solo_rc == 0:
            with runner_mod._flaky_lock:
                runner_mod._FLAKY_RESULTS.append((
                    fpath,
                    f"--- Pooled batch failed; isolated solo retry PASSED ---\n{batch_output[-2500:]}\n",
                ))
            results.append((fpath, 0, solo_out, solo_summary, solo_wall))
        else:
            results.append((fpath, solo_rc, solo_out, solo_summary, solo_wall))
    return results


def run_pooled_suite(
    runner_mod: Any,
    files: list[Path],
    args: Any,
    pytest_passthrough: list[str],
    repo_root: Path,
    test_counts: dict[Path, int],
) -> int:
    """Execute *files* using pooled persistent workers + isolated quarantine."""
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    runner_mod._sweep_killed_run_roots(runner_mod._runner_scratch_root())

    durations = runner_mod._load_durations(repo_root)
    batch_size = getattr(args, "batch_size", None) or int(
        os.environ.get("HERMES_TEST_BATCH_SIZE", str(DEFAULT_BATCH_SIZE))
    )
    shuffle_raw = getattr(args, "shuffle", None) or os.environ.get("HERMES_TEST_SHUFFLE", "").strip()
    shuffle_seed = str(shuffle_raw) if shuffle_raw else None
    strict_pooled = bool(getattr(args, "strict_pooled", False)) or os.environ.get(
        "HERMES_TEST_POOLED_STRICT", ""
    ).strip() in ("1", "true", "yes")

    isolated, batches = plan_pooled_batches(files, durations, repo_root, batch_size=batch_size)
    approx_total_tests = sum(test_counts.values())
    print(
        f"Pooled mode: {len(batches)} batches ({len(files) - len(isolated)} files, batch_size={batch_size}) "
        f"+ {len(isolated)} isolated files with -j {args.jobs}"
        + (f" (shuffle={shuffle_seed})" if shuffle_seed else ""),
        flush=True,
    )

    state: dict[str, Any] = {
        "failures": [],
        "file_times": [],
        "files_done": 0,
        "tests_done": 0,
        "tests_passed": 0,
        "tests_failed": 0,
        "tests_skipped": 0,
        "skipped_files": [],
        "tests_errored": 0,
        "tests_collected": 0,
        "files_crashed": 0,
    }
    lock = threading.Lock()
    started = time.monotonic()

    def _exec_batch(batch: list[Path]) -> list[tuple[Path, int, str, dict[str, int], float]]:
        est_sum = sum(float(durations.get(_rel_posix(p, repo_root), 1.0)) for p in batch)
        batch_timeout = max(float(args.file_timeout), est_sum * 3.0 + 180.0)
        _, rc, out, report, wall = _run_one_batch(
            runner_mod, batch, pytest_passthrough, repo_root, batch_timeout, shuffle_seed,
        )
        passed_rows, failed_files = _split_batch_outcomes(runner_mod, batch, rc, out, report, wall, repo_root)
        rows: list[tuple[Path, int, str, dict[str, int], float]] = [
            (fpath, 0, "", summary, dur) for fpath, summary, dur in passed_rows
        ]
        if failed_files:
            rows.extend(
                _handle_failed_batch_files(
                    runner_mod, failed_files, out, report, wall,
                    pytest_passthrough, repo_root, args, durations, strict_pooled,
                )
            )
        return rows

    def _exec_isolated(fpath: Path) -> list[tuple[Path, int, str, dict[str, int], float]]:
        ft = runner_mod._effective_file_timeout(fpath, repo_root, args.file_timeout, durations)
        return [runner_mod._run_one_file(fpath, pytest_passthrough, repo_root, ft, args.file_retries)]

    def _on_rows(fut: Future[list[tuple[Path, int, str, dict[str, int], float]]]) -> None:
        rows = fut.result()
        with lock:
            for fpath, rc, out, summary, dur in rows:
                _record_file_result(
                    state, runner_mod, fpath, rc, out, summary, dur,
                    repo_root, pytest_passthrough, test_counts, approx_total_tests,
                )

    work: list[tuple[float, str, Any]] = []
    for f in isolated:
        work.append((float(durations.get(_rel_posix(f, repo_root), 1.0)), "iso", f))
    for b in batches:
        est = sum(float(durations.get(_rel_posix(p, repo_root), 0.6)) for p in b)
        work.append((est, "batch", b))
    work.sort(key=lambda item: -item[0])

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs: list[Future] = []
        for _, kind, payload in work:
            fut = pool.submit(_exec_isolated if kind == "iso" else _exec_batch, payload)
            fut.add_done_callback(_on_rows)
            futs.append(fut)
        for fut in futs:
            fut.result() if fut.exception() is None else None

    return _finalize_pooled_run(runner_mod, state, files, args, repo_root, approx_total_tests, time.monotonic() - started)


def _finalize_pooled_run(
    runner_mod: Any,
    state: dict[str, Any],
    files: list[Path],
    args: Any,
    repo_root: Path,
    approx_total_tests: int,
    elapsed: float,
) -> int:
    failures = state["failures"]
    print()
    pct = min(100, (state["tests_done"] / approx_total_tests * 100)) if approx_total_tests else 0
    notes = runner_mod._summary_notes(
        failures, len(files), state["tests_errored"], state["files_crashed"], state["tests_skipped"],
    )
    print(
        f"=== Summary: {len(files)} files, {state['tests_passed']} tests passed, "
        f"{state['tests_failed']} failed{notes} ({pct:.0f}% complete) in {elapsed:.1f}s ({args.jobs} workers) ==="
    )

    off_host = runner_mod._off_host_marker_files(files)
    if off_host:
        print()
        for spec, n in sorted(off_host.items()):
            lanes = ", ".join(runner_mod._LANES[lane] for lane in sorted(runner_mod.spec_hosts(spec)))
            print(
                f"  note: platforms({spec!r}) tests (in {n} file{'s' if n != 1 else ''}) were "
                f"SKIPPED on this host ({sys.platform}); they run on {lanes}."
            )

    no_tests_ran = bool(files) and state["tests_collected"] == 0 and not state["files_crashed"]
    if no_tests_ran:
        print()
        print(f"=== ✗ NO TESTS RAN — 0 collected across {len(files)} file{'s' if len(files) != 1 else ''}. This is NOT a pass. ===")

    if runner_mod._FLAKY_RESULTS:
        print()
        print(
            f"=== ⚠ {len(runner_mod._FLAKY_RESULTS)} FLAKY file{'s' if len(runner_mod._FLAKY_RESULTS) != 1 else ''} "
            "(failed once, passed on retry — fix these) ==="
        )
        for f, output in runner_mod._FLAKY_RESULTS:
            print(f"  {runner_mod._format_file(f, repo_root)}")
            print(output.rstrip())

    clean_times = runner_mod._clean_pass_durations(state["file_times"], failures, runner_mod._FLAKY_RESULTS)
    if clean_times:
        runner_mod._save_durations(clean_times, repo_root)
        print(f"  Durations cached to {runner_mod._DURATIONS_FILE} ({len(clean_times)} files)")

    skips_fail = bool(args.fail_on_skip) and runner_mod._report_skips(state["skipped_files"], repo_root)
    if failures:
        runner_mod._print_failure_report(failures, repo_root)
        return 1
    return 1 if (no_tests_ran or skips_fail) else 0
