"""Verify scripts/run_tests_parallel.py kills test-spawned grandchildren.

Setup
-----
A test in this file spawns a long-lived Python grandchild that writes
its PID + a nonce to a tempfile, then exits without cleaning up.
With the old ``subprocess.run`` runner, that grandchild would orphan
and outlive the test (and the whole runner). With the current Popen +
``start_new_session`` + ``_kill_tree`` runner, the grandchild gets
SIGKILL'd via process-group kill when its file's pytest exits.

The leaker test always passes — its only job is to spawn a grandchild
and walk away. The verifier runs the runner over the leaker file in a
subprocess, then waits for the grandchild PID to disappear from the
kernel's process table.

POSIX-only: Windows has its own grandchild lifecycle (no shared session,
``taskkill /F /T`` semantics). Marked accordingly.
"""

from __future__ import annotations

import errno
import json
import shutil
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest


@pytest.fixture(autouse=True)
def isolated_probe_environment(monkeypatch):
    # Probe files exercise pytest/runner mechanics, not installed third-party
    # plugins. Autoloading the developer environment changes their startup cost.
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")


def _probe_root(tmp_path):
    root = tmp_path / "runner-root"
    scripts = root / "scripts"
    (scripts / "ci").mkdir(parents=True, exist_ok=True)
    real = Path(__file__).resolve().parents[2] / "scripts"
    shutil.copy2(real / "run_tests_parallel.py", scripts)
    shutil.copy2(real / "run_tests_launch.py", scripts)
    shutil.copy2(real / "run_tests_fork_child.py", scripts)
    shutil.copy2(real / "run_tests_pooled.py", scripts)
    shutil.copytree(real / "run_tests", scripts / "run_tests", ignore=shutil.ignore_patterns("__pycache__"),
                    dirs_exist_ok=True)
    # The runner shares the platforms() spec resolver with the CI lane selector.
    shutil.copy2(real / "ci" / "list_os_marked_tests.py", scripts / "ci")
    return root


def _pid_alive(pid: int) -> bool:
    """POSIX: send signal 0 to probe whether ``pid`` is still alive.

    ``os.kill(pid, 0)`` raises ``ProcessLookupError`` if the process is
    gone, ``PermissionError`` if it exists but we can't signal it
    (someone else's pid). We treat PermissionError as "alive" because
    the process exists and that's all we need to know.
    """
    if sys.platform == "win32":  # pragma: no cover — POSIX-only test
        # On Windows we'd use OpenProcess + GetExitCodeProcess; this
        # test is skipped on Windows so the path is unreachable.
        raise RuntimeError("_pid_alive POSIX-only")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_progress_output_tolerates_legacy_stdout_encoding(tmp_path: Path) -> None:
    """Progress glyphs must not crash the runner on non-UTF-8 consoles."""
    repo_root = _probe_root(tmp_path)
    runner = repo_root / "scripts" / "run_tests_parallel.py"

    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    probe = probe_dir / "test_probe_smoke.py"
    probe.write_text("def test_smoke():\n    assert True\n", encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "cp1252:strict"

    proc = subprocess.run(
        [
            sys.executable,
            str(runner),
            "--paths",
            str(probe_dir),
            "-j",
            "1",
            "--file-timeout",
            "30",
        ],
        cwd=probe_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
        check=False,
    )

    assert proc.returncode == 0, proc.stdout
    assert "UnicodeEncodeError" not in proc.stdout
    assert "1 tests passed" in proc.stdout


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass
def test_grandchild_leak_is_killed_by_runner(tmp_path: Path) -> None:
    """Run the parallel runner over a probe file and verify cleanup.

    1. Materialize a probe file that spawns a long-lived grandchild and
       writes its PID to disk before exiting.
    2. Invoke ``scripts/run_tests_parallel.py`` against the probe file.
    3. Wait for the grandchild PID to vanish (poll for ~5s).
    4. Assert the runner exited cleanly AND the grandchild is dead.
    """
    repo_root = _probe_root(tmp_path)
    runner = repo_root / "scripts" / "run_tests_parallel.py"
    assert runner.exists(), f"runner missing at {runner}"

    # Probe lives in a temp dir, NOT under tests/, so the regular suite
    # never picks it up — only our explicit invocation does.
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    probe = probe_dir / "test_probe_leaker.py"
    nonce = f"{os.getpid()}-{int(time.time() * 1000)}"
    handoff = tmp_path / f"grandchild-{nonce}.json"

    probe_src = textwrap.dedent(f"""
        import json, os, subprocess, sys, time
        from pathlib import Path

        HANDOFF = Path({str(handoff)!r})

        def test_spawns_grandchild_and_walks_away():
            # Long-lived grandchild: detached, ignores SIGTERM (we want
            # SIGKILL or process-group kill to be the only thing that
            # works, simulating a misbehaving server).
            child = subprocess.Popen(
                [
                    sys.executable, "-c",
                    "import os, signal, sys, time; "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    "sys.stdout.write(f'gc-pgid={{os.getpgid(0)}} gc-pid={{os.getpid()}}\\\\n'); "
                    "sys.stdout.flush(); "
                    "time.sleep(600)",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                # IMPORTANT: do NOT pass start_new_session here. We want
                # the grandchild to inherit the pytest subprocess's
                # process group, so when the runner kills the group the
                # grandchild dies too.
            )
            # Read the first line so we can record gc's pgid in the
            # handoff, then walk away — don't close the pipe (would
            # signal EOF and let the child see SIGPIPE on next write).
            first_line = child.stdout.readline().decode().strip()
            HANDOFF.write_text(json.dumps({{
                "pid": child.pid,
                "diag": first_line,
                "test_pid": os.getpid(),
                "test_pgid": os.getpgid(0),
            }}))
            assert child.pid > 0
    """).strip()
    probe.write_text(probe_src + "\n")

    # Run the parallel runner against just the probe file. The runner
    # discovers under ``tests/`` by default, so we override via --paths.
    proc = subprocess.run(
        [
            sys.executable,
            str(runner),
            "--paths",
            str(probe_dir),
            "-j",
            "1",
            # Tight per-file timeout: the probe finishes in <1s, no
            # need for 10min.
            "--file-timeout",
            "30",
        ],
        cwd=probe_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        # The runner declares its stdio UTF-8 (see _make_stdio_glyph_safe);
        # decode the same way so ✓-glyph assertions hold on Windows, where
        # text=True alone would decode with the locale codec (cp1252).
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )

    assert handoff.exists(), (
        f"probe never wrote handoff file; runner output:\n{proc.stdout}"
    )
    handoff_data = json.loads(handoff.read_text())
    grandchild_pid = handoff_data["pid"]
    diag = handoff_data.get("diag", "(no diag)")
    test_pid = handoff_data.get("test_pid")
    test_pgid = handoff_data.get("test_pgid")
    handoff.unlink()

    # The runner must have exited cleanly (probe test passes).
    assert proc.returncode == 0, (
        f"runner exited {proc.returncode}; output:\n{proc.stdout}"
    )

    # The grandchild must be gone. Poll for a bit because process-group
    # SIGKILL + reaping isn't synchronous; on a loaded box it can take
    # a beat.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not _pid_alive(grandchild_pid):
            break
        time.sleep(0.05)
    else:
        # Test cleanup: kill the leaked grandchild ourselves so a
        # FAILED assertion doesn't leave a sleep(600) running.
        try:
            os.kill(grandchild_pid, 9)
        except ProcessLookupError:
            pass
        pytest.fail(
            f"grandchild PID {grandchild_pid} survived runner exit; "
            f"diag={diag!r} test_pid={test_pid} test_pgid={test_pgid}; "
            f"runner output:\n{proc.stdout}"
        )



@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass
def test_detached_grandchild_is_killed_by_runner(tmp_path: Path) -> None:
    """A child in its OWN session (an auto-started ``gateway run``) escapes the process-group
    kill; the runner still finds it by the attempt's temp root in its environment."""
    repo_root = _probe_root(tmp_path)
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    handoff = tmp_path / "detached.json"
    (probe_dir / "test_probe_detached.py").write_text(textwrap.dedent(f"""
        import json, os, subprocess, sys
        from pathlib import Path

        def test_spawns_detached_child_and_walks_away():
            child = subprocess.Popen(
                [sys.executable, "-c",
                 "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)"],
                start_new_session=True,
            )
            Path({str(handoff)!r}).write_text(json.dumps({{"pid": child.pid}}), encoding="utf-8")
    """).lstrip(), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "run_tests_parallel.py"),
         "--paths", str(probe_dir), "-j", "1", "--file-timeout", "30"],
        cwd=probe_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace", timeout=60, check=False,
    )
    pid = json.loads(handoff.read_text(encoding="utf-8-sig"))["pid"]
    deadline = time.monotonic() + 5.0
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    if _pid_alive(pid):
        os.kill(pid, 9)
        pytest.fail(f"detached child {pid} survived the runner; output:\n{proc.stdout}")
    assert proc.returncode == 0, proc.stdout

# ── Bare pytest-flag passthrough ─────────────────────────────────────────────
#
# The runner routes any token starting with ``-`` that isn't one of its own
# options (``-j``/``--jobs``, ``--paths``, ``--slice``, ``--file-timeout``,
# ``--generate-slices``, ``--files``, ``--include-integration``,
# ``--files-from``) straight
# through to each per-file pytest invocation — no ``--`` separator required.
# Before this, a bare ``-q`` errored out with "unrecognized arguments",
# forcing a retry on every run. These tests are behavior contracts, not
# snapshots: they assert that bare flags reach pytest and that value-taking
# flags (``-k expr``) keep their value instead of having it stolen by the
# positional-path discovery.


def _make_probe_dir(tmp_path: Path) -> Path:
    """Two trivial passing tests, one named test_alpha, one test_beta."""
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    (probe_dir / "test_flagprobe.py").write_text(
        "def test_alpha():\n    assert True\n\n"
        "def test_beta():\n    assert True\n"
    )
    return probe_dir


def _load_runner(name: str):
    """scripts/run_tests_parallel.py as a module, for tests of its helpers."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[2] / "scripts" / "run_tests_parallel.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_runner(probe_dir: Path, *extra: str) -> subprocess.CompletedProcess:
    repo_root = _probe_root(probe_dir.parent)
    runner = repo_root / "scripts" / "run_tests_parallel.py"
    return subprocess.run(
        [sys.executable, str(runner), "--paths", str(probe_dir),
         "-j", "1", "--file-timeout", "30", *extra],
        cwd=probe_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        # The runner declares its stdio UTF-8 (see _make_stdio_glyph_safe);
        # decode the same way so ✓-glyph assertions hold on Windows, where
        # text=True alone would decode with the locale codec (cp1252).
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )


@pytest.mark.parametrize("help_flag", ["-h", "--help"])
def test_help_prints_usage_without_discovering_or_running_tests(
    tmp_path: Path, help_flag: str
) -> None:
    """Runner help stays in argparse instead of becoming a pytest sweep."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    runner = repo_root / "scripts" / "run_tests_parallel.py"

    proc = subprocess.run(
        [sys.executable, str(runner), "--paths", str(tmp_path / "no-tests"), help_flag],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        timeout=10,
        check=False,
    )

    assert proc.returncode == 0, proc.stdout
    assert "usage:" in proc.stdout
    assert "Discovered" not in proc.stdout


def test_unknown_bare_flag_errors_with_usage_instead_of_sweeping(tmp_path: Path) -> None:
    """A typo'd flag fails once, up front, and never reaches a per-file pytest.

    Bare tokens are checked against pytest's own option set, so real pytest
    forms (attached short value ``-rA``, bare ``-x``) still pass through and
    run, while ``--jbs`` is rejected with this runner's usage before discovery.
    """
    probe_dir = _make_probe_dir(tmp_path)

    proc = _run_runner(probe_dir, "--jbs")
    assert proc.returncode == 2, proc.stdout
    assert "usage:" in proc.stdout and "unrecognized arguments: --jbs" in proc.stdout
    assert "Discovered" not in proc.stdout

    proc = _run_runner(probe_dir, "-rA", "-x")
    assert proc.returncode == 0, proc.stdout
    assert "2✓" in proc.stdout or "2 passed" in proc.stdout, proc.stdout


def test_known_flag_missing_value_errors_with_usage_instead_of_sweeping(
    tmp_path: Path,
) -> None:
    """``--tb`` with no value is a pytest UsageError, not a per-file sweep.

    The flag itself is known, so an unknown-token check alone lets it through;
    pytest's own parser must be allowed to reject it up front.
    """
    probe_dir = _make_probe_dir(tmp_path)

    proc = _run_runner(probe_dir, "--tb")
    assert proc.returncode == 2, proc.stdout
    assert "usage:" in proc.stdout and "--tb: expected one argument" in proc.stdout
    assert "Discovered" not in proc.stdout


def test_file_retry_self_heals_and_prints_both_attempts(tmp_path: Path) -> None:
    """A pass-on-retry is green, loud, and retains the failing traceback."""
    repo_root = _probe_root(tmp_path)
    runner = repo_root / "scripts" / "run_tests_parallel.py"
    marker = tmp_path / "ran-once"
    probe = tmp_path / "test_flaky_probe.py"
    probe.write_text(
        textwrap.dedent(
            f"""
            from pathlib import Path

            def test_flaky_once():
                marker = Path({str(marker)!r})
                if not marker.exists():
                    marker.write_text("failed once")
                    assert False, "simulated first-attempt flake"
                assert True
            """
        ),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(runner),
            "--files",
            str(probe),
            "--file-retries",
            "1",
            "-j",
            "1",
            "-q",
        ],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=60,
        check=False,
    )

    assert proc.returncode == 0, proc.stdout
    assert "FLAKY file" in proc.stdout
    assert "simulated first-attempt flake" in proc.stdout
    assert "first-attempt output" in proc.stdout
    assert "retry output" in proc.stdout




# ---------------------------------------------------------------------------
# Zero-collection is not a pass; node ids are translated, not dropped.
#
# Both behaviors were real foot-guns: a run where NOTHING was collected printed
# "0 tests passed, 0 failed (100% complete)" (reads green), and a pytest node id
# (`file.py::Class::test`) was silently discarded by path discovery so the run
# ended with "No test files to run" while looking like an accepted selector.


def test_zero_collected_across_run_fails_and_says_so(tmp_path: Path) -> None:
    """A -k that matches nothing must FAIL, not report a green summary."""
    probe_dir = _make_probe_dir(tmp_path)
    proc = _run_runner(probe_dir, "-k", "zzz_matches_nothing")
    assert proc.returncode == 1, proc.stdout
    assert "NO TESTS RAN" in proc.stdout
    assert "NOT a pass" in proc.stdout




def test_fail_on_skip_fails_a_run_with_any_skip_even_beside_an_xfail(tmp_path: Path) -> None:
    """--fail-on-skip reads the parsed skip count, not the progress line.

    The remote-backends lane once grepped the line for an ``<n>s,`` suffix,
    which an xfail printed after the skip (``1✓ 1s 1xf, ...``) hid.
    """
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    (probe_dir / "test_skipprobe.py").write_text(
        "import pytest\n\n"
        "def test_runs():\n    assert True\n\n"
        "def test_skips():\n    pytest.skip('host not wired')\n\n"
        "@pytest.mark.xfail(strict=True)\ndef test_xfails():\n    assert False\n"
    )
    plain = _run_runner(probe_dir)
    assert plain.returncode == 0, plain.stdout
    assert "1s 1xf," in plain.stdout, plain.stdout

    gated = _run_runner(probe_dir, "--fail-on-skip")
    assert gated.returncode == 1, gated.stdout
    assert "1 test SKIPPED under --fail-on-skip" in gated.stdout
    assert "test_skipprobe.py  (1 skipped)" in gated.stdout


def test_fail_on_skip_passes_a_run_without_skips(tmp_path: Path) -> None:
    proc = _run_runner(_make_probe_dir(tmp_path), "--fail-on-skip")
    assert proc.returncode == 0, proc.stdout
    assert "SKIPPED" not in proc.stdout


@pytest.mark.parametrize("form,expected", [
    ("positional", ["alpha", "beta"]), ("bare-k", ["alpha"]),
    ("node-id", ["alpha"]), ("explicit-k", ["beta"]),
    ("pathsep", ["alpha", "beta", "gamma"]),
])
def test_runner_selection_records_actual_test_identity(tmp_path, form, expected):
    probe = tmp_path / "probe"
    other = tmp_path / "other"
    probe.mkdir()
    other.mkdir()
    receipt = tmp_path / "witnesses"
    receipt.mkdir()
    for directory, filename, names in ((probe, "test_flags.py", ["alpha", "beta"]),
                                       (other, "test_other.py", ["gamma"])):
        (directory / filename).write_text("from pathlib import Path\n" + "".join(
            f"def test_{name}():\n    Path({str(receipt / name)!r}).touch()\n" for name in names
        ), encoding="utf-8")
    target = str(probe / "test_flags.py")
    arguments = {
        "positional": [str(probe), "-q"],
        "bare-k": ["--paths", str(probe), "-k", "test_alpha"],
        "node-id": [target + "::test_alpha"],
        "explicit-k": [target + "::test_alpha", "-k", "test_beta"],
        "pathsep": ["--paths", os.pathsep.join([str(probe), str(other)])],
    }[form]
    runner = _probe_root(tmp_path) / "scripts/run_tests_parallel.py"
    result = subprocess.run([sys.executable, str(runner), *arguments, "-j", "1", "--file-timeout", "30"],
                            cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted(path.name for path in receipt.iterdir()) == expected


@pytest.mark.parametrize("selector", ["files", "discovery"])
@pytest.mark.parametrize("ignore", ["glob", "glob-spaced", "path"])
def test_passthrough_ignore_drops_files_the_runner_hands_pytest_explicitly(
    tmp_path, selector, ignore,
):
    """Each file reaches its own pytest as an explicit argument, which pytest's
    --ignore/--ignore-glob never filter; the runner must apply them itself. The
    Windows lane's ``--ignore-glob='*test_desktop_update_windows_*.py'`` gate was a
    no-op, so those files ran (and hit the per-file cap) on PRs it meant to spare."""
    root = _probe_root(tmp_path)   # relative globs anchor at the repo root (per-file pytest's cwd)
    probe = root / "tests" / "probe"
    probe.mkdir(parents=True)
    receipt = tmp_path / "witnesses"
    receipt.mkdir()
    for name in ("keep", "gated_skipme"):
        (probe / f"test_{name}.py").write_text(
            f"from pathlib import Path\ndef test_{name}():\n    Path({str(receipt / name)!r}).touch()\n",
            encoding="utf-8")
    pick = (["--files", os.pathsep.join(f"tests/probe/test_{n}.py" for n in ("keep", "gated_skipme"))]
            if selector == "files" else ["--paths", str(probe)])
    flag = {"glob": ["--ignore-glob=*test_gated_*.py"],
            "glob-spaced": ["--ignore-glob", "*test_gated_*.py"],
            "path": ["--ignore=tests/probe/test_gated_skipme.py"]}[ignore]
    runner = root / "scripts/run_tests_parallel.py"
    result = subprocess.run([sys.executable, str(runner), *pick, "-j", "1", "--file-timeout", "30", "--", *flag],
                            cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted(path.name for path in receipt.iterdir()) == ["keep"], result.stdout
    assert "excluded 1 test file" in result.stdout, result.stdout




@pytest.mark.platforms("posix")  # POSIX signal death; Windows has no SIGSEGV exit
def test_interpreter_crash_is_reported_as_a_crash_not_as_no_tests_ran(tmp_path: Path) -> None:
    """A file whose interpreter dies by signal is classified as CRASHED (#113186).

    A native fault after some tests passed leaves no pytest summary line, so
    every count parses to 0. The runner used to file that under "no tests ran
    (collection/import error)" beneath a summary reading ``0 failed`` — two
    wrong diagnoses for one real bug. The crash must be named on the summary
    line and in the failure buckets, and the run must still exit non-zero.
    """
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    (probe_dir / "test_probe_crash.py").write_text(
        textwrap.dedent(
            """
            import os, signal

            def test_before():
                assert True

            def test_crash():
                os.kill(os.getpid(), signal.SIGSEGV)
            """
        )
    )

    proc = _run_runner(probe_dir, "--file-retries", "0")

    assert proc.returncode != 0
    assert "1 file CRASHED" in proc.stdout
    assert "SIGSEGV" in proc.stdout
    assert "where no tests ran" not in proc.stdout
    assert "NO TESTS RAN" not in proc.stdout


def test_parse_summary_counts_setup_errors() -> None:
    """"41 passed, 7 errors" parses both counts (the input the Summary relies on)."""
    import importlib.util

    runner = Path(__file__).resolve().parents[2] / "scripts" / "run_tests_parallel.py"
    spec = importlib.util.spec_from_file_location("_rtp_errors_probe", runner)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fake = (
        "tests/tools/test_plugin_guard.py ....EEEEEEE\n"
        "ERROR tests/tools/test_plugin_guard.py::test_x - RuntimeError: boom\n"
        "======= 41 passed, 7 errors in 3.21s =======\n"
    )
    assert mod._parse_pytest_summary(fake) == {"passed": 41, "errors": 7}


def test_setup_errors_are_named_on_the_summary_line(tmp_path: Path) -> None:
    """Setup ERRORs must appear on the Summary line, not hide behind "0 failed".

    A file whose tests all pass except for fixture-setup ERRORs exits 1, but
    the Summary used to read "N tests passed, 0 failed" and the file was
    filed under "all tests passed but pytest exited non-zero". The error
    count must be on the Summary line and in its own failure bucket.
    """
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    (probe_dir / "test_probe_setup_errors.py").write_text(
        textwrap.dedent(
            """
            import pytest

            @pytest.fixture
            def broken():
                raise RuntimeError("setup boom")

            def test_ok_one():
                assert True

            def test_ok_two():
                assert True

            @pytest.mark.parametrize("n", range(3))
            def test_needs_broken(broken, n):
                assert True
            """
        )
    )

    proc = _run_runner(probe_dir, "--file-retries", "0")

    assert proc.returncode == 1, proc.stdout
    summary = next(l for l in proc.stdout.splitlines() if "=== Summary:" in l)
    assert "2 tests passed, 0 failed, 3 errors" in summary, summary
    assert "with pytest ERRORs" in proc.stdout
    assert "(2 passed, 3 errors)" in proc.stdout
    assert "all tests passed but pytest exited non-zero" not in proc.stdout
    assert "where no tests ran" not in proc.stdout


def test_clean_run_summary_has_no_errors_note(tmp_path: Path) -> None:
    probe_dir = _make_probe_dir(tmp_path)
    proc = _run_runner(probe_dir)
    assert proc.returncode == 0, proc.stdout
    summary = next(l for l in proc.stdout.splitlines() if "=== Summary:" in l)
    assert "error" not in summary, summary


def test_import_error_file_is_a_failed_file_on_the_summary_line(tmp_path: Path) -> None:
    """A file that dies at import is a FAILED file on the Summary line, with its cause.

    pytest interrupts it with exit 2 and ``collected 0 items / 1 error``, so
    it has no failed-test count: the Summary used to read "2 tests passed,
    0 failed" beside it. A file that collects nothing (pytest exit 5, e.g.
    platform-gated) stays a pass.
    """
    probe_dir = _make_probe_dir(tmp_path)
    (probe_dir / "test_probe_import_error.py").write_text(
        "@pytest.mark.parametrize('n', [1])\ndef test_n(n):\n    assert n\n"
    )
    (probe_dir / "test_probe_collects_nothing.py").write_text("VALUE = 1\n")

    proc = _run_runner(probe_dir, "--file-retries", "0")

    assert proc.returncode == 1, proc.stdout
    summary = next(l for l in proc.stdout.splitlines() if "=== Summary:" in l)
    assert "2 tests passed, 0 failed, 1 error" in summary, summary
    assert "FAILED: 1 of 3 files (1 at import/collection)" in summary, summary
    lines = proc.stdout.splitlines()
    header = lines.index("=== 1 file that FAILED AT IMPORT/COLLECTION (0 tests ran) ===")
    cause = lines[header + 1]
    assert "test_probe_import_error.py" in cause, proc.stdout
    assert "NameError: name 'pytest' is not defined" in cause, proc.stdout
    assert "where no tests ran" not in proc.stdout


def test_named_test_path_that_does_not_exist_fails_the_run(tmp_path: Path) -> None:
    """A mistyped or deleted file named on the command line must not run green without it."""
    probe_dir = _make_probe_dir(tmp_path)
    runner = _probe_root(tmp_path) / "scripts" / "run_tests_parallel.py"
    missing = probe_dir / "test_probe_not_there.py"

    proc = subprocess.run(
        [sys.executable, str(runner), str(probe_dir / "test_flagprobe.py"), str(missing),
         "-j", "1", "--file-timeout", "30"],
        cwd=probe_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace", timeout=60, check=False,
    )

    assert proc.returncode == 2, proc.stdout
    assert f"no such test path: {missing}" in proc.stdout
    assert "=== Summary:" not in proc.stdout


# ── --files-from: file-backed explicit file lists ───────────────────────────
#
# --files carries the whole list as ONE argv element, and Linux caps a
# single argument at MAX_ARG_STRLEN (128 KiB) — a much smaller limit than
# ARG_MAX. The whole-suite list (~210 KB) dies with E2BIG in execve before
# the runner's first line runs. --files-from takes the same explicit list
# from a file (or stdin via '-'), one path per line, so the list is bounded
# by the filesystem instead of one argv element.


def test_files_from_runs_exactly_the_listed_files(tmp_path: Path) -> None:
    """A newline-separated list file bypasses discovery like --files."""
    probe_dir = _make_probe_dir(tmp_path)
    extra = tmp_path / "probe_extra"
    extra.mkdir()
    (extra / "test_extra.py").write_text("def test_extra():\n    assert True\n")

    list_file = tmp_path / "files.txt"
    list_file.write_text(
        f"{probe_dir / 'test_flagprobe.py'}\n\n{extra / 'test_extra.py'}\n",
        encoding="utf-8",
    )

    # --paths points at the probe dir too; an explicit list must win and
    # NOT discover the extra file by accident.
    proc = _run_runner(probe_dir, "--files-from", str(list_file), "-q")
    assert proc.returncode == 0, proc.stdout
    assert "Running 2 test files" in proc.stdout, proc.stdout
    assert "3 passed" not in proc.stdout, proc.stdout


def test_files_from_dash_reads_the_list_from_stdin(tmp_path: Path) -> None:
    """--files-from - reads the list from stdin."""
    probe_dir = _make_probe_dir(tmp_path)

    repo_root = Path(__file__).resolve().parent.parent.parent
    runner = repo_root / "scripts" / "run_tests_parallel.py"
    proc = subprocess.run(
        [sys.executable, str(runner), "--files-from", "-",
         "-j", "1", "--file-timeout", "30", "-q"],
        input=f"{probe_dir / 'test_flagprobe.py'}\n",
        cwd=repo_root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace", timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout
    assert "Running 1 test files" in proc.stdout, proc.stdout
    assert "✓2" in proc.stdout or "2 passed" in proc.stdout, proc.stdout


@pytest.mark.platforms("posix")  # uid-keyed; Windows has no os.getuid and a per-user temp dir
def test_scratch_root_is_per_user(tmp_path: Path, monkeypatch) -> None:
    """Two users on one host must never share the runner's scratch root.

    A fixed literal in a world-writable sticky dir belongs to whoever created it first: a
    root-owned root (a container or system-service run) makes every later ``mkdtemp`` there
    fail with EPERM for every other user, with no non-root way back.
    """
    import importlib

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))
    runner = importlib.import_module("run_tests_parallel")

    # Exercise the non-/var/tmp arm so the probe never mints roots in the real shared dir.
    # (Narrow: on 3.14 ``Path.is_dir()`` itself goes through ``os.path.isdir``.)
    monkeypatch.setattr(runner.tempfile, "gettempdir", lambda: str(tmp_path))
    real_isdir = os.path.isdir
    monkeypatch.setattr(runner.os.path, "isdir",
                        lambda path: False if str(path) == "/var/tmp" else real_isdir(path))

    monkeypatch.setattr(runner.os, "getuid", lambda: 1000)
    mine = Path(runner._runner_scratch_root())
    monkeypatch.setattr(runner.os, "getuid", lambda: 0)
    theirs = Path(runner._runner_scratch_root())

    assert mine != theirs
    assert mine.is_dir() and theirs.is_dir()
    assert mine.parent == tmp_path and theirs.parent == tmp_path


@pytest.mark.platforms("posix")
def test_scratch_candidates_keep_a_distinct_fallback_when_tempdir_is_var_tmp(monkeypatch) -> None:
    """A duplicate preferred/system-temp path must not erase the fallback candidate."""
    import importlib

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))
    runner = importlib.import_module("run_tests_parallel")
    monkeypatch.setattr(runner.os, "getuid", lambda: 1000)
    monkeypatch.setattr(runner.os.path, "isdir", lambda path: str(path) == "/var/tmp")
    monkeypatch.setattr(runner.tempfile, "gettempdir", lambda: "/var/tmp")

    assert runner._scratch_root_candidates() == [
        Path("/var/tmp/hermes-pytest-1000"),
        Path("/var/tmp/hermes-pytest-1000-fallback"),
    ]


@pytest.mark.parametrize(
    "probe_error",
    [PermissionError("existing root is not writable"), OSError(errno.ENOSPC, "no space")],
    ids=["permission", "enospc"],
)
def test_scratch_root_falls_back_when_var_tmp_is_not_writable(
    tmp_path: Path, monkeypatch, capsys, probe_error: OSError
) -> None:
    """A root whose mkdir succeeds but probe fails must use a distinct sibling."""
    import importlib

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))
    runner = importlib.import_module("run_tests_parallel")

    real_makedirs = runner.os.makedirs
    real_mkdtemp = runner.tempfile.mkdtemp
    real_isdir = runner.os.path.isdir
    uid_suffix = ""
    if hasattr(runner.os, "getuid"):
        monkeypatch.setattr(runner.os, "getuid", lambda: 1000)
        uid_suffix = "-1000"
    monkeypatch.setattr(runner.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(runner.os.path, "isdir",
                        lambda path: True if str(path) == "/var/tmp" else real_isdir(path))

    blocked_var_tmp_roots = {
        Path("/var/tmp") / f"hermes-pytest{uid_suffix}",
        Path("/var/tmp") / f"hermes-pytest{uid_suffix}-fallback",
    }

    def deny_var_tmp(path, *args, **kwargs):
        if Path(path) in blocked_var_tmp_roots:
            raise PermissionError("read-only test fixture")
        return real_makedirs(path, *args, **kwargs)

    def fail_existing_root(*args, **kwargs):
        if kwargs.get("dir") and Path(kwargs["dir"]) == tmp_path / f"hermes-pytest{uid_suffix}":
            raise probe_error
        return real_mkdtemp(*args, **kwargs)

    monkeypatch.setattr(runner.os, "makedirs", deny_var_tmp)
    monkeypatch.setattr(runner.tempfile, "mkdtemp", fail_existing_root)

    root = Path(runner._runner_scratch_root())

    assert root == tmp_path / f"hermes-pytest{uid_suffix}-fallback"
    assert root.is_dir()
    assert "Hermes test scratch fallback selected" in capsys.readouterr().err


def test_scratch_candidates_skip_a_system_temp_inside_native_home(tmp_path: Path, monkeypatch) -> None:
    """Relocation must use the native-home sibling instead of a nested temp directory."""
    import importlib

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))
    runner = importlib.import_module("run_tests_parallel")
    native = tmp_path / "native-home"
    native.mkdir()
    monkeypatch.setattr(runner.os.path, "isdir", lambda path: False if str(path) == "/var/tmp" else True)
    monkeypatch.setattr(runner.tempfile, "gettempdir", lambda: str(native / "tmp"))

    candidates = runner._scratch_root_candidates(native)

    assert candidates[0] == tmp_path / "hermes-pytest"
    assert all(not candidate.resolve().is_relative_to(native) for candidate in candidates)


def test_runner_subprocess_uses_fallback_after_existing_root_probe_fails(tmp_path: Path) -> None:
    """The real runner path survives mkdir success followed by mkdtemp failure."""
    repo_root = Path(__file__).resolve().parents[2]
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    uid_suffix = f"-{os.getuid()}" if hasattr(os, "getuid") else ""
    blocked = scratch / f"hermes-pytest{uid_suffix}"
    blocked.mkdir()

    shim = tmp_path / "sitecustomize"
    shim.mkdir()
    (shim / "sitecustomize.py").write_text(
        "import os, tempfile\n"
        "_isdir = os.path.isdir\n"
        "os.path.isdir = lambda path: False if str(path) == '/var/tmp' else _isdir(path)\n"
        "_mkdtemp = tempfile.mkdtemp\n"
        "_blocked = os.environ['HERMES_TEST_BLOCKED_ROOT']\n"
        "def _probe(*args, **kwargs):\n"
        "    if str(kwargs.get('dir')) == _blocked:\n"
        "        raise PermissionError('existing root is not writable')\n"
        "    return _mkdtemp(*args, **kwargs)\n"
        "tempfile.mkdtemp = _probe\n",
        encoding="utf-8",
    )
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    (probe_dir / "test_fallback.py").write_text(
        "import tempfile\n"
        "from pathlib import Path\n"
        "def test_runner_selected_distinct_fallback():\n"
        "    assert Path(tempfile.gettempdir()).parent.name.endswith('-fallback')\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env.update({
        "TMPDIR": str(scratch),
        "TMP": str(scratch),
        "TEMP": str(scratch),
        "PYTHONPATH": str(shim),
        "HERMES_TEST_BLOCKED_ROOT": str(blocked),
    })
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "run_tests_parallel.py"),
         "--paths", str(probe_dir), "-j", "1", "--file-timeout", "30"],
        cwd=repo_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )

    assert proc.returncode == 0, proc.stdout


def test_off_host_note_names_platforms_specs_that_exclude_this_host(tmp_path: Path) -> None:
    """A green local run must say which platforms() tests were skipped and where
    they run; specs are resolved (posix is not off-host on Linux or macOS)."""
    probe_dir = _make_probe_dir(tmp_path)
    (probe_dir / "test_gated.py").write_text(
        "import pytest\n\n"
        "@pytest.mark.platforms('not linux')\ndef test_elsewhere():\n    assert True\n\n"
        "@pytest.mark.platforms('posix')\ndef test_posix():\n    assert True\n\n"
        "@pytest.mark.platforms('windows')\ndef test_windows():\n    assert True\n",
        encoding="utf-8",
    )
    proc = _run_runner(probe_dir)
    notes = [line for line in proc.stdout.splitlines() if "SKIPPED on this host" in line]
    host = {"linux": "linux", "darwin": "macos", "win32": "windows"}[sys.platform]
    off_host = {"windows"} - {host}
    if host == "linux":
        off_host.add("not linux")
    if host == "windows":
        off_host.add("posix")
    assert {n.split("platforms(")[1].split(")")[0].strip("'") for n in notes} == off_host, proc.stdout
    assert all("they run on the" in n for n in notes), proc.stdout


def test_slices_partition_the_suite_exactly_even_with_different_duration_caches(capsys) -> None:
    """Each CI slice job restores its own duration cache; the slices must still cover every file once."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "rtp_slices", Path(__file__).resolve().parents[2] / "scripts" / "run_tests_parallel.py")
    rtp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rtp)
    root = Path("/repo")
    files = [root / f"tests/t_{i:03d}.py" for i in range(101)]
    caches = [{f"tests/t_{i:03d}.py": float(i) for i in range(101)}, {"tests/t_000.py": 500.0}, {}]
    slices = [rtp._slice_files(list(reversed(files)) if i % 2 else files, i % 3 + 1, 3, caches[i % 3], root)
              for i in range(3)]
    assert sorted(f for s in slices for f in s) == sorted(files)


def test_slices_balance_on_the_committed_weights_identically_in_every_job(tmp_path, capsys) -> None:
    """Heavy files that sorted round-robin would stack into one slice are spread, every job
    computes the same partition whatever cache it restored, and every file runs exactly once."""
    rtp = _load_runner("rtp_weights")
    files = [tmp_path / f"tests/t_{i:03d}.py" for i in range(90)]
    for f in files:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.touch()
    heavy = files[::3][:6]  # t_000, t_003, ...: all slice 1 of 3 under round-robin
    weights = {f"tests/{f.name}": 64 for f in heavy}
    weights["tests/t_deleted.py"] = 128  # a stale entry must not break or skew anything
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "run_tests_slice_weights.json").write_text(json.dumps(weights), encoding="utf-8")
    caches = [{f"tests/t_{i:03d}.py": float(90 - i) for i in range(90)}, {"tests/t_001.py": 900.0}, {}]

    partitions = [
        [rtp._slice_files(order, i, 3, cache, tmp_path) for i in (1, 2, 3)]
        for order, cache in zip((files, list(reversed(files)), files[45:] + files[:45]), caches)
    ]

    assert partitions[0] == partitions[1] == partitions[2]
    assert sorted(f for s in partitions[0] for f in s) == sorted(files)
    assert [sum(f in heavy for f in s) for s in partitions[0]] == [2, 2, 2]
    assert [len(s) for s in partitions[0]] == [30, 30, 30]  # unknown files share the default weight
    assert "1 slice weights name files that no longer exist" in capsys.readouterr().out


def test_slice_weights_regenerate_from_the_runners_own_progress_lines(tmp_path, capsys) -> None:
    """--write-slice-weights reads what the runner prints per file (also with CI log prefixes):
    median across runs, files under the floor dropped, the rest rounded to a power of two."""
    rtp = _load_runner("rtp_regen")
    root = tmp_path

    def progress(walls: dict[str, float], rc: int) -> str:
        for name, wall in walls.items():
            rtp._print_progress(1, 10, root / name, rc, wall, root, 1, 0, {}, {"passed": 3, "skipped": 1}, wall)
        return capsys.readouterr().out

    # Each median picks its bucket apart from min/mean/max and floor/ceil; edge.py sits on the floor.
    runs = [{"tests/slow.py": 100.0, "tests/mid.py": 7.0, "tests/edge.py": 8.0, "tests/fast.py": 1.5},
            {"tests/slow.py": 190.0, "tests/mid.py": 23.0, "tests/edge.py": 8.0, "tests/fast.py": 9.0},
            {"tests/slow.py": 900.0, "tests/mid.py": 20.0, "tests/edge.py": 8.0}]
    logs = []
    for i, walls in enumerate(runs):
        text = progress(walls, rc=int(i == 1))  # run 1's files failed, so the runner printed ✗ for them
        if i == 1:  # a GitHub job log: every line carries a timestamp
            text = "".join(f"2026-12-03T13:25:07.3147735Z {line}\n" for line in text.splitlines())
        logs.append(tmp_path / f"run{i}.log")
        logs[-1].write_text(text, encoding="utf-8")
    (root / "scripts").mkdir()

    assert rtp._write_slice_weights([str(p) for p in logs], root) == 0

    written = json.loads((root / "scripts" / "run_tests_slice_weights.json").read_text(encoding="utf-8"))
    assert written == {"tests/edge.py": 8, "tests/mid.py": 16, "tests/slow.py": 256}
    assert rtp._load_slice_weights(root) == written
    (tmp_path / "empty.log").write_text("no progress lines here\n", encoding="utf-8")
    assert rtp._write_slice_weights([str(tmp_path / "empty.log")], root) == 1  # keeps the weights it had
    assert rtp._load_slice_weights(root) == written


def test_slice_weights_preserve_spaces_in_progress_paths(tmp_path, capsys) -> None:
    rtp = _load_runner("rtp_spaces")
    name = "tests/regression fixtures/test_example.py"
    rtp._print_progress(1, 1, tmp_path / name, 0, 17.0, tmp_path, 1, 0, {}, {"passed": 1}, 17.0)
    assert rtp._slice_weights_from_logs([capsys.readouterr().out]) == {name: 16}


def test_slice_weights_normalize_windows_progress_paths() -> None:
    rtp = _load_runner("rtp_windows_progress")
    log = r"[100.0% |     1/~1 | ✓1 | ✗0] ✓ tests\tools\test_example.py (1✓, 17.0s)"
    assert rtp._slice_weights_from_logs([log]) == {"tests/tools/test_example.py": 16}


def test_windows_runner_walls_never_become_linux_slice_weights(tmp_path, capsys) -> None:
    """An install journey takes ~900 s on its Windows runner and is skipped in ~1.5 s on Linux:
    the median of both was a Linux weight of ~1.5 s at best and the journey's 900 s at worst."""
    rtp = _load_runner("rtp_windows_logs")
    journey = "tests/e2e/core/windows_update/test_crash_cells.py"
    linux = tmp_path / "linux.log"
    linux.write_text(f"[ 82.3% |   330/~401 | ✓858 | ✗  1] ✓ {journey} (6 tests, 1.7s)\n"
                     "[ 90.0% |   331/~401 | ✓859 | ✗  1] ✓ tests/tools/test_slow.py (3✓, 40.0s)\n",
                     encoding="utf-8")
    windows = [tmp_path / f"win{i}.log" for i in range(2)]
    for path in windows:
        path.write_text("2026-12-11T01:11:54.8948841Z [100.0% |     6/~6 | ✓6 | ✗0] ✓ "
                        f"{journey.replace('/', chr(92))} (6✓, 908.3s)\r\n", encoding="utf-8")
    (tmp_path / "scripts").mkdir()

    assert rtp._write_slice_weights([str(p) for p in (linux, *windows)], tmp_path) == 0

    written = json.loads((tmp_path / "scripts" / "run_tests_slice_weights.json").read_text(encoding="utf-8"))
    assert written == {"tests/tools/test_slow.py": 32}
    assert "skipped 2 Windows runner log(s)" in capsys.readouterr().out


def test_slice_weights_match_windows_paths_by_their_posix_form() -> None:
    """The weights file holds POSIX paths; a Windows checkout looks files up by
    backslash paths, so the weights must still reach them (Windows arm64 slices too)."""
    rtp = _load_runner("rtp_winkeys")
    root = PureWindowsPath(r"C:\work\hermes-agent")
    files = [root / "tests" / "hermes_cli" / "test_x.py", root / "tests" / "test_y.py",
             PureWindowsPath(r"D:\elsewhere\tests\test_z.py")]
    weights = {"tests/hermes_cli/test_x.py": 64, "tests/test_gone.py": 8, "tests/test_z.py": 16}

    assert rtp._slice_durations(files, weights, root) == {r"tests\hermes_cli\test_x.py": 64}
    posix_root = PurePosixPath("/work/hermes-agent")
    assert rtp._slice_durations([posix_root / "tests/hermes_cli/test_x.py"], weights, posix_root) == {
        "tests/hermes_cli/test_x.py": 64}


_FORK_PROBE = textwrap.dedent("""
    import atexit, json, multiprocessing, multiprocessing.util, os, sys, tempfile
    from pathlib import Path

    OUT = Path({out!r})

    def _worker_facts(parent_tmpdir):
        return {{
            "tmpdir_is_parents": os.environ.get("TMPDIR") == parent_tmpdir,
            "gettempdir_under_parents": tempfile.gettempdir().startswith(parent_tmpdir),
            "own_pid": os.getpid() != int(os.environ["PROBE_PARENT_PID"]),
        }}

    def _nested_workers():
        # A test's own workers, as a real suite starts them: spawn, and the default.
        os.environ["PROBE_PARENT_PID"] = str(os.getpid())
        facts = {{}}
        for method in ("spawn", None):
            ctx = multiprocessing.get_context(method)
            with ctx.Pool(1) as pool:
                facts[method or "default"] = pool.apply(_worker_facts, (os.environ["TMPDIR"],))
        return facts

    def test_child_starts_like_a_fresh_pytest_process():
        atexit.register(lambda: (OUT.parent / ("atexit-" + OUT.name)).write_text("ran"))
        OUT.write_text(json.dumps({{
            "own_session": os.getsid(0) == os.getpid(),
            "tmpdir": os.environ.get("TMPDIR"),
            "temproot": os.environ.get("PYTEST_DEBUG_TEMPROOT"),
            "gettempdir": tempfile.gettempdir(),
            "cwd": os.getcwd(),
            "path0": sys.path[0],
            "sys_path": sys.path,
            "argv0": sys.argv[0],
            "product_preloaded": sorted(m for m in ("hermes_cli", "agent", "gateway", "tools") if m in sys.modules),
            "forkserver_env": os.environ.get("HERMES_TEST_FORKSERVER"),
            "mp_process": multiprocessing.current_process().name,
            "mp_parent": multiprocessing.parent_process(),
            "main_module": sys.modules["__main__"].__spec__.name,
            "mp_main_is_main": sys.modules.get("__mp_main__") is sys.modules["__main__"],
            "mp_tempdir_in_tmpdir": multiprocessing.util.get_temp_dir().startswith(os.environ["TMPDIR"]),
            "nested_workers": _nested_workers(),
        }}))

    def test_failure_is_reported():
        assert {fail!r} == "no"
""").lstrip()


@pytest.mark.platforms("linux")
def test_fork_server_child_matches_a_fresh_pytest_subprocess(tmp_path: Path, monkeypatch) -> None:
    """HERMES_TEST_FORKSERVER=1 must hand each file the state a fresh ``python -m pytest`` has."""
    seen = {}
    for fork in ("", "1"):
        probe_dir = tmp_path / f"probe{fork}"
        probe_dir.mkdir()
        out = tmp_path / f"facts{fork}.json"
        (probe_dir / "test_probe_fork.py").write_text(_FORK_PROBE.format(out=str(out), fail="no"), encoding="utf-8")
        # Runs first (-j 1, path order): the probe must not be the server's first child,
        # which inherits less runner state than every later one. The first file copies
        # the runner's environment before the knob is consumed, so it checks that.
        (probe_dir / "test_a_first.py").write_text(
            "import os\n\ndef test_first():\n    assert 'HERMES_TEST_FORKSERVER' not in os.environ\n",
            encoding="utf-8")
        monkeypatch.setenv("HERMES_TEST_FORKSERVER", fork)
        # No retries: a retried first file runs after the knob is consumed and passes anyway.
        proc = _run_runner(probe_dir, "--file-retries", "0")
        assert proc.returncode == 0, proc.stdout
        assert ("fork server: on" in proc.stdout) == bool(fork), proc.stdout
        facts = json.loads(out.read_text())
        assert (tmp_path / f"atexit-facts{fork}.json").read_text() == "ran"
        assert facts["tmpdir"] == facts["temproot"] == facts["gettempdir"], facts
        # Per-run paths differ between the two runs; compare their shape instead.
        facts["tmpdir"] = facts["temproot"] = facts["gettempdir"] = "<per-file root>"
        facts["cwd"] = os.path.relpath(facts["cwd"], tmp_path).replace(os.sep, "/")
        facts["path0"] = os.path.relpath(facts["path0"], tmp_path).replace(os.sep, "/").replace(f"probe{fork}", "probe")
        facts["sys_path"] = [p.replace(str(tmp_path), "<tmp>").replace(f"probe{fork}", "probe") for p in facts["sys_path"]]
        seen[fork] = facts
    assert seen["1"] == seen[""], seen
    # A test's own workers start, see the file's TMPDIR, and return their result.
    worker = {"tmpdir_is_parents": True, "gettempdir_under_parents": True, "own_pid": True}
    assert seen["1"]["nested_workers"] == {"spawn": worker, "default": worker}, seen["1"]
    assert seen["1"]["own_session"] and seen["1"]["product_preloaded"] == []
    assert seen["1"]["forkserver_env"] is None  # the runner consumes it; tests never see it


@pytest.mark.platforms("linux")
def test_no_file_in_the_opening_wave_sees_the_fork_server_knob(tmp_path: Path, monkeypatch) -> None:
    """Files that copy the runner's env before the first one starts the server must not see the knob."""
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    check = "import os\n\ndef test_knob_absent():\n    assert 'HERMES_TEST_FORKSERVER' not in os.environ\n"
    for i in range(24):
        (probe_dir / f"test_wave_{i:02d}.py").write_text(check, encoding="utf-8")
    monkeypatch.setenv("HERMES_TEST_FORKSERVER", "1")
    proc = _run_runner(probe_dir, "-j", "12", "--file-retries", "0")
    assert proc.returncode == 0, proc.stdout
    assert "fork server: on" in proc.stdout and "24 tests passed" in proc.stdout, proc.stdout


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("tail", [(), ("--", "--")], ids=["plain", "literal-double-dash"])
def test_fork_server_files_still_run_under_w_error(tmp_path: Path, monkeypatch, tail) -> None:
    """The server preloads anyio, which pytest then warns it cannot rewrite: -W error must not abort every file."""
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    (probe_dir / "test_w_error.py").write_text("def test_ok():\n    pass\n", encoding="utf-8")
    monkeypatch.delenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD")  # autoload marks anyio for rewrite, as in a real run
    monkeypatch.setenv("HERMES_TEST_FORKSERVER", "1")
    proc = _run_runner(probe_dir, "--file-retries", "0", "-W", "error", *tail)
    assert proc.returncode == 0, proc.stdout
    assert "fork server: on" in proc.stdout and "1 tests passed" in proc.stdout, proc.stdout


@pytest.mark.platforms("linux")
def test_fork_server_reports_failures_and_kills_stragglers(tmp_path: Path, monkeypatch) -> None:
    """A failing file is red, and a hung file is killed at the per-file timeout, under the fork server."""
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    (probe_dir / "test_probe_red.py").write_text(
        _FORK_PROBE.format(out=str(tmp_path / "f.json"), fail="yes"), encoding="utf-8")
    grandchild = tmp_path / "grandchild.pid"
    # The grandchild's env lacks the file's temp root, so only the process-group
    # kill can find it, not the runner's leftover sweep.
    (probe_dir / "test_probe_hang.py").write_text(
        "import os, subprocess, time\n\n"
        "def test_hangs():\n"
        "    child = subprocess.Popen(['sleep', '600'], env={'PATH': os.environ['PATH']})\n"
        f"    open({str(grandchild)!r}, 'w').write(str(child.pid))\n"
        "    time.sleep(600)\n",
        encoding="utf-8")
    monkeypatch.setenv("HERMES_TEST_FORKSERVER", "1")
    proc = _run_runner(probe_dir, "-j", "2", "--file-timeout", "5", "--file-retries", "0")
    assert proc.returncode != 0, proc.stdout
    assert "test_probe_red.py" in proc.stdout and "1 failed" in proc.stdout, proc.stdout
    assert "5s exceeded; process tree SIGKILL'd" in proc.stdout, proc.stdout
    pid = int(grandchild.read_text())
    deadline = time.monotonic() + 5
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _pid_alive(pid), "the timed-out file's grandchild outlived it"


@pytest.mark.platforms("linux")
def test_fork_child_drops_the_servers_env_and_cached_tempdir(tmp_path: Path) -> None:
    """A variable only the fork server has, and its cached gettempdir(), must not reach a file."""
    repo_root = Path(__file__).resolve().parents[2]
    probe = tmp_path / "test_probe_child.py"
    probe.write_text(
        "import os, tempfile\n\n"
        "def test_sees_only_its_own_state():\n"
        "    assert 'HERMES_FORK_SERVER_ONLY' not in os.environ\n"
        "    assert tempfile.gettempdir() == os.environ['TMPDIR']\n",
        encoding="utf-8",
    )
    file_tmp = tmp_path / "file-tmp"
    file_tmp.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    env["TMPDIR"] = str(file_tmp)
    out = tmp_path / "out.txt"
    # Stand-in for the fork server: it has its own variable and has already asked gettempdir().
    server = (
        "import json, os, sys, tempfile\n"
        "os.environ['HERMES_FORK_SERVER_ONLY'] = '1'\n"
        "tempfile.tempdir = sys.argv[1]\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "from scripts import run_tests_fork_child\n"
        "run_tests_fork_child.run(argv=['pytest', sys.argv[3], '-q', '-p', 'no:cacheprovider'],\n"
        "                         cwd=sys.argv[4], env=json.loads(sys.argv[5]), sys_path=sys.path[1:],\n"
        "                         out_path=sys.argv[6])\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", server, str(tmp_path), str(repo_root), str(probe), str(tmp_path),
         json.dumps(env), str(out)],
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert proc.returncode == 0, out.read_text(encoding="utf-8") + proc.stderr
    assert "1 passed" in out.read_text(encoding="utf-8")


@pytest.mark.platforms("linux")
def test_fork_server_exit_status_survives_concurrent_starts() -> None:
    """Starting a child polls every live child; a status read racing that poll must not turn 0 into 255."""
    import multiprocessing
    from concurrent.futures import ThreadPoolExecutor

    from scripts import run_tests_launch

    ctx = multiprocessing.get_context("forkserver")

    def one(_):
        proc = ctx.Process(target=sys.exit, args=(0,))
        run_tests_launch.start_forked(proc)
        return run_tests_launch.forked_exit_status(proc, 60)

    # Unlocked, about 1 status in 400 comes back 255; 2000 children take ~3s.
    with ThreadPoolExecutor(16) as pool:
        statuses = list(pool.map(one, range(2000)))
    assert statuses == [0] * 2000, sorted(set(statuses))


def test_a_green_file_that_exits_non_zero_reports_its_exit_status(tmp_path: Path) -> None:
    """The failure dump of a file whose tests all passed must say how the process exited."""
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    (probe_dir / "conftest.py").write_text(
        "def pytest_sessionfinish(session):\n    session.exitstatus = 3\n", encoding="utf-8")
    (probe_dir / "test_green.py").write_text("def test_ok():\n    pass\n", encoding="utf-8")
    proc = _run_runner(probe_dir, "--file-retries", "0")
    assert proc.returncode != 0, proc.stdout
    assert "all tests passed but pytest exited non-zero" in proc.stdout, proc.stdout
    assert "(pytest child exit status 3)" in proc.stdout, proc.stdout


def test_files_start_slowest_cached_first_and_keep_order_without_a_cache() -> None:
    """A slow file submitted last runs alone at the end of the run; start it first."""
    rtp = _load_runner("rtp_order")
    root = Path("/repo")
    a, b, c, d = (root / f"tests/test_{n}.py" for n in "abcd")
    files = [a, b, c, d]
    cache = {"tests/test_b.py": 1.0, "tests/test_c.py": 90.0, "tests/test_d.py": 5.0}
    # Uncached a gets the 2.0s default estimate, between d and b.
    assert rtp._longest_first(files, cache, root) == [c, d, a, b]
    assert rtp._longest_first(files, {}, root) == files
