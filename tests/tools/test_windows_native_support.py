"""Behavioral tests for Windows-specific compatibility fixes.

Host-independent tests run everywhere; tests that need a real Windows host
are marked ``platforms("windows")`` (they mock only dependencies such as
``subprocess.run`` / ``os.kill``, never ``sys.platform``).
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock

import pytest


# ---------------------------------------------------------------------------
# configure_windows_stdio
# ---------------------------------------------------------------------------


class TestConfigureWindowsStdio:
    """``hermes_cli.stdio.configure_windows_stdio`` wiring.

    The function must:
    - be a no-op on non-Windows
    - only configure once per process (idempotent)
    - set PYTHONIOENCODING / PYTHONUTF8 without overriding explicit user settings
    - reconfigure sys.stdout/stderr/stdin to UTF-8 on Windows
    - flip the console code page to CP_UTF8 (65001) via ctypes
    - respect HERMES_DISABLE_WINDOWS_UTF8 opt-out
    """

    @pytest.fixture(autouse=True)
    def _reset_configured(self, monkeypatch):
        """Reload the module before each test so the _CONFIGURED flag resets."""
        # Remove from sys.modules so import triggers a fresh load
        sys.modules.pop("hermes_cli.stdio", None)
        # Fresh import now; tests import from hermes_cli.stdio themselves,
        # but this guarantees the module they get is a brand-new copy.
        import hermes_cli.stdio as _s
        _s._CONFIGURED = False
        yield
        sys.modules.pop("hermes_cli.stdio", None)

    def test_no_op_on_posix(self, monkeypatch):
        from hermes_cli import stdio

        monkeypatch.setattr(stdio, "is_windows", lambda: False)
        result = stdio.configure_windows_stdio()
        assert result is False



    def test_reconfigure_stream_handles_missing_method(self, monkeypatch):
        """StringIO-like objects without .reconfigure() must not blow up."""
        from hermes_cli import stdio
        import io

        buf = io.StringIO()
        # Must not raise
        stdio._reconfigure_stream(buf)


# ---------------------------------------------------------------------------
# terminate_pid — the centralized kill primitive
# ---------------------------------------------------------------------------


@pytest.mark.platforms("windows")
class TestTerminatePidRoutingOnWindows:
    """``gateway.status.terminate_pid`` must use taskkill /T /F on Windows.

    ``platforms("windows")``: this used to patch the module-level ``_IS_WINDOWS``
    flag on Linux, which selected the taskkill branch on a host where
    ``taskkill`` does not exist and ``gateway/status`` cannot even import its
    ``msvcrt`` branch. On the Windows runner the flag is genuinely True, so
    only ``subprocess.run`` is mocked — the dependency, not the host.
    """

    def test_force_uses_taskkill_on_windows(self, monkeypatch):
        from gateway import status

        captured = {}

        def fake_run(args, **kwargs):
            captured["args"] = args
            result = MagicMock()
            result.returncode = 0
            result.stderr = ""
            result.stdout = ""
            return result

        monkeypatch.setattr(status.subprocess, "run", fake_run)
        monkeypatch.setattr(status, "_get_process_start_time", lambda pid: 123456)
        status.terminate_pid(12345, force=True, expected_start_time=123456)

        assert captured["args"][0] == "taskkill"
        assert "/PID" in captured["args"]
        assert "12345" in captured["args"]
        assert "/T" in captured["args"]
        assert "/F" in captured["args"]

    def test_force_taskkill_failure_raises_oserror(self, monkeypatch):
        """taskkill fails and the target's held handle never signals: the error stands.

        The handle is a fake so the verdict does not depend on whatever real process
        (or exited-but-referenced process object) owns PID 12345 on the runner.
        """
        from types import SimpleNamespace

        from gateway import status, status_taskkill

        def fake_run(args, **kwargs):
            result = MagicMock()
            result.returncode = 128
            result.stderr = "ERROR: The process cannot be terminated."
            result.stdout = ""
            return result

        wait_timeout = 0x102
        kernel32 = SimpleNamespace(
            OpenProcess=MagicMock(return_value=0x1234),
            WaitForSingleObject=MagicMock(return_value=wait_timeout),
            CloseHandle=MagicMock(return_value=1),
        )
        monkeypatch.setattr(status_taskkill.ctypes, "windll", SimpleNamespace(kernel32=kernel32))
        monkeypatch.setattr(status.subprocess, "run", fake_run)
        monkeypatch.setattr(status, "_get_process_start_time", lambda pid: 123456)
        with pytest.raises(OSError, match="cannot be terminated"):
            status.terminate_pid(12345, force=True, expected_start_time=123456)
        kernel32.WaitForSingleObject.assert_called_once()
        kernel32.CloseHandle.assert_called_once()

    def test_graceful_on_windows_uses_os_kill_sigterm(self, monkeypatch):
        """Non-force path calls os.kill with SIGTERM (Windows has no SIGKILL).

        ``terminate_pid(pid)`` with force=False bypasses the taskkill branch
        and uses ``os.kill`` directly — so platform doesn't actually matter
        for the signal choice.  Verifies the getattr fallback works.
        """
        from gateway import status

        captured = {}

        def fake_kill(pid, sig):
            captured["pid"] = pid
            captured["sig"] = sig

        monkeypatch.setattr(status.os, "kill", fake_kill)
        status.terminate_pid(99, force=False)

        assert captured["pid"] == 99
        assert captured["sig"] == signal.SIGTERM

    def test_taskkill_not_found_falls_back_to_os_kill(self, monkeypatch):
        """On Windows without taskkill (WinPE, containers), fall back gracefully."""
        from gateway import status

        captured = {}

        def fake_run(args, **kwargs):
            raise FileNotFoundError(2, "taskkill not found")

        def fake_kill(pid, sig):
            captured["pid"] = pid
            captured["sig"] = sig

        monkeypatch.setattr(status.subprocess, "run", fake_run)
        monkeypatch.setattr(status.os, "kill", fake_kill)
        monkeypatch.setattr(status, "_get_process_start_time", lambda pid: 123456)
        status.terminate_pid(42, force=True, expected_start_time=123456)

        assert captured["pid"] == 42
        assert captured["sig"] == signal.SIGTERM


# ---------------------------------------------------------------------------
# OSError widening on liveness probes
#
# Post-#21561, ``ProcessRegistry._is_host_pid_alive`` delegates to
# ``gateway.status._pid_exists``, which is the cross-platform liveness
# primitive (psutil-first, ctypes/os.kill fallback). The tests below assert
# (a) the delegation is correct and (b) ``_pid_exists`` correctly widens
# Windows' ``OSError(WinError 87)`` / ``PermissionError`` behavior on the
# POSIX fallback branch.
# ---------------------------------------------------------------------------




@pytest.mark.platforms("linux")
class TestPidExistsOSErrorWidening:
    """gateway.status._pid_exists itself must widen Windows errors correctly.

    The POSIX fallback branch (reached when psutil isn't importable) is the
    only path where Python raises ``OSError(WinError 87)`` on Windows for a
    gone PID instead of ``ProcessLookupError``. The function must catch the
    wider ``OSError`` to match POSIX semantics.

    ``platforms("linux")``: the subject is the POSIX fallback branch and its
    ``os.kill`` error handling, exercised with the errno values Windows
    produces. Gating to Linux is what makes ``_IS_WINDOWS`` genuinely False
    here instead of forced false by a patch.
    """

    def test_oserror_gone_pid_returns_false(self, monkeypatch):
        """Simulate Windows' OSError(WinError 87) for a gone PID via the POSIX fallback."""
        from gateway import status

        # Force the psutil-first branch to miss so we exercise the fallback.
        monkeypatch.setitem(
            __import__("sys").modules, "psutil",
            type("P", (), {"pid_exists": staticmethod(lambda pid: (_ for _ in ()).throw(ImportError()))})()
        )

        def fake_kill(pid, sig):
            raise OSError(22, "Invalid argument")

        monkeypatch.setattr(status.os, "kill", fake_kill)
        assert status._pid_exists(12345) is False

    def test_permission_error_returns_true(self, monkeypatch):
        """POSIX fallback: PermissionError means alive (owned by another user)."""
        from gateway import status

        monkeypatch.setitem(
            __import__("sys").modules, "psutil",
            type("P", (), {"pid_exists": staticmethod(lambda pid: (_ for _ in ()).throw(ImportError()))})()
        )

        def fake_kill(pid, sig):
            raise PermissionError(1, "Operation not permitted")

        monkeypatch.setattr(status.os, "kill", fake_kill)
        assert status._pid_exists(12345) is True


# ---------------------------------------------------------------------------
# tzdata dependency
# ---------------------------------------------------------------------------


class TestTzdataDependencyDeclared:
    """Windows installs must pull tzdata for zoneinfo to work."""

    def test_pyproject_declares_tzdata_for_win32(self):
        root = Path(__file__).resolve().parents[2]
        source = (root / "pyproject.toml").read_text(encoding="utf-8")
        # The dependency line should be conditional on sys_platform == 'win32'
        # and should NOT be in the core dependencies for Linux/macOS. We do
        # not care about the exact pinned version (which is bumped over time)
        # — only that tzdata is declared with a win32 marker. This is an
        # invariant check, not a snapshot test.
        import re
        # Match `"tzdata` … `; sys_platform == 'win32'"` allowing any version
        # specifier in between (==X.Y.Z, >=X.Y.Z,<W, etc.) and either quote
        # style on the marker.
        pattern = re.compile(
            r'"tzdata[^"]*;\s*sys_platform\s*==\s*[\'"]win32[\'"][^"]*"'
        )
        assert pattern.search(source), (
            "tzdata must be a Windows-only dep in pyproject.toml dependencies "
            "(declared with a `; sys_platform == 'win32'` marker)"
        )


# ---------------------------------------------------------------------------
# _subprocess_compat shared helpers
# ---------------------------------------------------------------------------


class TestSubprocessCompatHelpers:
    """hermes_cli/_subprocess_compat.py POSIX + Windows behaviour."""


    def test_resolve_node_command_returns_absolute_on_posix(self):
        """On Linux, resolve_node_command('sh', ['-c','echo hi']) picks up /bin/sh."""
        from hermes_cli._subprocess_compat import resolve_node_command
        # We can't assert "npm is on PATH" portably; use `sh` which is
        # guaranteed on POSIX.  On Windows the test only confirms the
        # no-crash fallback path.
        argv = resolve_node_command("sh", ["-c", "echo hi"])
        assert argv[1:] == ["-c", "echo hi"]
        # First element is either an absolute path (sh found) or the bare
        # name (fallback) — both are acceptable behaviours.


    @pytest.mark.platforms("windows")
    def test_windows_detach_flags_exclude_detached_process(self):
        """DETACHED_PROCESS must stay OUT of every detach bundle.

        ``platforms("windows")`` (with ``IS_WINDOWS`` no longer patched): the helpers
        return 0 off Windows, so on Linux the old flag patch was the only
        thing making the bit assertions reachable at all.

        Two reasons (the #54220/#56747 console-flash class):
        1. MSDN: CREATE_NO_WINDOW is IGNORED when combined with
           DETACHED_PROCESS — the hide bit would be dead.
        2. A console-less daemon forces every console-subsystem descendant
           (git, gh, cmd, node, …) to allocate its own visible console — a
           flash per spawn that no per-call-site hide sweep can fully cover.
           CREATE_NO_WINDOW instead gives the daemon one hidden console that
           all descendants inherit (parent-console root cause isolated by
           the desktop backend fix, commit aa2ae36c3f).
        """
        from hermes_cli import _subprocess_compat as sc
        assert not sc.windows_detach_flags() & 0x00000008, (
            "DETACHED_PROCESS must not be in windows_detach_flags(): it makes "
            "CREATE_NO_WINDOW a no-op and re-creates the per-descendant "
            "console flash (#54220/#56747)."
        )
        assert not sc.windows_detach_flags_without_breakaway() & 0x00000008, (
            "DETACHED_PROCESS must not be in the no-breakaway fallback either."
        )

    @pytest.mark.platforms("windows")
    def test_windows_detach_flags_includes_breakaway_from_job(self):
        """CREATE_BREAKAWAY_FROM_JOB is load-bearing for the GUI-driven update path.

        Without it, the gateway-respawn watcher spawned by ``hermes update``
        (which runs under hermes-setup.exe, itself a grandchild of the
        Electron Desktop app) gets reaped when Electron exits and its
        Win32 job object is torn down by the OS.  Result: gateway dies
        during update and never comes back.

        Regression guard against accidentally dropping the breakaway bit
        from the default detach bundle.  This was fixed in
        ``fix/windows-gateway-reliability`` (PR #40909) and the bit must
        stay in the default bundle going forward.
        """
        from hermes_cli import _subprocess_compat as sc
        assert sc.windows_detach_flags() & 0x01000000, (
            "CREATE_BREAKAWAY_FROM_JOB (0x01000000) must remain in the "
            "default detach flag bundle so the Desktop GUI update flow "
            "can respawn the gateway after Electron exits."
        )

    @pytest.mark.platforms("windows")
    def test_windows_detach_flags_without_breakaway_drops_only_that_bit(self):
        """Fallback retry payload for restrictive job objects.

        Some Windows Terminal / container / kiosk configurations refuse
        CREATE_BREAKAWAY_FROM_JOB with ERROR_ACCESS_DENIED.  Callers
        catch ``OSError`` and retry with this payload (see
        ``gateway_windows._spawn_detached`` for the canonical pattern).
        It must drop ONLY the breakaway bit -- DETACHED_PROCESS et al.
        are still required for the child to survive the parent's exit.
        """
        from hermes_cli import _subprocess_compat as sc
        full = sc.windows_detach_flags()
        fallback = sc.windows_detach_flags_without_breakaway()
        # Fallback equals full minus the breakaway bit, nothing else changed.
        assert fallback == full & ~0x01000000
        # And the detach bits we still need are present (hidden console, own
        # process group -- NOT console-less DETACHED_PROCESS, see
        # test_windows_detach_flags_exclude_detached_process).
        assert fallback & 0x00000200, "fallback missing CREATE_NEW_PROCESS_GROUP"
        assert fallback & 0x08000000, "fallback missing CREATE_NO_WINDOW"

    @pytest.mark.windows_only
    def test_windows_hide_flags_includes_breakaway_from_job(self):
        """CREATE_BREAKAWAY_FROM_JOB is load-bearing for windows_hide_flags()
        too, not just windows_detach_flags() -- same root cause, different
        caller shape.

        windows_hide_flags() backs every short-lived synchronous helper
        (subprocess.run for git/gh/taskkill/version probes, the local
        terminal backend's bash spawn in tools/environments/local.py, ...).
        The Desktop app (Electron) wraps ALL of its child processes --
        including the terminal tool's bash.exe -- in a Windows Job Object.
        Win32 silently ignores CREATE_NO_WINDOW for a process inside a job
        it does not own unless that process also carries
        CREATE_BREAKAWAY_FROM_JOB: the console still allocates and is
        visible for a frame before the app's own job teardown catches up,
        reproducing the exact flash windows_hide_flags() exists to prevent.

        windows_detach_flags() already carries this bit (see
        test_windows_detach_flags_includes_breakaway_from_job above,
        PR #40909) -- windows_hide_flags() was never updated to match, and
        this exact one-line gap was reported multiple times (#54323,
        #55604) but never actually landed on this function. Regression
        guard against re-dropping it once fixed.
        """
        from hermes_cli import _subprocess_compat as sc
        assert sc.windows_hide_flags() & 0x01000000, (
            "CREATE_BREAKAWAY_FROM_JOB (0x01000000) must be present in "
            "windows_hide_flags() so short-lived hidden spawns (git, gh, "
            "the local terminal backend's bash.exe, ...) don't flash a "
            "console for a frame when the parent is inside an Electron/"
            "Tauri Windows Job Object (Hermes Desktop)."
        )

    @pytest.mark.windows_only
    def test_windows_hide_flags_excludes_detached_process(self):
        """windows_hide_flags() must never include DETACHED_PROCESS.

        Unlike windows_detach_flags(), this helper is documented (its own
        docstring) as hiding the console WITHOUT detaching -- callers using
        subprocess.run() need stdio inherited/piped and the child to stay
        in the parent's process group so Ctrl+C and job teardown still
        propagate. DETACHED_PROCESS would also silently neutralize
        CREATE_NO_WINDOW (MSDN: ignored when combined with
        CREATE_NEW_CONSOLE or DETACHED_PROCESS), re-creating the exact
        console-flash bug class this helper exists to prevent.
        """
        from hermes_cli import _subprocess_compat as sc
        assert not sc.windows_hide_flags() & 0x00000008, (
            "DETACHED_PROCESS must not be in windows_hide_flags(): it "
            "both breaks the documented non-detaching contract and makes "
            "CREATE_NO_WINDOW a no-op (#54220/#56747)."
        )




# ---------------------------------------------------------------------------
# terminal_backends/local.py Windows temp dir & PATH injection
# ---------------------------------------------------------------------------


class TestLocalEnvironmentWindowsTempDir:
    """LocalEnvironment.get_temp_dir must return a native Windows path on
    Windows, NOT the POSIX ``/tmp`` literal (which Python can't open)."""

    def test_posix_path_preserved_on_linux(self):
        """Linux/macOS behaviour MUST be unchanged — return / tmp or
        tempfile.gettempdir()-derived POSIX path.  This is the 'do no harm'
        test — regressions here break every Unix user's terminal tool."""
        from terminal_backends.local import LocalEnvironment

        env = LocalEnvironment(cwd="/tmp", timeout=10, env={})
        tmp_dir = env.get_temp_dir()
        if sys.platform != "win32":
            assert tmp_dir.startswith("/"), (
                f"POSIX temp dir must start with '/'; got {tmp_dir!r}"
            )



class TestLocalEnvironmentPathInjectionGated:
    """Sane PATH completion must stay POSIX-only."""

    @pytest.mark.platforms("windows")
    def test_windows_path_is_left_unchanged(self):
        """``platforms("windows")``: the assertion is that a real Windows ``PATH``
        (``;``-separated, drive-lettered) comes back untouched. On Linux the
        old ``_IS_WINDOWS`` patch made the function return early without ever
        meeting a genuine Windows PATH."""
        from terminal_backends.local import _append_missing_sane_path_entries

        path = r"C:\Windows\System32;C:\Program Files\Git\bin"
        assert _append_missing_sane_path_entries(path) == path


# ---------------------------------------------------------------------------
# cli.py git path normalization
# ---------------------------------------------------------------------------


class TestGitBashPathNormalization:
    """_normalize_git_bash_path should turn /c/Users/... into C:\\Users\\...
    on Windows and leave paths unchanged on POSIX."""

    def test_posix_noop(self):
        """Must NOT mutate paths on Linux/macOS."""
        from hermes_cli.worktree_ops import _normalize_git_bash_path
        if sys.platform != "win32":
            assert _normalize_git_bash_path("/home/teknium/foo") == "/home/teknium/foo"
            assert _normalize_git_bash_path("/c/Users/foo") == "/c/Users/foo"
            assert _normalize_git_bash_path("C:/Users/foo") == "C:/Users/foo"
            assert _normalize_git_bash_path(None) is None


    @pytest.mark.platforms("windows")
    def test_windows_translation(self):
        """On native Windows, /c/Users/... becomes C:\\Users\\...

        ``platforms("windows")``: the function's whole job is producing native
        Windows paths, which is only meaningful where ``os.sep`` is ``\\``.
        """
        from hermes_cli import worktree_ops as cli_mod
        assert cli_mod._normalize_git_bash_path("/c/Users/foo") == r"C:\Users\foo"
        assert cli_mod._normalize_git_bash_path("/C/Users/foo") == r"C:\Users\foo"
        assert cli_mod._normalize_git_bash_path("/cygdrive/d/data") == r"D:\data"
        assert cli_mod._normalize_git_bash_path("/mnt/c/Users") == r"C:\Users"
        # Already-native path is preserved
        assert cli_mod._normalize_git_bash_path(r"C:\Users\foo") == r"C:\Users\foo"
        # Forward-slash Windows path is preserved (git on Windows often
        # returns this form; it's valid for both bash and Python, so we
        # don't need to translate).
        assert cli_mod._normalize_git_bash_path("C:/Users/foo") == "C:/Users/foo"




# ---------------------------------------------------------------------------
# Gateway detached watcher — Windows creationflags
# ---------------------------------------------------------------------------




class TestWindowlessGatewayRestartSpec:
    """gateway_windows.windowless_gateway_restart_spec — supplies the
    hidden-console respawn spec (normalized interpreter + stable cwd + env
    overlay)."""

    @pytest.mark.platforms("linux")
    def test_noop_on_non_windows(self):
        import hermes_cli.gateway_windows as gw

        argv = ["/path/venv/bin/python", "-m", "hermes_cli.main", "gateway", "run"]
        new_argv, cwd, env = gw.windowless_gateway_restart_spec(list(argv))
        assert new_argv == argv
        assert cwd == ""
        assert env == {}

    def test_empty_argv_is_safe(self):
        import hermes_cli.gateway_windows as gw

        new_argv, cwd, env = gw.windowless_gateway_restart_spec([])
        assert new_argv == []
        assert cwd == ""
        assert env == {}

    @pytest.mark.platforms("windows")
    def test_windows_keeps_console_python_and_preserves_tail(self):
        """On Windows the console interpreter is kept (hidden-console launch,
        NOT a pythonw swap — #54220/#56747) while every subsequent argument
        is preserved verbatim.

        ``platforms("windows")``: faking this on Linux needed two more fakes to hold
        it up — a pre-import so the lazy ``hermes_cli.gateway`` import didn't
        re-run ``gateway/status``'s ``import msvcrt`` branch, and a mock of
        ``get_hermes_home`` because the real one's ``Path.resolve()`` consults
        sysconfig and blew up under the platform patch. Both workarounds were
        symptoms of testing Windows on a host that isn't Windows; on the
        Windows runner neither is needed.
        """
        import hermes_cli.gateway_windows as gw

        argv = [
            "C:/venv/Scripts/python.exe",
            "-m",
            "hermes_cli.main",
            "--profile",
            "work",
            "gateway",
            "run",
            "--replace",
        ]

        # Only the environment-dependent lookups are stubbed — the host is
        # genuinely Windows here.
        with mock.patch.object(
            gw, "_stable_gateway_working_dir", return_value="C:/hermes"
        ), mock.patch(
            "hermes_cli.config.get_hermes_home", return_value="C:/hermes"
        ):
            new_argv, cwd, env = gw.windowless_gateway_restart_spec(list(argv))

        # Interpreter is kept as the console python — hidden-console launch,
        # no pythonw swap.
        assert new_argv[0] == "C:/venv/Scripts/python.exe"
        # Everything after the interpreter is byte-for-byte preserved.
        assert new_argv[1:] == argv[1:]
        assert cwd == "C:/hermes"
        assert env["VIRTUAL_ENV"] == str(Path("C:/venv"))
        assert "PYTHONPATH" in env


# ---------------------------------------------------------------------------
# gateway/run.py :: GatewayRunner._launch_detached_restart_command
# outer watcher Popen breakaway-denied fallback (PR #42993)
# ---------------------------------------------------------------------------


@pytest.mark.platforms("windows")
class TestGatewayRunRestartWatcherOuterPopenFallback:
    """The Windows ``/restart`` watcher in ``gateway.run`` spawns an outer
    detached ``python -c <watcher>`` process with
    ``windows_detach_popen_kwargs()`` (which carries
    ``CREATE_BREAKAWAY_FROM_JOB``).  A restrictive parent job object rejects
    the breakaway bit with ``ERROR_ACCESS_DENIED`` (surfaced as ``OSError``);
    the launcher must retry once without breakaway, preserving argv and the
    scrubbed environment, and only warn — never crash, never leak secrets —
    if the retry also fails.

    Behavioral: drives the real coroutine with a mocked ``subprocess.Popen``
    rather than asserting on source text.

    ``platforms("windows")``: this used to run on Linux behind a ``sys.platform``
    patch, and the breakaway-bit assertions had to be skipped there anyway
    (``_subprocess_compat`` caches ``IS_WINDOWS`` at import, so the flags
    were all 0) — i.e. the most important assertions in the class never
    executed. On the Windows runner they do.
    """

    @staticmethod
    def _fake_self():
        from types import SimpleNamespace

        return SimpleNamespace(
            _detached_restart_helper_started=False,
            _restart_drain_timeout=0.0,
        )

    @classmethod
    def _drive(cls, gr):
        asyncio.run(
            gr.GatewayRunner._launch_detached_restart_command(cls._fake_self())
        )

    def test_outer_watcher_retries_without_breakaway_on_oserror(self, monkeypatch):
        import gateway.run as gr
        from hermes_cli._subprocess_compat import (
            windows_detach_flags_without_breakaway,
            windows_detach_popen_kwargs,
        )

        monkeypatch.setattr(gr, "_resolve_hermes_bin", lambda: ["hermes"])

        calls = []

        def fake_popen(argv, **kwargs):
            calls.append((argv, kwargs))
            if len(calls) == 1:
                raise OSError(5, "Access is denied")  # ERROR_ACCESS_DENIED
            return MagicMock()

        monkeypatch.setattr("subprocess.Popen", fake_popen)

        self._drive(gr)

        assert len(calls) == 2, "outer watcher must retry exactly once on OSError"
        (argv1, kw1), (argv2, kw2) = calls

        # argv is identical across primary and fallback, and every current
        # watcher parameter survives:
        #   [python, "-I", "-c", <bootstrap + watcher script>, str(pid), str(restart_after_s), *cmd_argv]
        assert argv1 == argv2
        assert argv1[1:3] == ["-I", "-c"]
        assert argv1[4] == str(os.getpid())
        assert float(argv1[5]) >= 5.0  # restart deadline preserved
        assert argv1[-2:] == ["gateway", "restart"]

        # Scrubbed env preserved and identical on both calls.
        assert kw1["env"] is kw2["env"]
        assert "_HERMES_GATEWAY" not in kw1["env"]

        # Stable, non-flag spawn configuration preserved across both attempts.
        assert kw1["stdout"] is subprocess.DEVNULL
        assert kw1["stderr"] is subprocess.DEVNULL
        assert kw2["stdout"] is subprocess.DEVNULL
        assert kw2["stderr"] is subprocess.DEVNULL

        # Primary spreads the full detach helper.  Assert every returned helper
        # kwarg is present on the call.  The fallback uses the explicit
        # no-breakaway creationflags.
        expected_primary = windows_detach_popen_kwargs()
        for key, value in expected_primary.items():
            assert kw1[key] == value
        assert kw2["creationflags"] == windows_detach_flags_without_breakaway()
        assert "start_new_session" not in kw2

        # The point of the whole fallback: primary asks for breakaway, the
        # retry drops exactly that bit. Reachable now that the flags are real.
        _BREAKAWAY = 0x01000000
        assert kw1["creationflags"] & _BREAKAWAY, (
            "primary spawn must request CREATE_BREAKAWAY_FROM_JOB"
        )
        assert not (kw2["creationflags"] & _BREAKAWAY), (
            "fallback spawn must drop CREATE_BREAKAWAY_FROM_JOB"
        )


    def test_outer_watcher_happy_path_spawns_once(self, monkeypatch):
        import gateway.run as gr

        monkeypatch.setattr(gr, "_resolve_hermes_bin", lambda: ["hermes"])

        calls = []
        monkeypatch.setattr(
            "subprocess.Popen",
            lambda argv, **kwargs: calls.append((argv, kwargs)) or MagicMock(),
        )
        warn = MagicMock()
        monkeypatch.setattr(gr.logger, "warning", warn)

        self._drive(gr)

        assert len(calls) == 1, "no retry when the primary spawn succeeds"
        warn.assert_not_called()

    def test_outer_watcher_dual_failure_warns_without_leaking_secrets(
        self, monkeypatch
    ):
        import gateway.run as gr

        monkeypatch.setattr(gr, "_resolve_hermes_bin", lambda: ["hermes"])

        calls = []

        def always_fail(argv, **kwargs):
            calls.append((argv, kwargs))
            raise OSError(5, "Access is denied")

        monkeypatch.setattr("subprocess.Popen", always_fail)
        warn = MagicMock()
        monkeypatch.setattr(gr.logger, "warning", warn)

        # Deterministic sentinel in the environment the watcher inherits
        # (watcher_env = os.environ.copy()); the warning must never echo it.
        secret = "maxwell-do-not-log-this-secret-42993"
        monkeypatch.setenv("HERMES_TEST_SECRET", secret)

        # Dual failure must NOT propagate — the user's CLI still exits cleanly.
        self._drive(gr)

        assert len(calls) == 2, "both primary and fallback attempted"
        warn.assert_called_once()

        # Secret-safe logging: only (interpreter basename, error field, error
        # code) are logged — never the exception object (str(exc) can carry a
        # path), the argv (watcher source + interpreter path), or env contents.
        argv_used, kwargs_used = calls[0]
        fmt, *log_args = warn.call_args.args
        assert len(log_args) == 3, "warning should log only (basename, field, code)"
        basename_arg, error_field, error_code = log_args
        assert basename_arg == os.path.basename(argv_used[0])
        assert error_field in ("winerror", "errno")
        assert isinstance(error_code, int)
        for arg in log_args:
            assert not isinstance(arg, (OSError, list, dict))

        # The watcher's env carried the sentinel; the rendered warning must not.
        assert secret in (kwargs_used.get("env") or {}).get("HERMES_TEST_SECRET", "")
        rendered = fmt % tuple(log_args)
        assert secret not in rendered
        assert argv_used[2] not in rendered  # watcher script body
        assert "argv" not in fmt.lower()
        assert "env=" not in fmt.lower()


# ---------------------------------------------------------------------------
# cron pre-run scripts resolve bash dynamically (Git Bash on Windows)
# ---------------------------------------------------------------------------


class TestCronSchedulerBashResolution:
    """cron.scheduler_script must resolve bash via PATH (Git Bash on Windows) and,
    when no bash exists, return an actionable error instead of a [WinError 2] crash."""

    def test_sh_script_uses_bash_found_on_path(self, tmp_path, monkeypatch):
        from cron import scheduler_script

        script = tmp_path / "job.sh"
        script.write_text("echo hi\n", encoding="utf-8")
        found = str(tmp_path / "git" / "bin" / "bash.exe")
        monkeypatch.setattr(scheduler_script.shutil, "which",
                            lambda name: found if name == "bash" else None)

        argv, _overlay, error = scheduler_script._script_argv(script)

        assert error is None
        assert argv == [found, str(script)]

    def test_missing_bash_returns_actionable_error(self, tmp_path, monkeypatch):
        from cron import scheduler_script

        script = tmp_path / "job.sh"
        script.write_text("echo hi\n", encoding="utf-8")
        real_isfile = os.path.isfile
        monkeypatch.setattr(scheduler_script.shutil, "which", lambda name: None)
        monkeypatch.setattr(scheduler_script.os.path, "isfile",
                            lambda p: False if p == "/bin/bash" else real_isfile(p))

        argv, _overlay, error = scheduler_script._script_argv(script)

        assert argv is None
        assert "bash not found" in error
        assert "job.sh" in error
