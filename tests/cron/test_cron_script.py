"""Tests for cron job script injection feature.

Tests cover:
- Script field in job creation / storage / update
- Script execution and output injection into prompts
- Error handling (missing script, timeout, non-zero exit)
- Path resolution (absolute, relative to HERMES_HOME/scripts/)
"""

import contextlib
import json
import os
import re
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


@pytest.fixture
def cron_env(tmp_path, monkeypatch):
    """Isolated cron environment with temp HERMES_HOME."""
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "cron").mkdir()
    (hermes_home / "cron" / "output").mkdir()
    (hermes_home / "scripts").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    # Clear cached module-level paths
    import cron.jobs as jobs_mod
    monkeypatch.setattr(jobs_mod, "HERMES_DIR", hermes_home)
    monkeypatch.setattr(jobs_mod, "CRON_DIR", hermes_home / "cron")
    monkeypatch.setattr(jobs_mod, "JOBS_FILE", hermes_home / "cron" / "jobs.json")
    monkeypatch.setattr(jobs_mod, "OUTPUT_DIR", hermes_home / "cron" / "output")

    return hermes_home


class TestJobScriptField:
    """Test that the script field is stored and retrieved correctly."""

    def test_create_job_with_script(self, cron_env):
        from cron.jobs import create_job, get_job

        job = create_job(
            prompt="Analyze the data",
            schedule="every 30m",
            script="/path/to/monitor.py",
        )
        assert job["script"] == "/path/to/monitor.py"

        loaded = get_job(job["id"])
        assert loaded["script"] == "/path/to/monitor.py"


    def test_update_job_add_script(self, cron_env):
        from cron.jobs import create_job, update_job

        job = create_job(prompt="Hello", schedule="every 1h")
        assert job.get("script") is None

        updated = update_job(job["id"], {"script": "/new/script.py"})
        assert updated["script"] == "/new/script.py"


def test_cronjob_tool_rejects_stale_past_one_shot(cron_env, monkeypatch):
    from tools.cronjob_tools import cronjob

    now = datetime(2026, 3, 18, 4, 30, 0, tzinfo=UTC)
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: now)
    stale = (now - timedelta(minutes=5)).isoformat()

    result = json.loads(cronjob(action="create", prompt="Too late", schedule=stale))

    assert result["success"] is False
    assert "past and cannot be scheduled" in result["error"]


class TestRunJobScript:
    """Test the _run_job_script() function."""

    def test_successful_script(self, cron_env):
        from cron.scheduler_script import _run_job_script

        script = cron_env / "scripts" / "test.py"
        script.write_text('print("hello from script")\n')

        success, output = _run_job_script(str(script))
        assert success is True
        assert output == "hello from script"

    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize("make_interpreter, expected", [
        (lambda d: "python3", "absolute or ~-prefixed"),
        (lambda d: str(d / "missing" / "python3"), "not found"),
        (lambda d: str(d), "not a file"),
        (lambda d: (d / "python3").write_text("") or str(d / "python3"), "not executable"),
        (lambda d: "/bin/bash", "must be a Python executable"),
        (lambda d: (d / "python").symlink_to("/bin/bash") or str(d / "python"),
         "must be a Python executable"),
        (lambda d: (d / "pythonw").symlink_to(sys.executable) or str(d / "pythonw"),
         "must be a Python executable"),
    ], ids=["bare-name", "missing", "directory", "not-executable", "bash",
            "python-symlink-to-bash", "pythonw"])
    def test_configured_interpreter_is_refused_unless_a_python_path(
        self, cron_env, tmp_path, make_interpreter, expected
    ):
        """#70500: a bad job ``interpreter`` fails the run with a clear message instead of
        raising — and never runs a ``.py`` body under a non-Python image, which would let an
        unscanned script execute as shell."""
        from cron.scheduler_script import _run_job_script

        script = cron_env / "scripts" / "job.py"
        script.write_text('print("ran")\n')

        success, output = _run_job_script(str(script), interpreter=make_interpreter(tmp_path))
        assert success is False
        assert expected in output

    def test_script_stdout_non_utf8_decoded_lossily(self, cron_env):
        """A stray non-UTF-8 byte in script stdout must not fail the run (#105582).

        The POSIX decode path used text=True without errors= (i.e. errors='strict'), so a
        single bad byte raised UnicodeDecodeError in communicate() and the whole run failed
        with "Script execution failed: 'utf-8' codec can't decode ...", discarding the
        output. The Windows branch already decoded lossily (#45099).
        """
        from cron.scheduler_script import _run_job_script

        script = cron_env / "scripts" / "binary_stdout.py"
        script.write_text(
            "import sys\n"
            'sys.stdout.buffer.write(b"alert before \\x80 after\\n")\n'
        )

        success, output = _run_job_script(str(script))
        assert success is True
        assert "alert before" in output
        assert "\ufffd" in output

    def test_script_relative_path(self, cron_env):
        from cron.scheduler_script import _run_job_script

        script = cron_env / "scripts" / "relative.py"
        script.write_text('print("relative works")\n')

        success, output = _run_job_script("relative.py")
        assert success is True
        assert output == "relative works"

    def test_missing_script_names_the_profile_folder(self, cron_env):
        """Scripts resolve per profile (#4707); the runtime error must say so (#94821)."""
        from cron.scheduler_script import _run_job_script

        success, output = _run_job_script("copied-from-other-profile.py")
        assert success is False
        assert "Script not found" in output
        assert str(cron_env / "scripts") in output


    def test_script_subprocess_env_sanitized(self, cron_env, monkeypatch):
        """Cron scripts must not inherit Hermes provider env (SECURITY.md §2.3)."""
        from terminal_backends.local_env_policy import _HERMES_PROVIDER_ENV_BLOCKLIST
        from cron.scheduler_script import _run_job_script

        # sorted() so the probed var is deterministic across runs
        # (frozenset iteration order varies with PYTHONHASHSEED).
        blocked_var = min(_HERMES_PROVIDER_ENV_BLOCKLIST)
        monkeypatch.setenv(blocked_var, "must_not_leak")

        script = cron_env / "scripts" / "env_probe.py"
        script.write_text(
            textwrap.dedent(
                f"""\
                import os
                key = {blocked_var!r}
                print("PRESENT" if os.environ.get(key) else "ABSENT")
                """
            )
        )

        success, output = _run_job_script("env_probe.py")
        assert success is True
        assert output == "ABSENT"

    @pytest.mark.platforms("windows")
    def test_windows_uv_venv_python_script_bypasses_launcher(self, cron_env, tmp_path, monkeypatch):
        # Windows-only: the fake ``sys.platform`` could not reproduce the
        # ``Scripts/python.exe`` launcher layout or the CREATE_NO_WINDOW
        # creationflags this branch exists for.
        from cron import scheduler as sched_mod
        from cron import scheduler_script as sched_script
        from cron.scheduler_script import _run_job_script

        script = cron_env / "scripts" / "probe.py"
        script.write_text('print("ok")\n')

        venv = tmp_path / "venv"
        venv_scripts = venv / "Scripts"
        site_packages = venv / "Lib" / "site-packages"
        base = tmp_path / "base"
        venv_scripts.mkdir(parents=True)
        site_packages.mkdir(parents=True)
        base.mkdir()
        venv_python = venv_scripts / "python.exe"
        base_python = base / "python.exe"
        venv_python.write_text("", encoding="utf-8")
        base_python.write_text("", encoding="utf-8")
        (venv / "pyvenv.cfg").write_text(f"home = {base}\nuv = true\n", encoding="utf-8")

        captured = {}

        class FakeProc:
            def __init__(self, argv, **kwargs):
                captured["argv"] = argv
                captured["kwargs"] = kwargs
                self.returncode = 0

            def poll(self):
                return self.returncode

            def communicate(self, timeout=None):
                return ("ok\n", "")

            def wait(self, timeout=None):
                return self.returncode

        fake_run = FakeProc

        monkeypatch.setattr(sched_mod.sys, "executable", str(venv_python))
        monkeypatch.setattr(sched_script, "windows_hide_flags", lambda: 0x08000000)
        monkeypatch.setattr(sched_mod.subprocess, "Popen", fake_run)

        success, output = _run_job_script("probe.py")

        assert success is True
        assert output == "ok"
        # Overlay mode bootstraps with site.addsitedir() so .pth files
        # (editable installs) are processed — plain PYTHONPATH cannot do that.
        assert captured["argv"][0] == str(base_python)
        assert captured["argv"][1] == "-c"
        assert "site.addsitedir" in captured["argv"][2]
        m = re.search(r"site\.addsitedir\('([^']*)'\)", captured["argv"][2])
        assert m is not None
        assert Path(m.group(1)) == site_packages
        assert captured["argv"][3] == str(script.resolve())
        # The script runner always adds CREATE_NEW_PROCESS_GROUP on win32 so a
        # cancel can taskkill the whole tree; on POSIX the getattr default is
        # 0 and the flag set is exactly windows_hide_flags().
        expected_flags = sched_script.windows_hide_flags() | getattr(
            sched_mod.subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        assert captured["kwargs"]["creationflags"] == expected_flags
        env = captured["kwargs"]["env"]
        assert env["VIRTUAL_ENV"] == str(venv)
        assert str(site_packages) in env["PYTHONPATH"]

    def test_bootstrap_argv_makes_pth_editable_installs_importable(self, cron_env, tmp_path):
        """The bootstrap must process .pth files — the whole reason the
        overlay mode exists is that PYTHONPATH alone cannot (editable
        installs would raise ModuleNotFoundError in cron scripts)."""

        from cron.scheduler_script import _windows_cron_bootstrap_argv

        venv = tmp_path / "venv"
        site_packages = venv / "Lib" / "site-packages"
        site_packages.mkdir(parents=True)
        # Simulate `pip install -e`: a .pth file pointing at a source dir.
        editable_src = tmp_path / "editable_pkg"
        editable_src.mkdir()
        (editable_src / "mypkg.py").write_text("VALUE = 42\n", encoding="utf-8")
        (site_packages / "editable.pth").write_text(
            str(editable_src) + "\n", encoding="utf-8"
        )

        script = cron_env / "scripts" / "probe.py"
        script.write_text("import mypkg; print(mypkg.VALUE)\n", encoding="utf-8")

        argv = _windows_cron_bootstrap_argv(
            sys.executable, {"VIRTUAL_ENV": str(venv)}, str(script)
        )
        # Run the bootstrap with the current interpreter (stands in for the
        # base python.exe on Windows; the semantics are interpreter-agnostic).
        result = subprocess.run(argv, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "42"

    def test_bootstrap_keeps_script_directory_on_sys_path(self, cron_env, tmp_path):
        """`python script.py` puts the script's directory on sys.path, so a
        script may import a sibling module. The bootstrap must preserve that
        (runpy.run_path alone does not add it)."""

        from cron.scheduler_script import _windows_cron_bootstrap_argv

        venv = tmp_path / "venv"
        site_packages = venv / "Lib" / "site-packages"
        site_packages.mkdir(parents=True)

        (cron_env / "scripts" / "sibling_helper.py").write_text(
            "GREETING = 'sibling ok'\n", encoding="utf-8"
        )
        script = cron_env / "scripts" / "probe.py"
        script.write_text(
            "import sibling_helper; print(sibling_helper.GREETING)\n",
            encoding="utf-8",
        )

        argv = _windows_cron_bootstrap_argv(
            sys.executable, {"VIRTUAL_ENV": str(venv)}, str(script)
        )
        result = subprocess.run(argv, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "sibling ok"

    def test_bootstrap_argv_falls_back_without_site_packages(self, cron_env, tmp_path):
        """Unresolvable venv layout must not break the run — fall back to a
        plain invocation (pre-existing PYTHONPATH behaviour)."""
        from cron.scheduler_script import _windows_cron_bootstrap_argv

        script = cron_env / "scripts" / "probe.py"
        script.write_text('print("ok")\n', encoding="utf-8")

        argv = _windows_cron_bootstrap_argv(
            sys.executable, {"VIRTUAL_ENV": str(tmp_path / "missing")}, str(script)
        )
        assert argv == [sys.executable, str(script)]

    @pytest.mark.platforms("posix")
    def test_posix_managed_store_script_runs_on_venv_with_live_checkout(
        self, cron_env, tmp_path, monkeypatch
    ):
        """#123044/#123440: on a POSIX managed-store install a cron ``.py`` script imports the
        selected venv's packages, resolves Hermes from the LIVE checkout ahead of the venv's
        workspace snapshot, keeps ``python script.py`` path and ``__main__`` semantics, and
        leaves no ``PYTHONPATH`` for its own children to inherit."""
        from cron import scheduler_script
        from pm.environments import site_packages

        venv = tmp_path / "selected-venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").symlink_to(sys.executable)
        (venv / "pyvenv.cfg").write_text(
            f"home = {Path(sys.base_prefix) / 'bin'}\ninclude-system-site-packages = false\n",
            encoding="utf-8",
        )
        deps = site_packages(venv)
        deps.mkdir(parents=True)
        (deps / "probe_pkg.py").write_text("VALUE = 42\n", encoding="utf-8")
        snapshot = tmp_path / "workspace-snapshot"
        snapshot.mkdir()
        (snapshot / "hermes_constants.py").write_text("STALE = True\n", encoding="utf-8")
        (deps / "snapshot.pth").write_text(f"{snapshot}\n", encoding="utf-8")

        monkeypatch.setattr(
            "hermes_cli._launchers.resolve_store_python", lambda repo: Path(sys.executable)
        )
        monkeypatch.setattr("pm.environments.selected_venv", lambda repo: venv)
        monkeypatch.delenv("PYTHONPATH", raising=False)

        script = cron_env / "scripts" / "probe.py"
        script.write_text(
            "import atexit, os, pickle, sys, probe_pkg, hermes_constants\n"
            "class Probe: pass\n"
            "atexit.register(lambda: print('pickled', bool(pickle.dumps(Probe()))))\n"
            "print(probe_pkg.VALUE)\n"
            "print(hermes_constants.__file__)\n"
            "print(sys.path[0])\n"
            "print('PYTHONPATH=' + (os.environ.get('PYTHONPATH') or ''))\n",
            encoding="utf-8",
        )

        success, output = scheduler_script._run_job_script("probe.py")
        assert success is True, output
        value, constants_file, path0, pythonpath, pickled = output.splitlines()
        assert value == "42"
        repo = Path(scheduler_script.__file__).resolve().parents[1]
        assert Path(constants_file).resolve() == repo / "hermes_constants.py"
        assert Path(path0).resolve() == script.parent.resolve()
        assert pythonpath == "PYTHONPATH="
        assert pickled == "pickled True"  # __main__ outlives the body, as in a plain run

    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize("broken", ["selection_raises", "interpreter_missing"])
    def test_posix_unusable_store_selection_fails_the_run_not_the_tick(
        self, cron_env, tmp_path, monkeypatch, broken
    ):
        """An unusable PM selection (broken record, or a venv whose interpreter is gone) is
        reported as a failed run naming the cause: never a silent run on the bare store Python,
        and never an exception escaping ``_run_job_script`` to strand the execution row."""
        from cron.scheduler_script import _run_job_script

        def _broken(repo):
            raise RuntimeError("dependency environment is missing or outside this install")

        monkeypatch.setattr(
            "hermes_cli._launchers.resolve_store_python", lambda repo: Path(sys.executable)
        )
        monkeypatch.setattr(
            "pm.environments.selected_venv",
            _broken if broken == "selection_raises" else (lambda repo: tmp_path / "gone-venv"),
        )
        (cron_env / "scripts" / "probe.py").write_text('print("ok")\n', encoding="utf-8")

        success, output = _run_job_script("probe.py")
        assert success is False
        assert "dependency environment" in output

    def test_emoji_stdout_round_trips_through_script_capture(self, cron_env):
        """Emoji in script stdout must reach the caller intact (#42384).

        On Windows the fix is the utf-8 + errors='replace' popen kwargs
        (asserted above); on POSIX the UTF-8 locale default must already
        carry emoji through. Either way the delivery content is the real
        text, never an exception.
        """
        from cron.scheduler_script import _run_job_script

        script = cron_env / "scripts" / "emoji.py"
        script.write_text(
            'import sys\n'
            'sys.stdout.buffer.write("backup done \\N{PARTY POPPER} 日次".encode("utf-8"))\n',
            encoding="utf-8",
        )

        success, output = _run_job_script("emoji.py")

        assert success is True
        assert "backup done 🎉 日次" == output



class TestBuildJobPromptWithScript:
    """Test that script output is injected into the prompt."""

    def test_script_output_injected(self, cron_env):
        from cron.scheduler import _build_job_prompt

        script = cron_env / "scripts" / "data.py"
        script.write_text('print("new PR: #123 fix typo")\n')

        job = {
            "prompt": "Report any notable changes.",
            "script": str(script),
        }
        prompt = _build_job_prompt(job)
        assert "## Script Output" in prompt
        assert "new PR: #123 fix typo" in prompt
        assert "Report any notable changes." in prompt

    def test_script_error_injected(self, cron_env):
        from cron.scheduler import _build_job_prompt

        job = {
            "prompt": "Report status.",
            "script": "nonexistent_monitor.py",
        }
        prompt = _build_job_prompt(job)
        assert "## Script Error" in prompt
        assert "not found" in prompt.lower()
        assert "Report status." in prompt

    def test_script_error_keeps_captured_output_out_of_the_prompt(self, cron_env, caplog):
        """#156227: the model is told to report a failed pre-run script and its reply goes to
        chat, so the script's stderr (here a credential on its command line) stays in the local
        log and the prompt carries only the runner's fixed head."""
        import logging

        from cron.scheduler import _build_job_prompt

        (cron_env / "scripts" / "crash.py").write_text(
            "import sys\nsys.stderr.write(\"Command ['curl', '-u', 'user:secret-token'] timed out\\n\")\n"
            "sys.exit(1)\n")
        with caplog.at_level(logging.WARNING, logger="cron.scheduler"):
            prompt = _build_job_prompt({"id": "ab12cd34", "prompt": "Report status.", "script": "crash.py"})
        assert "## Script Error" in prompt and "Script exited with code 1" in prompt, prompt
        assert "secret-token" not in prompt and "`hermes logs errors`" in prompt, prompt
        # The captured output reached the log; assert a plain marker, not the credential, which
        # a future redaction rule may mask there too.
        assert "Command ['curl'" in caplog.text and "Command ['curl'" not in prompt
        # A runner refusal with no fixed head echoes its configured value: only the generic line goes.
        prompt = _build_job_prompt({"id": "ab12cd34", "prompt": "Report status.", "script": "../secret-token.py"})
        assert "did not finish successfully" in prompt and "secret-token" not in prompt, prompt

    def test_no_script_unchanged(self, cron_env):
        from cron.scheduler import _build_job_prompt

        job = {"prompt": "Simple job."}
        prompt = _build_job_prompt(job)
        assert "## Script Output" not in prompt
        assert "Simple job." in prompt


class TestCronjobToolScript:
    """Test the cronjob tool's script parameter."""


    def test_clear_script(self, cron_env, monkeypatch):
        monkeypatch.setenv("HERMES_INTERACTIVE", "1")
        from tools.cronjob_tools import cronjob

        (cron_env / "scripts" / "some_script.py").write_text("print('hi')\n")
        create_result = json.loads(cronjob(
            action="create",
            schedule="every 1h",
            prompt="Monitor things",
            script="some_script.py",
        ))
        job_id = create_result["job_id"]

        update_result = json.loads(cronjob(
            action="update",
            job_id=job_id,
            script="",
        ))
        assert update_result["success"] is True
        assert "script" not in update_result["job"]

    def test_list_shows_script(self, cron_env, monkeypatch):
        monkeypatch.setenv("HERMES_INTERACTIVE", "1")
        from tools.cronjob_tools import cronjob

        (cron_env / "scripts" / "data_collector.py").write_text("print('hi')\n")
        cronjob(
            action="create",
            schedule="every 1h",
            prompt="Monitor things",
            script="data_collector.py",
        )

        list_result = json.loads(cronjob(action="list"))
        assert list_result["success"] is True
        assert len(list_result["jobs"]) == 1
        assert list_result["jobs"][0]["script"] == "data_collector.py"


class TestScriptPathContainment:
    """Regression tests for path containment bypass in _run_job_script().

    Prior to the fix, absolute paths and ~-prefixed paths bypassed the
    scripts_dir containment check entirely, allowing arbitrary script
    execution through the cron system.
    """

    def test_absolute_path_outside_scripts_dir_blocked(self, cron_env):
        """Absolute paths outside ~/.hermes/scripts/ must be rejected."""
        from cron.scheduler_script import _run_job_script

        # Create a script outside the scripts dir
        outside_script = cron_env / "outside.py"
        outside_script.write_text('print("should not run")\n')

        success, output = _run_job_script(str(outside_script))
        assert success is False
        assert "blocked" in output.lower() or "outside" in output.lower()


    def test_tilde_path_blocked(self, cron_env):
        """~ prefixed paths must be rejected (expanduser bypasses check)."""
        from cron.scheduler_script import _run_job_script

        success, output = _run_job_script("~/evil.py")
        assert success is False
        assert "blocked" in output.lower() or "outside" in output.lower()

    def test_tilde_traversal_blocked(self, cron_env):
        """~/../../../tmp/evil.py must be rejected."""
        from cron.scheduler_script import _run_job_script

        success, output = _run_job_script("~/../../../tmp/evil.py")
        assert success is False
        assert "blocked" in output.lower() or "outside" in output.lower()

    def test_relative_traversal_still_blocked(self, cron_env):
        """../../etc/passwd style traversal must still be blocked."""
        from cron.scheduler_script import _run_job_script

        success, output = _run_job_script("../../etc/passwd")
        assert success is False
        assert "blocked" in output.lower() or "outside" in output.lower()

    def test_relative_path_inside_scripts_dir_allowed(self, cron_env):
        """Relative paths within the scripts dir should still work."""
        from cron.scheduler_script import _run_job_script

        script = cron_env / "scripts" / "good.py"
        script.write_text('print("ok")\n')

        success, output = _run_job_script("good.py")
        assert success is True
        assert output == "ok"

    def test_subdirectory_inside_scripts_dir_allowed(self, cron_env):
        """Relative paths to subdirectories within scripts/ should work."""
        from cron.scheduler_script import _run_job_script

        subdir = cron_env / "scripts" / "monitors"
        subdir.mkdir()
        script = subdir / "check.py"
        script.write_text('print("sub ok")\n')

        success, output = _run_job_script("monitors/check.py")
        assert success is True
        assert output == "sub ok"


    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="Symlinks require elevated privileges on Windows",
    )
    def test_symlink_escape_blocked(self, cron_env, tmp_path):
        """Symlinks pointing outside scripts/ must be rejected."""
        from cron.scheduler_script import _run_job_script

        # Create a script outside the scripts dir
        outside = tmp_path / "outside_evil.py"
        outside.write_text('print("escaped")\n')

        # Create a symlink inside scripts/ pointing outside
        link = cron_env / "scripts" / "sneaky.py"
        link.symlink_to(outside)

        success, output = _run_job_script("sneaky.py")
        assert success is False
        assert "blocked" in output.lower() or "outside" in output.lower()


class TestCronjobToolScriptValidation:
    """Test API-boundary validation of cron script paths in cronjob_tools."""


    def test_create_with_traversal_script_rejected(self, cron_env, monkeypatch):
        monkeypatch.setenv("HERMES_INTERACTIVE", "1")
        from tools.cronjob_tools import cronjob

        result = json.loads(cronjob(
            action="create",
            schedule="every 1h",
            prompt="Monitor things",
            script="../../etc/passwd",
        ))
        assert result["success"] is False
        assert "escapes" in result["error"].lower() or "traversal" in result["error"].lower()


class TestRunJobEnvVarCleanup:
    """Test that run_job() env vars are cleaned up even on early failure."""

    def test_env_vars_cleaned_on_early_error(self, cron_env, monkeypatch):
        """Origin env vars must be cleaned up even if run_job fails early."""
        # Ensure env vars are clean before test
        for key in (
            "HERMES_SESSION_PLATFORM",
            "HERMES_SESSION_CHAT_ID",
            "HERMES_SESSION_CHAT_NAME",
        ):
            monkeypatch.delenv(key, raising=False)

        # Build a job with origin info that will fail during execution
        # (no valid model, no API key — will raise inside try block)
        job = {
            "id": "test-envleak",
            "name": "env-leak-test",
            "prompt": "test",
            "schedule_display": "every 1h",
            "origin": {
                "platform": "telegram",
                "chat_id": "12345",
                "chat_name": "Test Chat",
            },
        }

        from cron.scheduler import run_job

        # Expect it to fail (no model/API key), but env vars must be cleaned
        try:
            run_job(job)
        except Exception:
            pass

        # Verify env vars were cleaned up by the finally block
        assert os.environ.get("HERMES_SESSION_PLATFORM") is None
        assert os.environ.get("HERMES_SESSION_CHAT_ID") is None
        assert os.environ.get("HERMES_SESSION_CHAT_NAME") is None


class TestScriptTimeoutTreeKill:
    """Phase 4a (#85125): a script timeout must leave zero living descendants."""

    @staticmethod
    def _stub_kills(monkeypatch, tree_kill_result):
        """Record both OS-signalling paths instead of sending real signals."""
        from agent import deadline
        from cron import scheduler_script as sched_script

        tree_kill_calls, fallback_calls = [], []
        monkeypatch.setattr(
            deadline, "kill_process_tree",
            lambda pid: tree_kill_calls.append(pid) or tree_kill_result,
        )
        monkeypatch.setattr(sched_script, "_terminate_cron_script_process", fallback_calls.append)
        return tree_kill_calls, fallback_calls

    def test_unified_tree_kill_failure_falls_back(self, monkeypatch):
        """A tree-kill that signals nothing must not leave the timed-out script
        running: the process-group termination still runs."""
        from cron import scheduler_script as sched_script

        proc = SimpleNamespace(pid=12345, poll=lambda: None)
        tree_kill_calls, fallback_calls = self._stub_kills(monkeypatch, False)

        sched_script._terminate_cron_script_tree(cast("subprocess.Popen", proc))

        assert tree_kill_calls == [12345]
        assert fallback_calls == [proc]

    def test_invalid_pid_never_reaches_unified_tree_kill(self, monkeypatch):
        """pid 0 must never reach kill_process_tree: on POSIX its final
        ``os.kill(0, SIGKILL)`` signals the scheduler's own process group."""
        from cron import scheduler_script as sched_script

        proc = SimpleNamespace(pid=0, poll=lambda: None)
        tree_kill_calls, fallback_calls = self._stub_kills(monkeypatch, True)

        sched_script._terminate_cron_script_tree(cast("subprocess.Popen", proc))

        assert tree_kill_calls == []
        assert fallback_calls == [proc]

    def test_already_exited_proc_is_left_alone(self, monkeypatch):
        """A script that finished right at the deadline is already reaped: its
        pid may be recycled, so neither kill path may signal it."""
        from cron import scheduler_script as sched_script

        proc = SimpleNamespace(pid=12345, poll=lambda: 0)
        tree_kill_calls, fallback_calls = self._stub_kills(monkeypatch, True)

        sched_script._terminate_cron_script_tree(cast("subprocess.Popen", proc))

        assert tree_kill_calls == []
        assert fallback_calls == []

    def test_cancel_path_also_tree_kills(self, monkeypatch, cron_env):
        """The ownership-lost/cancel kill site is the timeout site's sibling:
        it must go through the same tree-kill (#71148 class)."""
        from cron import scheduler_script as sched_script

        tree_calls = []

        def _record_and_kill(proc, job_pgid=None):
            # Record the routing, then really kill so _drain_script_pipes
            # reaps instantly instead of waiting out its 5s communicate().
            tree_calls.append(proc.pid)
            proc.kill()

        monkeypatch.setattr(sched_script, "_terminate_cron_script_tree", _record_and_kill)

        class _Cancelled:
            def is_set(self):
                return True

            def set(self):
                pass

        scripts_dir = cron_env / "scripts"
        (scripts_dir / "long.py").write_text(
            "import time; time.sleep(30)\n", encoding="utf-8"
        )
        ok, out = sched_script._run_job_script(
            str(scripts_dir / "long.py"),
            workdir=str(cron_env),
            cancel_event=_Cancelled(),
        )
        assert not ok
        assert "ownership was lost" in out
        assert len(tree_calls) == 1

    @pytest.mark.live_system_guard_bypass
    def test_timeout_leaves_no_setsid_grandchild(self, cron_env, monkeypatch):
        """The script spawns a grandchild in its OWN session (start_new_session).
        killpg alone cannot reach it; agent.deadline.kill_process_tree must —
        after the timeout the grandchild must no longer be running."""
        import time

        psutil = pytest.importorskip(
            "psutil",
            reason="kill_process_tree needs psutil to reach own-session descendants",
        )

        from cron import scheduler as sched
        from cron import scheduler_script as sched_script

        def is_live(pid):
            try:
                process = psutil.Process(pid)
                # 'dead' = mid-reap (exited); see test_script_termination_reaps_descendants.
                return process.is_running() and process.status() not in (
                    psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD)
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                return False

        scripts_dir = cron_env / "scripts"
        pid_file = cron_env / "grandchild.pid"
        (scripts_dir / "spawner.py").write_text(
            "import subprocess, sys, time\n"
            "p = subprocess.Popen(\n"
            "    [sys.executable, '-c', 'import time; time.sleep(30)'],\n"
            "    start_new_session=True,\n"
            "    stdin=subprocess.DEVNULL,\n"
            "    stdout=subprocess.DEVNULL,\n"
            "    stderr=subprocess.DEVNULL,\n"
            ")\n"
            f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("HERMES_CRON_SCRIPT_TIMEOUT", "2")
        monkeypatch.setattr(sched, "_SCRIPT_TIMEOUT", sched._DEFAULT_SCRIPT_TIMEOUT)

        ok, out = sched_script._run_job_script(
            str(scripts_dir / "spawner.py"), workdir=str(cron_env)
        )
        assert not ok and out.startswith("Script timed out after 2s:"), (
            f"expected the timeout path, got success={ok}, output={out!r}"
        )

        deadline = time.monotonic() + 5
        gpid = None
        while time.monotonic() < deadline and gpid is None:
            try:
                gpid = int(pid_file.read_text().strip())
            except (FileNotFoundError, ValueError):
                time.sleep(0.05)
        assert gpid is not None, "spawner never wrote the grandchild pid"

        try:
            deadline = time.monotonic() + 5
            while is_live(gpid) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not is_live(gpid), (
                f"grandchild pid {gpid} survived the script timeout — the "
                "timeout path orphaned an own-session descendant"
            )
        finally:
            if is_live(gpid):
                try:
                    psutil.Process(gpid).kill()
                except psutil.NoSuchProcess:
                    pass

    @pytest.mark.live_system_guard_bypass
    @pytest.mark.platforms("posix")
    def test_timeout_surviving_child_of_exited_script_is_killed(self, cron_env, monkeypatch):
        """#125780: the script itself exits right after forking a child that keeps the
        pipe write ends open, so at the deadline the direct process is already reaped
        (``poll()`` returns its code) while the child still runs in the job's own process
        group. The cleanup must reach that surviving group instead of returning early and
        stranding a pipe-holder the drain then has to wait out."""
        import time

        psutil = pytest.importorskip("psutil", reason="the survivor probe needs psutil")

        from cron import scheduler as sched
        from cron import scheduler_script as sched_script

        def find_survivor():
            # The survivor is located by the job's workdir, not a pid file: at cleanup
            # time only the job's process group — not its pids — is still known.
            for process in psutil.process_iter(["cwd", "name"]):
                info = process.info
                if info["cwd"] == str(cron_env) and "python" in (info["name"] or "").lower():
                    return process
            return None

        scripts_dir = cron_env / "scripts"
        # The forked child inherits the script's stdout/stderr pipes and its process
        # group, then outlives the leader — exactly the pipe-holder #125780 describes.
        # It drops a marker directory in the workdir first so the test can tell "never
        # started" apart from "started and cleaned up".
        (scripts_dir / "spawner.py").write_text(
            "import os\n"
            "child = os.fork()\n"
            "if child == 0:\n"
            "    os.mkdir('survivor_started_125780')\n"
            "    import time\n"
            "    time.sleep(30)\n"
            "    os._exit(0)\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("HERMES_CRON_SCRIPT_TIMEOUT", "2")
        monkeypatch.setattr(sched, "_SCRIPT_TIMEOUT", sched._DEFAULT_SCRIPT_TIMEOUT)

        ok, out = sched_script._run_job_script(
            str(scripts_dir / "spawner.py"), workdir=str(cron_env)
        )
        assert not ok and out.startswith("Script timed out after 2s:"), (
            f"expected the timeout path, got success={ok}, output={out!r}"
        )
        assert (cron_env / "survivor_started_125780").exists(), (
            "spawner never started the survivor child"
        )

        survivor = find_survivor()
        try:
            assert survivor is None or survivor.status() == psutil.STATUS_ZOMBIE, (
                f"survivor pid {survivor.pid} outlived the script's timeout — the "
                "exited-parent cleanup returned early and stranded a pipe-holding "
                "child in the job's process group"
            )
        finally:
            if survivor is not None and survivor.is_running() \
                    and survivor.status() != psutil.STATUS_ZOMBIE:
                with contextlib.suppress(psutil.NoSuchProcess):
                    survivor.kill()

    @pytest.mark.platforms("posix")
    def test_exited_parent_group_fallback_signals_only_the_recorded_group(
        self, monkeypatch):
        """The orphaned-group fallback drives the recorded pgid through probe → TERM →
        grace → probe, and never signals any other group."""
        import signal as signal_mod

        from cron import scheduler_script as sched_script

        job_pgid = 424242
        signalled, sleeps = [], []
        real_sigterm = signal_mod.SIGTERM

        def fake_killpg(pgid, sig):
            if pgid != job_pgid:
                # Any other group being touched is the assertion's business.
                signalled.append((pgid, sig))
                raise PermissionError("outside the job group")
            signalled.append((pgid, sig))
            if sig == real_sigterm:
                # After TERM the group empties: the second probe reports ESRCH.
                def gone(probe_pgid, probe_sig):
                    raise ProcessLookupError()
                monkeypatch.setattr(os, "killpg", gone)

        monkeypatch.setattr(os, "killpg", fake_killpg)
        monkeypatch.setattr(sched_script.time, "sleep", sleeps.append)
        proc = SimpleNamespace(pid=12345, poll=lambda: 0)

        sched_script._terminate_cron_script_tree(
            cast("subprocess.Popen", proc), job_pgid=job_pgid)

        assert [sig for _, sig in signalled] == [0, real_sigterm], (
            f"expected probe-then-TERM on the recorded group only, got {signalled}")
        assert sleeps == [0.5], "the TERM grace period must be bounded to one short sleep"

    @pytest.mark.platforms("posix")
    def test_exited_parent_group_fallback_ignores_dead_group(self, monkeypatch):
        """A recorded pgid whose group has no members left is a no-op: the probe raises
        ESRCH, no signal is sent and the TERM grace sleep is never entered."""
        import signal as signal_mod

        from cron import scheduler_script as sched_script

        signalled, sleeps = [], []

        def dead_group_killpg(pgid, sig):
            signalled.append((pgid, sig))
            raise ProcessLookupError()

        monkeypatch.setattr(os, "killpg", dead_group_killpg)
        monkeypatch.setattr(sched_script.time, "sleep", sleeps.append)
        proc = SimpleNamespace(pid=12345, poll=lambda: 0)

        sched_script._terminate_cron_script_tree(
            cast("subprocess.Popen", proc), job_pgid=12345)

        assert signalled == [(12345, 0)], (
            f"a dead group must only ever be probed, got {signalled}")
        assert sleeps == [], "an empty group must not reach the TERM grace sleep"

    @pytest.mark.platforms("posix")
    def test_exited_parent_group_fallback_escalates_to_kill(self, monkeypatch):
        """A group that still has members after the TERM grace period is escalated
        to SIGKILL on the recorded group."""
        import signal as signal_mod

        from cron import scheduler_script as sched_script

        job_pgid = 424242
        signalled, sleeps = [], []

        def stubborn_group_killpg(pgid, sig):
            # Probes and TERM succeed; the group never empties.
            signalled.append((pgid, sig))

        monkeypatch.setattr(os, "killpg", stubborn_group_killpg)
        monkeypatch.setattr(sched_script.time, "sleep", sleeps.append)
        proc = SimpleNamespace(pid=12345, poll=lambda: 0)

        sched_script._terminate_cron_script_tree(
            cast("subprocess.Popen", proc), job_pgid=job_pgid)

        sigkill = getattr(signal_mod, "SIGKILL", signal_mod.SIGTERM)
        assert [sig for _, sig in signalled] == [0, signal_mod.SIGTERM, 0, sigkill], (
            f"expected probe → TERM → probe → KILL on the recorded group, got {signalled}")
        assert sleeps == [0.5], "exactly one TERM grace sleep before the KILL escalation"

    @pytest.mark.platforms("posix")
    def test_exited_parent_never_signals_a_non_positive_group(self, monkeypatch):
        """pgid 0 is the caller's own process group and a negative pgid is not a group
        this job spawned: both must be kept out of the fallback entirely, and no
        recorded pgid means the historic leave-alone behavior stands."""
        from cron import scheduler_script as sched_script

        signalled, sleeps = [], []

        def fail_killpg(pgid, sig):
            signalled.append((pgid, sig))
            raise AssertionError(f"killpg reached for pgid={pgid!r}")

        monkeypatch.setattr(os, "killpg", fail_killpg)
        monkeypatch.setattr(sched_script.time, "sleep", sleeps.append)
        for job_pgid in (0, -1, None):
            proc = SimpleNamespace(pid=12345, poll=lambda: 0)
            sched_script._terminate_cron_script_tree(
                cast("subprocess.Popen", proc), job_pgid=job_pgid)

        assert signalled == [], (
            f"a non-positive or missing pgid must never reach killpg, got {signalled}")
        assert sleeps == []
