"""Tests for gateway code-skew detection (stale-checkout guard).

Companion to ``tests/test_stale_utils_module_import.py``: that test proves the
crash; these prove the guard that turns it into a clear "restart the gateway"
message before a model switch can hit it.  The dashboard mirror (#86207) lives
here too: ``web_server_config._dashboard_code_skew_guard`` and the
``/api/model/options`` 503 guard, which protect the Models page from the same
stale-module ImportError after ``hermes update``.
"""

import asyncio
import contextlib
import subprocess
from types import SimpleNamespace

import pytest

from gateway import code_skew
from gateway.listener.control import replace_listener_verb
import hermes_cli.web_routers.models as _rt_models
import hermes_cli.web_server_config as _web_server_config
import hermes_cli.web_server_profiles as _web_server_profiles


@pytest.fixture(autouse=True)
def _reset_boot_fingerprint(monkeypatch):
    """Each test starts with no recorded boot fingerprint."""
    monkeypatch.setattr(code_skew, "_boot_fingerprint", None)
    monkeypatch.setattr(code_skew, "_listener_only_fingerprint", None, raising=False)


class TestDetectCodeSkew:
    def test_no_boot_fingerprint_means_no_skew(self, monkeypatch):
        # Nothing recorded (e.g. non-git install) -> never a false positive.
        monkeypatch.setattr(code_skew, "_fingerprint", lambda: "git:refs/heads/main:def456")
        assert code_skew.detect_code_skew() is None


    def test_drift_is_detected_with_short_revs(self, monkeypatch):
        monkeypatch.setattr(code_skew, "_fingerprint", lambda: "git:refs/heads/main:abc1234567890")
        code_skew.record_boot_fingerprint()

        monkeypatch.setattr(code_skew, "_fingerprint", lambda: "git:refs/heads/main:def4567890123")
        skew = code_skew.detect_code_skew()
        assert skew == ("abc1234567", "def4567890")




class TestShort:

    def test_keeps_unresolved_marker(self):
        assert code_skew._short("git:refs/heads/main:unresolved") == "unresolved"



class TestModelSwitchSkewGuard:

    def test_guard_message_names_revs_and_restart(self, monkeypatch):
        from gateway import slash_commands_model as slash_commands

        monkeypatch.setattr(code_skew, "detect_code_skew", lambda: ("abc1234567", "def4567890"))
        msg = slash_commands._model_switch_skew_guard()
        assert msg is not None
        assert "abc1234567" in msg
        assert "def4567890" in msg
        assert "hermes gateway restart" in msg


class TestDashboardCodeSkewGuard:
    """Dashboard mirror of the gateway's model-switch skew guard (#86207)."""


    def test_dashboard_guard_message_names_revs_and_restart(self, monkeypatch):

        monkeypatch.delenv("HERMES_SERVE_HEADLESS", raising=False)
        monkeypatch.setattr(code_skew, "detect_code_skew", lambda: ("abc1234567", "def4567890"))
        msg = _web_server_config._dashboard_code_skew_guard()
        assert msg is not None
        assert "abc1234567" in msg
        assert "def4567890" in msg
        assert "restart" in msg.lower()
        # Browser-dashboard path: never hardcode a Linux-only unit (#97046).
        assert "systemctl" not in msg

    def test_serve_guard_message_points_at_desktop_backend(self, monkeypatch):

        monkeypatch.setenv("HERMES_SERVE_HEADLESS", "1")
        monkeypatch.setattr(code_skew, "detect_code_skew", lambda: ("abc1234567", "def4567890"))
        msg = _web_server_config._dashboard_code_skew_guard()
        assert msg is not None
        assert "Desktop-owned backend" in msg
        assert "systemctl" not in msg
        assert "hermes-dashboard" not in msg


class TestModelOptionsSkewGuard:
    """/api/model/options must refuse with a clear 503 when the dashboard is stale.

    Regression for #86207: a dashboard kept alive across ``hermes update``
    serves stale modules, so the picker's lazy import of names the update added
    (``agent.model_metadata.is_grok_46_family``) raised ImportError and the
    handler collapsed it into a generic 500.  With the guard, the stale process
    surfaces "Restart required" (503) and never reaches the payload build.
    """

    def test_stale_dashboard_returns_503_and_skips_payload_build(self, monkeypatch):
        from fastapi import HTTPException

        monkeypatch.setattr(code_skew, "detect_code_skew", lambda: ("abc1234567", "def4567890"))

        payload_calls: list = []
        monkeypatch.setattr(
            "hermes_cli.inventory.build_model_options_payload",
            lambda *a, **k: payload_calls.append(1) or {"providers": []},
        )

        with pytest.raises(HTTPException) as excinfo:
            asyncio.run(_rt_models.get_model_options())

        assert excinfo.value.status_code == 503
        assert "restart" in str(excinfo.value.detail).lower()
        # The stale-import crash site (the payload build) is never reached.
        assert payload_calls == []

    def test_fresh_dashboard_builds_payload_unchanged(self, monkeypatch):

        monkeypatch.setattr(code_skew, "detect_code_skew", lambda: None)

        async def _fake_run_in_threadpool(func):
            return func()

        monkeypatch.setattr(_rt_models, "run_in_threadpool", _fake_run_in_threadpool)
        monkeypatch.setattr(
            _web_server_profiles, "_profile_scope", lambda profile: contextlib.nullcontext()
        )
        monkeypatch.setattr("hermes_cli.inventory.load_picker_context", dict)

        payload_calls: list = []
        expected = {"providers": [], "model": {}, "provider": None}
        monkeypatch.setattr(
            "hermes_cli.inventory.build_model_options_payload",
            lambda *a, **k: payload_calls.append(1) or expected,
        )

        result = asyncio.run(_rt_models.get_model_options())

        assert result == expected
        assert payload_calls == [1]


class TestModelSetSkewGuard:
    """#99859 (R2): POST /api/model/set is the WRITE twin of the guarded picker —
    a stale process persisting a post-update model string serves an invalid model
    after the restart it itself needs. It must refuse with the same 503 and never
    reach the assignment apply."""

    def test_stale_model_set_returns_503_and_skips_assignment(self, monkeypatch):
        from fastapi import HTTPException

        monkeypatch.setattr(code_skew, "detect_code_skew", lambda: ("abc1234567", "def4567890"))

        applied: list = []
        monkeypatch.setattr(_rt_models, "_apply_model_assignment_sync", lambda *a, **k: applied.append(1))

        body = _rt_models.ModelAssignment(scope="main", provider="nous", model="some-model")
        with pytest.raises(HTTPException) as excinfo:
            asyncio.run(_rt_models.set_model_assignment(body))

        assert excinfo.value.status_code == 503
        assert "restart" in str(excinfo.value.detail).lower()
        assert applied == []


_ACCEPT = "gateway/listener/accept.py"
# What ``git diff-tree -r -z`` prints for one edited file, with the NULs as ``printf`` escapes.
_RECORD = f":100644 100644 {'a' * 40} {'b' * 40} M\\0{_ACCEPT}\\0"


def _commit(repo, files, *, links=None) -> str:
    """Commit *files* (``None`` deletes) and *links* on the checked-out branch; the new HEAD."""
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        if text is not None:
            path.write_text(text, encoding="utf-8")
    for rel, target in (links or {}).items():
        (repo / rel).unlink(missing_ok=True)
        (repo / rel).symlink_to(target)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "move"], check=True)
    return subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def booted_checkout(tmp_path, monkeypatch):
    """A git checkout this process booted from."""
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    _commit(repo, {_ACCEPT: "V = 1\n", "agent/turn.py": "V = 1\n"})
    monkeypatch.setattr(code_skew, "_PROJECT_ROOT", repo)
    code_skew.record_boot_fingerprint()
    return repo


def _replace_listener(*, fails: bool = False, meanwhile=lambda: None) -> None:
    """Send one ``replace-listener`` through the gateway's own control handler."""
    async def replace(expected_pid):
        meanwhile()
        if fails:
            raise RuntimeError("Webapp acceptor failed its startup handshake")
        return expected_pid + 1

    runner = SimpleNamespace(
        session_runtime_descriptor={"instance_id": "i1", "state": "ready"},
        session_api=SimpleNamespace(acceptor=SimpleNamespace(pid=41, replace=replace)))

    async def drive():
        handler = replace_listener_verb(runner, asyncio.get_running_loop())
        return await asyncio.to_thread(handler, {"instance_id": "i1", "listener_pid": 41}, None)

    if fails:
        with pytest.raises(RuntimeError, match="startup handshake"):
            asyncio.run(drive())
    else:
        assert asyncio.run(drive())["listener_pid"] == 42


class TestListenerOnlyMove:
    """A live listener swap leaves the gateway on its boot commit for good: nothing restarts it, so
    a skew it kept reporting would block model selection until someone restarted it by hand. Only
    ``accept.py`` may differ, because the acceptor child runs that file and the gateway never imports it."""

    def test_model_selection_works_after_the_swap_until_an_ordinary_update(self, booted_checkout, monkeypatch):
        from fastapi import HTTPException

        from gateway import slash_commands_model
        from tui_gateway import server

        monkeypatch.setattr("hermes_cli.inventory.build_model_options_payload", lambda *a, **k: {"providers": []})
        monkeypatch.setattr(_rt_models, "_apply_model_assignment_sync", lambda *a, **k: {"ok": True})
        body = _rt_models.ModelAssignment(scope="auxiliary", provider="nous", model="m", confirm_expensive_model=True)

        def http_status(request) -> int:
            try:
                asyncio.run(request)
            except HTTPException as exc:
                return exc.status_code
            return 200

        def surfaces() -> tuple:
            return (http_status(_rt_models.get_model_options()), http_status(_rt_models.set_model_assignment(body)),
                    slash_commands_model._model_switch_skew_guard() is None,
                    server._methods["model.options"]("rid", {}).get("error", {}).get("code"))

        works, refuses = (200, 200, True, None), (503, 503, False, 5098)
        assert surfaces() == works
        _commit(booted_checkout, {_ACCEPT: "V = 2\n"})
        assert surfaces() == refuses, "the move alone proves nothing: the old acceptor still runs"
        _replace_listener()
        assert surfaces() == works
        _commit(booted_checkout, {"agent/turn.py": "V = 2\n"})
        assert surfaces() == refuses
        _replace_listener()
        assert surfaces() == refuses, "swapping the listener again does not reload agent/turn.py"

    def test_consecutive_listener_only_updates_stay_compatible(self, booted_checkout):
        for version in (2, 3):
            _commit(booted_checkout, {_ACCEPT: f"V = {version}\n"})
            assert code_skew.detect_code_skew() is not None
            _replace_listener()
            assert code_skew.detect_code_skew() is None

    def test_failed_replacement_keeps_the_skew(self, booted_checkout):
        _commit(booted_checkout, {_ACCEPT: "V = 2\n"})
        _replace_listener(fails=True)
        assert code_skew.detect_code_skew() is not None

    def test_a_move_that_lands_during_the_replacement_keeps_the_skew(self, booted_checkout):
        _replace_listener(meanwhile=lambda: _commit(booted_checkout, {_ACCEPT: "V = 2\n"}))
        assert code_skew.detect_code_skew() is not None, "the new acceptor may still run the old script"

    @pytest.mark.parametrize("files, links", [
        ({_ACCEPT: "V = 2\n", "agent/turn.py": "V = 2\n"}, None),
        ({_ACCEPT: "V = 2\n", "agent/added.py": ""}, None),
        ({"agent/turn.py": "V = 2\n"}, None),
        ({_ACCEPT: None}, None),
        ({}, {_ACCEPT: "/etc/hosts"}),
    ], ids=["also-changed", "also-added", "acceptor-untouched", "acceptor-deleted", "acceptor-symlinked"])
    def test_any_other_move_keeps_the_skew(self, booted_checkout, files, links):
        _commit(booted_checkout, files, links=links)
        _replace_listener()
        assert code_skew.detect_code_skew() is not None

    def test_another_branch_keeps_the_skew(self, booted_checkout):
        subprocess.run(["git", "-C", str(booted_checkout), "checkout", "-q", "-b", "other"], check=True)
        _commit(booted_checkout, {_ACCEPT: "V = 2\n"})
        _replace_listener()
        assert code_skew.detect_code_skew() is not None

    @pytest.mark.parametrize("git_script, proven", [
        (f"printf '{_RECORD}'", True),
        (None, False),
        ("exit 128", False),
        ("exec sleep 60", False),
        ("exit 0", False),
        (f"printf '{_RECORD}'; exit 1", False),
        (f"printf '{_RECORD[:-2]}'", False),
        (f"printf '{_RECORD}:100644'", False),
        (f"printf 'garbage 100644\\0{_ACCEPT}\\0'", False),
        (f"printf '{_RECORD.replace('a' * 40, 'a')}'", False),
        (f"printf '{_RECORD.replace('a' * 40, 'a' * 41)}'", False),
        (f"printf '{_RECORD.replace('a' * 40, 'a' * 64)}'", False),
        (f"printf '{_RECORD.replace('a' * 40, 'a' * 64).replace('b' * 40, 'b' * 64)}'", False),
    ], ids=["one-edit", "no-git", "git-fails", "git-hangs", "empty", "answers-then-fails", "truncated",
            "trailing-record", "garbage-header", "short-object-id", "long-object-id", "mixed-object-ids",
            "other-object-format"])
    @pytest.mark.platforms("posix")
    def test_only_a_whole_git_answer_clears_the_skew(self, booted_checkout, tmp_path, monkeypatch, git_script, proven):
        _commit(booted_checkout, {_ACCEPT: "V = 2\n"})
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        if git_script is not None:
            (bin_dir / "git").write_text(f"#!/bin/sh\n{git_script}\n", encoding="utf-8")
            (bin_dir / "git").chmod(0o755)
        if git_script == "exec sleep 60":
            monkeypatch.setattr(code_skew, "_GIT_TIMEOUT_S", 0.5)
        monkeypatch.setenv("PATH", str(bin_dir) if git_script is None else f"{bin_dir}:/usr/bin:/bin")
        _replace_listener()
        assert (code_skew.detect_code_skew() is None) is proven
