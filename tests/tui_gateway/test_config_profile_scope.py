"""config.get / config.set must honor params.profile (issue #95760).

A single dashboard backend in desktop app-global remote mode serves every
profile. projects.* RPCs already bind params.profile via @_profile_scoped;
config.get / config.set did not, so reads and persistent writes used the
launch profile's config.yaml for every focused profile.
"""

from __future__ import annotations

from pathlib import Path

import hermes_yaml as yaml

from tui_gateway import server
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


LAUNCH_CWD = "/workspace/default"
WORKER_CWD = "/workspace/code"
LAUNCH_ROOTS = ["/workspace/default"]
WORKER_ROOTS = ["/workspace/code"]


def _write_cfg(home: Path, cwd: str, roots: list[str], *, show_reasoning: bool = True,
               tool_progress: str = "all") -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "terminal": {"cwd": cwd},
                "desktop": {"repo_scan_roots": list(roots)},
                "display": {"busy_input_mode": "queue", "show_reasoning": show_reasoning,
                            "tool_progress": tool_progress},
            }
        ),
        encoding="utf-8",
    )


def _homes(tmp_path: Path, *, launch_reasoning: bool = True, worker_reasoning: bool = True,
           launch_tool_progress: str = "all", worker_tool_progress: str = "all") -> tuple[Path, Path]:
    launch = tmp_path / "launch"
    worker = tmp_path / "profiles" / "code"
    _write_cfg(launch, LAUNCH_CWD, LAUNCH_ROOTS, show_reasoning=launch_reasoning,
               tool_progress=launch_tool_progress)
    _write_cfg(worker, WORKER_CWD, WORKER_ROOTS, show_reasoning=worker_reasoning,
               tool_progress=worker_tool_progress)
    return launch, worker


def _reset_cfg_cache() -> None:
    server._cfg_cache = None
    server._cfg_sig = None
    server._cfg_path = None


def _bind_homes(monkeypatch, launch: Path, worker: Path) -> None:
    monkeypatch.setattr(server, "_hermes_home", launch)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setattr(
        server,
        "_profile_home",
        lambda name: worker if (name or "").strip() == "code" else None,
    )
    _reset_cfg_cache()


def _get(params: dict) -> dict:
    return server._methods["config.get"]("rid-get", params)


def _set(params: dict) -> dict:
    return server._methods["config.set"]("rid-set", params)


def _read_yaml(home: Path) -> dict:
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8")) or {}


def test_config_get_full_reads_params_profile_yaml_not_launch(tmp_path, monkeypatch):
    launch, worker = _homes(tmp_path)
    _bind_homes(monkeypatch, launch, worker)

    launch_resp = _get({"key": "full"})
    assert launch_resp["result"]["config"]["terminal"]["cwd"] == LAUNCH_CWD
    assert launch_resp["result"]["config"]["desktop"]["repo_scan_roots"] == LAUNCH_ROOTS

    _reset_cfg_cache()
    worker_resp = _get({"key": "full", "profile": "code"})
    assert worker_resp["result"]["config"]["terminal"]["cwd"] == WORKER_CWD
    assert worker_resp["result"]["config"]["desktop"]["repo_scan_roots"] == WORKER_ROOTS

    # Launch file must be untouched by the focused-profile read.
    assert _read_yaml(launch)["terminal"]["cwd"] == LAUNCH_CWD


def test_config_set_persistent_write_lands_on_params_profile_yaml(tmp_path, monkeypatch):
    launch, worker = _homes(tmp_path)
    _bind_homes(monkeypatch, launch, worker)

    resp = _set({"key": "busy", "value": "steer", "profile": "code"})
    assert resp["result"]["value"] == "steer"

    worker_cfg = _read_yaml(worker)
    launch_cfg = _read_yaml(launch)
    assert worker_cfg["display"]["busy_input_mode"] == "steer"
    assert launch_cfg["display"]["busy_input_mode"] == "queue"
    assert launch_cfg["terminal"]["cwd"] == LAUNCH_CWD
    assert worker_cfg["terminal"]["cwd"] == WORKER_CWD


def test_config_set_without_profile_still_writes_launch_home(tmp_path, monkeypatch):
    launch, worker = _homes(tmp_path)
    _bind_homes(monkeypatch, launch, worker)

    resp = _set({"key": "busy", "value": "interrupt"})
    assert resp["result"]["value"] == "interrupt"
    assert _read_yaml(launch)["display"]["busy_input_mode"] == "interrupt"
    assert _read_yaml(worker)["display"]["busy_input_mode"] == "queue"


def test_launch_cwd_reads_launch_config_during_foreign_profile_scope(tmp_path, monkeypatch):
    launch, worker = _homes(tmp_path)
    launch_cwd = tmp_path / "launch-workspace"
    worker_cwd = tmp_path / "worker-workspace"
    launch_cwd.mkdir()
    worker_cwd.mkdir()
    _write_cfg(launch, str(launch_cwd), LAUNCH_ROOTS)
    _write_cfg(worker, str(worker_cwd), WORKER_ROOTS)
    _bind_homes(monkeypatch, launch, worker)

    token = set_hermes_home_override(str(worker))
    try:
        assert server._launch_configured_cwd() == str(launch_cwd)
    finally:
        reset_hermes_home_override(token)


def test_profile_cwd_write_does_not_retarget_launch_session(tmp_path, monkeypatch):
    launch, worker = _homes(tmp_path)
    launch_cwd = tmp_path / "launch-workspace"
    worker_cwd = tmp_path / "worker-workspace"
    launch_cwd.mkdir()
    worker_cwd.mkdir()
    _write_cfg(launch, ".", LAUNCH_ROOTS)
    _write_cfg(worker, str(worker_cwd), WORKER_ROOTS)
    _bind_homes(monkeypatch, launch, worker)
    monkeypatch.setenv("TERMINAL_CWD", str(launch_cwd))
    monkeypatch.setattr(server, "_schedule_agent_build", lambda _sid: None)
    monkeypatch.setattr(server, "_schedule_session_cap_enforcement", lambda: None)

    response = _set(
        {"key": "terminal.cwd", "value": str(worker_cwd), "profile": "code"}
    )
    assert response["result"]["cwd"] == str(worker_cwd)
    assert _read_yaml(worker)["terminal"]["cwd"] == str(worker_cwd)
    assert server.os.environ["TERMINAL_CWD"] == str(launch_cwd)

    created = server._methods["session.create"]("rid-create", {"cols": 80})
    sid = created["result"]["session_id"]
    try:
        assert created["result"]["info"]["cwd"] == str(launch_cwd)
        assert server._sessions[sid]["profile_home"] is None
    finally:
        server._sessions.pop(sid, None)


def test_session_bound_profile_cwd_write_does_not_retarget_launch_process(tmp_path, monkeypatch):
    launch, worker = _homes(tmp_path)
    launch_cwd = tmp_path / "launch-workspace"
    worker_cwd = tmp_path / "worker-workspace"
    launch_cwd.mkdir()
    worker_cwd.mkdir()
    _bind_homes(monkeypatch, launch, worker)
    monkeypatch.setenv("TERMINAL_CWD", str(launch_cwd))
    monkeypatch.setitem(
        server._sessions,
        "worker-session",
        {"agent": None, "profile_home": str(worker), "session_key": "worker-session"},
    )

    response = _set(
        {"session_id": "worker-session", "key": "terminal.cwd", "value": str(worker_cwd)}
    )

    assert response["result"]["cwd"] == str(worker_cwd)
    assert _read_yaml(worker)["terminal"]["cwd"] == str(worker_cwd)
    assert server.os.environ["TERMINAL_CWD"] == str(launch_cwd)


def test_launch_profile_cwd_write_updates_non_local_terminal_task(tmp_path, monkeypatch):
    launch, worker = _homes(tmp_path)
    old_cwd = tmp_path / "old-workspace"
    new_cwd = tmp_path / "new-workspace"
    old_cwd.mkdir()
    new_cwd.mkdir()
    _bind_homes(monkeypatch, launch, worker)
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CWD", str(old_cwd))

    response = _set({"key": "terminal.cwd", "value": str(new_cwd)})

    assert response["result"]["cwd"] == str(new_cwd)
    assert _read_yaml(launch)["terminal"]["cwd"] == str(new_cwd)
    assert server.os.environ["TERMINAL_CWD"] == str(new_cwd)
    assert server._terminal_task_cwd(None) == str(new_cwd)


# ── display.show_reasoning (the session's flag silences every reasoning.delta) ───────────────


def test_show_reasoning_follows_the_sessions_profile_not_the_launcher(tmp_path, monkeypatch):
    """Regression for #164037 (HX002): a launcher running with ``display.show_reasoning: false``
    handed that value to the live record of every session it hosted for another profile, and
    ``_emit_reasoning_delta`` re-checks exactly that record — so every ``reasoning.delta`` of those
    chats was dropped although the profile's own config enabled reasoning."""
    launch, worker = _homes(tmp_path, launch_reasoning=False, worker_reasoning=True)
    _bind_homes(monkeypatch, launch, worker)

    assert server._load_show_reasoning() is False, "the launcher keeps its own display flag"
    assert server._load_show_reasoning(str(worker)) is True, (
        "a session record for a hosted profile reads THAT profile's display config"
    )


def test_session_create_records_the_hosted_profiles_show_reasoning(tmp_path, monkeypatch):
    launch, worker = _homes(tmp_path, launch_reasoning=False, worker_reasoning=True)
    _bind_homes(monkeypatch, launch, worker)
    monkeypatch.setattr(server, "_schedule_agent_build", lambda _sid: None)
    monkeypatch.setattr(server, "_schedule_session_cap_enforcement", lambda: None)

    resp = server._methods["session.create"](
        "rid-create", {"profile": "code", "source": "tui", "cwd": str(tmp_path)}
    )
    sid = resp["result"]["session_id"]
    try:
        assert server._sessions[sid]["show_reasoning"] is True
    finally:
        with server._sessions_lock:
            server._sessions.pop(sid, None)


def test_tool_progress_follows_the_sessions_profile_not_the_launcher(tmp_path, monkeypatch):
    """The same HX002 read as ``show_reasoning``, one line further down: ``tool_progress`` is
    ``off`` for a hosted profile whose own config says ``verbose``, so ``_on_tool_start`` sends no
    ``tool.start`` for a regular tool."""
    launch, worker = _homes(tmp_path, launch_tool_progress="off", worker_tool_progress="verbose")
    _bind_homes(monkeypatch, launch, worker)
    monkeypatch.delenv("HERMES_TUI_TOOL_PROGRESS", raising=False)

    assert server._load_tool_progress_mode() == "off", "the launcher keeps its own display flag"
    assert server._load_tool_progress_mode(str(worker)) == "verbose", (
        "a session record for a hosted profile reads THAT profile's display config"
    )


def test_tool_progress_env_still_wins_over_the_profile(tmp_path, monkeypatch):
    launch, worker = _homes(tmp_path, launch_tool_progress="off", worker_tool_progress="verbose")
    _bind_homes(monkeypatch, launch, worker)
    monkeypatch.setenv("HERMES_TUI_TOOL_PROGRESS", "all")

    assert server._load_tool_progress_mode() == "all"
    assert server._load_tool_progress_mode(str(worker)) == "all"


def test_session_create_records_the_hosted_profiles_tool_progress(tmp_path, monkeypatch):
    launch, worker = _homes(tmp_path, launch_reasoning=False, worker_reasoning=True,
                            launch_tool_progress="off", worker_tool_progress="verbose")
    _bind_homes(monkeypatch, launch, worker)
    monkeypatch.delenv("HERMES_TUI_TOOL_PROGRESS", raising=False)
    monkeypatch.setattr(server, "_schedule_agent_build", lambda _sid: None)
    monkeypatch.setattr(server, "_schedule_session_cap_enforcement", lambda: None)

    resp = server._methods["session.create"](
        "rid-create", {"profile": "code", "source": "tui", "cwd": str(tmp_path)}
    )
    sid = resp["result"]["session_id"]
    try:
        assert server._sessions[sid]["tool_progress_mode"] == "verbose"
        assert server._sessions[sid]["show_reasoning"] is True
    finally:
        with server._sessions_lock:
            server._sessions.pop(sid, None)
