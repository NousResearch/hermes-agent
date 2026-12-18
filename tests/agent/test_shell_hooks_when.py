"""``when:`` filters on shell hooks: a filtered hook starts only for matching events, an unknown
field or value is refused at load, and a widened filter needs fresh consent."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent import shell_hooks


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes_home"))
    monkeypatch.delenv("HERMES_ACCEPT_HOOKS", raising=False)
    from hermes_cli import plugins
    monkeypatch.setattr(plugins, "_plugin_manager", plugins.PluginManager())
    shell_hooks.reset_for_tests()
    yield
    shell_hooks.reset_for_tests()


def _recording_script(tmp_path: Path) -> tuple[Path, Path]:
    log = tmp_path / "fired.log"
    script = tmp_path / "quota.sh"
    script.write_text(f"#!/usr/bin/env bash\ncat >> '{log}'\necho >> '{log}'\n", encoding="utf-8")
    script.chmod(0o755)
    return script, log


def _cfg(command: str, when) -> dict:
    entry = {"command": command}
    if when is not None:
        entry["when"] = when
    return {"hooks": {"on_session_end": [entry]}}


def test_filtered_hook_starts_only_for_matching_events_and_bad_filters_are_refused(tmp_path):
    from hermes_cli.plugins import get_plugin_manager

    script, log = _recording_script(tmp_path)
    for bad in ({"failure_klass": "rate_limit"}, {"failure_class": "rate_limt"}, {"failure_class": []}):
        assert shell_hooks.iter_configured_hooks(_cfg(str(script), bad)) == []
        assert shell_hooks.register_from_config(_cfg(str(script), bad), accept_hooks=True) == []
    # A field another event owns is refused too: child_role only filters subagent_stop.
    assert shell_hooks.iter_configured_hooks(_cfg(str(script), {"child_role": "leaf"})) == []

    registered = shell_hooks.register_from_config(_cfg(str(script), {"failure_class": "rate_limit"}),
                                                  accept_hooks=True)
    assert len(registered) == 1
    manager = get_plugin_manager()
    for failure_class in ("auth", None, "rate_limit"):
        manager.invoke_hook("on_session_end", session_id="s1", failed=failure_class is not None,
                            failure_class=failure_class)
    fired = log.read_text(encoding="utf-8").strip().splitlines() if log.exists() else []
    assert len(fired) == 1 and '"failure_class": "rate_limit"' in fired[0]


def test_widening_a_filter_needs_fresh_consent_narrowing_does_not(tmp_path):
    script, _log = _recording_script(tmp_path)
    command = str(script)
    shell_hooks._record_approval("on_session_end", command, when=shell_hooks._when_key({"failure_class": "rate_limit"}))

    def allowed(when) -> bool:
        return shell_hooks.spec_allowlisted(shell_hooks.iter_configured_hooks(_cfg(command, when))[0])

    # Older releases load only (event, command) pairs. Never let a downgrade
    # convert this filtered grant into permission to run on every turn.
    row = shell_hooks.load_allowlist()["approvals"][0]
    assert "event" not in row and row["filtered_event"] == "on_session_end"
    assert shell_hooks._entry_scope({**row, "when": {}}) is None
    assert allowed({"failure_class": ["rate_limit"]})
    assert not allowed({"failure_class": ["rate_limit", "auth"]})
    assert not allowed(None)
    # Non-interactive registration never widens silently.
    assert shell_hooks.register_from_config(_cfg(command, {"failure_class": ["rate_limit", "auth"]})) == []

    # A pre-filter (unfiltered) approval covers any filter; a filtered one still needs its own scope.
    shell_hooks.revoke(command)
    shell_hooks._record_approval("on_session_end", command)
    assert allowed({"failure_class": ["rate_limit", "auth"]}) and allowed(None)


def test_refresh_removes_stale_lifecycle_callbacks_even_with_malformed_sibling(tmp_path):
    from hermes_cli.plugins import get_plugin_manager

    script, log = _recording_script(tmp_path)
    command = str(script)
    shell_hooks._record_approval("on_session_end", command)
    shell_hooks.sync_from_config(lambda: _cfg(command, None))
    cfg = _cfg(command, {"failure_class": "rate_limit"})
    cfg["hooks"]["on_session_end"].append({"command": command, "when": {"typo": "auth"}})
    shell_hooks.sync_from_config(lambda: cfg)
    manager = get_plugin_manager()
    for reason in ("auth", "rate_limit"):
        manager.invoke_hook("on_session_end", failure_class=reason)
    shell_hooks.revoke(command)
    shell_hooks.sync_from_config(lambda: cfg)
    manager.invoke_hook("on_session_end", failure_class="rate_limit")
    assert len(log.read_text().splitlines()) == 1


def test_unsaved_launch_grant_narrows_and_yields_to_persisted_approval(tmp_path, monkeypatch):
    from hermes_cli.plugins import get_plugin_manager

    script, log = _recording_script(tmp_path)
    command = str(script)
    narrow = _cfg(command, {"failure_class": "rate_limit"})
    with monkeypatch.context() as unwritable:
        unwritable.setattr(shell_hooks, "atomic_json_write", lambda *a, **k: (_ for _ in ()).throw(OSError("ro")))
        shell_hooks.accept_for_launch(_cfg(command, {"failure_class": ["auth", "rate_limit"]}))
    for _ in range(2):
        shell_hooks.sync_from_config(lambda: narrow)
    manager = get_plugin_manager()
    manager.invoke_hook("on_session_end", failure_class="rate_limit")
    assert log.exists()
    shell_hooks._record_approval("on_session_end", command)
    shell_hooks.sync_from_config(lambda: narrow)
    shell_hooks.revoke(command)
    shell_hooks.sync_from_config(lambda: narrow)
    manager.invoke_hook("on_session_end", failure_class="rate_limit")
    assert len(log.read_text().splitlines()) == 1
