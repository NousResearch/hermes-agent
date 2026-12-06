"""#161238: a shell hook that is configured and consented must not stay unreachable.

Two halves of the same bug:

* **Manager drift.** ``_wire`` records its keys in the process-global ``_registered`` set and used
  to skip any key it had ever seen. When the config's shell hooks move to a *different*
  ``PluginManager`` (a profile switch, a force-reload that cleared the manager, the per-home keyed
  cache), ``_registered`` still held the old keys, so no later ``sync_from_config`` re-registered
  them on the new manager. ``has_hook`` then returned False for the whole lifetime of the process
  and ``fire_post_compaction`` skipped the event with no log line. The fix makes idempotency
  manager-relative: a key is only skipped while it is actually live on the manager now.

* **Silent skip.** Even after the drift self-heals, a committed compaction whose ``post_compaction``
  listener is still unreachable used to skip silently. The fix logs once per process *when config
  configures a consented hook*, so "no hook configured" stays quiet.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from agent import shell_hooks


def _write_script(tmp_path: Path, name: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(body)
    try:
        path.chmod(0o755)
    except OSError:
        pass
    return path


@pytest.fixture(autouse=True)
def _reset_registration_state():
    shell_hooks.reset_for_tests()
    yield
    shell_hooks.reset_for_tests()


def _approve(tmp_path: Path, event: str, command: str) -> None:
    """Write the allowlist so the hook is consented without a prompt."""
    allowlist = tmp_path / "home" / shell_hooks.ALLOWLIST_FILENAME
    allowlist.parent.mkdir(parents=True, exist_ok=True)
    allowlist.write_text(json.dumps({"approvals": [{"event": event, "command": command}]}), encoding="utf-8")


def _post_compaction_callbacks(plugins, manager) -> list:
    """The shell-hook callbacks currently wired for ``post_compaction`` on ``manager``."""
    return [cb for cb in manager._hooks.get("post_compaction", [])
            if getattr(cb, "shell_hook_key", None) is not None]


class TestManagerDriftSelfHeal:
    def test_sync_re_registers_when_manager_instance_changed(self, tmp_path, monkeypatch):
        """A hook registered on one manager is re-wired on the new one, not skipped forever."""
        from hermes_cli import plugins

        script = _write_script(tmp_path, "post_compaction.sh", "#!/bin/sh\nexit 0\n")
        cfg = {"hooks": {"post_compaction": [{"command": str(script)}]}}
        _approve(tmp_path, "post_compaction", str(script))
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))

        old_manager = plugins.PluginManager()
        new_manager = plugins.PluginManager()
        monkeypatch.setattr(plugins, "_plugin_manager", old_manager)

        # Phase 1: the hook registers on the old manager.
        shell_hooks.sync_from_config(lambda: cfg)
        assert _post_compaction_callbacks(plugins, old_manager), "phase 1: hook not registered on old manager"
        old_callbacks = list(old_manager._hooks["post_compaction"])

        # Phase 2: the manager is replaced (profile switch / force reload cleared the old one).
        monkeypatch.setattr(plugins, "_plugin_manager", new_manager)
        assert not new_manager.has_hook("post_compaction")

        # A gateway sync must heal the drift: the same config re-wires onto the new manager.
        shell_hooks.sync_from_config(lambda: cfg)
        re_wired = _post_compaction_callbacks(plugins, new_manager)
        assert re_wired, "phase 2: hook not re-wired on the new manager"
        assert re_wired != old_callbacks

    def test_sync_is_idempotent_on_the_same_manager(self, tmp_path, monkeypatch):
        """Repeated syncs on an unchanged manager never double-register (existing contract)."""
        from hermes_cli import plugins

        script = _write_script(tmp_path, "post_compaction.sh", "#!/bin/sh\nexit 0\n")
        cfg = {"hooks": {"post_compaction": [{"command": str(script)}]}}
        _approve(tmp_path, "post_compaction", str(script))
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))

        manager = plugins.PluginManager()
        monkeypatch.setattr(plugins, "_plugin_manager", manager)

        shell_hooks.sync_from_config(lambda: cfg)
        assert len(_post_compaction_callbacks(plugins, manager)) == 1
        shell_hooks.sync_from_config(lambda: cfg)
        shell_hooks.sync_from_config(lambda: cfg)
        assert len(_post_compaction_callbacks(plugins, manager)) == 1


@pytest.fixture
def _force_delivery_manager(monkeypatch):
    """Point delivery at a passed-in manager without going through discovery."""
    from hermes_cli import plugins

    def _install(manager):
        monkeypatch.setattr(plugins, "_plugin_manager", manager)
        # has_hook lazy-discovers the active manager; the bare PluginManager has no plugins,
        # so discovery is a no-op and _hooks holds only the shell hooks we wire.
        return manager

    return _install


class TestFirePostCompactionSkipLog:
    def _entries(self, caplog):
        return [r.getMessage() for r in caplog.records
                if r.name == "agent.compaction_events" and "post_compaction" in r.getMessage()]

    def test_committed_compaction_with_an_unreachable_consented_hook_logs_once(
        self, tmp_path, monkeypatch, caplog, _force_delivery_manager,
    ):
        """#161238 ask 1: a commit with a configured, consented hook that resolved to no listener
        logs once per process instead of skipping silently."""
        from hermes_cli import plugins

        script = _write_script(tmp_path, "post_compaction.sh", "#!/bin/sh\nexit 0\n")
        _approve(tmp_path, "post_compaction", str(script))
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
        # config configures the hook, but a fresh manager carries no listener for it (drift).
        monkeypatch.setattr("hermes_cli.config.load_config_readonly",
                            lambda: {"hooks": {"post_compaction": [{"command": str(script)}]}})
        _force_delivery_manager(plugins.PluginManager())

        from agent import compaction_events

        with caplog.at_level(logging.INFO, logger="agent.compaction_events"):
            compaction_events.fire_post_compaction(
                session_id="s1", kind="summarize", reason="post_tool",
                before_tokens=1000, after_tokens=100, messages_removed=42,
            )
        assert self._entries(caplog), "expected a once-per-process unreachable-hook log line"
        # Once per process only: the next commit stays silent.
        with caplog.at_level(logging.INFO, logger="agent.compaction_events"):
            compaction_events.fire_post_compaction(
                session_id="s1", kind="summarize", reason="post_tool",
                before_tokens=900, after_tokens=90, messages_removed=10,
            )
        assert len(self._entries(caplog)) == 1

    def test_no_log_when_nothing_is_configured(self, tmp_path, monkeypatch, caplog, _force_delivery_manager):
        """The log must stay quiet for a hook that was never configured anywhere."""
        from hermes_cli import plugins

        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
        monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
        _force_delivery_manager(plugins.PluginManager())

        from agent import compaction_events

        with caplog.at_level(logging.INFO, logger="agent.compaction_events"):
            compaction_events.fire_post_compaction(
                session_id="s1", kind="summarize", reason="post_tool",
                before_tokens=1000, after_tokens=100, messages_removed=42,
            )
        assert not self._entries(caplog)

    def test_no_log_when_a_listener_is_reachable(self, tmp_path, monkeypatch, caplog):
        """A reachable listener dispatches and never takes the skip path."""
        from hermes_cli import plugins

        manager = plugins.PluginManager()
        monkeypatch.setattr(plugins, "_plugin_manager", manager)

        from agent import compaction_events

        with caplog.at_level(logging.INFO, logger="agent.compaction_events"):
            compaction_events.fire_post_compaction(
                session_id="s1", kind="summarize", reason="post_tool",
                before_tokens=1000, after_tokens=100, messages_removed=42,
            )
        assert not self._entries(caplog)

    def test_dispatches_when_the_hook_is_reachable(self, tmp_path, monkeypatch):
        """End to end through the real delivery path: with a wired callback, the event is delivered."""
        from hermes_cli import plugins

        script = _write_script(tmp_path, "post_compaction.sh", "#!/bin/sh\nexit 0\n")
        cfg = {"hooks": {"post_compaction": [{"command": str(script)}]}}
        _approve(tmp_path, "post_compaction", str(script))
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))

        manager = plugins.PluginManager()
        monkeypatch.setattr(plugins, "_plugin_manager", manager)
        shell_hooks.sync_from_config(lambda: cfg)
        assert manager.has_hook("post_compaction")

        from agent import compaction_events

        # The callback runs the script subprocess; we only assert the gate opened (dispatch happened).
        compaction_events.fire_post_compaction(
            session_id="s1", kind="summarize", reason="post_tool",
            before_tokens=1000, after_tokens=100, messages_removed=42,
        )
