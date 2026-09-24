"""CLI routing and lifecycle tests for /session-topic."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from hermes_cli.cli_commands_mixin import CLICommandsMixin
from hermes_cli.commands import resolve_command


class _TestCLI(CLICommandsMixin):
    def __init__(self, db, agent=None):
        self._session_db = db
        self.session_id = "session"
        self.agent = agent or SimpleNamespace(
            _ensure_db_session=lambda: None,
            _session_init_model_config={},
            _topic_segmentation_enabled=False,
            _active_topic_id=None,
            context_compressor=SimpleNamespace(),
        )


def _cli(db, agent=None) -> _TestCLI:
    return _TestCLI(db, agent)


def _store(tmp_path: Path):
    import persistence_assembly
    from tests.fixtures.storage_seed import seed_session

    store = persistence_assembly.open_persistence(
        persistence_assembly.profile_scope(home=tmp_path), eager=True)
    seed_session(store, "session", "cli")
    return store


def _writer_agent(store) -> SimpleNamespace:
    """The agent shape the TUI surface holds: a real writer persistence handle."""
    return SimpleNamespace(
        _ensure_db_session=lambda: None,
        _session_init_model_config={},
        _topic_segmentation_enabled=False,
        _active_topic_id=None,
        context_compressor=SimpleNamespace(),
        persistence=store,
        _session_db=store,
    )


def test_registry_keeps_telegram_topic_and_adds_cli_only_session_topic():
    telegram = resolve_command("topic")
    session_topic = resolve_command("session-topic")

    assert telegram is not None and telegram.gateway_only is True
    assert session_topic is not None and session_topic.cli_only is True
    assert resolve_command("session-topics") is session_topic


def test_cli_new_switch_off_persist_override_without_renaming(tmp_path, capsys):
    store = _store(tmp_path)
    try:
        store.sessions.set_title("session", "User title")
        git = store.messages.ensure_topic("session", "git")
        cli = _cli(store, _writer_agent(store))

        cli._handle_session_topic_command("/session-topic new cooking")
        cooking = store.messages.get_active_topic("session")
        assert cooking is not None and cooking["title"] == "cooking"
        assert cli.agent._topic_segmentation_enabled is True
        assert cli.agent.context_compressor._active_topic_id == cooking["id"]

        cli._handle_session_topic_command(f"/session-topic switch {git['id']}")
        active = store.messages.get_active_topic("session")
        assert active is not None and active["id"] == git["id"]

        cli._handle_session_topic_command("/session-topic off")
        assert cli.agent._topic_segmentation_enabled is False
        assert cli.agent._active_topic_id is None
        assert store.sessions.get_model_config_value(
            "session", "topic_segmentation_enabled"
        ) is False
        assert store.sessions.get_title("session") == "User title"
        assert "Session topic segmentation disabled" in capsys.readouterr().out
    finally:
        store.close()


def test_cli_invalid_switch_preserves_active_topic(tmp_path, capsys):
    store = _store(tmp_path)
    try:
        topic = store.messages.ensure_topic("session", "git")
        cli = _cli(store, _writer_agent(store))

        cli._handle_session_topic_command("/session-topic switch 999999")

        active = store.messages.get_active_topic("session")
        assert active is not None and active["id"] == topic["id"]
        assert "does not belong" in capsys.readouterr().out
    finally:
        store.close()
