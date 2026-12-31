"""Worker guidance stays accurate for the dispatcher's configurable timeout."""

import pytest


@pytest.mark.parametrize(
    ("override", "expected_timeout"),
    [(None, 14400), (900, 900), (86400, 86400), (0, 0), ("invalid", 0)],
)
def test_guidance_with_dispatcher_timeout_config(monkeypatch, tmp_path, override, expected_timeout):
    from gateway.kanban_watchers_dispatcher import _resolve_dispatcher_settings
    from hermes_cli import kanban_db
    from hermes_cli.config import load_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = "{}" if override is None else f"kanban:\n  dispatch_stale_timeout_seconds: {override}\n"
    (tmp_path / "config.yaml").write_text(config, encoding="utf-8")
    settings = _resolve_dispatcher_settings(load_config()["kanban"], kanban_db)
    assert settings.stale_timeout_seconds == expected_timeout


def test_worker_guidance_describes_timeout_and_heartbeat_policy():
    import re

    from agent.prompt_builder import KANBAN_GUIDANCE
    from hermes_cli.kanban_db_dispatch import _STALE_HEARTBEAT_GAP_SECONDS

    guidance = KANBAN_GUIDANCE.lower()
    assert "kanban.dispatch_stale_timeout_seconds" in guidance
    assert not re.search(r"\b(?:default\s+)?4\s*hours?\b", guidance)
    assert re.search(r"\b0\b[^.\n]*\bdisables?\b[^.\n]*\bstale\b", guidance)
    assert "kanban_heartbeat" in guidance
    assert re.search(r"\b(?:before|within)\b[^.\n]*\btimeout\b", guidance)
    assert _STALE_HEARTBEAT_GAP_SECONDS == 3600
    assert re.search(r"\b(?:hour|hourly|60\s*minutes?)\b", guidance)
