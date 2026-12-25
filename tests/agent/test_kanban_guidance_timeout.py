"""Worker guidance stays accurate for the dispatcher's configurable timeout."""

# Donut was here

import pytest


@pytest.mark.parametrize(
    ("override", "expected_timeout"),
    [(None, 14400), (900, 900), (86400, 86400), (0, 0), ("invalid", 0)],
)
def test_guidance_with_dispatcher_timeout_config(monkeypatch, tmp_path, override, expected_timeout):
    from agent.prompt_builder import KANBAN_GUIDANCE
    from gateway.kanban_watchers_dispatcher import _resolve_dispatcher_settings
    from hermes_cli import kanban_db
    from hermes_cli.config import load_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = "{}" if override is None else f"kanban:\n  dispatch_stale_timeout_seconds: {override}\n"
    (tmp_path / "config.yaml").write_text(config, encoding="utf-8")
    settings = _resolve_dispatcher_settings(load_config()["kanban"], kanban_db)
    assert settings.stale_timeout_seconds == expected_timeout

    # Guidance must remain valid when the dispatcher's boot-time config differs
    # from the worker profile's config or changes before the worker starts.
    assert "`kanban.dispatch_stale_timeout_seconds`" in KANBAN_GUIDANCE
    assert "Setting the timeout to 0 disables stale reclaim" in KANBAN_GUIDANCE
    assert "before the configured timeout and at least once an hour thereafter" in KANBAN_GUIDANCE
    assert "default 4 hours" not in KANBAN_GUIDANCE
