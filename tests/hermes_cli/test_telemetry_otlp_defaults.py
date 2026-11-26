"""``telemetry.otlp`` (BYO OTel trace export) defaults and its Remote Config schema."""

from __future__ import annotations

from hermes_cli.config_defaults import DEFAULT_CONFIG


def test_telemetry_otlp_defaults_are_off_and_content_fenced():
    assert DEFAULT_CONFIG["telemetry"]["otlp"] == {
        "enabled": False,
        "endpoint": "",
        "headers_env": {},
        "content_mode": "fenced_metadata",
        "include_shared_metrics_marks": False,
        "resource_attributes": {},
    }


def test_shared_metrics_send_is_untouched_and_off():
    # BYO OTel export is a separate plane: it must never switch anonymous shared metrics on.
    shared = DEFAULT_CONFIG["telemetry"]["shared_metrics"]
    assert shared["send"] is False and shared["enabled"] is False


def test_monitoring_export_otlp_is_unchanged():
    assert DEFAULT_CONFIG["monitoring"]["export"]["otlp"] == {"enabled": False, "endpoint": "", "headers_env": {}}


def test_session_segments_defaults_are_declared_and_off():
    # Portal's Remote Config catalog sets these two keys; its drift check needs them in DEFAULT_CONFIG.
    assert DEFAULT_CONFIG["gateway"]["telemetry"] == {"session_segments": {"on_compaction": False, "max_turns": 0}}


def test_session_segments_unconfigured_never_rotate(tmp_path, monkeypatch):
    from agent import relay_runtime

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("model: test/model\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    relay_runtime._reset_segments_config_for_tests()
    try:
        assert relay_runtime._segments_config() == {"on_compaction": False, "max_turns": 0}
        (home / "config.yaml").write_text(
            "gateway:\n  telemetry:\n    session_segments:\n      on_compaction: true\n      max_turns: 7\n", encoding="utf-8")
        relay_runtime._reset_segments_config_for_tests()
        assert relay_runtime._segments_config() == {"on_compaction": True, "max_turns": 7}
    finally:
        relay_runtime._reset_segments_config_for_tests()


def test_session_segments_schema_leaves():
    from hermes_cli.web_server_config import CONFIG_SCHEMA

    assert CONFIG_SCHEMA["gateway.telemetry.session_segments.on_compaction"]["type"] == "boolean"
    assert CONFIG_SCHEMA["gateway.telemetry.session_segments.max_turns"]["type"] == "number"


def test_content_mode_is_a_select_with_both_modes():
    from hermes_cli.web_server_config import CONFIG_SCHEMA, _SCHEMA_OVERRIDES

    override = _SCHEMA_OVERRIDES["telemetry.otlp.content_mode"]
    assert override["type"] == "select"
    assert override["options"] == ["fenced_metadata", "full_traces"]
    entry = CONFIG_SCHEMA["telemetry.otlp.content_mode"]
    assert entry["type"] == "select" and entry["options"] == ["fenced_metadata", "full_traces"]


def test_schema_exposes_every_scalar_otlp_leaf():
    # Empty-dict defaults (headers_env, resource_attributes) have no flat leaf, exactly like
    # monitoring.export.otlp.headers_env: the schema walk only emits scalar leaves.
    from hermes_cli.web_server_config import CONFIG_SCHEMA

    assert CONFIG_SCHEMA["telemetry.otlp.enabled"]["type"] == "boolean"
    assert CONFIG_SCHEMA["telemetry.otlp.endpoint"]["type"] == "string"
    assert CONFIG_SCHEMA["telemetry.otlp.include_shared_metrics_marks"]["type"] == "boolean"
    assert "telemetry.otlp.headers_env" not in CONFIG_SCHEMA
    assert "monitoring.export.otlp.headers_env" not in CONFIG_SCHEMA
