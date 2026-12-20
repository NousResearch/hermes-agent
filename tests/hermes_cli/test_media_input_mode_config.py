"""``agent.audio_input_mode`` / ``agent.video_input_mode`` loaded from a real config.yaml."""

from types import SimpleNamespace

import pytest

import hermes_yaml as yaml

CAPABLE, PLAIN = "gpt-6.3-astra", "plain-model"


@pytest.mark.parametrize(("kind", "mode", "model", "api_mode", "expected"), [
    ("audio", "auto", CAPABLE, "codex_responses", "native"),       # auto: the catalog says the model hears
    ("audio", "auto", PLAIN, "codex_responses", "text"),           # auto: it does not
    ("audio", None, CAPABLE, "chat_completions", "native"),        # unset key = the shipped default, auto
    ("audio", "native", PLAIN, "chat_completions", "native"),      # explicit native skips the catalog
    ("audio", "text", CAPABLE, "codex_responses", "text"),
    ("audio", "native", CAPABLE, "anthropic_messages", "text"),    # a wire with no audio part
    ("video", "auto", CAPABLE, "codex_responses", "native"),       # video follows the image (vision) gate
    ("video", "auto", PLAIN, "codex_responses", "text"),
    ("video", "native", PLAIN, "chat_completions", "native"),
    ("video", "text", CAPABLE, "codex_responses", "text"),
    ("video", "native", CAPABLE, "codex_app_server", "text"),      # the app-server owns its own input
])
def test_media_input_modes_load_from_config_yaml(tmp_path, monkeypatch, kind, mode, model, api_mode, expected):
    from agent.media_input import decide_media_input_mode
    from hermes_cli.config import load_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent_cfg = {} if mode is None else {f"{kind}_input_mode": mode}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"agent": agent_cfg}), encoding="utf-8")
    monkeypatch.setattr("agent.models_dev.get_model_info", lambda provider, name: SimpleNamespace(
        supports_audio_input=lambda: name == CAPABLE, supports_vision=lambda: name == CAPABLE))
    monkeypatch.setattr("agent.image_routing._lookup_supports_vision", lambda provider, name, cfg, **kw: name == CAPABLE)

    cfg = load_config()
    assert cfg["agent"][f"{kind}_input_mode"] == (mode or "auto")
    assert decide_media_input_mode(kind, "openai-codex", model, cfg, api_mode=api_mode) == expected
