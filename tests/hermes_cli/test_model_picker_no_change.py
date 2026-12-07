"""Provider setup that saves no choice must leave endpoint credentials untouched."""
import pytest

@pytest.mark.parametrize("selected", ["gemini-acp", "manual-process"])
def test_manual_setup_does_not_clear_existing_endpoint(monkeypatch, selected):
    from hermes_cli import main
    from hermes_cli import config
    monkeypatch.setattr(config, "load_config", lambda: {"model": {"provider": "custom", "default": "kept"}})
    monkeypatch.setattr(main, "_named_custom_provider_map", lambda _: {})
    monkeypatch.setattr(main, "_resolve_active_provider", lambda *a: "custom")
    monkeypatch.setattr(main, "_pick_provider", lambda *a: selected)
    monkeypatch.setattr(main, "_profile_model_setup_flow", lambda _: lambda *a: None)
    monkeypatch.setattr(main, "_offer_reasoning_after_pick", lambda *a: None)
    cleared = []
    monkeypatch.setattr(main, "_clear_stale_openai_base_url", lambda: cleared.append(True))
    main.select_provider_and_model()
    assert cleared == []


def test_saved_pick_still_clears_stale_endpoint(monkeypatch):
    from hermes_cli import main
    from hermes_cli import config
    saves = [0]
    monkeypatch.setattr(config, "load_config", lambda: {"model": {"provider": "custom", "default": "kept"}})
    monkeypatch.setattr(main, "_named_custom_provider_map", lambda _: {})
    monkeypatch.setattr(main, "_resolve_active_provider", lambda *a: "custom")
    monkeypatch.setattr(main, "_pick_provider", lambda *a: "gemini-acp")
    monkeypatch.setattr(main, "_model_choice_save_count", lambda: saves[0])
    monkeypatch.setattr(main, "_profile_model_setup_flow", lambda _: lambda *a: saves.__setitem__(0, saves[0] + 1))
    monkeypatch.setattr(main, "_offer_reasoning_after_pick", lambda *a: None)
    cleared = []
    monkeypatch.setattr(main, "_clear_stale_openai_base_url", lambda: cleared.append(True))
    main.select_provider_and_model()
    assert cleared == [True]
