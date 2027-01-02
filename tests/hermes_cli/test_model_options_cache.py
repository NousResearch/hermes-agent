"""``model.options`` reuses a warm picker payload until the profile inputs change."""

from __future__ import annotations

from hermes_cli import inventory
from hermes_cli.inventory import ConfigContext


def _ctx() -> ConfigContext:
    return ConfigContext(
        current_provider="opencode-go",
        current_model="deepseek-v4.1-flash",
        current_base_url="",
        user_providers={},
        custom_providers=[],
    )


def _payload(model: str = "one") -> dict:
    return {"providers": [{"slug": "opencode-go", "models": [model]}], "model": model, "provider": "opencode-go"}


def _patch_build(monkeypatch, tmp_path, results):
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(inventory, "load_picker_context", _ctx)
    monkeypatch.setattr(inventory, "_apply_limits", lambda rows: None)
    monkeypatch.setattr(inventory, "_apply_usage", lambda rows, context=None: None)
    monkeypatch.setattr(inventory, "_prewarm_pricing_async", lambda *args, **kwargs: None)

    def fake_build(ctx, **kwargs):
        results.append((ctx, kwargs))
        return _payload(str(len(results)))

    monkeypatch.setattr(inventory, "build_models_payload", fake_build)


def test_repeat_open_returns_independent_cached_payload(monkeypatch, tmp_path):
    calls: list = []
    _patch_build(monkeypatch, tmp_path, calls)

    first = inventory.build_model_options_payload(_ctx())
    second = inventory.build_model_options_payload(_ctx())
    assert len(calls) == 1
    assert first == second
    assert first is not second
    first["providers"].clear()
    assert inventory.build_model_options_payload(_ctx())["providers"]


def test_refresh_bypasses_cache_and_refreshes_the_entry(monkeypatch, tmp_path):
    calls: list = []
    _patch_build(monkeypatch, tmp_path, calls)

    inventory.build_model_options_payload(_ctx())
    inventory.build_model_options_payload(_ctx())
    refreshed = inventory.build_model_options_payload(_ctx(), refresh=True)
    cached_after = inventory.build_model_options_payload(_ctx())

    assert len(calls) == 2
    assert calls[1][1]["refresh"] is True
    assert cached_after == refreshed


def test_config_write_invalidates_cached_payload(monkeypatch, tmp_path):
    calls: list = []
    _patch_build(monkeypatch, tmp_path, calls)
    config = tmp_path / "config.yaml"
    config.write_text("model:\n  provider: opencode-go\n", encoding="utf-8")

    inventory.build_model_options_payload(_ctx())
    assert len(calls) == 1
    config.write_text("model:\n  provider: opencode-go\n  default: another-model\n", encoding="utf-8")
    inventory.build_model_options_payload(_ctx())
    assert len(calls) == 2


def test_warm_model_options_cache_primes_default_and_explicit(monkeypatch, tmp_path):
    seen: list = []
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(inventory, "load_picker_context", _ctx)

    def fake_build(ctx, **kwargs):
        seen.append(kwargs)
        return _payload()

    monkeypatch.setattr(inventory, "build_model_options_payload", fake_build)
    inventory.warm_model_options_cache()
    assert seen == [{}, {"explicit_only": True}]
