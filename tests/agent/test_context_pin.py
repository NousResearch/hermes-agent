"""``model.context_length`` is a visible pin: one warning when it disagrees with the advertised
window, and a ``(pinned)`` label wherever the window is rendered (#66168)."""
import logging

from agent.compaction import context_accounting as context_pin
from agent.compaction.context_accounting import context_pin_suffix, is_context_pinned, warn_once_on_pin_disagreement


def test_pin_disagreement_warns_once_and_keeps_pin(monkeypatch, caplog):
    monkeypatch.setattr(context_pin, "_warned_pins", set())
    monkeypatch.setattr(context_pin, "advertised_context_length", lambda model, base_url="", provider="": 200_000)
    with caplog.at_level(logging.WARNING, logger="agent.compaction.context_accounting"):
        assert warn_once_on_pin_disagreement("claude-sonnet-4", "", 999_000) is True
        # Second session start in the same process: silent.
        assert warn_once_on_pin_disagreement("claude-sonnet-4", "", 999_000) is False
        # Control: a pin that matches the advertised window is not a disagreement.
        assert warn_once_on_pin_disagreement("claude-sonnet-4", "", 200_000) is False
    warnings = [r for r in caplog.records if r.name == "agent.compaction.context_accounting" and r.levelno >= logging.WARNING]
    assert len(warnings) == 1


def test_advertised_context_length_ignores_stale_low_gemini_cache_row(tmp_path, monkeypatch):
    import hermes_yaml as yaml
    from agent import model_metadata as mm
    from agent.compaction import context_accounting as context_pin

    proxy = "https://gemini-proxy.example/v1"
    cache_file = tmp_path / "context_length_cache.yaml"
    monkeypatch.setattr(mm, "_get_context_cache_path", lambda: cache_file)
    monkeypatch.setattr(mm, "_load_model_metadata_disk_cache", dict)
    model = "gemini-3.5-flash"
    key = mm._context_cache_key(model, proxy)
    cache_file.write_text(yaml.safe_dump({"context_lengths": {key: 131_072}}))
    assert context_pin.advertised_context_length(model, proxy, "google") == mm.DEFAULT_CONTEXT_LENGTHS["gemini"]

    native = "https://generativelanguage.googleapis.com/v1beta/openai"
    native_key = mm._context_cache_key(model, native)
    cache_file.write_text(yaml.safe_dump({"context_lengths": {native_key: 131_072}}))
    assert context_pin.advertised_context_length(model, native) == mm.DEFAULT_CONTEXT_LENGTHS["gemini"]


def test_advertised_context_length_keeps_provider_confirmed_smaller_window(tmp_path, monkeypatch):
    from agent import model_metadata as mm
    from agent.compaction import context_accounting as context_pin

    proxy = "https://gemini-proxy.example/v1"
    cache_file = tmp_path / "context_length_cache.yaml"
    monkeypatch.setattr(mm, "_get_context_cache_path", lambda: cache_file)
    monkeypatch.setattr(mm, "_load_model_metadata_disk_cache", dict)
    mm.save_provider_context_length("gemini-3.5-flash", proxy, 131_072, provider="google")
    assert context_pin.advertised_context_length("gemini-3.5-flash", proxy, "google") == 131_072


def test_pinned_label_only_when_shown_value_is_the_pin():
    assert is_context_pinned(999_000, 999_000) is True
    assert context_pin_suffix(999_000, 999_000) == " (pinned)"
    # Route changed / pin dropped, unpinned, or non-int pins never label.
    assert context_pin_suffix(200_000, 999_000) == ""
    assert context_pin_suffix(200_000, None) == ""
    assert context_pin_suffix(1, True) == ""
