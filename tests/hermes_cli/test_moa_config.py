import pytest

from agent.errors import MoAPresetNotFoundError
from hermes_cli.moa_config import (
    DEFAULT_MOA_AGGREGATOR,
    DEFAULT_MOA_PRESET_NAME,
    DEFAULT_MOA_REFERENCE_MODELS,
    exact_moa_preset_name,
    normalize_moa_config,
    resolve_moa_preset,
)


def test_moa_slot_picker_excludes_unconfigured_providers(monkeypatch):
    from hermes_cli import moa_cmd

    captured = {}
    monkeypatch.setattr(moa_cmd, "load_picker_context", lambda: object())

    def fake_build(_context, **kwargs):
        captured.update(kwargs)
        return {
            "providers": [
                {"slug": "moa", "models": ["default"]},
                {"slug": "opencode-go", "models": ["deepseek-v4-pro"]},
            ]
        }

    monkeypatch.setattr(moa_cmd, "build_models_payload", fake_build)

    assert [row["slug"] for row in moa_cmd._model_options()] == ["opencode-go"]
    assert captured["include_unconfigured"] is False


def _enabled_refs(refs):
    return [{**slot, "enabled": True} for slot in refs]


@pytest.mark.parametrize("value", [[], {}])
def test_empty_collections_do_not_enable_moa_or_an_advisor(value):
    slot = {"provider": "local", "model": "one", "enabled": value}
    preset = {"enabled": value, "reference_models": [slot]}
    config = {"presets": {"local": preset}}
    assert exact_moa_preset_name(config, "local") is None
    assert resolve_moa_preset(config, "local")["reference_models"][0]["enabled"] is False


def test_normalize_moa_config_uses_default_named_preset():
    cfg = normalize_moa_config({})

    assert cfg["default_preset"] == DEFAULT_MOA_PRESET_NAME
    assert list(cfg["presets"]) == [DEFAULT_MOA_PRESET_NAME]
    assert cfg["reference_models"] == _enabled_refs(DEFAULT_MOA_REFERENCE_MODELS)
    assert cfg["aggregator"] == DEFAULT_MOA_AGGREGATOR








def test_exact_preset_matching_skips_disabled_presets():
    """A disabled preset must not match the implicit bare-name switch path.

    Regression for #55187: with ``enabled: false`` presets, a plain model
    switch whose name collides with a preset key (e.g. ``default``) silently
    pivoted the session onto the MoA virtual provider. The per-preset
    ``enabled`` opt-out must gate this implicit match.
    """
    config = {
        "presets": {
            "default": {"enabled": False},
            "klo": {"enabled": False},
        },
    }
    assert exact_moa_preset_name(config, "default") is None
    assert exact_moa_preset_name(config, "klo") is None






def test_resolve_missing_moa_preset_has_actionable_error():
    cfg = {
        "default_preset": "日常对话-高峰",
        "presets": {"日常对话-高峰": {}, "日常对话-非高峰": {}},
    }

    with pytest.raises(MoAPresetNotFoundError) as exc_info:
        resolve_moa_preset(cfg, "日常对话-高峰期")

    message = str(exc_info.value)
    assert "日常对话-高峰期" in message
    assert "日常对话-高峰" in message
    assert "日常对话-非高峰" in message


def test_missing_moa_preset_is_non_retryable():
    from agent.error_classifier import FailoverReason, classify_api_error

    result = classify_api_error(
        MoAPresetNotFoundError("MoA preset 'old' was not found"),
        provider="moa",
        model="old",
    )

    assert result.reason == FailoverReason.model_not_found
    assert result.retryable is False
    assert result.should_fallback is False








def _preset(**extra):
    base = {
        "reference_models": [{"provider": "openrouter", "model": "anthropic/claude-opus-4.8"}],
        "aggregator": {"provider": "openrouter", "model": "anthropic/claude-opus-4.8"},
    }
    base.update(extra)
    return {"default_preset": "p", "presets": {"p": base}}






# ── validate_moa_payload (write-boundary validation, #64156) ─────────────────
#
# normalize_moa_config is deliberately tolerant at READ time (hand-edited
# configs degrade to defaults). validate_moa_payload is the strict WRITE-time
# counterpart: it must flag exactly the payloads normalize would silently
# repair, so API save paths reject them instead of corrupting user config.


def _valid_preset_payload():
    return {
        "reference_models": [{"provider": "openrouter", "model": "deepseek/deepseek-v4-pro"}],
        "aggregator": {"provider": "openrouter", "model": "anthropic/claude-opus-4.8"},
    }




def test_validate_moa_payload_agrees_with_clean_slot():
    """Contract: a payload validate accepts must survive normalize UNCHANGED in
    its slots — validate and _clean_slot can never disagree (else a payload
    could pass validation and still be swapped for defaults)."""
    from hermes_cli.moa_config import validate_moa_payload

    payload = {"presets": {"p": _valid_preset_payload()}}
    assert validate_moa_payload(payload) == []

    cfg = normalize_moa_config(payload)
    # Slots survive with only the canonical enabled=True default added — no
    # provider/model swap, no defaults substitution.
    assert cfg["presets"]["p"]["reference_models"] == _enabled_refs(payload["presets"]["p"]["reference_models"])
    assert cfg["presets"]["p"]["aggregator"] == payload["presets"]["p"]["aggregator"]


def test_config_key_aggregator_fields_are_the_slot_fields_clean_slot_keeps():
    """``config set`` recognizes exactly the aggregator fields the normalizer keeps (no drift)."""
    from hermes_cli.moa_config import _AGGREGATOR_SLOT_FIELDS, _clean_slot

    slot = {"provider": "p", "model": "m", "reasoning_effort": "high", "extra": "dropped"}
    assert set(_clean_slot(slot)) == _AGGREGATOR_SLOT_FIELDS


def test_print_config_marks_aggregator_as_billed_and_warns_on_provider_mismatch(capsys):
    """#112359: the aggregator is the acting model billed for the run; when it sits on a
    different provider than the main model, ``hermes moa list``/``configure`` say so."""
    from hermes_cli import moa_cmd

    moa_cmd._print_config({"model": {"provider": "openai-codex"}})

    out = capsys.readouterr().out
    # Default preset's aggregator is on openrouter → the notice names both providers.
    notice = next(line for line in out.splitlines() if "Aggregator is on" in line)
    assert "openrouter" in notice and "openai-codex" in notice


@pytest.mark.parametrize("cfg", [{"model": {"provider": "openrouter"}}, {}])
def test_billing_notice_silent_when_providers_match_or_main_unknown(cfg, capsys):
    from hermes_cli import moa_cmd

    moa_cmd._print_config(cfg)

    out = capsys.readouterr().out
    assert "Aggregator is on" not in out


def test_print_config_names_the_hand_edited_slots_it_dropped(capsys):
    """#175315: the list showed the substituted defaults as if they were what config.yaml says."""
    from hermes_cli import moa_cmd

    good = {"provider": "openrouter", "model": "test/actor"}
    moa_cmd._print_config({"moa": {"presets": {
        "unset": {}, "complete": {"reference_models": [good], "aggregator": good},
        "partial": {"reference_models": [good, {"model": "test/lost"}], "aggregator": {"provider": "moa", "model": "x"}},
        "refs": {"reference_models": [{"model": "test/lost"}], "aggregator": good}}}})

    dropped = [line for line in capsys.readouterr().out.splitlines() if "ignores" in line]
    assert len(dropped) == 3
    assert "'partial'" in dropped[0] and "aggregator" in dropped[0] and "recursive MoA" in dropped[0]
    assert "'partial'" in dropped[1] and "reference model 2" in dropped[1] and "runs without it" in dropped[1]
    assert "'refs'" in dropped[2] and "uses the default reference models" in dropped[2]
    assert all(slot["model"] in dropped[2] for slot in DEFAULT_MOA_REFERENCE_MODELS)


@pytest.mark.parametrize("name, field, value", [
    *(("default", "aggregator", value) for value in ({}, [], "")),
    *(("default", "reference_models", value) for value in ("not json", 5, {})),
    (" review ", "aggregator", {"model": "test/judge"})])
def test_print_config_warns_about_every_malformed_value_the_runtime_replaces(name, field, value, capsys):
    from hermes_cli import moa_cmd

    good = {"provider": "openrouter", "model": "test/actor"}
    raw = {"presets": {name: {"reference_models": [good], "aggregator": good, field: value}}}
    assert resolve_moa_preset(raw)[field] == resolve_moa_preset({})[field]

    moa_cmd._print_config({"moa": raw})
    dropped = [line for line in capsys.readouterr().out.splitlines() if "ignores" in line]
    assert len(dropped) == 1 and f"'{name.strip()}'" in dropped[0]


@pytest.mark.parametrize("unset", [{}, {"aggregator": None, "reference_models": None}, {"reference_models": []}])
def test_print_config_does_not_warn_about_slots_nobody_configured(unset, capsys):
    from hermes_cli import moa_cmd

    moa_cmd._print_config({"moa": {"presets": {"default": unset}}})
    assert "ignores" not in capsys.readouterr().out


# ── Per-slot max_tokens ────────────────────────────────────────────────────






# --- fanout cadence normalization (every_n) ---








# --- privacy_filter normalization ---






