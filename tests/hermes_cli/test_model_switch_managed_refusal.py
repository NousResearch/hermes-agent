"""A managed llama.cpp planner refusal must survive the config-declared-model fallback.

``switch_model`` turns an ordinary validation reject into an accepted, persistable selection when
``_config_declares_model`` succeeds. That exception is for overridable catalog misses — not a
definitive managed planner refusal for a staged GGUF that cannot fit this machine.
"""

from __future__ import annotations

from contextlib import ExitStack
from unittest.mock import patch

from hermes_cli.model_switch import switch_model

_REFUSED_ID = "Big-33B-Q4_K_M"
_REFUSAL = "needs ~29.0 GiB at the 64K floor but only ~25.6 GiB are available"
_MANAGED_URL = "http://127.0.0.1:18434/v1"

# settings-only providers.llamacpp block (no base_url): declares the model for the catalog-miss
# fallback without rerouting validation onto the custom: endpoint branch.
_DECLARED = {"llamacpp": {"models": {_REFUSED_ID: {}, "Qwen3-4B-Q4_K_M": {}}}}


def _run_switch(*, validation=None):
    """Drive ``switch_model`` for a llamacpp pick; optionally stub validation, else use real path."""
    with ExitStack() as stack:
        for target, kwargs in (
            ("hermes_cli.model_switch.resolve_alias", {"return_value": None}),
            ("hermes_cli.model_switch.list_provider_models", {"return_value": []}),
            ("hermes_cli.models.detect_provider_for_model", {"return_value": None}),
            ("hermes_cli.model_switch.get_model_info", {"return_value": None}),
            ("hermes_cli.model_switch.get_model_capabilities", {"return_value": None}),
            (
                "hermes_cli.runtime_provider.resolve_runtime_provider",
                {
                    "return_value": {
                        "api_key": "managed-key",
                        "base_url": _MANAGED_URL,
                        "api_mode": "chat_completions",
                    }
                },
            ),
        ):
            stack.enter_context(patch(target, **kwargs))
        stack.enter_context(
            patch(
                "hermes_cli.model_switch.normalize_model_for_provider",
                side_effect=lambda model, provider: model,
            )
        )
        if validation is not None:
            stack.enter_context(
                patch(
                    "hermes_cli.models_validate.validate_requested_model",
                    return_value=validation,
                )
            )
        return switch_model(
            raw_input=_REFUSED_ID,
            current_provider="llamacpp",
            current_model="Qwen3-4B-Q4_K_M",
            current_base_url=_MANAGED_URL,
            current_api_key="managed-key",
            user_providers=_DECLARED,
            custom_providers=[],
        )


def test_config_declared_managed_refusal_is_not_overridden():
    """A refused model listed under ``providers.llamacpp.models`` must still fail the switch."""
    from hermes_cli.local_runtime.presets import PresetEntry

    decisions = {
        _REFUSED_ID: PresetEntry(
            model_id=_REFUSED_ID, window=0, spilled=False, refusal=_REFUSAL,
        )
    }
    with ExitStack() as stack:
        stack.enter_context(patch("hermes_cli.models.fetch_api_models", return_value=["other-model"]))
        stack.enter_context(
            patch(
                "hermes_cli.models.probe_api_models",
                return_value={
                    "models": ["other-model"],
                    "probed_url": f"{_MANAGED_URL}/models",
                    "resolved_base_url": _MANAGED_URL,
                    "suggested_base_url": None,
                    "used_fallback": False,
                },
            )
        )
        stack.enter_context(
            patch(
                "hermes_cli.local_runtime.bootstrap.staged_model_ids",
                return_value=["Qwen3-4B-Q4_K_M", _REFUSED_ID],
            )
        )
        stack.enter_context(
            patch("hermes_cli.local_runtime.presets.read_preset_decisions", return_value=decisions)
        )
        stack.enter_context(
            patch("hermes_cli.local_runtime.growth.is_managed_endpoint", return_value=True)
        )
        result = _run_switch()

    assert result.success is False
    assert "can't run on this machine" in (result.error_message or "")
    assert "25.6 GiB" in (result.error_message or "")


def test_overridable_catalog_miss_still_accepts_config_declared_model():
    """Ordinary rejects remain overridable when config declares the model (control case)."""
    validation = {
        "accepted": False,
        "persist": False,
        "recognized": False,
        "message": f"Model `{_REFUSED_ID}` was not found in this provider's model listing.",
    }
    result = _run_switch(validation=validation)
    assert result.success is True, result.error_message
    assert result.new_model == _REFUSED_ID
