"""A ``model.context_length`` pin must not transmit across a default re-point.

The pin is entered once, for the model/route that is default at the time. Re-pointing the
block at a new provider (``config set model.provider``) or a new default model
(``config set model.default``) must drop it — the persisted ``/model`` switch already clears
it via ``should_clear_context_pin``; the direct ``config set`` path is where an orphaned pin
survived and silently overrode the new model's advertised window.
"""

from hermes_cli.config_route_guard import stale_route_notice
from hermes_cli.route_identity import drop_stale_model_route


def _subq_block(**overrides):
    block = {
        "default": "subq-savant-latest",
        "provider": "custom:api.subq.ai",
        "api_mode": "chat_completions",
        "context_length": 4_000_000,
    }
    block.update(overrides)
    return {"model": block}


def test_config_set_provider_drops_stale_pin_with_route():
    cfg = _subq_block()
    notice = stale_route_notice(cfg, "model.provider", "nous")
    assert "context_length" not in cfg["model"]
    assert "api_mode" not in cfg["model"]
    assert "model.context_length" in notice


def test_config_set_default_drops_pin_entered_for_old_default():
    cfg = _subq_block(provider="nous", base_url="https://inference-api.nousresearch.com/v1")
    notice = stale_route_notice(cfg, "model.default", "stealth/tinsel-alpha")
    assert "context_length" not in cfg["model"]
    assert "Cleared model.context_length" in notice
    assert "subq-savant-latest" in notice


def test_config_set_default_same_model_keeps_pin():
    cfg = _subq_block()
    assert stale_route_notice(cfg, "model.default", "subq-savant-latest") == ""
    assert cfg["model"]["context_length"] == 4_000_000


def test_config_set_default_without_pin_is_quiet():
    cfg = {"model": {"default": "subq-savant-latest", "provider": "nous"}}
    assert stale_route_notice(cfg, "model.default", "stealth/tinsel-alpha") == ""


def test_drop_stale_model_route_pops_pin_when_route_dropped():
    block = {"provider": "custom:api.subq.ai", "api_mode": "chat_completions",
             "context_length": 4_000_000}
    popped, unverified = drop_stale_model_route(block, "nous", {"model": block})
    assert unverified is False
    assert popped["context_length"] == 4_000_000
    assert "context_length" not in block


def test_drop_stale_model_route_keeps_pin_when_endpoint_is_the_new_providers():
    block = {"provider": "nous", "base_url": "https://inference-api.nousresearch.com/v1",
             "api_mode": "chat_completions", "context_length": 4_000_000}
    popped, unverified = drop_stale_model_route(block, "nous", {"model": block})
    assert (popped, unverified) == ({}, False)
    assert block["context_length"] == 4_000_000
