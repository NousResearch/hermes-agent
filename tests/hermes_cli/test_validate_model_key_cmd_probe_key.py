"""A /model validation probe for a ``key_cmd`` provider signs with a minted token, never the token
source's repr: the repr 401s, so a reachable ``/models`` was reported as unreachable (#154004)."""

from agent.command_token_source import CommandTokenSource
from hermes_cli.models_validate import validate_requested_model

ENDPOINT = "https://gateway.example.test/v1"


def test_custom_probe_signs_with_a_minted_key_not_the_token_source(monkeypatch):
    seen = {}

    def _probe(api_key, base_url, *, request_headers=None, **_kw):
        seen.update(api_key=api_key, base_url=base_url)
        return {"models": ["selected-model"]}

    from hermes_cli import models as _m
    monkeypatch.setattr(_m, "probe_api_models", _probe)

    verdict = validate_requested_model(
        "selected-model", "custom",
        api_key=CommandTokenSource("printf fixture-token", "relay"),
        base_url=ENDPOINT,
    )

    assert seen["api_key"] == "fixture-token"
    assert isinstance(seen["api_key"], str)
    assert verdict["accepted"] is True


def test_a_literal_key_is_unchanged(monkeypatch):
    """The mint only applies to callables: a string key keeps reaching the probe verbatim."""
    seen = {}

    def _probe(api_key, base_url, *, request_headers=None, **_kw):
        seen.update(api_key=api_key)
        return {"models": ["selected-model"]}

    from hermes_cli import models as _m
    monkeypatch.setattr(_m, "probe_api_models", _probe)

    validate_requested_model("selected-model", "custom", api_key="sk-literal", base_url=ENDPOINT)
    assert seen["api_key"] == "sk-literal"


def test_a_failing_key_cmd_probes_keyless_rather_than_sending_a_repr(monkeypatch):
    """A mint that fails must degrade to an empty key (the endpoint then 401s honestly), never to the
    object's repr, which leaks the token source's type and address into the Authorization header."""
    seen = {}

    def _probe(api_key, base_url, *, request_headers=None, **_kw):
        seen.update(api_key=api_key)
        return {"models": None}

    from hermes_cli import models as _m
    monkeypatch.setattr(_m, "probe_api_models", _probe)

    validate_requested_model(
        "selected-model", "custom",
        api_key=CommandTokenSource("exit 1", "relay"),
        base_url=ENDPOINT,
    )

    assert seen["api_key"] == ""
    assert "CommandTokenSource" not in str(seen["api_key"])
