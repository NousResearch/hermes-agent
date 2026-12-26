"""Startup --provider must not price the default model's endpoint (#176858)."""
from types import SimpleNamespace
from unittest.mock import patch

from hermes_cli.main import _confirm_startup_expensive_model_override as check

_NOUS = "https://inference-api.nousresearch.com/v1"
_LOCAL = "http://127.0.0.1:8000/v1"


def _urls(config, args) -> list[str]:
    with (
        patch("hermes_cli.config.load_config", return_value=config),
        patch("agent.models_dev.get_model_info", return_value=None),
        patch("agent.usage_pricing.fetch_endpoint_model_metadata", return_value={}) as lookup,
    ):
        check(args)
    return [call.args[0] for call in lookup.call_args_list]


def test_provider_override_does_not_query_the_default_pricing_endpoint():
    args = SimpleNamespace(provider="omlx", model="local-test-only")
    for default_url in (_NOUS, ""):
        urls = _urls(
            {
                "model": {"provider": "nous", "base_url": default_url},
                "providers": {"omlx": {"base_url": _LOCAL}},
            },
            args,
        )
        assert _NOUS not in urls


def test_model_override_on_the_same_provider_keeps_the_configured_endpoint():
    urls = _urls(
        {"model": {"provider": "nous", "base_url": _NOUS, "default": "old-model"}},
        SimpleNamespace(provider="", model="some-other-model"),
    )
    assert urls == [_NOUS]
