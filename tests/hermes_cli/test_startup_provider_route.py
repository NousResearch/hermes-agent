"""Startup pricing must use the selected endpoint, not the default one (#176858)."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_cli.main import _confirm_startup_expensive_model_override as check
from hermes_cli.model_selection_guards import selection_warnings

_NOUS = "https://inference-api.nousresearch.com/v1"
_LOCAL = "http://127.0.0.1:8000/v1"


@pytest.mark.parametrize("default_url, providers", [
    (_NOUS, {"providers": {"omlx": {"base_url": _LOCAL}}}),
    ("", {"providers": {"omlx": {"base_url": _LOCAL}}}),
    (_NOUS, {"custom_providers": [{"name": "omlx", "base_url": _LOCAL}]}),
])
def test_provider_override_uses_the_selected_route(default_url, providers):
    config = {"model": {"provider": "nous", "base_url": default_url, "api_key": "default-only"}, **providers}
    with (
        patch("hermes_cli.config.load_config", return_value=config),
        patch("hermes_cli.model_selection_guards.selection_warnings", wraps=selection_warnings) as guard,
        patch("agent.models_dev.get_model_info", return_value=None),
        patch("agent.usage_pricing.fetch_endpoint_model_metadata", return_value={}) as lookup,
    ):
        check(SimpleNamespace(model="local-test-only", provider="omlx"))
    guard.assert_called_once_with("local-test-only", provider="omlx", base_url=_LOCAL, api_key="")
    assert _NOUS not in [call.args[0] for call in lookup.call_args_list]


@pytest.mark.parametrize("overrides, expected_url, expected_key", [
    ({}, _NOUS, "default-only"),
    ({"provider": "Nous"}, _NOUS, "default-only"),
    ({"base_url": _LOCAL}, _LOCAL, ""),
    ({"provider": "nous", "base_url": _LOCAL, "api_key": "explicit"}, _LOCAL, "explicit"),
])
def test_model_override_keeps_credentials_scoped_to_the_endpoint(overrides, expected_url, expected_key):
    config = {"model": {"provider": "nous", "base_url": _NOUS, "api_key": "default-only"}}
    with (
        patch("hermes_cli.config.load_config", return_value=config),
        patch("agent.models_dev.get_model_info", return_value=None),
        patch("agent.usage_pricing.fetch_endpoint_model_metadata", return_value={}) as lookup,
    ):
        check(SimpleNamespace(model="some-other-model", **overrides))
    lookup.assert_called_once_with(expected_url, api_key=expected_key)
