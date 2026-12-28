"""Behaviour contract for the custom-endpoint ``context_length`` write path.

The Desktop panel's "Context" field stores an optional ``context_length``
override on a custom provider (blank = auto-detect). Saving a cleared field
must REMOVE the stored pin at both levels (entry and ``models.<id>``); a body
that omits the key is a partial update and leaves the override alone.
"""

from types import SimpleNamespace

import pytest

from agent.compaction.context_accounting import configured_context_length_for_runtime
from hermes_cli.web_models import CustomEndpointUpdate
from hermes_cli.web_routers.config_env import _write_custom_endpoint

_BASE_URL = "http://192.168.1.69:11434/v1"
_MODEL = "qwen3:8b"


def _cfg_with_pin() -> dict:
    return {
        "providers": {
            "nasty": {
                "name": "NASty",
                "base_url": _BASE_URL,
                "model": _MODEL,
                "context_length": 1,
                "models": {_MODEL: {"context_length": 1}},
            }
        }
    }


def _body(**overrides) -> CustomEndpointUpdate:
    payload = {"id": "nasty", "name": "NASty", "base_url": _BASE_URL, "model": _MODEL}
    payload.update(overrides)
    return CustomEndpointUpdate(**payload)


@pytest.mark.parametrize("cleared", [0, None])
def test_a_present_blank_context_length_clears_the_stored_pin(cleared):
    cfg = _cfg_with_pin()

    _write_custom_endpoint(cfg, _body(context_length=cleared))

    entry = cfg["providers"]["nasty"]
    assert "context_length" not in entry
    assert "context_length" not in entry["models"][_MODEL]


def test_omitted_context_length_leaves_the_pin_and_a_positive_one_replaces_it():
    cfg = _cfg_with_pin()

    _write_custom_endpoint(cfg, _body())
    entry = cfg["providers"]["nasty"]
    assert entry["context_length"] == 1
    assert entry["models"][_MODEL]["context_length"] == 1

    _write_custom_endpoint(cfg, _body(context_length=65536))
    entry = cfg["providers"]["nasty"]
    assert entry["context_length"] == 65536
    assert entry["models"][_MODEL]["context_length"] == 65536


def test_a_per_model_only_pin_is_shown_and_an_unrelated_save_keeps_its_scope():
    from hermes_cli.web_routers.config_env import _custom_endpoint_response

    cfg = _cfg_with_pin()
    entry = cfg["providers"]["nasty"]
    del entry["context_length"]
    entry["models"] = {_MODEL: {"context_length": 65536}, "other:7b": {}}

    assert _custom_endpoint_response(cfg)["endpoints"][0]["context_length"] == 65536

    # The panel omits an unedited Context: a rename must not widen the pin to the endpoint.
    _write_custom_endpoint(cfg, _body(name="Renamed"))
    entry = cfg["providers"]["nasty"]
    assert entry["name"] == "Renamed"
    assert "context_length" not in entry
    assert entry["models"][_MODEL]["context_length"] == 65536
    assert "context_length" not in entry["models"]["other:7b"]


def _runtime_context(cfg: dict, provider: str = "custom") -> object:
    return configured_context_length_for_runtime(
        SimpleNamespace(model=_MODEL, provider=provider, base_url=_BASE_URL), cfg)


def test_clearing_a_direct_config_endpoint_removes_the_pin_the_runtime_reads():
    from hermes_cli.web_routers.config_env import _custom_endpoint_response

    cfg = {"model": {"provider": "custom", "base_url": _BASE_URL, "default": _MODEL, "context_length": 4096}}
    row = _custom_endpoint_response(cfg)["endpoints"][0]
    assert (row["source"], row["context_length"]) == ("direct-config", 4096)

    _write_custom_endpoint(cfg, CustomEndpointUpdate(
        id=row["id"], name=row["name"], base_url=_BASE_URL, model=_MODEL, context_length=None))

    assert _runtime_context(cfg) is None
    assert all(e["context_length"] is None for e in _custom_endpoint_response(cfg)["endpoints"])


def test_the_editor_shows_the_context_the_runtime_resolves():
    from hermes_cli.web_routers.config_env import _custom_endpoint_response

    cfg = _cfg_with_pin()
    cfg["providers"]["nasty"].update({"context_length": 8192, "models": {_MODEL: {"context_length": 32768}}})
    cfg["model"] = {"provider": "nasty", "default": _MODEL}
    shown = _custom_endpoint_response(cfg)["endpoints"][0]["context_length"]
    assert shown == _runtime_context(cfg, "nasty") == 32768

    cfg["model"]["context_length"] = 65536
    shown = _custom_endpoint_response(cfg)["endpoints"][0]["context_length"]
    assert shown == _runtime_context(cfg, "nasty") == 65536
