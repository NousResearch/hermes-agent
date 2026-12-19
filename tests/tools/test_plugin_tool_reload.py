"""A forced plugin reload must not make an unchanged tool disappear from a concurrent chat."""

import json
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Event
from unittest.mock import create_autospec

import pytest

from tests.tools import plugin_sweep
from tests.tools.plugin_sweep import NAME, TOOLSET, installed_probe, paused_reload
from tools import deferral
from tools.calls import handle_function_call

CALL = {"calls": [{"name": NAME, "arguments": {}}]}


@pytest.fixture
def probe(tmp_path, monkeypatch):
    handler = create_autospec(plugin_sweep.answer, side_effect=plugin_sweep.answer)
    monkeypatch.setattr(plugin_sweep, "answer", handler)
    with installed_probe(tmp_path, monkeypatch) as manager:
        yield manager, handler


def bridge(name, args, toolset=TOOLSET):
    return json.loads(handle_function_call(name, args, enabled_toolsets=[toolset]))


@pytest.mark.parametrize(("name", "args"), [
    ("tool_search", {"queries": [NAME]}),
    ("tool_describe", {"names": [NAME]}),
    ("tool_call", CALL),
])
def test_lookup_during_reload(probe, monkeypatch, name, args):
    manager, handler = probe
    assert NAME in bridge("tool_describe", {"names": [NAME]})["tools"]
    reading = Event()

    def read():
        reading.set()
        return bridge(name, args)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with paused_reload(manager, monkeypatch):
            lookup = pool.submit(read)
            assert reading.wait(10)
            wait([lookup], timeout=1)
        answer = lookup.result(timeout=10)
    if name == "tool_call":
        assert answer == {"ok": True}
        handler.assert_called_once_with({})
        assert "not available in this session" in bridge(name, args, "file")["error"]
        handler.assert_called_once_with({})
    else:
        assert NAME in answer["tools"], answer


def test_reload_during_validation_does_not_dispatch_or_replay(probe, monkeypatch):
    """Even an identically named replacement cannot inherit a half-resolved call."""
    manager, handler = probe
    validate = deferral.validate_deferred_call_args

    def reload_after_validation(name, args):
        result = validate(name, args)
        manager.discover_and_load(force=True)
        return result

    monkeypatch.setattr(deferral, "validate_deferred_call_args", reload_after_validation)
    answer = bridge("tool_call", CALL)
    assert "reloaded" in answer["error"]
    handler.assert_not_called()
