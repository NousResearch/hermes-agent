"""Context engine plugin conformance: a frozen context engine keeps working through both of its discovery paths.

``fixtures/conformance_context_engine`` is an engine written the way the context engine guide tells an
external author to write one, installed under a temp home's ``plugins/``. An engine reaches the agent
two ways: selected by name with ``context.engine`` (``plugins/context_engine`` category discovery, no
``plugins.enabled`` entry needed), or loaded by ``plugins.enabled`` through the general plugin manager,
which holds one shared instance each agent clones. The tests assert what the agent relies on: the
engine is discovered and selected, ``update_from_response`` / ``should_compress`` / ``compress`` run
with the documented arguments, the slash command its ``register(ctx)`` adds answers, and unloading the
general plugin takes the engine and the command back. Each runs in-process and under
``plugins.isolation: host``, where the engine's code must run in the host process.
"""

from __future__ import annotations

import os

import pytest

from tests.plugins.conformance.kind_support import events, make_home, plugin_row, stop_hosts_and_reset

ENGINE = "conformance_engine"
COMMAND = "conformance-engine-status"
DESCRIPTION = "Frozen context engine exercising the documented ContextEngine contract"
_MESSAGES = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "second"}]

_ISOLATION = [pytest.param("in_process", id="in_process"),
              pytest.param("host", id="host", marks=pytest.mark.platforms("any"))]  # the host is a child process


def _home(tmp_path, monkeypatch, isolation: str, *, select: bool, enable: bool):
    config: dict = {"plugins": {"isolation": isolation, **({"enabled": [ENGINE]} if enable else {})}}
    if select:
        config["context"] = {"engine": ENGINE}
    return make_home(tmp_path, monkeypatch, "conformance_context_engine", ENGINE, config)


def _ran_here(isolation: str, pid: int) -> bool:
    return (pid == os.getpid()) if isolation == "in_process" else (pid != os.getpid())


def _drive(engine, home, isolation: str) -> None:
    """Run the three abstract ContextEngine methods the agent calls and check what the engine saw."""
    from agent.context_engine import ContextEngine

    assert isinstance(engine, ContextEngine) and engine.name == ENGINE
    engine.update_from_response({"prompt_tokens": 1234, "completion_tokens": 5})
    assert engine.should_compress(5000) is True
    assert engine.should_compress(10) is False
    assert engine.compress(list(_MESSAGES), current_tokens=900) == _MESSAGES[-1:]

    [usage] = events(home, "update_from_response")
    assert usage["usage"] == {"prompt_tokens": 1234, "completion_tokens": 5}
    assert [row["prompt_tokens"] for row in events(home, "should_compress")] == [5000, 10]
    [compress] = events(home, "compress")
    assert (compress["count"], compress["current_tokens"]) == (2, 900)
    pids = {row["pid"] for name in ("update_from_response", "should_compress", "compress") for row in events(home, name)}
    assert len(pids) == 1 and _ran_here(isolation, pids.pop()), (isolation, pids, os.getpid())


@pytest.fixture
def reset_managers():
    yield
    stop_hosts_and_reset()


# -- category discovery: ``context.engine`` names the engine ----------------------------------------

@pytest.mark.parametrize("isolation", _ISOLATION)
def test_selected_engine_is_discovered_and_drives_the_contract(tmp_path, monkeypatch, reset_managers, isolation):
    from agent.agent_init import _select_context_engine
    from hermes_cli import plugins
    from plugins.context_engine import discover_context_engines

    home = _home(tmp_path, monkeypatch, isolation, select=True, enable=False)
    plugins.discover_plugins()
    row = plugin_row(plugins.get_plugin_manager(), ENGINE)
    assert row["enabled"] is False, row  # no plugins.enabled entry: the general manager never ran it
    assert events(home, "register") == []

    assert (ENGINE, DESCRIPTION, True) in discover_context_engines()
    engine = _select_context_engine({"context": {"engine": ENGINE}})
    assert engine is not None, "context.engine did not select the installed engine"
    assert all(_ran_here(isolation, row["pid"]) for row in events(home, "register"))
    _drive(engine, home, isolation)


def test_selected_engine_command_is_forwarded_to_the_plugin_command_registry(tmp_path, monkeypatch, reset_managers):
    """In-process, category discovery forwards the engine's ``register_command`` so its slash command
    behaves like a plugin one. (Under host isolation a category plugin's other registrations are
    no-ops, see ``plugin_host_child._CapturingContext``; that is not part of this contract.)"""
    from agent.agent_init import _select_context_engine
    from hermes_cli.plugins import get_plugin_command_handler, get_plugin_commands

    _home(tmp_path, monkeypatch, "in_process", select=True, enable=False)
    assert _select_context_engine({"context": {"engine": ENGINE}}) is not None

    assert get_plugin_commands()[COMMAND]["description"] == "Conformance engine status"
    handler = get_plugin_command_handler(COMMAND)
    assert handler is not None and handler("abc") == "conformance-engine:abc"


@pytest.mark.parametrize("isolation", _ISOLATION)
def test_unselected_engine_is_listed_without_running_its_code(tmp_path, monkeypatch, reset_managers, isolation):
    from agent.agent_init import _select_context_engine
    from plugins.context_engine import discover_context_engines

    home = _home(tmp_path, monkeypatch, isolation, select=False, enable=False)

    assert (ENGINE, DESCRIPTION, False) in discover_context_engines()
    assert _select_context_engine({}) is None  # the built-in compressor stays
    assert events(home, "register") == []


# -- general discovery: ``plugins.enabled`` loads the engine into the plugin manager ----------------

@pytest.fixture(params=_ISOLATION)
def enabled_engine(request, tmp_path, monkeypatch):
    """The process plugin manager after real discovery of a home that enables (not selects) the engine."""
    from hermes_cli import plugins

    home = _home(tmp_path, monkeypatch, request.param, select=False, enable=True)
    plugins.discover_plugins()
    yield plugins.get_plugin_manager(), home, request.param
    stop_hosts_and_reset()


def test_enabled_engine_registers_on_the_plugin_manager(enabled_engine):
    from hermes_cli.plugins import get_plugin_command_handler, get_plugin_context_engine

    manager, home, isolation = enabled_engine
    row = plugin_row(manager, ENGINE)
    assert (row["enabled"], row.get("error")) == (True, None), row
    [register] = events(home, "register")
    assert _ran_here(isolation, register["pid"])

    shared = get_plugin_context_engine()
    assert shared is not None and shared.name == ENGINE
    handler = get_plugin_command_handler(COMMAND)
    assert handler is not None and handler("abc") == "conformance-engine:abc"


def test_each_agent_clone_of_the_enabled_engine_drives_the_contract(enabled_engine):
    """Agent init clones the manager's shared engine (``clone_for_agent``); the clone runs the contract
    and keeps its own budget state."""
    from hermes_cli.plugins import get_plugin_context_engine

    _manager, home, isolation = enabled_engine
    shared = get_plugin_context_engine()
    clone = shared.clone_for_agent()
    _drive(clone, home, isolation)
    assert clone.last_prompt_tokens == 1234
    assert shared.last_prompt_tokens == 0


def test_unload_takes_the_engine_and_its_command_back(enabled_engine):
    from hermes_cli.plugins import get_plugin_command_handler, get_plugin_context_engine

    manager, _home_dir, _isolation = enabled_engine
    assert manager.unload(ENGINE) is True

    assert get_plugin_context_engine() is None
    assert manager._context_engine is None
    assert get_plugin_command_handler(COMMAND) is None
    assert not manager._ownership_ledger.get(ENGINE)
