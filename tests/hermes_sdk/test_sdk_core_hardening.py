"""Regression and contract tests for core SDK hardening."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import date, datetime, time as dt_time
from decimal import Decimal
from enum import Enum, StrEnum
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Annotated, Optional, TypedDict
from uuid import UUID

import pytest
from pydantic import BaseModel, Field

import hermes_sdk
from hermes_sdk import API_VERSION, CliArgument, Plugin, Services, StateService, ToolParams
from hermes_sdk.projection import route_locality, thaw
from hermes_sdk.testing import FakeServices, FakeState, TestHost
from hermes_sdk.tools import ArgumentError, availability_check


class _DupStr(str):
    """Distinct-identity str subclass whose underlying string collides after str.__str__."""

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other: object) -> bool:
        return self is other


class _LyingStr(str):
    def __str__(self) -> str:
        return "wrong"


# --- agent conversation_loop / turn_api_request ---


def _make_loop_state(**overrides: object):
    from agent.conversation_loop import _LoopState
    from agent.memory_context import TurnRecall

    defaults: dict[str, object] = {
        "user_message": "",
        "system_message": "",
        "original_user_message": "",
        "conversation_history": [],
        "effective_task_id": "t1",
        "turn_id": "turn-1",
        "_should_review_memory": False,
        "_plugin_user_context": None,
        "_ext_prefetch_cache": None,
        "_turn_recall": TurnRecall(),  # what TurnContext hands a turn that recalled nothing
        "_spoken_reply_note": None,
        "messages": [],
        "active_system_prompt": "",
        "current_turn_user_idx": 0,
        "_preflight_compression_blocked": False,
        "max_compression_attempts": 1,
    }
    defaults.update(overrides)
    return _LoopState(**defaults)  # type: ignore[arg-type]


def test_refused_api_attempt_withholds_only_first_request_and_refunds_budget(monkeypatch) -> None:
    from agent.iteration_budget import IterationBudget
    from agent.turn_api_request import handle_refused_api_attempt, refund_unsent_api_attempt
    from hermes_cli.middleware import RequestBlocked

    withheld: list[tuple[dict, str]] = []
    finalized: list[str] = []
    monkeypatch.setattr(
        "agent.turn_context._withhold_blocked_prompt",
        lambda _agent, msg, orig: withheld.append((msg, orig)),
    )
    monkeypatch.setattr(
        "agent.conversation_loop._turn_without_loop",
        lambda _agent, _state, reason: finalized.append(reason) or {"final_response": reason},
    )

    budget = IterationBudget(4)
    assert budget.consume()
    agent = SimpleNamespace(_api_call_count=1, iteration_budget=budget)
    state = _make_loop_state(
        api_call_count=1,
        retry_count=0,
        current_turn_user_idx=0,
        original_user_message="secret prompt",
        messages=[{"role": "user", "content": "secret prompt"}],
        _iteration_budget_charged=True,
    )

    res = handle_refused_api_attempt(agent, state, RequestBlocked("blocked 1"))
    assert res == {"final_response": "blocked 1"}
    assert len(withheld) == 1
    assert state.api_call_count == 0 and agent._api_call_count == 0
    assert budget.used == 0 and state._iteration_budget_charged is False

    # Second API attempt in the same turn must keep the user prompt intact.
    assert budget.consume() and budget.consume()
    agent._api_call_count = 2
    state.api_call_count = 2
    state._iteration_budget_charged = True
    handle_refused_api_attempt(agent, state, RequestBlocked("blocked 2"))
    assert len(withheld) == 1
    assert state.api_call_count == 1 and agent._api_call_count == 1
    assert budget.used == 1 and state._iteration_budget_charged is False

    # Non-RequestBlocked error does not withhold the prompt even on attempt 1.
    assert budget.consume()
    state.api_call_count = 1
    agent._api_call_count = 1
    state._iteration_budget_charged = True
    handle_refused_api_attempt(agent, state, RuntimeError("middleware boom"))
    assert len(withheld) == 1
    assert state.api_call_count == 0 and budget.used == 1

    # Retries do not refund or decrement.
    state.api_call_count = 2
    state.retry_count = 1
    state._iteration_budget_charged = True
    refund_unsent_api_attempt(agent, state)
    assert state.api_call_count == 2 and budget.used == 1 and state._iteration_budget_charged is True

    # Grace call decrements counter without refunding budget.
    state.retry_count = 0
    state._iteration_budget_charged = False
    refund_unsent_api_attempt(agent, state)
    assert state.api_call_count == 1 and agent._api_call_count == 1 and budget.used == 1


def test_run_phase_tracks_iteration_budget_charged_for_normal_and_grace_calls() -> None:
    from agent.conversation_loop import _run_phase
    from agent.iteration_budget import IterationBudget
    from agent.turn_iteration_prep import begin_iteration

    budget = IterationBudget(2)
    agent = SimpleNamespace(
        _drain_pending_redirect=lambda: None,
        _checkpoint_mgr=SimpleNamespace(new_turn=lambda: None),
        _interrupt_requested=False,
        _budget_grace_call=False,
        _api_call_count=0,
        _touch_activity=lambda _msg: None,
        iteration_budget=budget,
        quiet_mode=True,
        _review_input_budget=None,
        _review_input_token_budget=None,
    )
    state = _make_loop_state(
        api_call_count=0,
        interrupted=False,
        _turn_exit_reason=None,
    )

    verdict = _run_phase(begin_iteration, agent, state)
    assert verdict.action == "fallthrough" and state._iteration_budget_charged is True

    agent._budget_grace_call = True
    verdict = _run_phase(begin_iteration, agent, state)
    assert verdict.action == "fallthrough" and state._iteration_budget_charged is False


# --- Item 2: API_VERSION and StateService export ---


def test_api_version_and_state_service_export() -> None:
    assert isinstance(API_VERSION, str)
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.-]+)?", API_VERSION)
    assert "StateService" in hermes_sdk.__all__
    assert StateService is hermes_sdk.services.StateService


# --- Item 3: strict JSON-mode Tool validation ---


def test_tool_strict_json_mode_parses_rich_types_and_rejects_coercions() -> None:
    class Color(Enum):
        RED = "red"
        ONE = 1

    class Mode(StrEnum):
        FAST = "fast"

    class Nested(BaseModel):
        tag: str = "ok"

    plugin = Plugin()

    @plugin.tool
    def rich(
        d: date,
        dt: datetime,
        t: dt_time,
        u: UUID,
        p: Path,
        dec: Decimal,
        c1: Color,
        c2: Color,
        m: Mode,
        tup: tuple[int, str],
        s: set[int],
        fs: frozenset[str],
        nested: Nested = Nested(),
    ) -> str:
        return f"{d}:{m}:{nested.tag}"

    tool = plugin.tools[0]
    parsed = tool.parse(
        MappingProxyType(
            {
                "d": "2026-12-21",
                "dt": "2026-12-21T10:20:30Z",
                "t": "10:20:30",
                "u": "12345678-1234-5678-1234-567812345678",
                "p": "/a/b",
                "dec": "1.25",
                "c1": "red",
                "c2": 1,
                "m": "fast",
                "tup": [1, "x"],
                "s": [1, 2],
                "fs": ["a", "b"],
            }
        )
    )
    assert parsed.d == date(2026, 12, 21)
    assert parsed.u == UUID("12345678-1234-5678-1234-567812345678")
    assert parsed.p == Path("/a/b")
    assert parsed.dec == Decimal("1.25")
    assert parsed.c1 is Color.RED and parsed.c2 is Color.ONE and parsed.m is Mode.FAST
    assert parsed.tup == (1, "x") and parsed.s == {1, 2} and parsed.fs == frozenset({"a", "b"})
    assert parsed.nested == Nested(tag="ok")

    @plugin.tool
    def nums(i: int = 1, f: float = 1.0) -> str:
        return f"{i}:{f}"

    num_tool = plugin.tools[1]
    for bad in (
        {"i": True},
        {"f": "1.5"},
        {"f": float("nan")},
        {"f": float("inf")},
        {"f": float("-inf")},
        {"f": 10**400},
        {"i": 10**5000},
        {"i": object()},
    ):
        with pytest.raises(ArgumentError):
            num_tool.parse(bad)


def test_tool_guards_non_mapping_keys_bytes_local_params_and_availability() -> None:
    plugin = Plugin()

    class LocalParams(ToolParams):
        count: int = Field(validation_alias="n", description="Item count")

    @plugin.tool
    def local_fn(params: LocalParams) -> int:
        return params.count

    tool = plugin.tools[0]
    assert tool.parse({_LyingStr("n"): 3}).count == 3

    for non_map in ("ctx", ["ctx"], None, 42):
        with pytest.raises(ArgumentError, match="dictionary"):
            tool.parse(non_map)  # type: ignore[arg-type]

    for bad_keys in (
        {1: 2},
        {"n": 1, _DupStr("n"): 2},
        {_DupStr("ctx"): 1},
    ):
        with pytest.raises(ArgumentError):
            tool.parse(bad_keys)  # type: ignore[arg-type]

    cycle: dict[str, object] = {}
    cycle["n"] = cycle
    with pytest.raises(ArgumentError):
        tool.parse(cycle)

    with pytest.raises(ArgumentError, match="Item count"):
        tool.parse({"n": "nope"})

    # Reject bytes parameters at declaration.
    class HasBytes(BaseModel):
        raw: bytes

    @dataclass
    class Packet:
        raw: bytes

    class Row(TypedDict):
        raw: bytes

    @dataclass
    class NestedPacket:
        inner: Packet

    @dataclass
    class CycleWithBytes:
        nxt: Optional[CycleWithBytes] = None
        raw: bytes = b""

    @dataclass
    class CycleClean:
        nxt: Optional[CycleClean] = None

    for bad_fn in (
        lambda: plugin.tool(lambda data: data),
    ):
        with pytest.raises(TypeError):
            bad_fn()

    def takes_bytes(data: bytes) -> None:
        del data

    def takes_opt_bytes(data: Optional[list[bytearray]] = None) -> None:
        del data

    def takes_ann_bytes(data: Annotated[memoryview, "bin"]) -> None:
        del data

    def takes_nested_bytes(item: HasBytes) -> None:
        del item

    def takes_packet(item: Packet) -> None:
        del item

    def takes_row(item: Row) -> None:
        del item

    def takes_nested_packet(item: NestedPacket) -> None:
        del item

    def takes_cycle_bytes(item: CycleWithBytes) -> None:
        del item

    for fn in (
        takes_bytes,
        takes_opt_bytes,
        takes_ann_bytes,
        takes_nested_bytes,
        takes_packet,
        takes_row,
        takes_nested_packet,
        takes_cycle_bytes,
    ):
        with pytest.raises(TypeError, match="bytes"):
            plugin.tool(fn)

    from hermes_sdk.tools import _contains_bytes

    assert _contains_bytes(CycleClean) is False

    # Reject typing_extensions.TypedDict containing bytes/bytearray/memoryview.
    from typing_extensions import NotRequired as ExtNotRequired, TypedDict as ExtTypedDict

    class ExtBytesRow(ExtTypedDict):
        raw: bytes

    class ExtBytearrayRow(ExtTypedDict):
        raw: bytearray

    class ExtMemoryviewRow(ExtTypedDict):
        raw: ExtNotRequired[memoryview]

    class ExtCleanRow(ExtTypedDict):
        label: str
        count: int

    for bad_ext in (ExtBytesRow, ExtBytearrayRow, ExtMemoryviewRow):
        def takes_ext(item: bad_ext) -> None:  # type: ignore[valid-type]
            del item

        with pytest.raises(TypeError, match="bytes"):
            plugin.tool(takes_ext)

    assert _contains_bytes(ExtCleanRow) is False

    # TypeAliasType wrapping binary types is rejected (bare, nested, stdlib & typing_extensions);
    # recursive and non-binary aliases do not loop or fail.
    import typing as _typing

    from typing_extensions import TypeAliasType as ExtTypeAliasType

    alias_ctors = [ExtTypeAliasType]
    std_alias_ctor = getattr(_typing, "TypeAliasType", None)
    if std_alias_ctor is not None:
        alias_ctors.append(std_alias_ctor)
    for ctor in alias_ctors:
        blob = ctor("Blob", bytes)
        label = ctor("Label", str)

        def takes_blob(data: blob) -> None:  # type: ignore[valid-type]
            del data

        def takes_nested_blob(data: list[blob | None]) -> None:  # type: ignore[valid-type]
            del data

        def takes_label(data: label) -> None:  # type: ignore[valid-type]
            del data

        with pytest.raises(TypeError, match="bytes"):
            plugin.tool(takes_blob)
        with pytest.raises(TypeError, match="bytes"):
            plugin.tool(takes_nested_blob)
        assert plugin.tool(takes_label) is takes_label
        plugin = Plugin()

    cyclic = SimpleNamespace()
    cyclic.__value__ = cyclic
    assert _contains_bytes(cyclic) is False

    # availability_check preserves closure defaults and sets __wrapped__.
    def zero() -> bool:
        return True

    wrapped_zero = availability_check(zero)
    assert getattr(wrapped_zero, "__wrapped__", None) is zero

    captured = availability_check(lambda key="expected": key == "expected")
    fake = FakeServices()
    try:
        bound = fake.to_services()
        assert captured(bound) is True
        seen: list[object] = []

        def opt_services(services=None) -> bool:
            seen.append(services)
            return services is bound

        assert availability_check(opt_services)(bound) is True
        assert seen == [bound]
    finally:
        fake.dispose()


# --- CliArgument + cli.py ---


@pytest.mark.parametrize("kwargs", [
    {"flag": True}, {"flag": True, "negatable": True}, {"flag": True, "inherited": True},
    {"default": "edit.md"}, {"choices": ("edit.md",)}, {"kind": int}, {"kind": float},
    {"repeat": True}, {"one_or_more": True},
])
def test_absolute_path_cli_argument_requires_a_single_explicit_string(kwargs) -> None:
    with pytest.raises(ValueError, match="absolute_path"):
        CliArgument("--file", absolute_path=True, **kwargs)


def test_absolute_path_cli_argument_requires_a_boolean() -> None:
    with pytest.raises(TypeError, match="absolute_path must be a boolean"):
        CliArgument("--file", absolute_path=1)


def test_cli_argument_validation_and_tuple_defaults() -> None:
    from hermes_cli.plugin_sdk.cli import add_actions, run_action

    with pytest.raises(ValueError, match="repeat=True"):
        CliArgument("--tag", default=("a",))
    with pytest.raises(ValueError, match="repeated"):
        CliArgument("--flag", flag=True, repeat=True)
    with pytest.raises(ValueError, match="tuple"):
        CliArgument("--tag", repeat=True, default="a")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="CLI defaults must match kind"):
        CliArgument("--tag", repeat=True, default=(None,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="choices"):
        CliArgument("--mode", choices=("a", "b"), default="c")
    with pytest.raises(ValueError, match="choices"):
        CliArgument("--mode", repeat=True, choices=("a", "b"), default=("a", "c"))

    spec = CliArgument("--tag", repeat=True, choices=("a", "b", "c"), default=("a",))
    assert "tuple" in (CliArgument.__doc__ or "")

    received: list[Mapping[str, object]] = []

    def handler(values, **_kw):
        received.append(values)
        return "ok", 0

    parser = argparse.ArgumentParser(prog="demo")
    default_tuple = spec.default
    add_actions(
        parser,
        [
            {
                "path": (),
                "description": "demo",
                "fields": [
                    {
                        "name": spec.name,
                        "help": "",
                        "flag": False,
                        "kind": "str",
                        "choices": spec.choices,
                        "default": default_tuple,
                        "optional": False,
                        "repeat": True,
                        "negatable": False,
                    }
                ],
                "handler": handler,
            }
        ],
    )
    ns1 = parser.parse_args(["--tag", "b"])
    assert run_action(ns1) == 0
    ns2 = parser.parse_args([])
    assert run_action(ns2) == 0
    assert default_tuple == ("a",)
    assert received == [{"tag": ("a", "b")}, {"tag": ("a",)}]


# --- Item 5: Plugin.owns and CLI inherited option collisions ---


@pytest.mark.parametrize("order", ["parent_first", "child_first", "include"])
@pytest.mark.parametrize("inherited", [False, True])
def test_plugin_cli_inherited_option_collision(order: str, inherited: bool) -> None:
    plugin = Plugin()
    parent_args = (CliArgument("--dry-run", flag=True, inherited=inherited),)
    child_args = (CliArgument("--dry_run", flag=True),)
    if order == "parent_first":
        plugin.cli_command("yard", arguments=parent_args)(lambda c, a: None)
        with pytest.raises(ValueError, match="parent command"):
            plugin.cli_command("yard sub deep", arguments=child_args)(lambda c, a: None)
    elif order == "child_first":
        plugin.cli_command("yard sub", arguments=child_args)(lambda c, a: None)
        with pytest.raises(ValueError, match="parent command"):
            plugin.cli_command("yard", arguments=parent_args)(lambda c, a: None)
    else:
        group = Plugin()
        plugin.cli_command("yard", arguments=parent_args)(lambda c, a: None)
        group.cli_command("yard sub", arguments=(CliArgument("dry_run"),))(lambda c, a: None)
        with pytest.raises(ValueError, match="parent command"):
            plugin.include(group)


def test_plugin_cli_inherited_alias_cannot_be_redeclared() -> None:
    plugin = Plugin()
    plugin.cli_command("yard", arguments=(
        CliArgument("--dry-run", flag=True, inherited=True, aliases=("-n",)),
    ))(lambda c, a: None)
    before = plugin.extensions
    with pytest.raises(ValueError, match="parent command"):
        plugin.cli_command("yard sub", arguments=(CliArgument("--name", aliases=("-n",)),))(
            lambda c, a: None
        )
    assert plugin.extensions == before


def test_plugin_owns_models_and_tool_available() -> None:
    plugin = Plugin()

    def model_factory(_services):
        return None

    def zero_avail() -> bool:
        return True

    def svc_avail(_services) -> bool:
        return True

    def unrelated() -> None:
        return None

    def tool_a() -> int:
        return 1

    def tool_b() -> int:
        return 2

    plugin.model_provider(model_factory)
    plugin.tool(tool_a, available=zero_avail)
    plugin.tool(tool_b, available=svc_avail)

    assert plugin.owns(model_factory)
    assert plugin.owns(zero_avail)
    assert plugin.owns(svc_avail)
    assert plugin.owns(tool_a) and plugin.owns(tool_b)
    assert not plugin.owns(unrelated)


# --- Item 6: projection N1 and N4 ---


def test_projection_rejects_duplicate_coerced_keys_and_classifies_routes() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        thaw({"a": 1, _DupStr("a"): 2})
    assert thaw({_LyingStr("a"): _LyingStr("b")}) == {"a": "b"}

    cases = [
        ("http://[::ffff:127.0.0.1]:8080", "loopback"),
        ("http://[::ffff:10.0.0.1]", "private"),
        ("http://[::ffff:169.254.1.1]", "private"),
        ("http://[::ffff:100.64.0.1]", "private"),
        ("http://[::ffff:0.0.0.0]", None),
        ("http://[::ffff:8.8.8.8]", "remote"),
        ("http://169.254.169.254", "private"),
        ("http://[fe80::1]", "private"),
        ("http://100.64.0.1", "private"),
        ("http://100.127.255.255", "private"),
        ("http://100.63.255.255", "remote"),
        ("http://100.128.0.0", "remote"),
        ("http://0.0.0.0", None),
        ("http://[::]", None),
        ("http://./", None),
        ("http://.:8080", None),
    ]
    for url, expected in cases:
        assert route_locality(url) == expected, url


# --- Item 7: lazy hermes_sdk.platform import ---


def test_hermes_sdk_import_loads_no_host_modules_and_platform_exports_lazily(tmp_path: Path) -> None:
    env = {**os.environ, "HERMES_HOME": str(tmp_path / "home")}
    script = (
        "import sys, hermes_sdk\n"
        "bad = [m for m in sys.modules if m.startswith(('gateway', 'agent', 'hermes_cli', 'tools'))]\n"
        "assert not bad, bad\n"
        "from hermes_sdk.platform import Platform\n"
        "p = Platform(name='demo', label='Demo', available=lambda: True, create=lambda s: None)\n"
        "assert p.name == 'demo'\n"
        "assert not [m for m in sys.modules if m.startswith('gateway.')]\n"
        "from hermes_sdk.platform import Inbound, PlatformAdapter\n"
        "from gateway import platform_adapter\n"
        "assert Inbound is platform_adapter.Inbound\n"
        "assert PlatformAdapter is platform_adapter.PlatformAdapter\n"
        "assert not hasattr(hermes_sdk.platform, 'NotARealExport')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# --- Item 8: Services.state and FakeServices disposal guards ---


def test_services_state_kw_only_and_fake_services_disposal() -> None:
    svc_fields = fields(Services)
    assert svc_fields[-1].name == "state" and svc_fields[-1].kw_only is True
    assert all(not f.kw_only for f in svc_fields[:-1])

    stub = object()
    legacy = Services(*([stub] * (len(svc_fields) - 1)))  # type: ignore[arg-type]
    for call in (
        lambda: legacy.state.get("k"),
        lambda: legacy.state.set("k", 1),
        lambda: legacy.state.delete("k"),
    ):
        with pytest.raises(RuntimeError, match="unavailable"):
            call()

    class Dummy:
        def ping(self) -> str:
            return "pong"

    fake = FakeServices(
        state={"seed": [1]},
        providers={("web_search", "sdkdesk")},
        sessions=Dummy(),  # type: ignore[arg-type]
        backends=Dummy(),  # type: ignore[arg-type]
        http=Dummy(),  # type: ignore[arg-type]
        models=Dummy(),  # type: ignore[arg-type]
        tools=Dummy(),  # type: ignore[arg-type]
        cron=Dummy(),  # type: ignore[arg-type]
        mcp=Dummy(),  # type: ignore[arg-type]
        host_settings=Dummy(),  # type: ignore[arg-type]
        media=Dummy(),  # type: ignore[arg-type]
        inventory=lambda: "inv",  # type: ignore[arg-type,return-value]
    )
    bound = fake.to_services()
    assert bound.state.get("seed") == [1]
    bound.state.set("k", {"v": 2})
    assert bound.state.get("k") == {"v": 2}
    bound.state.delete("k")
    assert bound.state.get("k", "gone") == "gone"
    assert bound.has_provider("web_search", "sdkdesk") is True
    assert bound.has_provider("web_search", "other") is False
    with pytest.raises(ValueError, match="Unknown scoped provider family: computer_use"):
        bound.has_provider("computer_use", "sdkdesk")
    assert bound.http.ping() == "pong"  # type: ignore[attr-defined]
    assert bound.media.ping() == "pong"  # type: ignore[attr-defined]
    assert bound.inventory() == "inv"  # type: ignore[comparison-overlap]

    tally_plugin = Plugin()

    @tally_plugin.tool
    def tally(row: dict[str, int]) -> int:
        return row["n"]

    with TestHost(tally_plugin, services=FakeServices(state=FakeState({"x": 1}))) as host:
        assert host.services.state.get("x") == 1
        assert host.call_tool("tally", {"row": MappingProxyType({"n": 1})}) == 1
        with pytest.raises(ArgumentError):
            host.call_tool("tally", [("row", {"n": 1}), ("row", {"n": 2})])  # type: ignore[arg-type]

    retained_state = bound.state
    retained_session = fake.session.to_session_service()
    retained_http = bound.http
    retained_ping = bound.http.ping  # type: ignore[attr-defined]
    retained_media = bound.media
    fake.dispose()

    for call in (
        lambda: retained_state.get("seed"),
        lambda: retained_state.set("x", 1),
        lambda: retained_state.delete("seed"),
        lambda: retained_session.cwd,
        lambda: retained_session.surface,
        lambda: retained_session.key,
        lambda: retained_session.origin,
        lambda: retained_session.cron,
        lambda: retained_session.ask("item?", ()),
        lambda: retained_session.inject("ok"),
        lambda: retained_http.ping(),  # type: ignore[attr-defined]
        retained_ping,
        lambda: retained_media.ping(),  # type: ignore[attr-defined]
        lambda: bound.sessions.ping(),  # type: ignore[attr-defined]
        lambda: bound.backends.ping(),  # type: ignore[attr-defined]
        lambda: bound.models.ping(),  # type: ignore[attr-defined]
        lambda: bound.tools.ping(),  # type: ignore[attr-defined]
        lambda: bound.cron.ping(),  # type: ignore[attr-defined]
        lambda: bound.mcp.ping(),  # type: ignore[attr-defined]
        lambda: bound.host_settings.ping(),  # type: ignore[attr-defined]
        lambda: bound.inventory(),
        lambda: bound.profiles,
        lambda: bound.profile,
        lambda: bound.process_role,
        lambda: bound.skills(),
    ):
        with pytest.raises(RuntimeError, match="disposed"):
            call()


def test_invalid_field_annotation_is_not_evaluated_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import ModuleType
    from hermes_sdk.tools import _structured_field_annotations

    calls = 0

    def boom() -> type:
        nonlocal calls
        calls += 1
        raise TypeError("bad annotation")

    mod_name = "_test_hermes_sdk_bad_ann"
    mod = ModuleType(mod_name)
    mod.boom = boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, mod_name, mod)

    @dataclass
    class Bad:
        value: str

    Bad.__annotations__ = {"value": "boom()"}
    Bad.__module__ = mod_name
    assert _structured_field_annotations(Bad) == ()
    assert calls == 1
