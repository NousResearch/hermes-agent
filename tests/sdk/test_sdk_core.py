"""Author declarations and host binding contracts."""

from __future__ import annotations

import asyncio
from contextvars import copy_context
from dataclasses import FrozenInstanceError
import json
from types import SimpleNamespace
from typing import Literal, Optional

import pytest

from hermes_sdk import (
    HostRefusedError,
    Plugin,
    PluginMetadata,
    StaleGenerationError,
    ToolError,
    ToolResult,
    current,
)


def bind(plugin):
    tools, cleanup = {}, []
    ctx = SimpleNamespace(
        plugin_id=plugin.name,
        on_unload=cleanup.append,
        register_tool=lambda **kw: tools.setdefault(kw["name"], kw),
        get_config=lambda key, default: key,
    )
    plugin.register(ctx)
    return tools, cleanup


def test_declaration_and_schema():
    plugin = Plugin("demo", "1.0", "Example")

    @plugin.tool(
        name="lookup", toolset="search", override=True, default_platforms=["cli"]
    )
    def fetch(
        keys: list[str],
        *,
        count: int = 1,
        mode: Literal["a", "b"] = "b",
        filters: Optional[dict[str, bool]] = None,
    ):
        """Read selected values."""
        return [keys, count, mode, filters]

    assert fetch(["a"]) == [["a"], 1, "b", None]
    assert plugin.metadata == PluginMetadata("demo", "1.0", "Example")
    with pytest.raises(FrozenInstanceError):
        plugin.metadata.__setattr__("name", "another")
    assert plugin.manifest_summary()["tools"] == ["lookup"]
    tools, _ = bind(plugin)
    reg = tools["lookup"]
    assert reg["toolset"] == "search" and reg["override"]
    assert tuple(reg["default_platforms"]) == ("cli",)
    assert reg["schema"]["description"] == "Read selected values."
    spec = reg["schema"]["parameters"]
    assert spec["required"] == ["keys"] and not spec["additionalProperties"]
    assert spec["properties"]["keys"]["items"] == {"type": "string"}
    assert spec["properties"]["mode"]["enum"] == ["a", "b"]
    assert spec["properties"]["count"]["default"] == 1
    assert {"type": "null"} in spec["properties"]["filters"]["anyOf"]
    assert json.loads(reg["handler"]({"keys": ["a"]}, task_id="host")) == fetch(["a"])
    for args in [
        {},
        {"keys": [1]},
        {"keys": [], "extra": "x"},
        {"keys": [], "count": True},
        {"keys": [], "mode": "c"},
        {"keys": [], "filters": {"x": 0}},
    ]:
        with pytest.raises(TypeError):
            reg["handler"](args)


def test_declared_name_takes_precedence_over_registry_path():
    plugin = Plugin("demo")
    ctx = SimpleNamespace(plugin_id="team/demo", on_unload=lambda fn: None)
    plugin.register(ctx)  # Minimal host with only a registry key.
    ctx.plugin_id = "team/other"
    with pytest.raises(HostRefusedError, match="identity"):
        plugin.register(ctx)
    ctx.manifest = SimpleNamespace(name="demo")
    plugin.register(ctx)
    ctx.plugin_name = "other"
    with pytest.raises(HostRefusedError, match="identity"):
        plugin.register(ctx)


def test_float_normalization_includes_optional_containers_and_defaults():
    plugin = Plugin("demo")

    empty: list[float] = []
    defaults: dict[str, float] = {"a": 1}

    @plugin.tool
    def number(
        n: float = 1,
        maybe: float | None = None,
        items: list[float] = empty,
        weights: dict[str, float] = defaults,
    ):
        result = []
        for x in (n, maybe, *items, *weights.values()):
            if x is not None:
                assert type(x) is float
                result.append(x.hex())
        return result

    row = bind(plugin)[0]["number"]
    run = row["handler"]
    assert json.loads(run({})) == [(1.0).hex(), (1.0).hex()]
    args = {"n": 1, "maybe": 2, "items": [3], "weights": {"b": 4}}
    assert json.loads(run(args)) == [x.hex() for x in (1.0, 2.0, 3.0, 4.0)]
    assert type(args["items"][0]) is int and type(defaults["a"]) is int
    with pytest.raises(TypeError):
        run({"items": [True]})
    with pytest.raises(TypeError):
        run({"maybe": 10**400})


def test_scope_expires_on_exception_and_unload():
    plugin = Plugin("demo")
    saved = []

    @plugin.tool
    def fail():
        saved.extend([current(), copy_context()])
        assert current().setting("key") == "key"
        raise LookupError("plugin error")

    tools, cleanup = bind(plugin)
    run = tools["fail"]["handler"]
    with pytest.raises(LookupError):
        run({})
    for callback in (
        current,
        lambda: saved[0].setting("key"),
        lambda: saved[1].run(current),
    ):
        with pytest.raises(StaleGenerationError):
            callback()
    cleanup[0]()
    with pytest.raises(StaleGenerationError):
        run({})
    # A new binding has an independent generation.
    with pytest.raises(LookupError):
        bind(plugin)[0]["fail"]["handler"]({})


def test_registration_refusal_revokes_partial_binding():
    plugin = Plugin("demo")

    @plugin.tool
    def task():
        return "ok"

    with pytest.raises(ValueError):
        plugin.tool(task)
    with pytest.raises(ValueError):
        plugin.register(SimpleNamespace(plugin_id="wrong"))
    saved = []
    with pytest.raises(HostRefusedError):
        plugin.register(
            SimpleNamespace(
                plugin_id="demo",
                on_unload=lambda fn: None,
                register_tool=lambda **kw: saved.append(kw["handler"]),
            )
        )
    with pytest.raises(StaleGenerationError):
        saved[0]({})


def test_async_scope_and_structured_result():
    plugin = Plugin("demo")

    @plugin.tool
    async def answer(success: bool):
        await asyncio.sleep(0)
        return (
            ToolResult(current().setting("answer"))
            if success
            else ToolError("not found")
        )

    reg = bind(plugin)[0]["answer"]
    assert reg["is_async"]
    assert asyncio.run(reg["handler"]({"success": True})) == "answer"
    assert (
        json.loads(asyncio.run(reg["handler"]({"success": False})))["error"]
        == "not found"
    )


def test_rejects_incompatible_defaults_and_unsupported_signatures():
    plugin = Plugin("demo")

    def wrong(x: int = False): ...
    def dynamic(**kwargs: str): ...
    def untyped(x): ...
    def non_json(x: dict[int, str]): ...
    def infinity(x: float = float("inf")): ...
    def union(x: int | str): ...

    for fn in (wrong, dynamic, untyped, non_json, infinity, union):
        with pytest.raises(TypeError):
            plugin.tool(fn)
    assert not plugin.declarations


def test_nested_json_validation_and_defaults_are_isolated_per_call():
    p = Plugin("demo")
    called = []
    defaults: list[dict[str, bool | None]] = []

    @p.tool(description="Make a batch")
    def batch(
        weight: float,
        label: Literal[1, 2],
        values: list[dict[str, bool | None]] = defaults,
    ):
        called.append(label)
        values.append({"done": True})
        return values

    row = bind(p)[0]["batch"]
    run = row["handler"]
    assert row["schema"]["description"] == "Make a batch"
    args = {"weight": 1.5, "label": 1}
    assert json.loads(run({**args, "weight": 1})) == [{"done": True}]
    called.clear()
    for kw in (
        {"weight": True},
        {"weight": float("nan")},
        {"label": True},
        {"values": [{"v": 1}]},
    ):
        with pytest.raises(TypeError):
            run({**args, **kw})
    for _ in range(2):
        assert json.loads(run(args)) == [{"done": True}]
    assert called == [1, 1] and defaults == []


def test_nested_calls_restore_the_original_lease_and_check_on_return():
    p = Plugin("demo")
    saved = []

    @p.tool
    def outer():
        saved.append(current())
        result = tools["inner"]["handler"]({})
        assert current() is saved[0]
        return result

    @p.tool
    def inner():
        with pytest.raises(StaleGenerationError):
            saved[0].setting("x")
        return current().setting("y")

    @p.tool
    def revoked():
        cleanup[0]()
        return "must not escape after unload"

    tools, cleanup = bind(p)
    assert tools["outer"]["handler"]({}) == "y"
    with pytest.raises(StaleGenerationError):
        tools["revoked"]["handler"]({})


def test_bounded_services_project_host_objects_and_revoke_retained_methods():
    p = Plugin("demo")
    saved = []
    messages = [{"role": "user", "content": "hi"}]
    raw = SimpleNamespace(text="reply")
    private = {"status": "ok"}

    @p.command("ask")
    def ask(text, *, session_id):
        svc = current()
        saved.append(svc.llm.complete)
        assert svc.messaging.post(text) is False
        assert svc.messaging.inject(text)
        assert svc.redaction.redact(text, force=True) == "hidden"
        value = svc.rpc.request_client(session_id, "status")
        assert isinstance(value, dict)
        value.clear()
        assert svc.rpc.emit_to_session(session_id, "done")
        return svc.llm.complete(messages)

    def complete(payload, *, max_tokens):
        payload.clear()
        return raw

    commands = {}
    ctx = SimpleNamespace(
        plugin_id=p.name,
        on_unload=lambda f: None,
        register_command=lambda name, fn, **kw: commands.setdefault(name, fn),
        llm=SimpleNamespace(complete=complete),
        post_message=lambda text: SimpleNamespace(ok=False),
        inject_message=lambda text, role: True,
        redact_text=lambda text, force: "hidden" if force else text,
        request_client=lambda sid, name, data, timeout: private,
        emit_to_session=lambda sid, event, data: sid == "one",
    )
    p.register(ctx)
    assert commands["ask"]("question", session_id="one") == "reply"
    assert messages and private == {"status": "ok"}
    with pytest.raises(StaleGenerationError):
        saved[0]([])
