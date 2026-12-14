"""Exercise offline registrations, generation boundaries and adapter call shapes."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event
from types import SimpleNamespace

import pytest

import hermes_sdk
from hermes_sdk import (
    Plugin,
    ServiceUnavailableError,
    StaleGenerationError,
    current,
    providers,
)
from hermes_sdk.testing import RecordingContext, TestHost


def test_offline_settings_state_services_and_reload():
    p = Plugin("sample")
    saved = []

    @p.tool
    def record(text: str):
        svc = current()
        saved.append(svc.state)
        svc.write("message", {"text": text})
        msg = svc.read("message")
        assert isinstance(msg, dict)
        msg["text"] = "local change"
        svc.set_setting("seen", True)
        svc.events.emit("seen", msg)
        assert svc.messaging.post(text)
        assert svc.session.profile().name == "default"
        assert svc.session.info().surface == "test"
        with pytest.raises(ServiceUnavailableError):
            svc.llm.complete([])
        stored = svc.state.get("message")
        assert isinstance(stored, dict)
        return f"{svc.setting('prefix')}{stored['text']}"

    @p.on_unload
    def finish():
        current().write_state("cleaned", True)

    host = TestHost(settings={"prefix": "hi "})
    host.register(p)
    old = host.tools["record"]["handler"]
    assert host.invoke_tool("record", {"text": "you"}) == "hi you"
    assert host.events == [("seen", {"text": "local change"})]
    assert host.settings["seen"] and host.messages == ["you"]
    with pytest.raises(StaleGenerationError):
        saved[0].set("message", {})
    host.unload()
    host.unload()
    assert not host.tools and host.state["cleaned"]
    host.register(p)
    with pytest.raises(StaleGenerationError):
        old({"text": "old"})
    assert host.call_tool("record", text="again") == "hi again"


def test_native_declarations_are_inert_and_scoped(tmp_path):
    p = Plugin("sample")
    calls = []

    def cb(*args, **kwargs):
        calls.append(current().setting("id"))
        return calls[-1]

    p.command("hello", "Greet")(cb)
    p.cli_command("run", "Run", setup=cb)(cb)
    p.rpc("view")(cb)
    p.session_env(cb)
    p.prompt_section("last", priority=1)(cb)
    p.prompt_section("first", priority=2)(cb)
    p.idle_task("poll", interval_seconds=7200)(cb)
    p.skill("help", tmp_path)
    p.locale("en", tmp_path)

    class Example(providers.DelegationProvider):
        @property
        def name(self):
            return "example"

        def route_task(self, task, config):
            return {}

    @p.provider("delegation")
    def provider():
        cb()
        return Example()

    assert not calls
    assert p.manifest_summary()["commands"] == ["hello", "run"]
    ctx = RecordingContext("sample", settings={"id": "ok"})
    p.register(ctx)
    assert calls == ["ok"]
    assert isinstance(ctx.providers["delegation"](), Example)
    assert list(ctx.prompt_sections) == ["first", "last"]
    assert ctx.idle_tasks["poll"][1] == 7200
    assert ctx.skills["help"] == ctx.locales["en"] == tmp_path
    for fn in [
        ctx.commands["hello"],
        *ctx.cli_commands["run"],
        ctx.rpcs["view"],
        ctx.prompt_sections["first"],
        ctx.idle_tasks["poll"][0],
        ctx.session_env[0][1],
    ]:
        assert fn() == "ok"
    ctx.unload()
    with pytest.raises(StaleGenerationError):
        fn()


def test_session_env_and_idle_task_native_abi():
    p = Plugin("demo")

    @p.session_env
    def BARE(session):
        return {"BARE": session}

    p.session_env(names=["DEMO"])(lambda session: {"DEMO": session})
    p.idle_task("task", interval_seconds=3600)(lambda run: None)
    with TestHost(p) as host:
        assert [names for names, _ in host.session_env] == [("BARE",), ("DEMO",)]
        assert host.idle_tasks["task"][1] == 3600
        host.register_idle_task("direct", BARE, interval_hours=0.5)
        host.register_idle_task("legacy", BARE, interval_seconds=1800)
        assert host.idle_tasks["direct"] == host.idle_tasks["legacy"] == (BARE, 1800)


@pytest.mark.parametrize(
    "role", ["tts", "transcription", "browser", "delegation", "terminal_env", "memory"]
)
def test_offline_provider_binders_and_factories(role):
    base = providers.PROVIDER_ROLES[role]
    methods = dict.fromkeys(base.__abstractmethods__, lambda self: None)
    factory = type("Example", (base,), {**methods, "name": "example"})
    ctx = RecordingContext("demo")
    getattr(providers, f"bind_{role}")(factory)(ctx)
    assert isinstance(ctx.provider_instances[role], factory)
    suffix = "terminal_environment" if role == "terminal_env" else role
    with pytest.raises(TypeError, match=base.__name__):
        getattr(ctx, f"register_{suffix}_provider")(object())
    ctx.unload()
    assert not ctx.provider_instances

    p = Plugin("demo")
    p.provider(role, factory)
    with TestHost(p) as host:
        assert isinstance(host.provider_instances[role], factory)
    bad = Plugin("demo")
    bad.provider(role, object)
    with pytest.raises(TypeError, match=base.__name__):
        TestHost(bad)


@pytest.mark.parametrize(
    "role", ["context_engine", "secret_source", "web_search", "image_gen", "video_gen"]
)
def test_structural_views_are_not_sdk_registration_contracts(role):
    p = Plugin("demo")
    p.provider(role, object)
    with pytest.raises(hermes_sdk.HostRefusedError, match="unsupported provider role"):
        TestHost(p)


def test_hook_and_middleware_adapters_are_lazy_and_lease_bound(monkeypatch):
    p = Plugin("sample")
    hook = SimpleNamespace(name="transform_llm_output")
    request = SimpleNamespace(name="tool_request")
    execution = SimpleNamespace(name="tool_execution")
    entered, resume = Event(), Event()
    calls = []

    @p.on(hook, hold_stream=True)
    def transform(event):
        return current().setting("prefix") + event["text"]

    @p.rewrite(request)
    def change(event):
        return {"args": {"value": event["args"]["value"] + 1}}

    @p.around(execution)
    def around(event, advance):
        entered.set()
        assert resume.wait(5)
        return advance()

    def adapt(name, fn, *, active):
        calls.append(name)

        def wrapper(**kwargs):
            assert active()

            def advance():
                if not active():
                    raise asyncio.CancelledError
                return kwargs["next_call"]()

            return fn(kwargs, advance) if name == execution.name else fn(kwargs)

        return wrapper

    assert not calls
    for module in ("hooks", "middleware"):
        monkeypatch.setattr(
            hermes_sdk, module, SimpleNamespace(adapt=adapt), raising=False
        )
    host = TestHost(p, settings={"prefix": "!"})
    assert calls == [hook.name, request.name, execution.name]
    assert host.fire_hook(hook, text="hi") == ["!hi"]
    assert host.run_middleware(request, args={"value": 2}) == {"value": 3}
    terminal = []
    with ThreadPoolExecutor(1) as executor:
        result = executor.submit(
            host.run_middleware, execution, terminal.append, args={}
        )
        try:
            assert entered.wait(5)
            host.unload()
        finally:
            resume.set()
        with pytest.raises(asyncio.CancelledError):
            result.result(timeout=5)
    assert not terminal


def test_legacy_adapters_and_context_signatures(monkeypatch):
    p = Plugin("sample")
    p.on(SimpleNamespace(name="session_start"))(lambda event: event["id"])
    monkeypatch.setattr(
        hermes_sdk,
        "hooks",
        SimpleNamespace(adapt=lambda name, fn: lambda **kw: fn(kw)),
        raising=False,
    )
    p.idle_task("poll", 7200)(lambda run: None)
    p.provider("tts", lambda: "instance")
    p.prompt_section("section")(lambda session: "prompt")
    p.session_env(names=["TEST"])(lambda sid: {"TEST": sid})
    ctx = RecordingContext("sample")
    slots = {}
    monkeypatch.setattr(
        ctx,
        "register_idle_task",
        lambda name, fn, *, interval_hours: slots.update(hours=interval_hours),
    )
    monkeypatch.setattr(ctx, "register_provider", None)
    monkeypatch.setattr(
        ctx,
        "register_tts_provider",
        lambda instance: slots.setdefault("provider", instance),
        raising=False,
    )
    p.register(ctx)
    assert ctx.hooks["session_start"][0](id="abc") == "abc"
    assert slots == {"hours": 2, "provider": "instance"}
    assert ctx.session_env[0][0] == ("TEST",)
    assert ctx.prompt_sections["section"]({}) == "prompt"


def test_async_tool_and_unload_cleanup_order():
    p = Plugin("sample")
    order = []
    p.on_unload(lambda: order.append("first"))
    p.on_unload(lambda: order.append("second"))

    @p.tool
    async def echo(numbers: list[int]):
        return [current().read_state("key"), *numbers]

    with TestHost(p, state={"key": 0}) as host:
        assert json.loads(asyncio.run(host.ainvoke_tool("echo", numbers=[1]))) == [0, 1]
    assert order == ["second", "first"]


def test_sync_returning_awaitable_keeps_its_own_lease():
    p = Plugin("demo")
    saved = []

    @p.command("async")
    def command(text):
        saved.append(current())

        async def finish():
            assert current() is saved[0]
            return saved[0].setting("value")

        return finish()

    with TestHost(p, settings={"value": 5}) as host:
        result = host.commands["async"]("text")
        with pytest.raises(StaleGenerationError):
            saved[0].setting("value")
        assert asyncio.run(result) == 5
        with pytest.raises(StaleGenerationError):
            saved[0].setting("value")


def test_all_cleanup_runs_even_when_one_callback_raises():
    p = Plugin("demo")
    order = []
    p.on_unload(lambda: order.append("last"))

    @p.on_unload
    def broken():
        raise RuntimeError("failed cleanup")

    p.on_unload(lambda: order.append("first"))
    with pytest.raises(RuntimeError, match="failed cleanup"):
        with TestHost(p):
            pass
    assert order == ["first", "last"]
