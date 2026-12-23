"""Model-provider clients that declare ``acreate``: synchronous Hermes calls reach ``create``, awaited ones ``acreate``."""

import asyncio
import os
from typing import Any

import pytest

import providers
from hermes_cli import plugins
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.test_sdk_lifecycle import _forget_mirror, _model_package

_CALLS = """
import asyncio, os, sys
from types import SimpleNamespace
from hermes_sdk import Plugin
from hermes_sdk.models import AsyncCompletions, Completions, ExternalProcess, ModelProvider

plugin = Plugin()

def reply(text):
    message = SimpleNamespace(role="assistant", content=f"{text} {os.getpid()}", tool_calls=None)
    return SimpleNamespace(id="r", model="fixture-1", object="chat.completion", created=0,
                           choices=[SimpleNamespace(index=0, finish_reason="stop", message=message)],
                           usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2))

def chunk(text, finish=None):
    delta = SimpleNamespace(role="assistant", content=text, tool_calls=None)
    return SimpleNamespace(id="c", model="fixture-1", object="chat.completion.chunk", created=0,
                           choices=[SimpleNamespace(index=0, delta=delta, finish_reason=finish)], usage=None)

class Selecting:
    def create(self, **request):
        if request.get("stream"):
            return iter([chunk(f"create {os.getpid()}"), chunk("", "stop")])
        return reply("create")

    async def acreate(self, **request):
        await asyncio.sleep(0)
        if not request.get("stream"):
            return reply("acreate")

        async def chunks():
            yield chunk(f"acreate {os.getpid()}")
            yield chunk("", "stop")
        return chunks()

class Legacy:
    async def create(self, **request):
        return reply("legacy")

class SyncAcreate(Selecting):
    def acreate(self, **request):
        return reply("sync-acreate")

def factory(completions: Completions, **flags):
    def build(**options):
        return type("Client", (), {"chat": SimpleNamespace(completions=completions), "close": lambda self: None,
                                   **flags})()
    return build

def provider(name, completions, **flags):
    return lambda services: ModelProvider(name, ExternalProcess(sys.executable, client=factory(completions, **flags)),
                                          models=("fixture-1",))

selecting: AsyncCompletions = Selecting()
plugin.model_provider(provider("sdk-calls", selecting))
plugin.model_provider(provider("sdk-legacy", Legacy(), HERMES_SKIP_ASYNC_WRAP=True))
plugin.model_provider(provider("sdk-sync-acreate", SyncAcreate()))
"""

_NAMES = ("sdk-calls", "sdk-legacy", "sdk-sync-acreate")


def _text(response: Any) -> str:
    return response.choices[0].message.content


async def _awaited(provider: str, *, stream: bool) -> str:
    from agent.auxiliary_client import async_call_llm, resolve_provider_client

    if not stream:
        return _text(await async_call_llm(provider=provider, model="fixture-1",
                                          messages=[{"role": "user", "content": "hi"}]))
    client, model = resolve_provider_client(provider, "fixture-1", async_mode=True)
    assert client is not None
    stream_reply = await client.chat.completions.create(model=model, stream=True,
                                                         messages=[{"role": "user", "content": "hi"}])
    return "".join([c.choices[0].delta.content async for c in stream_reply])


def _called(provider: str, *, stream: bool) -> str:
    from agent.auxiliary_client import call_llm, resolve_provider_client

    if not stream:
        return _text(call_llm(provider=provider, model="fixture-1", messages=[{"role": "user", "content": "hi"}]))
    client, model = resolve_provider_client(provider, "fixture-1")
    assert client is not None
    stream_reply = client.chat.completions.create(model=model, stream=True,
                                                  messages=[{"role": "user", "content": "hi"}])
    return "".join(c.choices[0].delta.content for c in stream_reply)


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_hermes_selects_create_or_acreate_by_how_it_calls(tmp_path, monkeypatch, mode):
    from agent.auxiliary_client import shutdown_cached_clients

    _model_package(tmp_path, monkeypatch, mode, _CALLS)
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            if mode == "host":
                error = providers.plugin_load_error("cli-model")
                assert all(providers.get_provider_profile(name) is None for name in _NAMES)
                assert all(name in error for name in _NAMES), error
                assert "overrides create_client()" in error and "plugins.isolation: in_process" in error
                return
            pid = os.getpid()
            for stream in (False, True):
                assert _called("sdk-calls", stream=stream) == f"create {pid}"
                assert asyncio.run(_awaited("sdk-calls", stream=stream)) == f"acreate {pid}"
            assert asyncio.run(_awaited("sdk-legacy", stream=False)) == f"legacy {pid}"
            profile = providers.get_provider_profile("sdk-sync-acreate")
            assert profile is not None
            with pytest.raises(TypeError, match="acreate must be an async def"):
                profile.create_client()
        finally:
            shutdown_cached_clients()
            for name in _NAMES:
                _forget_mirror(name)
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()
