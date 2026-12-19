"""Async auxiliary-call coverage for synchronous ACP-compatible chat clients."""

import asyncio
import copy
import functools
import inspect
import sys
import textwrap
import threading
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.auxiliary_client import _to_async_client, async_call_llm, call_llm
from agent.auxiliary_async_compat import _async_iter_from_sync, _acreate_compat


_ACP_MODEL = "gemini-4-hydrogen-low"


def _isolate_provider_registration(request, providers, auth):
    """Restore provider registry state after discovering a temporary user plugin."""
    registry_names = ("_REGISTRY", "_ALIASES", "_SOURCES", "_BUNDLED", "_HOME_LAYERS", "_HOST_PROFILE_MEMO")
    originals = {name: getattr(providers, name) for name in registry_names}
    snapshots = {name: value.copy() for name, value in originals.items()}
    generation = providers._REGISTRY_GENERATION
    list_cache = providers._PROVIDER_LIST_CACHE
    list_cache = list_cache.copy() if list_cache is not None else None
    auth_registry = auth.PROVIDER_REGISTRY
    auth_snapshot = dict(dict.items(auth_registry))
    auth_sync_pending = auth_registry._sync_pending
    from hermes_cli import auth_plugin_providers
    home_rows = auth_plugin_providers._HOME_ROWS
    home_rows_snapshot = home_rows.copy()
    mirrored = auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS
    mirrored_snapshot = mirrored.copy()

    def restore():
        for name, original in originals.items():
            current = getattr(providers, name)
            if current is not original:
                current.clear()
                current.update(snapshots[name])
            original.clear()
            original.update(snapshots[name])
            setattr(providers, name, original)
        providers._REGISTRY_GENERATION = generation
        providers._PROVIDER_LIST_CACHE = list_cache
        current_auth = auth.PROVIDER_REGISTRY
        if current_auth is not auth_registry:
            dict.clear(current_auth)
            dict.update(current_auth, auth_snapshot)
        dict.clear(auth_registry)
        dict.update(auth_registry, auth_snapshot)
        auth_registry._sync_pending = auth_sync_pending
        auth.PROVIDER_REGISTRY = auth_registry
        home_rows.clear()
        home_rows.update(home_rows_snapshot)
        mirrored.clear()
        mirrored.update(mirrored_snapshot)

    request.addfinalizer(restore)
    return restore


def _acp_completion(content: str = "from ACP") -> SimpleNamespace:
    return SimpleNamespace(
        id="acp-completion", model=_ACP_MODEL,
        choices=[SimpleNamespace(
            index=0, finish_reason="stop",
            message=SimpleNamespace(role="assistant", content=content, tool_calls=None),
        )],
        usage=SimpleNamespace(prompt_tokens=2, completion_tokens=3, total_tokens=5),
    )


def _sync_acp_client():
    from agent.acp_openai_bridge import completion_to_stream_chunks

    class ACPClient:
        HERMES_SKIP_ASYNC_WRAP = True
        api_key = "acp-test-key"
        base_url = "acp://test"

        def __init__(self):
            self.calls = []
            self.call_threads = []
            self.metadata = {"transport": "stdio"}
            self._hermes_aux_effective_provider = "agy-acp"
            self._hermes_aux_backend_provider = "agy-acp"
            self.closed = False
            self.chat = SimpleNamespace(
                transport="ACP chat facade",
                completions=SimpleNamespace(
                    create=self._create_chat_completion,
                    metadata={"wire": "OpenAI-shaped"},
                ),
            )

        def _create_chat_completion(self, **kwargs):
            self.calls.append(kwargs)
            self.call_threads.append(threading.get_ident())
            response = _acp_completion()
            return completion_to_stream_chunks(response) if kwargs.get("stream") else response

        def close(self):
            self.closed = True

    return ACPClient()


class TestSyncACPAsyncCompatibility:
    def test_to_async_client_wraps_marked_sync_client_and_proxies_metadata(self):
        client = _sync_acp_client()
        async_client, model = _to_async_client(client, _ACP_MODEL)

        assert async_client is not client
        assert model == _ACP_MODEL
        assert inspect.iscoroutinefunction(async_client.chat.completions.create)
        assert async_client.api_key == client.api_key
        assert async_client.base_url == client.base_url
        assert async_client.metadata is client.metadata
        assert async_client._hermes_aux_effective_provider == "agy-acp"
        assert async_client._hermes_aux_backend_provider == "agy-acp"
        assert async_client.chat.transport == client.chat.transport
        assert async_client.chat.completions.metadata is client.chat.completions.metadata
        assert async_client.HERMES_SKIP_ASYNC_WRAP is True
        assert not inspect.iscoroutinefunction(client.chat.completions.create)

        async_client.close()
        assert client.closed is True

    def test_async_proxy_can_be_shallow_copied(self):
        client = _sync_acp_client()
        async_client, _ = _to_async_client(client, _ACP_MODEL)

        copied = copy.copy(async_client)

        assert copied is not async_client
        assert copied._sync_client is client
        assert inspect.iscoroutinefunction(copied.chat.completions.create)

    def test_to_async_client_leaves_marked_coroutine_create_unchanged(self):
        class AsyncACPClient:
            HERMES_SKIP_ASYNC_WRAP = True

            def __init__(self):
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create),
                )

            async def _create(self, **_kwargs):
                return _acp_completion()

        client = AsyncACPClient()
        async_client, model = _to_async_client(client, _ACP_MODEL)
        assert async_client is client
        assert model == _ACP_MODEL

    @pytest.mark.asyncio
    async def test_to_async_client_keeps_sdk_rebuild_for_clients_without_marker(self, monkeypatch):
        from openai import AsyncOpenAI, OpenAI

        monkeypatch.setattr("agent.auxiliary_client._openai_http_client_kwargs", lambda *_args, **_kwargs: {})
        client = OpenAI(api_key="test-key", base_url="https://api.openai.com/v1")
        async_client = None
        try:
            async_client, model = _to_async_client(client, _ACP_MODEL)
            assert isinstance(async_client, AsyncOpenAI)
            assert async_client is not client
            assert model == _ACP_MODEL
        finally:
            if async_client is not None:
                await async_client.close()
            client.close()

    @pytest.mark.asyncio
    async def test_wrapped_sync_stream_offloads_iteration_and_closes(self):
        caller_thread = threading.get_ident()
        create_threads = []
        iterator_threads = []
        iteration_threads = []
        owner_closed = []

        class SyncIterator:
            def __init__(self):
                self.items = iter(("one", "two"))

            def __iter__(self):
                return self

            def __next__(self):
                iteration_threads.append(threading.get_ident())
                return next(self.items)

        class StreamOwner:
            def __iter__(self):
                iterator_threads.append(threading.get_ident())
                return SyncIterator()

            def close(self):
                owner_closed.append(True)

        client = _sync_acp_client()
        stream = StreamOwner()

        def create(**_kwargs):
            create_threads.append(threading.get_ident())
            return stream

        client.chat.completions.create = create
        async_client, _ = _to_async_client(client, _ACP_MODEL)
        chunks = await async_client.chat.completions.create(stream=True)
        assert [chunk async for chunk in chunks] == ["one", "two"]
        assert create_threads[0] != caller_thread
        assert iterator_threads and iterator_threads[0] != caller_thread
        assert iteration_threads and all(thread != caller_thread for thread in iteration_threads)
        assert owner_closed == [True]

    @pytest.mark.asyncio
    async def test_sync_stream_falls_back_to_closing_its_iterator(self):
        iterator_closed = []

        class SyncIterator:
            def __init__(self):
                self.items = iter(("one",))

            def __iter__(self):
                return self

            def __next__(self):
                return next(self.items)

            def close(self):
                iterator_closed.append(True)

        class StreamOwner:
            def __iter__(self):
                return SyncIterator()

        chunks = _async_iter_from_sync(StreamOwner())
        assert [chunk async for chunk in chunks] == ["one"]
        assert iterator_closed == [True]

    @pytest.mark.asyncio
    async def test_read_error_identity_survives_owner_cleanup_error(self):
        read_error = RuntimeError("stream read failed")
        close_error = RuntimeError("stream close failed")
        owner_closed = []
        iterator_closed = []

        class SyncIterator:
            def __iter__(self):
                return self

            def __next__(self):
                raise read_error

            def close(self):
                iterator_closed.append(True)

        class StreamOwner:
            def __iter__(self):
                return SyncIterator()

            def close(self):
                owner_closed.append(True)
                raise close_error

        with pytest.raises(RuntimeError, match="stream read failed") as caught:
            async for _chunk in _async_iter_from_sync(StreamOwner()):
                pass

        assert caught.value is read_error
        assert owner_closed == [True]
        assert iterator_closed == []

    @pytest.mark.asyncio
    async def test_read_error_identity_survives_iterator_close_error(self):
        read_error = RuntimeError("iterator read failed")
        close_error = RuntimeError("iterator close failed")
        closed = []

        class SyncStream:
            def __iter__(self):
                return self

            def __next__(self):
                raise read_error

            def close(self):
                closed.append(True)
                raise close_error

        with pytest.raises(RuntimeError, match="iterator read failed") as caught:
            async for _chunk in _async_iter_from_sync(SyncStream()):
                pass

        assert caught.value is read_error
        assert closed == [True]

    @pytest.mark.asyncio
    async def test_cancel_during_blocked_generator_next_returns_before_read_finishes(self):
        read_started = threading.Event()
        release_read = threading.Event()
        generator_closed = threading.Event()
        close_count = []

        def gen():
            try:
                read_started.set()
                if not release_read.wait(timeout=5):
                    raise TimeoutError("test did not release blocked next()")
                yield "chunk"
            finally:
                close_count.append(True)
                generator_closed.set()

        async def consume():
            async for _chunk in _async_iter_from_sync(gen()):
                pass

        task = asyncio.create_task(consume())
        try:
            assert await asyncio.to_thread(read_started.wait, 2)
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=2)
            assert task in done, "cancellation waited for blocked synchronous next()"
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not generator_closed.is_set()
        finally:
            release_read.set()
            if not task.done():
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        assert await asyncio.to_thread(generator_closed.wait, 2)
        assert close_count == [True]

    @pytest.mark.asyncio
    async def test_wait_for_timeout_returns_before_blocked_next_finishes(self):
        read_started = threading.Event()
        release_read = threading.Event()
        generator_closed = threading.Event()
        close_count = []

        def gen():
            try:
                read_started.set()
                if not release_read.wait(timeout=5):
                    raise TimeoutError("test did not release blocked next()")
                yield "chunk"
            finally:
                close_count.append(True)
                generator_closed.set()

        async def consume():
            async for _chunk in _async_iter_from_sync(gen()):
                pass

        consume_task = asyncio.create_task(consume())
        wait_task = None
        try:
            # The timeout must start only once next() is blocked inside the
            # generator; on a loaded runner the two executor hops before it can
            # take longer than the timeout itself.
            assert await asyncio.to_thread(read_started.wait, 2)
            wait_task = asyncio.create_task(asyncio.wait_for(consume_task, timeout=0.05))
            done, _ = await asyncio.wait({wait_task}, timeout=2)
            assert wait_task in done, "wait_for timeout waited for blocked synchronous next()"
            with pytest.raises(asyncio.TimeoutError):
                await wait_task
            assert not generator_closed.is_set()
        finally:
            release_read.set()
            for pending in (wait_task, consume_task):
                if pending is not None and not pending.done():
                    with suppress(asyncio.TimeoutError, asyncio.CancelledError, TimeoutError):
                        await pending

        assert await asyncio.to_thread(generator_closed.wait, 2)
        assert close_count == [True]

    @pytest.mark.asyncio
    async def test_double_cancel_during_blocked_iter_closes_once_after_initialization(self):
        iter_started = threading.Event()
        release_iter = threading.Event()
        owner_closed = threading.Event()
        close_count = []

        class BlockingIterable:
            def __iter__(self):
                iter_started.set()
                if not release_iter.wait(timeout=5):
                    raise TimeoutError("test did not release blocked iter()")
                return iter(())

            def close(self):
                close_count.append(True)
                owner_closed.set()

        async def consume():
            async for _chunk in _async_iter_from_sync(BlockingIterable()):
                pass

        task = asyncio.create_task(consume())
        try:
            assert await asyncio.to_thread(iter_started.wait, 2)
            task.cancel()
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=2)
            assert task in done, "double cancellation waited for blocked synchronous iter()"
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not owner_closed.is_set()
        finally:
            release_iter.set()
            if not task.done():
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        assert await asyncio.to_thread(owner_closed.wait, 2)
        assert close_count == [True]

    @pytest.mark.asyncio
    async def test_sync_create_returning_awaitable_is_awaited_for_plain_response(self):
        caller_thread = threading.get_ident()
        create_threads = []
        response = _acp_completion("awaited response")

        async def async_implementation(**_kwargs):
            return response

        @functools.wraps(async_implementation)
        def decorated_sync_create(**kwargs):
            create_threads.append(threading.get_ident())
            return async_implementation(**kwargs)

        assert not inspect.iscoroutinefunction(decorated_sync_create)
        result = await _acreate_compat(decorated_sync_create, {"stream": False})

        assert result is response
        assert create_threads and create_threads[0] != caller_thread

    @pytest.mark.asyncio
    async def test_sync_create_returning_awaitable_is_awaited_for_async_stream(self):
        caller_thread = threading.get_ident()
        create_threads = []

        async def async_implementation(**_kwargs):
            async def chunks():
                yield "one"
                yield "two"

            return chunks()

        @functools.wraps(async_implementation)
        def decorated_sync_create(**kwargs):
            create_threads.append(threading.get_ident())
            return async_implementation(**kwargs)

        assert not inspect.iscoroutinefunction(decorated_sync_create)
        chunks = await _acreate_compat(decorated_sync_create, {"stream": True})

        assert [chunk async for chunk in chunks] == ["one", "two"]
        assert create_threads and create_threads[0] != caller_thread

    @pytest.mark.asyncio
    async def test_async_call_llm_handles_sync_acp_client(self):
        sync_client = _sync_acp_client()
        client, _ = _to_async_client(sync_client, _ACP_MODEL)
        caller_thread = threading.get_ident()
        with (
            patch("agent.auxiliary_client._get_cached_client", return_value=(client, _ACP_MODEL)),
            patch("agent.auxiliary_client._resolve_task_provider_model",
                  return_value=("custom", _ACP_MODEL, None, None, None)),
            patch("agent.auxiliary_client._try_configured_fallback_chain") as mock_chain,
        ):
            result = await async_call_llm(
                task="vision", messages=[{"role": "user", "content": "inspect"}],
            )

        assert result.choices[0].message.content == "from ACP"
        assert sync_client.calls[0].get("stream") is not True
        assert sync_client.call_threads[0] != caller_thread
        mock_chain.assert_not_called()

    @pytest.mark.asyncio
    async def test_async_call_llm_handles_sync_acp_stream(self):
        sync_client = _sync_acp_client()
        client, _ = _to_async_client(sync_client, _ACP_MODEL)
        caller_thread = threading.get_ident()
        with (
            patch("agent.auxiliary_client._get_cached_client", return_value=(client, _ACP_MODEL)),
            patch("agent.auxiliary_client._resolve_task_provider_model",
                  return_value=("custom", _ACP_MODEL, None, None, None)),
            patch("agent.auxiliary_client._provider_requires_stream", return_value=True),
            patch("agent.auxiliary_client._try_configured_fallback_chain") as mock_chain,
        ):
            result = await async_call_llm(
                task="vision", messages=[{"role": "user", "content": "inspect"}],
            )

        assert sync_client.calls[0]["stream"] is True
        assert sync_client.calls[0]["stream_options"] == {"include_usage": True}
        assert result.choices[0].message.content == "from ACP"
        assert result.usage.total_tokens == 5
        assert sync_client.call_threads[0] != caller_thread
        mock_chain.assert_not_called()

    def test_call_llm_handles_same_sync_acp_client(self):
        client = _sync_acp_client()
        _to_async_client(client, _ACP_MODEL)
        with (
            patch("agent.auxiliary_client._get_cached_client", return_value=(client, _ACP_MODEL)),
            patch("agent.auxiliary_client._resolve_task_provider_model",
                  return_value=("custom", _ACP_MODEL, None, None, None)),
            patch("agent.auxiliary_client._try_configured_fallback_chain") as mock_chain,
            patch("agent.auxiliary_client._to_async_client") as mock_to_async,
        ):
            result = call_llm(task="vision", messages=[{"role": "user", "content": "inspect"}])

        assert result.choices[0].message.content == "from ACP"
        assert client.calls[0].get("stream") is not True
        mock_chain.assert_not_called()
        mock_to_async.assert_not_called()

    @pytest.mark.asyncio
    async def test_resolver_routes_registered_external_process_client_through_async_seam(
        self, tmp_path, monkeypatch, request,
    ):
        from agent.auxiliary_client import resolve_provider_client
        import providers
        from hermes_cli import auth

        home = tmp_path / "hermes"
        monkeypatch.setenv("HERMES_HOME", str(home))
        cleanup_registration = _isolate_provider_registration(request, providers, auth)
        provider = "aux-async-compat-regression"
        plugin = home / "plugins" / "model-providers" / provider
        plugin.mkdir(parents=True)
        (plugin / "plugin.yaml").write_text(
            f"name: {provider}\nkind: model-provider\nversion: 0.1.0\n",
            encoding="utf-8",
        )
        (plugin / "__init__.py").write_text(textwrap.dedent(f"""\
            import threading
            from types import SimpleNamespace

            from providers import register_provider
            from providers.base import ProviderProfile


            class _PrivateClient:
                HERMES_SKIP_ASYNC_WRAP = True

                def __init__(self, **_kwargs):
                    self.calls = []
                    self.call_threads = []
                    self.closed = False
                    self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

                def _create(self, **kwargs):
                    self.calls.append(kwargs)
                    self.call_threads.append(threading.get_ident())
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(
                            role="assistant", content="resolved through the provider registry"))],
                        usage=SimpleNamespace(total_tokens=5),
                    )

                def close(self):
                    self.closed = True


            class _PrivateProfile(ProviderProfile):
                def create_client(self, **kwargs):
                    return _PrivateClient(**kwargs)


            register_provider(_PrivateProfile(
                name={provider!r}, auth_type="external_process", base_url="acp://async-compat",
                process_command={sys.executable!r}, static_models=("probe-model",),
            ))
        """), encoding="utf-8")

        assert providers.get_provider_profile(provider) is not None
        async_client, model = resolve_provider_client(
            provider, model="probe-model", async_mode=True,
        )
        assert async_client is not None
        assert model == "probe-model"
        assert inspect.iscoroutinefunction(async_client.chat.completions.create)
        caller_thread = threading.get_ident()
        try:
            response = await async_client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": "inspect"}],
                stream=False,
            )
        finally:
            async_client.close()

        assert response.choices[0].message.content == "resolved through the provider registry"
        assert async_client.calls[0]["stream"] is False
        assert async_client.call_threads[0] != caller_thread
        assert async_client.closed is True
        cleanup_registration()
        assert provider not in providers._REGISTRY

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream_only", [False, True], ids=["stream-false", "stream-true"])
    async def test_async_call_llm_resolves_real_acp_client_for_vision(self, tmp_path, monkeypatch, request, stream_only):
        import providers
        from agent.acp_client import ACPClient
        from agent import auxiliary_client
        from hermes_cli import auth

        home = tmp_path / "hermes"
        monkeypatch.setenv("HERMES_HOME", str(home))
        cleanup_registration = _isolate_provider_registration(request, providers, auth)
        provider = f"aux-async-compat-{tmp_path.name.replace('-', '')}-{int(stream_only)}"
        plugin = home / "plugins" / "model-providers" / provider
        plugin.mkdir(parents=True)
        peer = tmp_path / "fake_acp_peer.py"
        peer.write_text(textwrap.dedent("""\
            import json
            import sys

            for line in sys.stdin:
                request = json.loads(line)
                method = request.get("method")
                if method == "initialize":
                    result = {"protocolVersion": 1}
                elif method == "session/new":
                    result = {"sessionId": "s1"}
                elif method == "session/prompt":
                    print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "hello"}}}}), flush=True)
                    result = {"stopReason": "end_turn"}
                else:
                    result = {}
                print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
        """), encoding="utf-8")
        (plugin / "plugin.yaml").write_text(
            f"name: {provider}\nkind: model-provider\nversion: 0.1.0\n", encoding="utf-8",
        )
        (plugin / "__init__.py").write_text(textwrap.dedent(f"""\
            import sys

            from agent.acp_client import ACPClient
            from providers import register_provider
            from providers.base import ProviderProfile


            class _RecordingACPClient(ACPClient):
                def __init__(self, **kwargs):
                    super().__init__(**kwargs)
                    self.stream_flags = []

                def _create_chat_completion(self, *, stream=False, **kwargs):
                    self.stream_flags.append(stream)
                    return super()._create_chat_completion(stream=stream, **kwargs)


            class _ACPProfile(ProviderProfile):
                def create_client(self, **kwargs):
                    return _RecordingACPClient(
                        command=kwargs.get("command") or {sys.executable!r},
                        args=kwargs.get("args") or [{str(peer)!r}],
                        acp_cwd={str(tmp_path)!r},
                        api_key=kwargs.get("api_key"), base_url=kwargs.get("base_url"),
                    )


            register_provider(_ACPProfile(
                name={provider!r}, auth_type="external_process", base_url="acp://async-compat-vision-test",
                process_command={sys.executable!r}, process_args=({str(peer)!r},),
                supports_streaming=True, fallback_models=("probe-model",),
            ))
        """), encoding="utf-8")
        stream_urls = "['acp://async-compat-vision-test']" if stream_only else "[]"
        (home / "config.yaml").write_text(textwrap.dedent(f"""\
            auxiliary:
              vision:
                provider: {provider}
                model: probe-model
              stream_only_base_urls: {stream_urls}
        """), encoding="utf-8")
        monkeypatch.setattr(auxiliary_client, "_client_cache", {})

        try:
            response = await async_call_llm(
                task="vision", messages=[{"role": "user", "content": "inspect"}],
            )
            assert response.choices[0].message.content == "hello"
            cached_clients = [entry[0] for entry in auxiliary_client._client_cache.values()]
            assert len(cached_clients) == 1
            adapted = cached_clients[0]
            native_client = adapted._sync_client
            assert isinstance(native_client, ACPClient)
            assert native_client.stream_flags == [stream_only]
            assert native_client._acp_command == sys.executable
            assert native_client._acp_args == [str(peer)]
        finally:
            for client, _default_model, _loop in auxiliary_client._client_cache.values():
                client.close()
        cleanup_registration()
        assert provider not in providers._REGISTRY

    @pytest.mark.asyncio
    async def test_async_call_llm_propagates_sync_acp_create_error(self):
        error = RuntimeError("ACP create failed")
        sync_client = _sync_acp_client()
        sync_client.chat.completions.create = MagicMock(side_effect=error)
        client, _ = _to_async_client(sync_client, _ACP_MODEL)

        with (
            patch("agent.auxiliary_client._get_cached_client", return_value=(client, _ACP_MODEL)),
            patch("agent.auxiliary_client._resolve_task_provider_model",
                  return_value=("custom", _ACP_MODEL, None, None, None)),
            patch("agent.auxiliary_client._try_configured_fallback_chain", return_value=(None, None, "")),
            pytest.raises(RuntimeError, match="ACP create failed") as caught,
        ):
            await async_call_llm(task="vision", messages=[{"role": "user", "content": "inspect"}])

        assert caught.value is error
