"""Regression tests for the compression-scoped auxiliary timeout floor (#54915).

Context compression summarises large conversation histories.  When the
resolved auxiliary provider is a reasoning model (e.g. Codex / GPT-5.5) the
summary can legitimately exceed the default ``auxiliary.compression.timeout``
of 120 s, causing the stream to time out and the compressor to fall back to a
deterministic context marker — silently losing the LLM summary.

The fix layers a *bounded* timeout floor on top of the config-derived
compression timeout, while honouring the four constraints from the issue:

  * Only the ``compression`` task gets the floor (other auxiliary tasks keep
    their own timeouts).
  * An explicit per-call ``timeout=`` override is **not** floored.
  * The floor is a minimum — a config value already above it is unchanged.
  * Both the sync (``call_llm``) and async (``async_call_llm``) paths are
    covered.

These tests exercise the real ``call_llm`` / ``async_call_llm`` production
paths with a mocked LLM client and assert the timeout that actually reaches
``client.chat.completions.create``.
"""

from unittest.mock import patch, MagicMock, AsyncMock

import pytest

from agent.auxiliary_client import call_llm, async_call_llm

# The committed bounded floor for config-derived compression timeouts.
# Behaviour contract (see AGENTS.md "Behavior contracts over snapshots"):
# compression's effective timeout must be at least this when it is
# config-derived.
COMPRESSION_TIMEOUT_FLOOR = 300.0

# The default ``auxiliary.compression.timeout`` shipped in the config schema
# (hermes_cli/config.py).  Simulated here as the config-derived value.
COMPRESSION_CONFIG_TIMEOUT = 120.0


def _ok_response():
    return {"ok": True}


def _client_sync(base_url="https://api.openai.com/v1"):
    client = MagicMock()
    client.base_url = base_url
    client.chat.completions.create.return_value = _ok_response()
    return client


def _client_async(base_url="https://api.openai.com/v1"):
    client = MagicMock()
    client.base_url = base_url
    client.chat.completions.create = AsyncMock(return_value=_ok_response())
    return client


def _patches(client, *, task_timeout):
    """Common mocks: provider resolution, cached client, response validation,
    and the config-derived task timeout."""
    return (
        patch("agent.auxiliary_client._resolve_task_provider_model",
              return_value=("openai-codex", "gpt-5.5", None, None, None)),
        patch("agent.auxiliary_client._get_cached_client",
              return_value=(client, "gpt-5.5" if client is not None else None)),
        patch("agent.auxiliary_client._validate_llm_response",
              side_effect=lambda resp, _task, **_kw: resp),
        patch("agent.auxiliary_client._get_task_timeout",
              return_value=task_timeout),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(("override", "expected"), [(None, 300), (45, 45)])
async def test_auto_fallback_keeps_its_budget_on_cache_hit(async_mode, override, expected):
    from agent import auxiliary_client as aux

    url = "http://127.0.0.1:8000/v1"
    sync = _client_sync(url)
    client = _client_async(url) if async_mode else sync
    chain = [{"provider": "custom", "base_url": url, "timeout": 300}]
    with (
        patch.object(aux, "_client_cache", {}),
        patch.object(aux, "_pool_cache_hint", return_value=""),
        patch.object(aux, "_get_auxiliary_task_config", return_value={"fallback_chain": chain}),
        patch.object(aux, "_resolve_task_provider_model", return_value=("auto", None, None, None, None)),
        patch.object(aux, "_main_route_target", return_value=("nous", "primary", None, None, None)),
        patch.object(aux, "_try_main_provider_route", return_value=None),
        patch.object(aux, "_try_configured_fallback_chain",
                     return_value=(sync, "local-model", "fallback_chain[0](custom)")) as choose,
        patch.object(aux, "_to_async_client", return_value=(client, "local-model")),
        patch.object(aux, "_validate_llm_response", side_effect=lambda resp, _task, **kw: resp),
        patch.object(aux, "_get_task_timeout", return_value=60),
    ):
        for _ in range(2):
            kwargs = dict(task="compression", messages=[{"role": "user", "content": "test"}], timeout=override)
            result = await async_call_llm(**kwargs) if async_mode else call_llm(**kwargs)
            assert result == _ok_response()
        choose.assert_called_once()
        assert aux._effective_provider_for_client(client, "auto") == "custom"
        assert [c.kwargs["timeout"] for c in client.chat.completions.create.call_args_list] == [expected] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(("local_budget", "remote_budget", "override", "expected"), [
    (300, None, None, (300, COMPRESSION_TIMEOUT_FLOOR)),
    (90, None, None, (90, COMPRESSION_TIMEOUT_FLOOR)),
    (300, 180, 45, (45, 45)),
    (300, 180, None, (300, 180)),
])
async def test_unavailable_primary_resolves_timeout_per_hop(
    async_mode, local_budget, remote_budget, override, expected,
):
    """A fallback selected before dispatch owns only its own timeout, not the next hop's."""
    make_client = _client_async if async_mode else _client_sync
    local = make_client("http://127.0.0.1:10243/v1")
    local.chat.completions.create.side_effect = TimeoutError("local timeout")
    remote = make_client("https://openrouter.ai/api/v1")
    chain = [
        {"provider": "custom", "base_url": local.base_url, "timeout": local_budget},
        {"provider": "openrouter", "base_url": remote.base_url},
    ]
    if remote_budget is not None:
        chain[1]["timeout"] = remote_budget
    p1, p2, p3, p4 = _patches(None, task_timeout=60.0)
    with (
        p1, p2, p3, p4,
        patch("agent.auxiliary_client._get_auxiliary_task_config", return_value={"fallback_chain": chain}),
        patch("agent.auxiliary_client._try_configured_fallback_chain", side_effect=[
            (local, "local-model", "fallback_chain[0](custom)"),
            (remote, "remote-model", "fallback_chain[1](openrouter)"),
        ]),
        patch("agent.auxiliary_client._to_async_client", side_effect=lambda c, m, **kw: (c, m)),
    ):
        kwargs = dict(task="compression", messages=[{"role": "user", "content": "summarise"}], timeout=override)
        result = await async_call_llm(**kwargs) if async_mode else call_llm(**kwargs)

    assert result == _ok_response()
    assert tuple(c.chat.completions.create.call_args.kwargs["timeout"] for c in (local, remote)) == expected


class TestCompressionTimeoutFloorSync:
    """Sync ``call_llm`` applies the floor to config-derived compression timeouts."""

    def test_config_derived_compression_timeout_is_raised_to_floor(self):
        """Layer 1: compression with a 120 s config timeout must reach the
        client with at least the 300 s floor."""
        client = _client_sync()
        p1, p2, p3, p4 = _patches(client, task_timeout=COMPRESSION_CONFIG_TIMEOUT)
        with p1, p2, p3, p4:
            call_llm(
                task="compression",
                messages=[{"role": "user", "content": "summarise this"}],
            )
        timeout = client.chat.completions.create.call_args.kwargs["timeout"]
        assert timeout >= COMPRESSION_TIMEOUT_FLOOR, (
            f"compression timeout {timeout} should be >= floor "
            f"{COMPRESSION_TIMEOUT_FLOOR}"
        )
        assert timeout > COMPRESSION_CONFIG_TIMEOUT, (
            "the too-low config timeout must not pass through unchanged"
        )


    def test_non_compression_task_is_not_floored(self):
        """Layer 4: only ``compression`` gets the floor; another auxiliary
        task with the same low config timeout must pass it through."""
        client = _client_sync()
        low = 30.0
        p1, p2, p3, p4 = _patches(client, task_timeout=low)
        with p1, p2, p3, p4:
            call_llm(
                task="title_generation",
                messages=[{"role": "user", "content": "x"}],
            )
        timeout = client.chat.completions.create.call_args.kwargs["timeout"]
        assert timeout == low, (
            f"non-compression task timeout must stay {low}, got {timeout}"
        )

    def test_local_primary_uses_short_timeout_but_remote_fallback_keeps_floor(self):
        primary = _client_sync("http://127.0.0.1:10243/v1")
        primary.chat.completions.create.side_effect = TimeoutError("local timeout")
        fallback = _client_sync("https://openrouter.ai/api/v1")
        local_timeout = 60.0
        chain = [{
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
        }]
        p1, p2, p3, p4 = _patches(primary, task_timeout=local_timeout)
        with (
            p1, p2, p3, p4,
            patch(
                "agent.auxiliary_client._get_auxiliary_task_config",
                return_value={"fallback_chain": chain},
            ),
            patch(
                "agent.auxiliary_client._try_configured_fallback_chain",
                return_value=(
                    fallback,
                    "fallback-model",
                    "fallback_chain[0](openrouter)",
                ),
            ),
        ):
            assert call_llm(
                task="compression",
                messages=[{"role": "user", "content": "summarise"}],
            ) == _ok_response()

        primary_timeout = primary.chat.completions.create.call_args.kwargs["timeout"]
        fallback_timeout = fallback.chat.completions.create.call_args.kwargs["timeout"]
        assert primary_timeout == local_timeout
        assert fallback_timeout >= COMPRESSION_TIMEOUT_FLOOR

    @pytest.mark.parametrize("explicit", [45.0, 60.0])
    def test_explicit_call_timeout_survives_remote_fallback(self, explicit):
        primary = _client_sync("http://localhost:10243/v1")
        primary.chat.completions.create.side_effect = TimeoutError("local timeout")
        fallback = _client_sync("https://openrouter.ai/api/v1")
        chain = [{
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
        }]
        p1, p2, p3, p4 = _patches(primary, task_timeout=60.0)
        with (
            p1, p2, p3, p4,
            patch(
                "agent.auxiliary_client._get_auxiliary_task_config",
                return_value={"fallback_chain": chain},
            ),
            patch(
                "agent.auxiliary_client._try_configured_fallback_chain",
                return_value=(
                    fallback,
                    "fallback-model",
                    "fallback_chain[0](openrouter)",
                ),
            ),
        ):
            call_llm(
                task="compression",
                messages=[{"role": "user", "content": "summarise"}],
                timeout=explicit,
            )

        assert fallback.chat.completions.create.call_args.kwargs["timeout"] == explicit



class TestCompressionTimeoutFloorAsync:
    """Async ``async_call_llm`` mirrors the sync floor (Layer 2)."""

    @pytest.mark.asyncio
    async def test_async_config_derived_compression_timeout_is_raised_to_floor(self):
        client = _client_async()
        p1, p2, p3, p4 = _patches(client, task_timeout=COMPRESSION_CONFIG_TIMEOUT)
        with p1, p2, p3, p4:
            await async_call_llm(
                task="compression",
                messages=[{"role": "user", "content": "summarise this"}],
            )
        timeout = client.chat.completions.create.call_args.kwargs["timeout"]
        assert timeout >= COMPRESSION_TIMEOUT_FLOOR, (
            f"async compression timeout {timeout} should be >= floor "
            f"{COMPRESSION_TIMEOUT_FLOOR}"
        )

    @pytest.mark.asyncio
    async def test_async_explicit_per_call_timeout_is_not_floored(self):
        client = _client_async()
        explicit = 45.0
        p1, p2, p3, p4 = _patches(client, task_timeout=COMPRESSION_CONFIG_TIMEOUT)
        with p1, p2, p3, p4:
            await async_call_llm(
                task="compression",
                messages=[{"role": "user", "content": "x"}],
                timeout=explicit,
            )
        timeout = client.chat.completions.create.call_args.kwargs["timeout"]
        assert timeout == explicit

    @pytest.mark.asyncio
    async def test_async_non_compression_task_is_not_floored(self):
        client = _client_async()
        low = 30.0
        p1, p2, p3, p4 = _patches(client, task_timeout=low)
        with p1, p2, p3, p4:
            await async_call_llm(
                task="session_search",
                messages=[{"role": "user", "content": "x"}],
            )
        timeout = client.chat.completions.create.call_args.kwargs["timeout"]
        assert timeout == low

    @pytest.mark.asyncio
    async def test_local_primary_uses_short_timeout_but_remote_fallback_keeps_floor(self):
        primary = _client_async("http://[::1]:10243/v1")
        primary.chat.completions.create.side_effect = TimeoutError("local timeout")
        fallback = _client_async("https://openrouter.ai/api/v1")
        local_timeout = 60.0
        chain = [{
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
        }]
        p1, p2, p3, p4 = _patches(primary, task_timeout=local_timeout)
        with (
            p1, p2, p3, p4,
            patch(
                "agent.auxiliary_client._get_auxiliary_task_config",
                return_value={"fallback_chain": chain},
            ),
            patch(
                "agent.auxiliary_client._try_configured_fallback_chain",
                return_value=(
                    fallback,
                    "fallback-model",
                    "fallback_chain[0](openrouter)",
                ),
            ),
            patch(
                "agent.auxiliary_client._to_async_client",
                return_value=(fallback, "fallback-model"),
            ),
        ):
            assert await async_call_llm(
                task="compression",
                messages=[{"role": "user", "content": "summarise"}],
            ) == _ok_response()

        primary_timeout = primary.chat.completions.create.call_args.kwargs["timeout"]
        fallback_timeout = fallback.chat.completions.create.call_args.kwargs["timeout"]
        assert primary_timeout == local_timeout
        assert fallback_timeout >= COMPRESSION_TIMEOUT_FLOOR
