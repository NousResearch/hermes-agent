"""A cron job with its own provider/model/base_url pin never walks the GLOBAL fallback chain (#100437).

Two vectors, one rule (``cron.scheduler._job_fallback_chain``, shared with delegate_task's pinned
children via ``hermes_cli.fallback_config.scoped_fallback_chain``):

- credential resolution: an AuthError / DNS blip on the pinned primary must not resolve a global
  ``fallback_providers`` entry instead;
- mid-run: the chain handed to ``AIAgent(fallback_model=...)`` is what the conversation loop's
  provider ladder walks on a 5xx/429, so a pinned job must not get the global chain.

Unpinned jobs (which store no provider/model since jobs follow the main model) keep inheriting
the chain at both points.

A chain DECLARED for cron — the job's own ``fallback_providers``, else ``cron.fallback_providers``
in config.yaml — is the one exception: a pinned job walks it at both points, so pinning a cheap
model no longer means zero failover. The unit-level matrix for that (per-job over block, ``[]``
disable, malformed entries, both call sites) lives in ``test_cron_scoped_fallback_chain.py``; the
``cron chain`` cases below prove the same through the real ``run_job``.

Drives the real ``run_job`` with AIAgent and ``resolve_runtime_provider`` mocked.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from cron import scheduler
from cron.scheduler import _CronJobConfig, _resolve_job_runtime
from hermes_cli.auth import AuthError
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

# The default install checks the repo out INSIDE the home (~/.hermes/hermes-agent). There, importing
# gateway.run makes hermes_bootstrap re-select the environment and read the install manifest beside
# the checkout (<checkout>/../manifest.json), which tests/home_io_guard.py refuses. CI checks out
# outside any Hermes home, so the run_job-driving cases below skip only on a default install.
_CHECKOUT_INSIDE_HOME = Path(__file__).resolve().parents[2].is_relative_to(Path.home() / ".hermes")
_needs_own_checkout = pytest.mark.skipif(
    _CHECKOUT_INSIDE_HOME,
    reason="checkout lives inside ~/.hermes: importing gateway.run reads the install manifest "
           "beside it, which the home I/O guard refuses (unrelated to this rule); CI runs these",
)


def _run_owned_job(job, tmp_path):
    """Run the job through the production owner bridge (cron turns execute inside the gateway
    owner, which lends its canonical store); returns run_job's ``(success, output, final,
    error)`` tuple."""
    from gateway.session_contract import SessionRef
    from gateway.session_cron import current_execution, execute
    from tests.fixtures.storage_seed import seed_session

    ref = SessionRef("test-profile", "cron-owner-session")
    admission_id = "cron-owner-admission"
    persistence = storage_handle(tmp_path)
    seed_session(persistence, ref.session_id, "cron")
    authority = SimpleNamespace(
        persistence=persistence, pending_results={},
        sessions={ref.session_id: SimpleNamespace(source=SimpleNamespace(user_id="cron-owner"))},
    )
    row = {"admission_id": admission_id, "request_id": "cron-owner-request",
           "principal_id": "cron-owner", "owner_epoch": 1, "generation": 1, "payload": {"text": ""}}
    policy = SimpleNamespace(request_json=json.dumps(
        {"cron_job": job, "extra_prompt": None, "request_id": "cron-owner-request"}))

    async def run():
        previous = current_execution()
        try:
            await execute(authority, ref, row, policy)
        except RuntimeError as exc:
            saved = authority.pending_results.get(admission_id)
            if saved is None:
                raise
            assert str(exc) == saved["result"]["cron_result"][3]
        assert current_execution() is previous
        return tuple(authority.pending_results[admission_id]["result"]["cron_result"])

    return asyncio.run(run())

_CONFIG = (
    "model:\n"
    "  default: gpt-5.6-sol\n"
    "  provider: openai-codex\n"
    "fallback_providers:\n"
    "  - provider: openrouter\n"
    "    model: z-ai/glm-5.2\n"
)
_CHAIN = [{"provider": "openrouter", "model": "z-ai/glm-5.2"}]
# A chain declared for cron: the cheap pin keeps its failover, the GLOBAL chain stays untouched.
_CONFIG_WITH_CRON = _CONFIG + (
    "cron:\n"
    "  fallback_providers:\n"
    "    - provider: deepseek\n"
    "      model: deepseek-chat\n"
)
_CRON_CHAIN = [{"provider": "deepseek", "model": "deepseek-chat"}]


def _runtime(provider):
    return {"api_key": "k", "base_url": "https://example.invalid/v1", "provider": provider,
            "api_mode": "chat_completions"}


def _run(tmp_path, job, *, primary_error=None, config=_CONFIG):
    """Run *job*; the primary resolve raises *primary_error* (if any), fallback entries succeed.
    Returns ``(success, error, requested providers, AIAgent kwargs — {} when never built)``."""
    (tmp_path / "config.yaml").write_text(config, encoding="utf-8")
    requested = []

    def resolve(**kwargs):
        requested.append(kwargs.get("requested"))
        if kwargs.get("requested") in ("openrouter", "deepseek"):
            return _runtime(kwargs["requested"])
        if primary_error is not None:
            raise primary_error
        return _runtime(kwargs.get("requested") or "openai-codex")

    with patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler._get_hermes_home", return_value=tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("hermes_cli.env_loader.load_hermes_dotenv"), \
         patch("hermes_cli.env_loader.reset_secret_source_cache"), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=resolve), \
         patch("tools.mcp_tool_discovery.discover_mcp_tools", return_value=[]), \
         patch("run_agent.AIAgent") as agent_cls:
        agent_cls.return_value.run_conversation.return_value = {"final_response": "ok"}
        success, _output, _final, error = _run_owned_job(dict(job), tmp_path)
    kwargs = agent_cls.call_args.kwargs if agent_cls.called else {}
    return success, error, requested, kwargs


def _job(**pin):
    return {"id": "pin-job", "name": "pin job", "prompt": "hi", "model": None, "provider": None,
            "base_url": None, **pin}


PINS = [
    pytest.param({"provider": "anthropic", "model": "claude-sonnet-5"}, id="provider+model"),
    pytest.param({"model": "claude-sonnet-5"}, id="model-only"),
    pytest.param({"provider": "anthropic"}, id="provider-only"),
    pytest.param({"provider": "custom", "base_url": "http://127.0.0.1:8080/v1", "model": "local"},
                 id="endpoint"),
]


@pytest.mark.parametrize("pin", PINS)
def test_pinned_job_primary_auth_failure_does_not_land_on_the_global_chain(tmp_path, pin):
    success, error, requested, agent_kwargs = _run(
        tmp_path, _job(**pin), primary_error=AuthError("No credentials stored"))
    assert success is False
    assert "No credentials stored" in (error or "")
    assert "openrouter" not in requested
    assert agent_kwargs == {}  # the job failed; nothing ran on a substituted route


def test_pinned_job_dns_blip_does_not_land_on_the_global_chain(tmp_path):
    import httpx

    success, _error, requested, agent_kwargs = _run(
        tmp_path, _job(provider="xai-oauth", model="grok-4.5"),
        primary_error=httpx.ConnectError("[Errno 8] nodename nor servname provided, or not known"))
    assert success is False
    assert set(requested) == {"xai-oauth"}  # preflight probe + real resolve; no chain entry
    assert agent_kwargs == {}


@pytest.mark.parametrize("pin", PINS)
def test_resolve_job_runtime_does_not_walk_the_chain_for_a_pinned_job(pin):
    """The resolver itself, below preflight (which can be off: ``cron.preflight: false``)."""
    jc = _CronJobConfig(cfg={"fallback_providers": list(_CHAIN)}, model=pin.get("model") or "gpt-5.6-sol",
                        model_cfg={}, cron_default_provider="")
    resolve = MagicMock(side_effect=AuthError("No credentials stored"))
    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", resolve):
        with pytest.raises(RuntimeError, match="No credentials stored"):
            _resolve_job_runtime(_job(**pin), "pin-job", jc)
    assert resolve.call_count == 1


def test_resolve_job_runtime_walks_the_chain_for_an_unpinned_job():
    jc = _CronJobConfig(cfg={"fallback_providers": list(_CHAIN)}, model="gpt-5.6-sol",
                        model_cfg={}, cron_default_provider="")

    def resolve(**kwargs):
        if kwargs.get("requested") == "openrouter":
            return _runtime("openrouter")
        raise AuthError("No credentials stored")

    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=resolve):
        runtime, model = _resolve_job_runtime(_job(), "free-job", jc)
    assert (runtime["provider"], model) == ("openrouter", "z-ai/glm-5.2")


@pytest.mark.parametrize("pin", PINS)
def test_pinned_job_agent_gets_no_runtime_fallback_ladder(tmp_path, pin):
    success, error, _requested, agent_kwargs = _run(tmp_path, _job(**pin))
    assert (success, error) == (True, None)
    assert agent_kwargs["fallback_model"] is None


def test_unpinned_job_still_walks_the_global_chain_at_resolve_time(tmp_path):
    success, error, requested, agent_kwargs = _run(
        tmp_path, _job(), primary_error=AuthError("No Codex credentials stored"))
    assert (success, error) == (True, None)
    assert requested == [None, "openrouter"]
    assert (agent_kwargs["provider"], agent_kwargs["model"]) == ("openrouter", "z-ai/glm-5.2")


def test_unpinned_job_agent_inherits_the_global_chain_mid_run(tmp_path):
    success, error, _requested, agent_kwargs = _run(tmp_path, _job())
    assert (success, error) == (True, None)
    assert agent_kwargs["fallback_model"] == _CHAIN


def test_legacy_snapshot_keys_are_not_a_pin(tmp_path):
    """Records written before jobs followed the main model carry *_snapshot keys; they follow the
    main model now, so they keep the chain too."""
    job = _job(provider_snapshot="openai-codex", model_snapshot="gpt-5.6-sol")
    success, error, _requested, agent_kwargs = _run(tmp_path, job)
    assert (success, error) == (True, None)
    assert agent_kwargs["fallback_model"] == _CHAIN


def test_pinned_job_same_provider_credential_pool_still_loads(tmp_path):
    """Credential-pool rotation stays on the pinned provider; it is not the fallback chain."""
    pool = MagicMock()
    pool.has_credentials.return_value = True
    with patch("agent.credential_pool.load_pool", return_value=pool) as load_pool:
        success, error, _requested, agent_kwargs = _run(
            tmp_path, _job(provider="anthropic", model="claude-sonnet-5"))
    assert (success, error) == (True, None)
    load_pool.assert_called_once_with("anthropic")
    assert agent_kwargs["credential_pool"] is pool
    assert agent_kwargs["fallback_model"] is None


def test_pinned_job_failure_notice_does_not_promise_a_backup(monkeypatch):
    monkeypatch.setattr(scheduler, "load_config", lambda: {"fallback_providers": list(_CHAIN)})
    phrase = scheduler._fallback_chain_phrase(_job(provider="anthropic", model="claude-sonnet-5"))
    assert "pinned" in phrase and "--unpin" in phrase
    assert "succeeded" not in phrase
    assert scheduler._fallback_chain_phrase(_job()) == "No backup provider succeeded either."


# ── a chain declared for cron: the pin keeps its failover ────────────────────────────────────────

@_needs_own_checkout
@pytest.mark.parametrize("pin", PINS)
def test_pinned_job_walks_the_declared_cron_chain_at_resolve_time(tmp_path, pin):
    """Pinned + ``cron.fallback_providers``: the run lands on the declared entry, never the global one."""
    success, error, requested, agent_kwargs = _run(
        tmp_path, _job(**pin), primary_error=AuthError("No credentials stored"),
        config=_CONFIG_WITH_CRON)
    assert (success, error) == (True, None)
    assert "openrouter" not in requested          # the GLOBAL chain stays off-limits to a pin
    assert requested[-1] == "deepseek"            # the cron-declared chain is walked
    assert (agent_kwargs["provider"], agent_kwargs["model"]) == ("deepseek", "deepseek-chat")
    assert agent_kwargs["fallback_model"] == _CRON_CHAIN


@_needs_own_checkout
def test_job_level_chain_beats_the_cron_block_end_to_end(tmp_path):
    job = _job(provider="anthropic", model="claude-sonnet-5",
               fallback_providers=[{"provider": "groq", "model": "llama-3.3-70b"}])

    def resolve(**kwargs):
        if kwargs.get("requested") == "groq":
            return _runtime("groq")
        raise AuthError("No credentials stored")

    with patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler._get_hermes_home", return_value=tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("hermes_cli.env_loader.load_hermes_dotenv"), \
         patch("hermes_cli.env_loader.reset_secret_source_cache"), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=resolve), \
         patch("tools.mcp_tool_discovery.discover_mcp_tools", return_value=[]), \
         patch("run_agent.AIAgent") as agent_cls:
        (tmp_path / "config.yaml").write_text(_CONFIG_WITH_CRON, encoding="utf-8")
        agent_cls.return_value.run_conversation.return_value = {"final_response": "ok"}
        success, _output, _final, error = _run_owned_job(dict(job), tmp_path)
    assert (success, error) == (True, None)
    assert agent_cls.call_args.kwargs["model"] == "llama-3.3-70b"
    assert agent_cls.call_args.kwargs["fallback_model"] == [
        {"provider": "groq", "model": "llama-3.3-70b"}]


@_needs_own_checkout
def test_pinned_job_without_a_declared_chain_still_fails_end_to_end(tmp_path):
    """Regression guard: the global chain alone never rescues a pinned job (unchanged behavior)."""
    success, error, requested, agent_kwargs = _run(
        tmp_path, _job(provider="anthropic", model="claude-sonnet-5"),
        primary_error=AuthError("No credentials stored"))
    assert success is False
    assert "No credentials stored" in (error or "")
    assert requested == ["anthropic"]
    assert agent_kwargs == {}


@_needs_own_checkout
def test_mid_run_ladder_carries_the_declared_cron_chain_end_to_end(tmp_path):
    success, error, _requested, agent_kwargs = _run(
        tmp_path, _job(provider="anthropic", model="claude-sonnet-5"), config=_CONFIG_WITH_CRON)
    assert (success, error) == (True, None)
    assert agent_kwargs["fallback_model"] == _CRON_CHAIN


@_needs_own_checkout
def test_declared_empty_list_disables_fallback_end_to_end(tmp_path):
    success, _error, requested, agent_kwargs = _run(
        tmp_path, _job(), primary_error=AuthError("No credentials stored"),
        config=_CONFIG + "cron:\n  fallback_providers: []\n")
    assert success is False
    assert requested == [None]
    assert agent_kwargs == {}
