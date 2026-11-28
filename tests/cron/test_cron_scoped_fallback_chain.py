"""A cron job keeps its explicit cheap-model pin AND still fails over across providers.

``cron.scheduler._job_fallback_chain`` is the single source of the chain for a cron run. With
nothing declared it keeps the pre-existing rule: a job pinned to its own ``provider`` / ``model`` /
``base_url`` never borrows the GLOBAL ``fallback_providers`` chain, an unpinned job inherits it.
What a pinned job MAY walk is a chain DECLARED for cron — the job's own ``fallback_providers``,
else the ``cron.fallback_providers`` config block — so pinning a cheap model no longer means zero
failover. Declared values go through ``hermes_cli.fallback_config.scoped_fallback_chain``, the
helper a pinned delegation child already uses: malformed entries are dropped rather than raised and
``fallback_providers: []`` disables fallback.

Both call sites are covered, because both must answer the same: ``_resolve_job_runtime``
(credential resolution, before any agent exists) and ``_resolve_cron_agent_setup`` (the mid-run
ladder handed to ``AIAgent(fallback_model=...)``).
"""

import pytest
from unittest.mock import MagicMock, patch

from cron import scheduler
from cron.scheduler import _CronJobConfig, _resolve_job_runtime
from hermes_cli.auth import AuthError

CHEAP = {"provider": "deepseek", "model": "deepseek-chat"}
SECOND = {"provider": "openrouter", "model": "z-ai/glm-5.2"}
JOB_CHAIN = [{"provider": "groq", "model": "llama-3.3-70b"}]
GLOBAL_CHAIN = [dict(SECOND)]

PINS = [
    pytest.param({"provider": "anthropic", "model": "claude-sonnet-5"}, id="provider+model"),
    pytest.param({"provider": None, "model": "claude-sonnet-5"}, id="model-only"),
    pytest.param({"provider": "anthropic", "model": None}, id="provider-only"),
    pytest.param({"provider": "custom", "model": "local",
                  "base_url": "http://127.0.0.1:8080/v1"}, id="endpoint"),
]


def _job(pin: bool = True, **extra) -> dict:
    job = {"id": "cheap-pin", "name": "cheap pin", "prompt": "hi", "model": "claude-sonnet-5",
           "provider": "anthropic", "base_url": None}
    if not pin:
        job.update(model=None, provider=None)
    job.update(extra)
    return job


def _cfg(*, cron=None, global_chain=True) -> dict:
    cfg: dict = {}
    if global_chain:
        cfg["fallback_providers"] = [dict(SECOND)]
    if cron is not None:
        cfg["cron"] = cron
    return cfg


def _runtime(provider: str) -> dict:
    return {"api_key": "k", "base_url": "https://example.invalid/v1", "provider": provider,
            "api_mode": "chat_completions"}


# ── the resolver: per-job > cron block > nothing declared ─────────────────────────────────────────

@pytest.mark.parametrize("pin", PINS)
def test_pinned_job_walks_the_cron_block_chain(pin):
    """Pinned + ``cron.fallback_providers`` -> that chain, not the global one."""
    job = _job(**pin)
    cfg = _cfg(cron={"fallback_providers": [dict(CHEAP)]})
    assert scheduler._job_fallback_chain(job, cfg) == [CHEAP]


def test_job_level_chain_beats_the_cron_block():
    job = _job(fallback_providers=[dict(JOB_CHAIN[0])])
    cfg = _cfg(cron={"fallback_providers": [dict(CHEAP)]})
    assert scheduler._job_fallback_chain(job, cfg) == JOB_CHAIN


@pytest.mark.parametrize("cfg", [
    pytest.param({"fallback_providers": [dict(SECOND)]}, id="global-only"),
    pytest.param({}, id="empty-config"),
    pytest.param({"fallback_providers": [dict(SECOND)], "cron": {}}, id="cron-empty"),
    pytest.param({"fallback_providers": [dict(SECOND)],
                  "cron": {"fallback_providers": None}}, id="cron-null"),
    pytest.param({"fallback_providers": [dict(SECOND)], "cron": "not-a-dict"}, id="cron-not-a-dict"),
])
def test_pinned_job_with_no_declared_chain_gets_none(cfg):
    """Regression guard: nothing declared keeps today's behavior exactly (never the global chain)."""
    assert scheduler._job_fallback_chain(_job(), cfg) is None


@pytest.mark.parametrize("pinned", [True, False])
@pytest.mark.parametrize("where", ["job", "cron"])
def test_declared_empty_list_disables_fallback(pinned, where):
    """``fallback_providers: []`` is an explicit disable, at either level, pinned or not."""
    if where == "job":
        job, cfg = _job(pin=pinned, fallback_providers=[]), _cfg(cron={"fallback_providers": [dict(CHEAP)]})
    else:
        job, cfg = _job(pin=pinned), _cfg(cron={"fallback_providers": []})
    assert scheduler._job_fallback_chain(job, cfg) is None


def test_unpinned_job_still_inherits_the_global_chain():
    assert scheduler._job_fallback_chain(_job(pin=False), _cfg()) == GLOBAL_CHAIN


def test_unpinned_job_prefers_its_declared_cron_chain_over_the_global_one():
    cfg = _cfg(cron={"fallback_providers": [dict(CHEAP)]})
    assert scheduler._job_fallback_chain(_job(pin=False), cfg) == [CHEAP]


def test_declared_single_dict_is_normalized_like_the_global_chain():
    """Legacy single-entry shape (a bare dict) is accepted by the canonical normalizer."""
    cfg = _cfg(cron={"fallback_providers": dict(CHEAP)})
    assert scheduler._job_fallback_chain(_job(), cfg) == [CHEAP]


# ── normalization: malformed declared entries are dropped, never raised ───────────────────────────

def test_malformed_declared_entries_are_dropped_not_raised():
    declared = [
        {"provider": "deepseek"},                      # no model
        {"model": "deepseek-chat"},                    # no provider
        "openrouter",                                   # not a mapping
        None,
        7,
        {"provider": "  ", "model": "x"},              # blank provider
        {"provider": " deepseek ", "model": " deepseek-chat ", "base_url": "https://fb.invalid/v1/"},
    ]
    cfg = _cfg(cron={"fallback_providers": declared})
    assert scheduler._job_fallback_chain(_job(), cfg) == [
        {"provider": "deepseek", "model": "deepseek-chat", "base_url": "https://fb.invalid/v1"},
    ]


def test_entirely_malformed_declared_chain_keeps_the_pinned_default():
    """Nothing usable left -> the pinned default (None), not a crash and not the global chain."""
    cfg = _cfg(cron={"fallback_providers": [{"provider": "deepseek"}, "nope"]})
    assert scheduler._job_fallback_chain(_job(), cfg) is None
    assert scheduler._job_fallback_chain(_job(pin=False), cfg) == GLOBAL_CHAIN


# ── call site 1: credential resolution ───────────────────────────────────────────────────────────

def _jc(cfg: dict, model: str = "claude-sonnet-5") -> _CronJobConfig:
    return _CronJobConfig(cfg=cfg, model=model, model_cfg={}, cron_default_provider="")


def test_resolution_walks_the_declared_cron_chain_for_a_pinned_job():
    resolve = MagicMock(side_effect=[AuthError("No credentials stored"), _runtime("deepseek")])
    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", resolve):
        runtime, model = _resolve_job_runtime(
            _job(), "cheap-pin", _jc(_cfg(cron={"fallback_providers": [dict(CHEAP)]})))
    assert (runtime["provider"], model) == ("deepseek", "deepseek-chat")
    assert resolve.call_count == 2
    assert "deepseek" in runtime["_fallback_notice"]


def test_resolution_does_not_walk_the_global_chain_for_a_pinned_job():
    resolve = MagicMock(side_effect=AuthError("No credentials stored"))
    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", resolve):
        with pytest.raises(RuntimeError, match="No credentials stored"):
            _resolve_job_runtime(_job(), "cheap-pin", _jc(_cfg()))
    assert resolve.call_count == 1


def test_resolution_prefers_the_job_level_chain_over_the_cron_block():
    resolve = MagicMock(side_effect=[AuthError("No credentials stored"), _runtime("groq")])
    cfg = _cfg(cron={"fallback_providers": [dict(CHEAP)]})
    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", resolve):
        runtime, model = _resolve_job_runtime(
            _job(fallback_providers=[dict(JOB_CHAIN[0])]), "cheap-pin", _jc(cfg))
    assert (runtime["provider"], model) == ("groq", "llama-3.3-70b")


# ── call site 2: the mid-run ladder, and parity between the two ──────────────────────────────────

def _setup(job: dict, cfg: dict):
    """``_resolve_cron_agent_setup`` with the provider mocked: the AIAgent kwargs source."""
    with patch("hermes_cli.runtime_provider.resolve_runtime_provider",
               return_value=_runtime(str(job.get("provider") or "openai-codex"))), \
         patch("tools.mcp_tool_discovery.discover_mcp_tools", return_value=[]):
        return scheduler._resolve_cron_agent_setup(
            dict(job), str(job.get("id")), str(job.get("name")), _jc(cfg))


@pytest.mark.parametrize("job,cfg", [
    pytest.param(_job(), _cfg(cron={"preflight": False, "fallback_providers": [dict(CHEAP)]}),
                 id="pinned+ cron chain"),
    pytest.param(_job(), _cfg(cron={"preflight": False}), id="pinned, nothing declared"),
    pytest.param(_job(fallback_providers=[dict(JOB_CHAIN[0])]),
                 _cfg(cron={"preflight": False, "fallback_providers": [dict(CHEAP)]}),
                 id="job chain over cron chain"),
    pytest.param(_job(pin=False), _cfg(cron={"preflight": False, "fallback_providers": []}),
                 id="unpinned, declared disable"),
    pytest.param(_job(pin=False), _cfg(cron={"preflight": False}), id="unpinned, inherits global"),
])
def test_mid_run_ladder_is_the_resolvers_chain(job, cfg):
    """One rule, two call sites: the ladder handed to AIAgent is ``_job_fallback_chain``'s answer."""
    assert _setup(job, cfg).fallback_model == scheduler._job_fallback_chain(dict(job), cfg)


def test_mid_run_ladder_carries_the_declared_chain_for_a_pinned_job():
    setup = _setup(_job(), _cfg(cron={"preflight": False, "fallback_providers": [dict(CHEAP)]}))
    assert setup.fallback_model == [CHEAP]


# ── operator-facing failure notice ───────────────────────────────────────────────────────────────

def test_pinned_job_with_a_declared_chain_never_claims_no_fallback(monkeypatch):
    monkeypatch.setattr(scheduler, "load_config", lambda: _cfg(cron={"fallback_providers": [dict(CHEAP)]}))
    phrase = scheduler._fallback_chain_phrase(_job())
    assert phrase == "No backup provider succeeded either."
    assert "--unpin" not in phrase


def test_pinned_job_without_a_declared_chain_keeps_the_pinned_wording(monkeypatch):
    monkeypatch.setattr(scheduler, "load_config", lambda: _cfg())
    phrase = scheduler._fallback_chain_phrase(_job())
    assert "pinned" in phrase and "--unpin" in phrase
    assert "succeeded" not in phrase


@pytest.mark.parametrize("pinned", [True, False])
def test_disabled_declared_chain_is_reported_as_disabled(monkeypatch, pinned):
    monkeypatch.setattr(scheduler, "load_config", lambda: _cfg(cron={"fallback_providers": []}))
    phrase = scheduler._fallback_chain_phrase(_job(pin=pinned))
    assert "disabled" in phrase
    assert "succeeded" not in phrase


def test_unreadable_config_keeps_the_pinned_wording_and_fails_open_otherwise(monkeypatch):
    def _raise():
        raise RuntimeError("config unreadable")

    monkeypatch.setattr(scheduler, "load_config", _raise)
    assert "--unpin" in scheduler._fallback_chain_phrase(_job())
    assert scheduler._fallback_chain_phrase() == "No backup provider succeeded either."
    assert scheduler._fallback_chain_phrase(_job(pin=False)) == "No backup provider succeeded either."
