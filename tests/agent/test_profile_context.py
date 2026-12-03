"""A cron job or webhook route with ``profile_context: false`` runs without the profile's personal
context: no SOUL.md identity, no MEMORY.md / USER.md, no memory tool. Each test builds the real
``AIAgent`` from the kwargs the cron scheduler or the gateway turn runner hands it and reads the
system prompt that agent would send, so what is asserted is what the model sees.
"""

import sys
import types

import pytest

from agent.profile_context import read_profile_context, wants_profile_context

SOUL = "SOUL-MARKER: approve nothing without asking the owner"
MEMORY = "MEMORY-MARKER: the owner's private note"
USER = "USER-MARKER: the owner's preference"

_FIXTURE_RUNTIME = {
    "model": "fixture",
    "provider": "custom",
    "base_url": "http://127.0.0.1:9/v1",
    "api_key": "fixture",
}


@pytest.fixture
def profile_home(tmp_path, monkeypatch):
    """A profile home holding a SOUL.md and both memory files."""
    home = tmp_path / "hermes"
    (home / "memories").mkdir(parents=True)
    (home / "SOUL.md").write_text(SOUL, encoding="utf-8")
    (home / "memories" / "MEMORY.md").write_text(MEMORY, encoding="utf-8")
    (home / "memories" / "USER.md").write_text(USER, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _seen_by_model(agent_kwargs: dict) -> dict:
    """Build the real AIAgent from a caller's kwargs (runtime swapped for an offline fixture) and
    report what of the profile's personal context reaches its system prompt and tools."""
    from agent.system_prompt import build_system_prompt
    from run_agent import AIAgent

    from model_tools import get_tool_definitions

    # The session store is the caller's; the profile home is the fixture's (HERMES_HOME).
    kwargs = {k: v for k, v in agent_kwargs.items() if k not in ("session_db", "session_id")}
    agent = AIAgent(**{**kwargs, **_FIXTURE_RUNTIME})
    prompt = build_system_prompt(agent)
    return {
        "soul": SOUL in prompt,
        "memory": MEMORY in prompt,
        "user": USER in prompt,
        "memory_tool": "memory" in agent.valid_tool_names,
        # session_search is a deferred tool (reached through tool_call), so read the catalog the
        # tool_search bridge serves rather than the directly exposed names.
        "past_sessions": "session_search" in {
            tool["function"]["name"] for tool in get_tool_definitions(
                agent.enabled_toolsets, agent.disabled_toolsets, quiet_mode=True,
                skip_tool_search_assembly=True)},
        "background_review": not agent.skip_background_review,
    }


# ── cron ────────────────────────────────────────────────────────────────────────────────────────

def _cron_agent_kwargs(monkeypatch, job: dict) -> dict:
    """The kwargs the scheduler constructs a job's agent with (``_construct_cron_agent``)."""
    import cron.scheduler as sched

    captured: dict = {}

    def capture(**kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace()

    monkeypatch.setattr(sched, "_resolve_cron_enabled_toolsets", lambda job, cfg: ["memory", "session_search", "file"])
    setup = sched._CronAgentSetup(model="fixture", runtime={"provider": "custom", "base_url": "http://127.0.0.1:9/v1"})
    sched._construct_cron_agent(capture, {"id": "job1", **job}, {}, setup,
                                workdir=job.get("workdir"), session_id="s", session_db=None)
    return captured


def test_cron_job_runs_inside_the_profile_context_by_default(profile_home, monkeypatch):
    seen = _seen_by_model(_cron_agent_kwargs(monkeypatch, {}))
    assert seen == {"soul": True, "memory": True, "user": True, "memory_tool": True, "past_sessions": True,
                    "background_review": False}


def test_cron_job_without_profile_context_sees_none_of_it(profile_home, monkeypatch):
    seen = _seen_by_model(_cron_agent_kwargs(monkeypatch, {"profile_context": False}))
    assert seen == {"soul": False, "memory": False, "user": False, "memory_tool": False, "past_sessions": False,
                    "background_review": False}


@pytest.mark.parametrize("profile_context, expected", [(None, True), (False, False)])
def test_cron_job_workdir_context_files_follow_the_setting(profile_home, monkeypatch, tmp_path,
                                                          profile_context, expected):
    workdir = tmp_path / "project"
    workdir.mkdir()
    (workdir / "AGENTS.md").write_text("AGENTS-MARKER", encoding="utf-8")
    job = {"workdir": str(workdir)}
    if profile_context is not None:
        job["profile_context"] = profile_context
    kwargs = _cron_agent_kwargs(monkeypatch, job)
    monkeypatch.setenv("TERMINAL_CWD", str(workdir))
    from agent.system_prompt import build_system_prompt
    from run_agent import AIAgent

    prompt = build_system_prompt(AIAgent(**{**kwargs, **_FIXTURE_RUNTIME}))
    assert ("AGENTS-MARKER" in prompt) is expected


# ── webhook routes through the gateway turn runner ──────────────────────────────────────────────

def _Source(route: str):
    """A delivery's session source, as WebhookAdapter stamps it."""
    from gateway.config import Platform
    from gateway.session import SessionSource

    return SessionSource(platform=Platform.WEBHOOK, chat_id=f"webhook:{route}:delivery-1",
                         chat_type="webhook", user_id=f"webhook:{route}")


def _webhook_agent_kwargs(routes: dict, route: str, cache=None, *, resolves=True) -> dict:
    """Resolve the agent for one turn of ``route`` through ``TurnRunner._resolve_turn_agent``;
    ``cache``, when given, is the gateway's agent cache the turn may reuse an agent from;
    ``resolves=False`` stands for a gateway that cannot resolve the turn's adapter."""
    from gateway.platforms.webhook import WebhookAdapter
    from gateway.run import GatewayRunner
    from gateway.run_turn_runner import TurnRunner

    adapter = object.__new__(WebhookAdapter)
    adapter._routes = routes
    captured: dict = {}

    def capture(**kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace()

    runner = object.__new__(GatewayRunner)
    runner._delivery_adapter_for = lambda source: adapter if resolves else None
    runner._prefill_messages = None
    runner._service_tier = None
    runner._session_db = None
    runner._refresh_fallback_model = lambda: None
    if cache is not None:
        import threading
        runner._agent_cache, runner._agent_cache_lock = cache, threading.Lock()
        runner._enforce_agent_cache_cap = lambda: None
        runner._init_cached_agent_for_turn = lambda agent, depth: None
        runner._spawn_release_thread = lambda *a, **k: None
    ctx = types.SimpleNamespace(
        source=_Source(route), session_key="k", session_id="s", user_config={}, _interrupt_depth=0,
        enabled_toolsets=["memory", "session_search", "file"], disabled_toolsets=None, AIAgent=capture,
        interim_assistant_messages_enabled=False)
    turn = object.__new__(TurnRunner)
    turn._runner, turn._ctx = runner, ctx
    turn._resolve_turn_agent(
        {"model": "fixture", "runtime": {}}, "webhook", None, 10, None, {})
    return captured


def test_webhook_route_runs_inside_the_profile_context_by_default(profile_home):
    kwargs = _webhook_agent_kwargs({"r": {"secret": "x"}}, "r")
    assert _seen_by_model(kwargs) == {"soul": True, "memory": True, "user": True,
                                      "memory_tool": True, "past_sessions": True, "background_review": True}


def test_webhook_route_without_profile_context_sees_none_of_it(profile_home):
    kwargs = _webhook_agent_kwargs({"r": {"secret": "x", "profile_context": False}}, "r")
    assert _seen_by_model(kwargs) == {"soul": False, "memory": False, "user": False,
                                      "memory_tool": False, "past_sessions": False, "background_review": False}


def test_a_webhook_turn_whose_adapter_cannot_be_resolved_is_refused_not_run_with_the_context(
        profile_home):
    with pytest.raises(RuntimeError, match="no adapter resolves its route"):
        _webhook_agent_kwargs({"r": {"secret": "x", "profile_context": False}}, "r", resolves=False)


def test_webhook_route_rejects_a_profile_context_that_is_not_a_boolean():
    from gateway.platforms.webhook import WebhookAdapter

    adapter = object.__new__(WebhookAdapter)
    adapter._global_secret = ""
    adapter._host = "127.0.0.1"
    with pytest.raises(ValueError, match="Route 'r': profile_context must be true or false"):
        adapter._validate_route("r", {"secret": "x", "profile_context": "false"})


# ── the stored setting ──────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value", ["false", 0, "no"])
def test_a_setting_that_is_not_a_boolean_is_refused(value):
    with pytest.raises(ValueError, match="profile_context must be true or false"):
        wants_profile_context({"profile_context": value})
    with pytest.raises(ValueError):
        read_profile_context(value)


def test_cron_cli_round_trip(profile_home):
    """``hermes cron create --no-profile-context`` / ``edit --profile-context`` go through the
    cronjob API, which stores and refuses the value."""
    import json

    from cron.jobs import get_job
    from tools.cronjob_tools import cronjob

    created = json.loads(cronjob(action="create", schedule="0 9 * * *", prompt="p", profile_context=False))
    assert created["success"] and created["job"]["profile_context"] is False
    job_id = created["job_id"]
    assert get_job(job_id)["profile_context"] is False

    assert json.loads(cronjob(action="update", job_id=job_id, profile_context=True))["success"]
    assert get_job(job_id)["profile_context"] is True

    refused = json.loads(cronjob(action="update", job_id=job_id, profile_context="false"))
    assert not refused["success"] and "profile_context must be true or false" in refused["error"]
    assert get_job(job_id)["profile_context"] is True


def test_a_cached_agent_is_rebuilt_when_its_route_changes_profile_context(profile_home):
    """The gateway reuses a session's cached agent while its config signature holds: flipping a
    route's ``profile_context`` must build a new agent, not reuse the one with the old prompt."""
    from collections import OrderedDict

    cache = OrderedDict()
    routes = {"r": {"secret": "x"}}
    first = _webhook_agent_kwargs(routes, "r", cache)
    assert first and first["load_soul_identity"] is True
    assert _webhook_agent_kwargs(routes, "r", cache) == {}  # same signature: reused, nothing built
    routes["r"]["profile_context"] = False
    rebuilt = _webhook_agent_kwargs(routes, "r", cache)
    assert _seen_by_model(rebuilt)["soul"] is False
