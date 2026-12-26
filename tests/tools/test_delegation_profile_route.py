"""A profile route runs the child AS that profile: its config, model, credentials and SOUL, never the
launching profile's — through the same scope binding a multiplexed gateway uses for a routed turn."""

import json
import threading
from unittest.mock import MagicMock, patch

import hermes_yaml as yaml
import pytest

from agent.child_identity import bind_child_identity


def _write_profile(home, *, host, model, key, secret, effort, soul=None):
    # A hosted (non-loopback) endpoint: the key must come from the profile's own secrets.
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump({
        "model": {"provider": "custom", "base_url": f"https://{host}/v1", "default": model, "key_env": "PROFILE_KEY"},
        "agent": {"reasoning_effort": effort},
    }), encoding="utf-8")
    (home / ".env").write_text(f"PROFILE_KEY={key}\nPROBE_SECRET={secret}\n", encoding="utf-8")
    if soul:
        (home / "SOUL.md").write_text(soul, encoding="utf-8")


@pytest.fixture
def two_profiles(tmp_path, monkeypatch):
    launch = tmp_path / "os-home" / ".hermes"
    _write_profile(launch, host="launch.invalid", model="launch-model", key="launch-key", secret="launch-secret",
                   effort="medium")
    coder = launch / "profiles" / "coder"
    _write_profile(coder, host="coder.invalid", model="coder-model", key="coder-key", secret="coder-secret",
                   effort="low", soul="I am the coder profile.")
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(launch))
    # The launch profile's secrets live in the process env, as after a normal dotenv load.
    monkeypatch.setenv("PROFILE_KEY", "launch-key")
    monkeypatch.setenv("PROBE_SECRET", "launch-secret")
    return launch, coder


def _snapshot():
    from agent.secret_scope import get_secret
    from hermes_cli.config import load_config_readonly
    from hermes_constants import get_hermes_home
    return {"home": str(get_hermes_home()), "secret": get_secret("PROBE_SECRET"),
            "model": load_config_readonly()["model"]["default"]}


def _parent():
    parent = MagicMock()
    parent.base_url, parent.api_key, parent.provider = "https://openrouter.ai/api/v1", "parent-key", "openrouter"
    parent.api_mode, parent.model, parent.platform = "chat_completions", "parent-model", "cli"
    parent.providers_allowed = parent.providers_ignored = parent.providers_order = parent.provider_sort = None
    parent._session_db, parent._delegate_depth, parent._active_children = None, 0, []
    parent._active_children_lock = threading.Lock()
    parent._print_fn = parent.tool_progress_callback = parent.thinking_callback = None
    parent._credential_pool = MagicMock(name="launch-pool")
    return parent


def test_profile_route_resolves_the_target_profiles_model_and_key(two_profiles):
    from agent.subagents.routes import _route_to_task_route

    launch, coder = two_profiles
    route = _route_to_task_route({"profile": "coder", "label": "coder"}, _parent(), {})
    assert route.profile_home == coder and route.label == "coder"
    assert (route.creds["model"], route.creds["base_url"], route.creds["api_key"]) == (
        "coder-model", "https://coder.invalid/v1", "coder-key")
    assert route.reasoning_effort.config == {"enabled": True, "effort": "low"}
    assert _snapshot() == {"home": str(launch), "secret": "launch-secret", "model": "launch-model"}


def test_unknown_profile_is_refused_with_an_instruction(two_profiles):
    from agent.delegation_provider import DelegationRouteError
    from agent.subagents.routes import _route_to_task_route

    with pytest.raises(DelegationRouteError, match="hermes profile list"):
        _route_to_task_route({"profile": "nobody"}, _parent(), {})


def test_child_is_built_and_converses_inside_the_target_profile_scope(two_profiles):
    from agent.subagents.spawn import _build_child_agent, _route_overrides
    from agent.subagents.child_run import _ChildRun
    from agent.subagents.routes import _route_to_task_route

    launch, coder = two_profiles
    parent = _parent()
    route = _route_to_task_route({"profile": "coder"}, parent, {})
    seen = {}

    def construct(**kwargs):
        seen["built"] = {**_snapshot(), **{k: kwargs.get(k) for k in ("model", "base_url", "api_key")},
                         "soul": kwargs.get("load_soul_identity")}
        return MagicMock(session_id="child-1")

    with patch("run_agent.AIAgent", side_effect=construct):
        child = _build_child_agent(task_index=0, goal="work as coder", context=None, toolsets=None,
                                   model=route.creds["model"], max_iterations=5, task_count=1,
                                   parent_agent=parent, **_route_overrides(route))
    assert seen["built"] == {"home": str(coder), "secret": "coder-secret", "model": "coder-model",
                             "base_url": "https://coder.invalid/v1", "api_key": "coder-key",
                             "soul": True}
    assert child._credential_pool is not parent._credential_pool  # never the launch profile's pool
    assert _snapshot()["secret"] == "launch-secret"

    class _Child:
        provider, model, _delegate_profile_home = "custom", "coder-model", coder

        def run_conversation(self, user_message, **kw):
            from agent.prompt_builder import load_soul_md
            seen["ran"] = {**_snapshot(), "soul": load_soul_md()}
            return {"final_response": "ok", "completed": True}

    class _Parent:
        _current_task_id = None

    run = _ChildRun(_Child(), _Parent(), 0, "work as coder", None, None)
    with patch("agent.subagents.child_run._create_isolated_worktree", return_value=None):
        run.seed_workspace()
        result, failure, _ = run.await_child()
    assert failure is None and result["final_response"] == "ok"
    assert seen["ran"]["home"] == str(coder) and seen["ran"]["secret"] == "coder-secret"
    assert seen["ran"]["model"] == "coder-model" and "coder profile" in (seen["ran"]["soul"] or "")
    assert _snapshot() == {"home": str(launch), "secret": "launch-secret", "model": "launch-model"}


def test_secret_missing_from_target_profile_never_falls_back_to_the_launch_env(two_profiles):
    from agent.secret_scope import get_secret
    from agent.subagents.routes import delegated_profile_scope

    _, coder = two_profiles
    (coder / ".env").write_text("PROFILE_KEY=coder-key\n", encoding="utf-8")
    with delegated_profile_scope(coder):
        assert get_secret("PROBE_SECRET") is None  # launch value sits in os.environ; never borrowed
    assert get_secret("PROBE_SECRET") == "launch-secret"
    assert json.loads(json.dumps(_snapshot()))["model"] == "launch-model"


def _set_config(home, **sections):
    cfg = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    cfg.update(sections)
    (home / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")


def _build(route, parent, index=0):
    from agent.subagents.spawn import _build_child_agent, _route_overrides
    seen = {}

    def construct(**kwargs):
        seen.update(kwargs)
        child = MagicMock(session_id=f"child-{index + 1}", _session_init_model_config={}, _delegate_child_profile=None)
        bind_child_identity(child, kwargs["child_identity"])
        return child

    with patch("run_agent.AIAgent", side_effect=construct):
        child = _build_child_agent(task_index=index, goal="work as coder", context=None, toolsets=None,
                                   model=route.creds["model"], max_iterations=5, task_count=1,
                                   parent_agent=parent, **_route_overrides(route))
    return child, seen


@pytest.fixture
def subagent_hooks(monkeypatch):
    from hermes_cli import plugins

    manager = plugins.PluginManager()
    monkeypatch.setattr(plugins, "_delivery_manager", lambda: manager)
    starts, stops, legacy = [], [], []
    manager._hooks["subagent_start"] = [lambda **kw: starts.append(kw)]
    manager._hooks["subagent_stop"] = [lambda **kw: stops.append(kw), lambda child_status: legacy.append(child_status)]
    return starts, stops, legacy


def test_child_profile_follows_the_route_across_out_of_order_delivery(two_profiles, subagent_hooks):
    from agent.subagents.results import _fire_subagent_stop_hooks
    from agent.subagents.routes import _route_to_task_route
    from hermes_sdk.hooks import subagent

    starts, stops, legacy = subagent_hooks
    parent = _parent()
    parent.session_id, parent._current_turn_id, parent._subagent_id = "parent", "turn", None
    routed, _ = _build(_route_to_task_route({"profile": " CoDer ", "label": "display only"}, parent, {}), parent)
    local, _ = _build(_route_to_task_route({"profile": "default"}, parent, {}), parent, index=1)
    _fire_subagent_stop_hooks([{"task_index": 1, "status": "completed"}, {"task_index": 0, "status": "error"}],
                              {0: routed, 1: local}, parent)
    identities = [("child-1", "coder"), ("child-2", None)]
    assert [(kw["child_session_id"], kw["child_profile"]) for kw in starts] == identities
    assert [(kw["child_session_id"], kw["child_profile"]) for kw in stops] == identities[::-1]
    assert legacy == ["completed", "error"]
    assert subagent.started.snapshot(starts[0]).child_profile == "coder"
    assert subagent.stopped.snapshot(stops[1]).child_profile == "coder"
    assert subagent.stopped.snapshot({"tool_call_history": [], "duration_ms": 0}).child_profile is None


@pytest.mark.platforms("posix")
def test_child_profile_preserves_the_registered_symlink_name(two_profiles, subagent_hooks):
    from agent.subagents.routes import _route_to_task_route

    launch, coder = two_profiles
    private = coder.rename(launch.parent / "private-directory")
    coder.symlink_to(private, target_is_directory=True)
    coder.with_name("alias").symlink_to(private, target_is_directory=True)
    parent = _parent()
    starts, _, _ = subagent_hooks
    _build(_route_to_task_route({"profile": "coder"}, parent, {}), parent)
    assert starts[0]["child_profile"] == "coder"


def test_unknown_home_never_exposes_a_directory_name(two_profiles, subagent_hooks):
    from agent.subagents.routes import _route_to_task_route

    launch, coder = two_profiles
    parent = _parent()
    starts, _, _ = subagent_hooks
    route = _route_to_task_route({"profile": "coder"}, parent, {})
    private = launch.parent / "foreign" / "profiles" / "private-directory"
    private.parent.mkdir(parents=True)
    route.profile_home = coder.rename(private)
    _build(route, parent)
    assert starts[0]["child_profile"] is None


@pytest.mark.parametrize("route,expected", [({}, None), ({"profile": "coder"}, None), ({"profile": "default"}, "default")])
def test_child_profile_is_relative_to_the_active_parent(two_profiles, subagent_hooks, route, expected):
    from agent.subagents.routes import _route_to_task_route, delegated_profile_scope

    launch, coder = two_profiles
    starts, _, _ = subagent_hooks
    parent = _parent()
    parent.persistence.scope.profile_dir = launch  # a multiplexed gateway can share its store
    with delegated_profile_scope(coder):
        _build(_route_to_task_route(route, parent, {}), parent)
    assert starts[0]["child_profile"] == expected


def test_child_profile_uses_the_parent_store_when_the_turn_scope_is_lost(two_profiles, subagent_hooks):
    from agent.subagents.routes import _route_to_task_route

    _, coder = two_profiles
    starts, _, _ = subagent_hooks
    parent = _parent()
    parent.persistence.scope.profile_dir = coder
    for profile in ("coder", "default"):
        _build(_route_to_task_route({"profile": profile}, parent, {}), parent)
    assert [kw["child_profile"] for kw in starts] == [None, "default"]


def test_profile_whose_default_is_an_alias_takes_the_alias_route(two_profiles):
    """Same owner as CLI startup: ``model.default: <alias>`` is the alias's model and endpoint."""
    from agent.subagents.routes import _route_to_task_route

    _, coder = two_profiles
    _set_config(coder, model={"default": "localqwen"},
                model_aliases={"localqwen": {"model": "qwen3-27b", "base_url": "http://127.0.0.1:8099/v1"}})
    route = _route_to_task_route({"profile": "coder"}, _parent(), {})
    assert (route.creds["model"], route.creds["base_url"]) == ("qwen3-27b", "http://127.0.0.1:8099/v1")


def test_named_custom_profile_child_leases_its_own_account_on_a_shared_url(two_profiles):
    from agent.subagents.routes import _route_to_task_route

    _, coder = two_profiles
    url = "https://gateway.invalid/v1"
    _set_config(coder, model={"provider": "open-ai", "default": "coder-model"},
                providers={"claude-ai": {"api": url, "api_key": "key-a"}, "open-ai": {"api": url, "api_key": "key-b"}})

    def entry(cid, key):
        return {"id": cid, "label": cid, "auth_type": "api_key", "priority": 0, "source": "manual",
                "access_token": key, "base_url": url}
    (coder / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {
        "claude-ai": [entry("a", "pool-key-a")], "open-ai": [entry("b", "pool-key-b")]}}), encoding="utf-8")

    parent = _parent()
    child, _ = _build(_route_to_task_route({"profile": "coder"}, parent, {}), parent)
    assert [e.access_token for e in child._credential_pool.entries()] == ["pool-key-b"]


@pytest.mark.parametrize("agent_cfg, expected", [
    ({"reasoning_effort": "high", "reasoning_overrides": {"coder-model": False}}, {"enabled": False}),
    ({}, None),  # unset in the target profile: its default, never the launching parent's level
])
def test_profile_child_reasoning_is_the_target_profiles_resolved_setting(two_profiles, agent_cfg, expected):
    from agent.subagents.routes import _route_to_task_route

    _, coder = two_profiles
    _set_config(coder, agent=agent_cfg)
    parent = _parent()
    parent.reasoning_config = {"enabled": True, "effort": "xhigh"}
    with patch("agent.subagents.config._load_config", return_value={"reasoning_effort": "xhigh"}):
        _, built = _build(_route_to_task_route({"profile": "coder"}, parent, {}), parent)
    assert built["reasoning_config"] == expected


def test_profile_child_lease_and_schema_retry_run_inside_the_target_profile(two_profiles):
    """The startup lease (``_swap_credential`` reloads TLS/headers from config) and the output_schema retry turn
    are child work: they run as the routed profile, like the first conversation."""
    from types import SimpleNamespace

    from agent.subagents.child_run import _lease_child_credential, _validate_child_output_schema

    launch, coder = two_profiles
    seen = {}

    class _Pool:
        def acquire_lease(self, credential_id=None):
            return "e1"

        def entries(self):
            return [SimpleNamespace(id="e1", base_url="https://coder.invalid/v1", last_status=None)]

    class _Child:
        base_url, session_id, _delegate_profile_home = "https://coder.invalid/v1", "child-1", coder
        _credential_pool, _delegate_output_schema = _Pool(), {"type": "object", "required": ["ok"]}

        def _swap_credential(self, entry):
            seen["lease"] = _snapshot()
            return True

        def run_conversation(self, user_message, **kw):
            seen["retry"] = _snapshot()
            return {"final_response": '{"ok": true}', "api_calls": 1}

    child = _Child()
    _lease_child_credential(child)
    outcome = _validate_child_output_schema(child, {"final_response": "not json"}, 0, "t-1", None)
    assert outcome.valid and outcome.retries == 1
    assert seen["lease"]["home"] == str(coder) and seen["lease"]["model"] == "coder-model"
    assert seen["retry"] == {"home": str(coder), "secret": "coder-secret", "model": "coder-model"}
    assert _snapshot() == {"home": str(launch), "secret": "launch-secret", "model": "launch-model"}


@pytest.mark.parametrize("failing", ["agent.secret_scope.set_secret_scope",
                                     "terminal_backends.terminal_scope.install_profile_terminal_scope"])
def test_profile_scope_that_fails_to_enter_leaves_the_parent_in_its_own_profile(two_profiles, failing):
    """A step of the scope binding that raises unwinds the steps already bound: the parent never stays
    inside the child's profile (home override, secret scope, multiplex flag)."""
    from agent.secret_scope import current_secret_scope_home, is_multiplex_active
    from agent.subagents.routes import delegated_profile_scope

    _, coder = two_profiles
    before = (_snapshot(), current_secret_scope_home(), is_multiplex_active())
    with patch(failing, side_effect=RuntimeError("scope step failed")), pytest.raises(RuntimeError):
        with delegated_profile_scope(coder):
            pass
    assert (_snapshot(), current_secret_scope_home(), is_multiplex_active()) == before


class _ProfileProvider:
    """A backend that routes every task to the ``coder`` profile."""
    name = "profile_routes"

    def task_parameters(self, config):
        return {}

    def route_task(self, task, config):
        return {"profile": "coder"}


def _resolve_coder_task(**requested):
    from agent.subagents.routes import resolve_task_routes
    with patch("agent.subagents.routes._active_provider", return_value=_ProfileProvider()):
        return resolve_task_routes([{"goal": "work as coder"}], {}, _parent(), requested)


def test_profile_route_is_refused_under_a_managed_worker_config_snapshot(two_profiles, monkeypatch):
    """A managed worker's config readers all return its frozen session config, so the target profile's
    config.yaml is unreachable there: refuse instead of pairing the launch model with the target's keys."""
    import os

    from agent import safe_worker_policy
    from agent.delegation_provider import DelegationRouteError
    from agent.subagents.routes import _route_to_task_route

    launch, _ = two_profiles
    frozen = yaml.safe_load((launch / "config.yaml").read_text(encoding="utf-8"))
    monkeypatch.setattr(safe_worker_policy, "_policy", safe_worker_policy._SafeWorkerPolicy(
        os.getpid(), False, False, json.dumps(frozen)))

    (route,), error = _resolve_coder_task()
    assert error is None and "managed worker" in (route.error or "")
    with pytest.raises(DelegationRouteError):
        _route_to_task_route({"profile": "coder"}, _parent(), {})


def test_profile_pinned_to_a_missing_acp_command_is_refused_at_routing(two_profiles, monkeypatch):
    """Same rule as ``delegation.provider`` (#80450): a profile whose provider is pinned to an ACP binary
    that is not on PATH refuses the spawn, naming the profile, instead of building a broken child."""
    import providers
    from hermes_cli import auth
    from providers.base import ProviderProfile

    _, coder = two_profiles
    profile = ProviderProfile(name="acme-acp", auth_type="external_process", base_url="acp://acme",
                              process_command="acme", process_args=("--acp", "--stdio"),
                              process_command_env_vars=("HERMES_ACME_ACP_COMMAND",),
                              base_url_env_var="ACME_ACP_BASE_URL")
    monkeypatch.setitem(providers._REGISTRY, profile.name, profile)
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    monkeypatch.setattr(auth, "PROVIDER_REGISTRY", dict(auth.PROVIDER_REGISTRY))
    auth.PROVIDER_REGISTRY[profile.name] = auth.ProviderConfig(
        profile.name, profile.name, profile.auth_type, inference_base_url=profile.base_url,
        base_url_env_var=profile.base_url_env_var)
    _set_config(coder, model={"provider": "acme-acp", "default": "coder-model"})
    # An acp+tcp endpoint keeps the configured command unresolved (the runtime resolver only refuses a missing
    # binary when it would spawn one); the delegation pin rule still refuses it.
    monkeypatch.setenv("HERMES_ACME_ACP_COMMAND", "hermes-test-missing-acp-binary")
    monkeypatch.setenv("ACME_ACP_BASE_URL", "acp+tcp://127.0.0.1:9")

    (route,), error = _resolve_coder_task()
    assert error is None and route.creds == {}
    assert "hermes-test-missing-acp-binary" in (route.error or "") and "coder" in route.error


@pytest.mark.parametrize("named, runs", [("z.ai", True), ("zai", True), ("glm", True), ("custom", False), ("openrouter", False)])
def test_a_call_may_name_a_profile_routes_provider_as_its_profile_does(two_profiles, named, runs):
    """The profile's own spelling (``z.ai``), another alias of it and the runtime id they resolve to name its route; the launching
    parent's provider does not."""
    _, coder = two_profiles
    _set_config(coder, model={"provider": "z.ai", "default": "glm-5"})
    (coder / ".env").write_text("GLM_API_KEY=coder-key\nGLM_BASE_URL=http://127.0.0.1:9/v1\n", encoding="utf-8")
    routes, error = _resolve_coder_task(provider=named)
    if runs:
        assert error is None and routes[0].error is None and routes[0].creds["provider"] == "zai"
    else:
        assert routes == [] and "'zai'" in error and "No subagent was started" in error


def test_one_profile_under_two_labels_resolves_once_and_keeps_each_label(two_profiles):
    from hermes_cli import runtime_provider
    from agent.subagents.routes import _route_to_task_route

    cache, parent = {}, _parent()
    with patch.object(runtime_provider, "resolve_runtime_provider", wraps=runtime_provider.resolve_runtime_provider) as rp:
        first = _route_to_task_route({"profile": "coder", "label": "reviewer"}, parent, cache)
        second = _route_to_task_route({"profile": "coder", "label": "fixer"}, parent, cache)
    assert rp.call_count == 1
    assert (first.label, second.label) == ("reviewer", "fixer")
    assert first.creds == second.creds and first.creds["model"] == "coder-model"


@pytest.mark.parametrize("worktree", [None, {"path": "/work/wt-1", "branch": "subagent/wt-1"}])
def test_profile_child_reads_the_starting_directory_seeded_for_it(two_profiles, worktree):
    """cwd records are keyed by the active profile on a multiplexed host: the child's starting directory (the
    parent's, or its isolated worktree) is recorded where the child, running as the target profile, reads it."""
    from agent.subagents.child_run import _ChildRun
    from agent.subagents.routes import child_profile_scope
    from tools.terminal_tool import clear_session_cwd, get_session_cwd, record_session_cwd

    _, coder = two_profiles

    class _Child:
        _delegate_profile_home = coder

    class _Parent:
        _current_task_id = "parent-task"

    record_session_cwd("parent-task", "/work/repo")
    run = _ChildRun(_Child(), _Parent(), 0, "work as coder", None, None)
    try:
        with patch("agent.subagents.child_run._create_isolated_worktree", return_value=worktree):
            run.seed_workspace()
        with child_profile_scope(run.child):
            assert get_session_cwd(run.child_task_id) == (worktree or {}).get("path", "/work/repo")
    finally:
        clear_session_cwd("parent-task")


def test_profile_child_uses_the_target_profiles_persistent_container(two_profiles):
    """Persistent Docker keys its container by profile: a child routed to ``coder`` inside a launch-profile
    session runs in coder's container (coder's image, mounts, env), while the session's delivery identity
    (HERMES_SESSION_PROFILE, read by notifications) stays the parent's."""
    from gateway.session_context import clear_session_vars, get_session_env, set_session_vars
    from tools import terminal_tool
    from agent.subagents.routes import delegated_profile_scope

    _, coder = two_profiles
    _set_config(coder, terminal={"backend": "docker", "container_persistent": True})
    tokens = set_session_vars(session_key="agent:main:telegram:dm:1", profile="default")
    try:
        with delegated_profile_scope(coder):
            assert terminal_tool._resolve_container_task_id("child-task") == "profile:coder"
            assert get_session_env("HERMES_SESSION_PROFILE", "") == "default"
    finally:
        clear_session_vars(tokens)


@pytest.fixture
def room_profiles(two_profiles, monkeypatch):
    from gateway import run as gateway_run

    launch, _ = two_profiles
    # The gateway snapshots its launch home on first import, possibly in an earlier pooled test.
    monkeypatch.setattr(gateway_run, "_hermes_home", launch)
    return two_profiles


def test_routed_child_in_a_room_turn_is_gated_by_its_own_stricter_approval_mode(room_profiles):
    """A Group Chat member turn (room policy ``smart``) delegating to ``coder`` (``approvals.mode: manual``):
    the child's dangerous command is gated at ``manual`` inside its profile scope, while the member's own
    turn keeps the room's ``smart``."""
    from gateway.hosted_room_execution_policy import (
        RoomExecutionPolicy, bind_room_execution_policy, execution_policy_mapping, reset_room_execution_policy)
    from approval import context as approval_context
    from agent.subagents.child_run import _ChildRun

    launch, coder = room_profiles
    _set_config(launch, approvals={"mode": "smart"})
    _set_config(coder, approvals={"mode": "manual"})
    seen = {}

    class _Child:
        provider, model, _delegate_profile_home = "custom", "coder-model", coder

        def run_conversation(self, user_message, **kw):
            seen["child"] = approval_context._get_approval_mode()
            return {"final_response": "ok", "completed": True}

    class _Parent:
        _current_task_id = None

    policy = RoomExecutionPolicy.from_mapping(execution_policy_mapping(target_profile="default"))
    assert policy.approval_mode == "smart"
    token = bind_room_execution_policy(policy)
    try:
        run = _ChildRun(_Child(), _Parent(), 0, "rm -rf ~/scratch/old", None, None)
        with patch("agent.subagents.child_run._create_isolated_worktree", return_value=None):
            run.seed_workspace()
            result, failure, _ = run.await_child()
        assert failure is None and result["final_response"] == "ok"
        assert seen["child"] == "manual"
        assert approval_context._get_approval_mode() == "smart"
    finally:
        reset_room_execution_policy(token)


def test_room_members_session_grant_cannot_preapprove_a_profile_routed_child(room_profiles, monkeypatch):
    """A 'session' grant on the member's terminal must not authorize a different profile's terminal."""
    from gateway.hosted_room_execution_policy import (
        RoomExecutionPolicy, bind_room_execution_policy, execution_policy_mapping, reset_room_execution_policy)
    from approval import gate as approval, context as approval_context
    from approval.context import reset_current_session_key, set_current_session_key
    from approval.detection.patterns import detect_dangerous_command
    from agent.subagents.child_run import _ChildRun

    launch, coder = room_profiles
    _set_config(launch, approvals={"mode": "smart"})
    _set_config(coder, approvals={"mode": "manual"})
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval, "_session_approved", {})
    monkeypatch.setattr(approval, "_permanent_approved", set())
    monkeypatch.setattr(approval, "_permanent_approved_by_home", {})
    monkeypatch.setattr(approval, "_permanent_baseline_by_home", {})

    command = "chmod 777 scratch-output"
    dangerous, pattern_key, _ = detect_dangerous_command(command)
    assert dangerous
    session_key = "room-member-grant-test"
    prompts, seen = [], {}

    def deny_on_prompt(*args, **kwargs):
        prompts.append(kwargs["command"])
        return {"approved": False, "message": "routed profile approval required"}

    monkeypatch.setattr(approval, "_human_decision", deny_on_prompt)

    class _Child:
        provider, model, _delegate_profile_home = "custom", "coder-model", coder

        def run_conversation(self, user_message, **kw):
            seen["home_mode"] = approval_context._get_approval_mode()
            seen["verdict"] = approval.check_dangerous_command(
                command, "local", approval_callback=lambda *args: None)
            return {"final_response": "ok", "completed": True}

    class _Parent:
        _current_task_id = None

    policy = RoomExecutionPolicy.from_mapping(execution_policy_mapping(target_profile="default"))
    assert policy.approval_mode == "smart"
    session_token = set_current_session_key(session_key)
    policy_token = bind_room_execution_policy(policy)
    try:
        approval.approve_session(session_key, pattern_key)
        # The existing grant stays valid for the member's own terminal.
        assert approval.check_dangerous_command(command, "local")["approved"]
        run = _ChildRun(_Child(), _Parent(), 0, command, None, None)
        with patch("agent.subagents.child_run._create_isolated_worktree", return_value=None):
            run.seed_workspace()
            result, failure, _ = run.await_child()
        assert failure is None and result["final_response"] == "ok"
        assert seen["home_mode"] == "manual"
        assert seen["verdict"]["approved"] is False
        assert prompts == [command]
        assert approval.check_dangerous_command(command, "local")["approved"]
    finally:
        reset_room_execution_policy(policy_token)
        reset_current_session_key(session_token)


def test_routed_childs_session_grant_stays_in_its_profile_and_ends_with_the_session(two_profiles, monkeypatch):
    """A 'session' grant given inside a profile-routed child covers that child's profile only, and
    ``clear_session`` (gateway /new, /stop) retires it with the conversation's other grants."""
    from approval import gate as approval
    from agent.subagents.routes import delegated_profile_scope

    _, coder = two_profiles
    monkeypatch.setattr(approval, "_session_approved", {})
    session_key, pattern_key = "routed-child-grant-test", "world/other-writable permissions"
    with delegated_profile_scope(coder):
        approval.approve_session(session_key, pattern_key)
        assert approval.is_approved(session_key, pattern_key)
    assert not approval.is_approved(session_key, pattern_key)
    approval.clear_session(session_key)
    with delegated_profile_scope(coder):
        assert not approval.is_approved(session_key, pattern_key)


def test_child_routed_back_to_the_launch_profile_uses_the_launch_profiles_container(two_profiles):
    """A ``coder`` chat on a default-launched gateway (its turn bound to coder, HERMES_SESSION_PROFILE=coder) routing
    a child to ``default`` runs that child in default's persistent container, not the parent chat's."""
    from gateway.session_context import clear_session_vars, set_session_vars
    from tools import terminal_tool
    from agent.subagents.routes import delegated_profile_scope

    launch, coder = two_profiles
    for home in (launch, coder):
        _set_config(home, terminal={"backend": "docker", "container_persistent": True})
    tokens = set_session_vars(session_key="agent:coder:telegram:dm:1", profile="coder")
    try:
        with delegated_profile_scope(coder):
            assert terminal_tool._resolve_container_task_id("parent-task") == "profile:coder"
            with delegated_profile_scope(launch):
                assert terminal_tool._resolve_container_task_id("child-task") == "default"
            assert terminal_tool._resolve_container_task_id("parent-task") == "profile:coder"
    finally:
        clear_session_vars(tokens)


_PROFILE_DISABLED = ["code_execution", "tts", "session_search", "connections"]


def _toolset_parent(disabled=None):
    parent = _parent()
    parent.enabled_toolsets = ["terminal", "file", "web", "code_execution", "tts", "session_search", "connections"]
    parent.disabled_toolsets = disabled
    return parent


def test_profile_child_reaches_no_disabled_tool_directly_or_through_tool_search(two_profiles, monkeypatch):
    """The disabled toolsets leave the direct tools, the tool_search catalog, hosted connector search and the
    connector call gate (``connections`` off means no ``connectors__*`` tool), not just the direct list."""
    from types import SimpleNamespace

    from agent.agent_init import _load_tools
    from agent.subagents.routes import _route_to_task_route
    from tools.calls import handle_function_call

    _, coder = two_profiles
    _set_config(coder, agent={"disabled_toolsets": _PROFILE_DISABLED})
    parent = _toolset_parent()
    _, built = _build(_route_to_task_route({"profile": "coder"}, parent, {}), parent)

    monkeypatch.setattr("hermes_cli.plugins.discover_plugins", lambda: None)
    hosted = MagicMock(return_value=([[]], None))
    monkeypatch.setattr("tools.connectors.search.connector_entries_by_group", hosted)
    enabled, disabled = built["enabled_toolsets"], built["disabled_toolsets"]
    agent = SimpleNamespace(quiet_mode=True, platform="subagent", enabled_toolsets=enabled, disabled_toolsets=disabled)
    _load_tools(agent, enabled, disabled)
    found = json.loads(handle_function_call(
        "tool_search", {"queries": ["execute python code speech session search"]},
        enabled_toolsets=agent.enabled_toolsets, disabled_toolsets=agent.disabled_toolsets))
    connector = json.loads(handle_function_call(
        "connectors__notes__LIST_ITEMS", {},
        enabled_toolsets=agent.enabled_toolsets, disabled_toolsets=agent.disabled_toolsets))

    surface = json.dumps(agent.tools) + json.dumps(found)
    for tool in ("execute_code", "text_to_speech", "session_search", "manage_connections"):
        assert tool not in surface
    assert not hosted.called
    assert "not available" in connector.get("error", "")


def test_profile_child_gets_only_tools_both_the_parent_and_the_profile_have(two_profiles):
    """A saved tool list caps the routed child (terminal, files, MCP servers and delegate_task included) and never
    adds to the parent's; a profile that never saved one leaves the parent's tools as they were."""
    from agent.subagents.routes import _route_to_task_route
    from tools.toolsets import _select_tool_names

    _, coder = two_profiles
    parent = _parent()
    parent.enabled_toolsets, parent.disabled_toolsets = ["hermes-cli", "x_search", "crm"], None

    def build(**config):
        _set_config(coder, **config)
        with patch("agent.subagents.spawn._get_max_spawn_depth", return_value=2):
            _, built = _build(_route_to_task_route({"profile": "coder"}, parent, {}), parent)
        return (_select_tool_names(built["enabled_toolsets"], built["disabled_toolsets"], quiet_mode=True),
                built["enabled_toolsets"], built["child_identity"].role)

    tools, toolsets, role = build()
    assert {"terminal", "write_file", "x_search", "delegate_task"} <= tools
    assert "crm" in toolsets and role == "orchestrator"

    tools, toolsets, role = build(platform_toolsets={"cli": ["web", "spotify", "no_mcp"]})
    assert tools == {"web_search", "web_extract"} and role == "leaf"
    assert not {"crm", "spotify"} & set(toolsets)

    assert build(platform_toolsets={"cli": []})[0] == set()

    parent.enabled_toolsets = ["mcp-file", "mcp-crm"]  # MCP servers; the first shares its name with a built-in toolset
    tools, toolsets, _ = build(platform_toolsets={"cli": ["file", "crm"]})
    assert not {"write_file", "read_file"} & tools and {"mcp-file", "mcp-crm"} <= set(toolsets)

    parent.enabled_toolsets = ["all"]
    assert build(platform_toolsets={"cli": ["web", "no_mcp"]})[0] == {"web_search", "web_extract"}
