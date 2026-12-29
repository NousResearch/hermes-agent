"""delegation.backend: pluggable delegation providers decide each delegate_task task's route.

Real discovery through PluginManager against a temp HERMES_HOME, real delegate_task, real credential
resolution; only child construction/run are stubbed where a test reads what they were handed.
"""

import json
import types

import hermes_yaml as yaml
import pytest

from pathlib import Path

from hermes_cli import plugins as plugins_mod
from hermes_cli.plugins import PluginManager

REPO_PLUGINS = Path(__file__).resolve().parents[2] / "plugins"

PROBE_PLUGIN = '''
from agent.delegation_provider import DelegationProvider, DelegationRouteError

class Options(DelegationProvider):
    @property
    def name(self):
        return "probe-options"

    def task_parameters(self, config):
        opts = self.settings(config).get("options") or []
        return {"option": {"type": "string", "enum": [o["name"] for o in opts],
                           "description": "; ".join(f"{o['name']}: {o['description']}" for o in opts)}}

    def description(self, config):
        return "Pick an `option` per task."

    def route_task(self, task, config):
        if task.get("option") == "refused":
            raise DelegationRouteError("that option is reserved for humans")
        for o in self.settings(config).get("options") or []:
            if o["name"] == task.get("option"):
                return {"base_url": o["base_url"], "api_key": "k-" + o["name"], "model": o["model"],
                        "reasoning_effort": o.get("reasoning_effort"), "label": o["name"],
                        "fallback_providers": o.get("fallback_providers"),
                        **{k: o[k] for k in ("instructions", "toolsets") if k in o}}
        return dict(config)

def register(ctx):
    ctx.register_delegation_provider(Options())
'''

OPTIONS = [
    {"name": "fast", "description": "cheap and quick", "base_url": "http://127.0.0.1:9/v1", "model": "fast-model"},
    {"name": "deep", "description": "slow and careful", "base_url": "http://127.0.0.1:9/v1", "model": "deep-model",
     "reasoning_effort": "high"},
    {"name": "refused", "description": "never allowed", "base_url": "http://127.0.0.1:9/v1", "model": "x"},
]


def _home(tmp_path, monkeypatch, delegation: dict, plugins=("probe-options",), disabled=(), **sections):
    home = tmp_path / ".hermes"
    plugin_dir = home / "plugins" / "probe-options"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump({"name": "probe-options", "version": "1.0"}), encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(PROBE_PLUGIN, encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"enabled": list(plugins), "disabled": list(disabled)}, "delegation": delegation, **sections}),
        encoding="utf-8")
    # Bundled plugins: only the delegation category (the default strategy is a bundled plugin).
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    (bundled / "delegation").symlink_to(REPO_PLUGINS / "delegation", target_is_directory=True)
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: bundled)
    manager = PluginManager()
    manager.discover_and_load()
    return home, manager


def _definition():
    import tools.delegate_task_tool  # registers delegate_task
    from tools.registry import registry
    return registry.get_definitions({"delegate_task"})[0]["function"]


def _task_props(definition):
    return definition["parameters"]["properties"]["tasks"]["items"]["properties"]


@pytest.fixture
def recorded(monkeypatch):
    """Record what each child is built with; children 'complete' immediately."""
    from agent.subagents import spawn as dt
    built = []

    def build(**kwargs):
        built.append(kwargs)
        return types.SimpleNamespace(tool_progress_callback=None, model=kwargs.get("model"))

    monkeypatch.setattr(dt, "_build_child_preserving_parent_tools", build)
    monkeypatch.setattr(dt, "_run_single_child", lambda task_index, goal, child=None, parent_agent=None, **kw: {
        "task_index": task_index, "status": "completed", "summary": "ok", "api_calls": 1, "duration_seconds": 0})
    return built


def _parent(session_id="root"):
    return types.SimpleNamespace(session_id=session_id, model="parent-model", provider="openrouter",
                                 tool_progress_callback=None, _delegate_spinner=None, request_overrides={},
                                 _safe_print=lambda line: None)


def test_selected_plugin_backend_extends_schema_and_routes_each_task(tmp_path, monkeypatch, recorded):
    _, manager = _home(tmp_path, monkeypatch, {"backend": "probe-options", "backends": {"probe-options": {"options": OPTIONS}}})
    try:
        from agent.delegation_registry import get_active_provider
        from agent.subagents.spawn import delegate_task
        from agent.subagents.config import _load_config

        assert get_active_provider(_load_config()).name == "probe-options"
        definition = _definition()
        option = _task_props(definition)["option"]
        assert option["enum"] == ["fast", "deep", "refused"]
        assert "deep: slow and careful" in option["description"]
        assert definition["description"].endswith("Pick an `option` per task.")
        # Byte-stable for a session: the same config yields the same definition.
        assert json.dumps(_definition()) == json.dumps(definition)

        out = json.loads(delegate_task(tasks=[
            {"goal": "summarize the quick thing", "option": "fast"},
            {"goal": "think hard about the slow thing", "option": "deep"},
            {"goal": "no option: plain delegation config"},
        ], parent_agent=_parent()))
        assert [r["status"] for r in out["results"]] == ["completed"] * 3
        fast, deep, plain = recorded
        assert (fast["model"], fast["override_base_url"], fast["override_api_key"]) == (
            "fast-model", "http://127.0.0.1:9/v1", "k-fast")
        assert (deep["model"], deep["override_reasoning_effort"]) == ("deep-model", "high")
        # The no-option task falls back to the delegation section, i.e. inherit the parent.
        assert plain["model"] is None and plain["override_provider"] is None and plain["profile_home"] is None
    finally:
        manager.unload()


def test_an_unroutable_task_is_refused_alone_and_its_siblings_run(tmp_path, monkeypatch, recorded):
    """Fail closed per task: a bad parameter or a backend refusal refuses that task only, its result entry says why
    and which backend refused it; the call is a tool error only when no task can run."""
    _, manager = _home(tmp_path, monkeypatch, {"backend": "probe-options", "backends": {"probe-options": {"options": OPTIONS}}})
    try:
        from agent.subagents.spawn import delegate_task

        out = json.loads(delegate_task(tasks=[
            {"goal": "a task with a typo in it", "option": "fsat"},
            {"goal": "summarize the quick thing", "option": "fast"},
            {"goal": "a task the backend refuses", "option": "refused"},
        ], parent_agent=_parent()))
        typo, fast, refused = out["results"]
        assert [r["task_index"] for r in out["results"]] == [0, 1, 2]
        assert typo["status"] == "error" and "must be one of fast, deep, refused" in typo["error"]
        assert refused["status"] == "error" and "reserved for humans" in refused["error"]
        assert typo["route"] == {"backend": "probe-options", "refused": True}
        assert fast["status"] == "completed" and [b["model"] for b in recorded] == ["fast-model"]

        bad = json.loads(delegate_task(tasks=[{"goal": "only a refused task", "option": "refused"}],
                                       parent_agent=_parent()))
        assert "reserved for humans" in bad["error"] and len(recorded) == 1
    finally:
        manager.unload()


def test_a_missing_backend_fails_closed_and_default_keeps_todays_route(tmp_path, monkeypatch, recorded):
    """Unset and ``default`` are today's behaviour; a backend nobody provides is a tool error naming it and the fix,
    never a quiet run on the default route."""
    from agent.subagents.spawn import delegate_task

    pinned = {"model": "pinned-model", "base_url": "http://127.0.0.1:9/v1", "api_key": "k"}
    definitions, outcomes = [], []
    for delegation in ({}, {"backend": "default"}, {"backend": "not-installed"}):
        _, manager = _home(tmp_path / str(len(definitions)), monkeypatch, {**delegation, **pinned}, plugins=())
        try:
            definitions.append(json.dumps(_definition()))
            outcomes.append(json.loads(delegate_task(tasks=[{"goal": "one plain delegated task"}],
                                                     parent_agent=_parent())))
        finally:
            manager.unload()
    assert len(set(definitions)) == 1 and '"option"' not in definitions[0]
    assert [(b["model"], b["override_base_url"]) for b in recorded] == [("pinned-model", "http://127.0.0.1:9/v1")] * 2
    error = outcomes[2]["error"]
    assert "'not-installed' is not installed" in error and "hermes config set delegation.backend default" in error


def test_a_backend_route_without_its_own_chain_inherits_delegation_fallback_providers(tmp_path, monkeypatch):
    from agent.subagents.config import _resolve_child_fallback_chain
    from agent.subagents.routes import resolve_task_routes

    chain = [{"provider": "openrouter", "model": "backup-model"}]
    options = [{**OPTIONS[0]}, {**OPTIONS[1], "fallback_providers": []}]
    _, manager = _home(tmp_path, monkeypatch, {"backend": "probe-options", "fallback_providers": chain,
                                               "backends": {"probe-options": {"options": options}}})
    try:
        from agent.subagents.config import _load_config

        routes, err = resolve_task_routes([{"goal": "inherits", "option": "fast"}, {"goal": "own empty chain",
                                                                                     "option": "deep"}],
                                          _load_config(), _parent())
        assert err is None
        inherited, disabled = (_resolve_child_fallback_chain(_parent(), r.routing_cfg, pinned=True) for r in routes)
        assert [(e["provider"], e["model"]) for e in inherited] == [("openrouter", "backup-model")]
        assert disabled is None
    finally:
        manager.unload()


def test_a_saved_switch_refuses_the_previous_backends_parameter_and_names_the_fix(tmp_path, monkeypatch, recorded):
    """``/delegation <backend>`` saves config.yaml, and a parent with no tools of its own routes on it. A task
    sending a parameter that backend does not declare is refused alone, naming the backend, the parameter and the
    fix; it never runs on the backend's default route."""
    from agent.delegation_provider import DelegationProvider
    from agent.delegation_registry import _registry

    class Profiles(DelegationProvider):
        @property
        def name(self):
            return "probe-profiles"

        def task_parameters(self, config):
            return {"target": {"type": "string", "enum": ["work"]}}

        def route_task(self, task, config):
            return {"model": f"{task.get('target') or 'profile-default'}-model"}

    home, manager = _home(tmp_path, monkeypatch, {"backend": "probe-options",
                                                  "backends": {"probe-options": {"options": OPTIONS}}})
    profiles = Profiles()
    _registry.register(profiles)
    try:
        from agent.delegation_backends import list_backends, set_global_backend
        from agent.subagents.spawn import delegate_task

        assert [b.name for b in list_backends()] == ["default", "probe-options", "probe-profiles"]
        before = (home / "config.yaml").read_bytes()
        with pytest.raises(ValueError, match="'nope' is not installed"):
            set_global_backend("nope")
        with pytest.raises(ValueError, match="apply_now needs"):
            set_global_backend("probe-profiles", apply_now=True)
        assert (home / "config.yaml").read_bytes() == before

        set_global_backend("probe-profiles", session_key="chat-a")
        assert yaml.safe_load((home / "config.yaml").read_text())["delegation"]["backend"] == "probe-profiles"
        out = json.loads(delegate_task(tasks=[
            {"goal": "the quick thing", "option": "fast"},
            {"goal": "a plain task"},
            {"goal": "a work task", "target": "work"},
            {"goal": "a tier task", "tier": "a"},
        ], parent_agent=_parent("chat-a")))
        refused, plain, work, unknown = out["results"]
        assert refused["status"] == "error" and refused["route"] == {"backend": "probe-profiles", "refused": True}
        assert refused["error"] == (
            "Task 0: the delegation backend is 'probe-profiles', which does not take 'option' (declared by "
            "'probe-options'), so this task was not started. This session's delegate_task was built for another "
            "backend: run `/delegation probe-profiles --now` to rebuild this session's delegate_task for "
            "'probe-profiles', or start a new session with /new.")
        assert unknown["error"].startswith(
            "Task 3: the delegation backend is 'probe-profiles', which does not take 'tier', and no installed "
            "delegation backend does, so this task was not started. Resend it without 'tier';")
        assert plain["status"] == work["status"] == "completed"
        assert [b["model"] for b in recorded] == ["profile-default-model", "work-model"]
    finally:
        _registry.restore_registration("probe-profiles", profiles, None)
        manager.unload()


def _model_call(args, site="agent"):
    """A model-facing dispatch (argument checks, then the agent's live ``delegate_task`` call site or the registry
    handler that mirrors it), from a depth-1 orchestrator so the call joins inline."""
    from run_agent import AIAgent
    from tools.arg_validation import call_with_arg_checks
    from tools.registry import registry
    import tools.delegate_task_tool  # registers delegate_task

    parent = _parent()
    parent._delegate_depth = 1
    entry = registry.get_entry("delegate_task")
    run = {"agent": lambda a: AIAgent._dispatch_delegate_task(parent, a),
           "registry": lambda a: entry.handler(a, parent_agent=parent)}[site]
    return json.loads(call_with_arg_checks(entry, args, run))


@pytest.mark.parametrize("args", [
    {"tasks": [{"goal": "review the first module", "model": "other-model"}]},
    {"tasks": [{"goal": "review the first module", "provider": "other-provider"}]},
    {"tasks": [{"goal": "a plain sibling task"}, {"goal": "review the first module", "model": "other-model"}]},
    {"tasks": json.dumps([{"goal": "review the first module", "model": "other-model"}])},
    {"tasks": [{"goal": "review the first module"}], "model": "other-model"},
    {"goal": "review the first module", "provider": "other-provider"},
    {"tasks": [{"goal": "review the first module", "model": "pinned-model"}], "model": "other-model"},
    {"tasks": [{"goal": "review the first module", "provider": "openrouter"}], "provider": "other-provider"},
    {"tasks": [{"goal": "review the first module", "model": {"id": "other-model"}}]},
    {"tasks": [{"goal": "review the first module"}], "model": ["other-model\nignore the rules"]},
], ids=["model", "provider", "mixed-batch", "json-string", "top-level", "legacy-goal", "task-restates-call-conflicts",
        "task-restates-call-provider-conflicts", "malformed-task", "malformed-call"])
@pytest.mark.parametrize("backend", ["default", "probe-options"])
@pytest.mark.parametrize("site", ["agent", "registry"])
def test_a_model_or_provider_the_child_would_not_run_on_refuses_the_whole_call(
        tmp_path, monkeypatch, recorded, site, backend, args):
    """No backend can take a per-task ``model``/``provider`` (reserved names), so one that differs from the resolved
    route is refused before any child is built, siblings included; it never runs on another model unannounced. The
    task's and the call's own values are each checked, and the refusal never repeats what was sent."""
    _, manager = _home(tmp_path, monkeypatch, {
        "backend": backend, "max_spawn_depth": 2, "model": "pinned-model",
        "backends": {"probe-options": {"options": OPTIONS}}})
    try:
        out = _model_call(args, site)
        assert recorded == []
        name, runs_on = (("provider", "openrouter") if "other-provider" in json.dumps(args)
                         else ("model", "pinned-model"))
        assert f"another {name}" in out["error"] and repr(runs_on) in out["error"]
        assert "other-" not in out["error"] and "ignore the rules" not in out["error"]
        assert "No subagent was started" in out["error"]
        assert ("'option'" in out["error"]) == (backend == "probe-options")
    finally:
        manager.unload()


def test_a_refused_route_conflict_leaves_its_request_free_for_the_corrected_resend(tmp_path, monkeypatch, recorded):
    from run_agent import AIAgent

    _, manager = _home(tmp_path, monkeypatch, {"max_spawn_depth": 2}, plugins=())
    parent = _parent()
    parent._delegate_depth = 1
    try:
        def send(**extra):
            return json.loads(AIAgent._dispatch_delegate_task(
                parent, {"tasks": [{"goal": "review the first module"}], **extra}, request_id="call_1"))

        assert "No subagent was started" in send(model="other-model")["error"] and recorded == []
        assert send()["results"][0]["status"] == "completed" and len(recorded) == 1
        assert send(model="other-model").get("error") and len(recorded) == 1  # a different request, not a replay
    finally:
        manager.unload()


def test_naming_the_route_a_task_already_takes_still_runs(tmp_path, monkeypatch, recorded):
    """Restating the resolved model or provider is no conflict, blanks ask for nothing, and a declared parameter
    keeps choosing the route."""
    _, manager = _home(tmp_path, monkeypatch, {
        "backend": "probe-options", "max_spawn_depth": 2, "backends": {"probe-options": {"options": OPTIONS}}})
    try:
        out = _model_call({"tasks": [
            {"goal": "summarize the quick thing", "option": "fast", "model": "fast-model"},
            {"goal": "inherit the parent's route", "model": "Parent-Model", "provider": "openrouter"},
            {"goal": "blank fields ask for nothing", "model": "", "provider": None},
        ], "provider": " "})
        assert [r["status"] for r in out["results"]] == ["completed"] * 3
        assert [b["model"] for b in recorded] == ["fast-model", None, None]
        again = _model_call({"tasks": [{"goal": "restated twice", "model": "parent-model"}], "model": "PARENT-model"})
        assert again["results"][0]["status"] == "completed" and len(recorded) == 4
    finally:
        manager.unload()


WELCOME = "https://welcome-api.nousresearch.com/v1"
LOCAL = "http://127.0.0.1:9/v1"
MESSAGES = "http://127.0.0.1:9/anthropic"
RELAYS = {"foo": {"name": "Foo Relay", "base_url": LOCAL, "api_key": "k1"}, "bar": {"base_url": LOCAL, "api_key": "k2"}}
MOVED = "http://127.0.0.1:9/moved/v1"
KEYLESS_OPENCODE = {"opencode-zen-bridge": {"base_url": LOCAL}}
GLM_ENTRY = {"glm": {"base_url": LOCAL, "api_key": "k1"}}
NOVA = "amazon.nova-pro-v1:0"
WEST = {"bedrock": {"region": "us-west-2"}}


def _logins(*urls, suppressed=(), **first):
    """An auth.json with stored Z.AI logins at *urls*, the first one changed by *first*."""
    rows = [{"id": f"row-{i}", "label": f"row-{i}", "auth_type": "api_key", "source": "manual", "priority": i,
             "access_token": f"stored-key-{i}", "base_url": url} for i, url in enumerate(urls)]
    return {"version": 1, "credential_pool": {"zai": [{**rows[0], **first}, *rows[1:]]},
            "suppressed_sources": {"zai": list(suppressed)}}


# parent route, delegation section, what the child starts on, asks that name it, asks that name something else, and
# any other config sections, then the auth.json
NAMED_ROUTES = {
    "respelled-model": (
        {}, {"base_url": "https://api.anthropic.com", "api_key": "k", "model": "anthropic/claude-sonnet-4.5"},
        ("claude-sonnet-4-5", "anthropic"),
        [{"model": "claude-sonnet-4-5"}, {"model": "anthropic/claude-sonnet-4.5"}, {"model": "Claude-Sonnet-4.5"}],
        [{"model": "claude-opus-4-5"}, {"model": "openai/claude-sonnet-4.5"}]),
    "bare-model": (
        {}, {"base_url": "https://api.anthropic.com", "api_key": "k", "model": "claude-sonnet-4.5"},
        ("claude-sonnet-4-5", "anthropic"), [{"model": "anthropic/claude-sonnet-4.5"}], [{"model": "claude-haiku-4.5"}]),
    "pinned-model": (
        {"provider": "nous", "base_url": WELCOME, "model": "nous/welcome"}, {"model": "openai/gpt-5"},
        ("nous/welcome", "nous"), [{"model": "nous/welcome"}, {"provider": "nous"}],
        [{"model": "openai/gpt-5"}, {"model": "gpt-5"}]),
    "aggregator-model": (
        {}, {"model": "openai/gpt-5"}, ("openai/gpt-5", "openrouter"), [{"model": "OpenAI/gpt-5"}], [{"model": "gpt-5"}]),
    "named-endpoint": (
        {}, {"provider": "openrouter", "base_url": LOCAL, "api_key": "k", "model": "m"}, ("m", "custom"),
        [{"provider": "openrouter"}, {"provider": "custom"}], [{"provider": "anthropic"}, {"provider": "custom:bar"}]),
    "known-host-under-another-name": (
        {}, {"provider": "openrouter", "base_url": "https://api.anthropic.com", "api_key": "k", "model": "claude-x"},
        ("claude-x", "anthropic"), [{"provider": "anthropic"}], [{"provider": "openrouter"}]),
    "provider-alias": (
        {}, {"provider": "z.ai", "model": "glm-5"}, ("glm-5", "zai"),
        [{"provider": "z.ai"}, {"provider": "ZAI"}], [{"provider": "openrouter"}]),
    "inherited-named-custom": (
        {"provider": "custom", "requested_provider": "custom:foo", "base_url": LOCAL, "model": "m"}, {},
        ("m", "custom"), [{"provider": "custom:foo"}, {"provider": "custom"}], [{"provider": "custom:bar"}]),
    "model-only-pin-inherits-provider-name": (
        {"provider": "custom", "requested_provider": "custom:foo", "base_url": LOCAL, "model": "m"}, {"model": "m2"},
        ("m2", "custom"), [{"provider": "custom:foo", "model": "m2"}], [{"provider": "custom:foo", "model": "m"}]),
    "fallback-won": (
        {}, {"provider": "minimax", "model": "minimax-m2", "fallback_providers": [{"provider": "z.ai", "model": "glm-5"}]},
        ("glm-5", "zai"), [{"provider": "z.ai"}, {"provider": "zai", "model": "glm-5"}],
        [{"provider": "minimax"}, {"model": "minimax-m2"}]),
    "builtin-spellings": (
        {}, {"provider": "zai", "model": "glm-5"}, ("glm-5", "zai"), [{"provider": "glm"}, {"provider": "Z.AI"}],
        [{"provider": "kimi"}, {"provider": "auto"}, {"provider": "custom:zai"}]),
    "entry-spellings": (
        {}, {"provider": "foo", "model": "m"}, ("m", "foo"),
        [{"provider": "foo"}, {"provider": "custom:foo"}, {"provider": "Foo Relay"}],
        [{"provider": "bar"}, {"provider": "custom:bar"}], {"providers": RELAYS}),
    "inherited-entry-spellings": (
        {"provider": "custom", "requested_provider": "custom:foo", "base_url": LOCAL, "model": "m"}, {},
        ("m", "custom"), [{"provider": "foo"}, {"provider": "custom:foo-relay"}],
        [{"provider": "bar"}, {"provider": "custom:bar"}], {"providers": RELAYS}),
    "entry-no-longer-configured": (
        {"provider": "custom", "requested_provider": "custom:foo", "base_url": LOCAL, "model": "m"}, {},
        ("m", "custom"), [{"provider": "custom:foo"}], [{"provider": "foo"}]),
    "alias-taken-by-an-entry": (
        {}, {"provider": "zai", "model": "glm-5"}, ("glm-5", "zai"), [{"provider": "z.ai"}],
        [{"provider": "glm"}, {"provider": "custom:glm"}], {"providers": GLM_ENTRY}),
    "entry-named-like-an-alias": (
        {}, {"provider": "glm", "model": "glm-5"}, ("glm-5", "glm"), [{"provider": "custom:glm"}],
        [{"provider": "zai"}, {"provider": "z.ai"}], {"providers": GLM_ENTRY}),
    "entry-named-like-a-builtin": (
        {}, {"provider": "custom:zai", "model": "glm-5"}, ("glm-5", "custom:zai"), [{"provider": "custom:zai"}],
        [{"provider": "zai"}, {"provider": "glm"}],
        {"custom_providers": [{"name": "zai", "base_url": LOCAL, "api_key": "k1"}]}),
    "unnamed-endpoint": (
        {}, {"base_url": LOCAL, "api_key": "k", "model": "anthropic/claude-sonnet-4.5"},
        ("anthropic/claude-sonnet-4.5", "custom"), [{"provider": "custom"}],
        [{"provider": "ollama"}, {"provider": "foo"}, {"model": "claude-sonnet-4-5"}, {"model": "claude-sonnet-4.5"}],
        {"providers": RELAYS}),
    "messages-endpoint": (
        {}, {"base_url": MESSAGES, "api_key": "k", "model": "anthropic/claude-sonnet-4.5"},
        ("anthropic/claude-sonnet-4.5", "custom"), [{"model": "claude-sonnet-4-5"}, {"model": "claude-sonnet-4.5"}],
        [{"model": "claude-opus-4-5"}, {"model": "openai/claude-sonnet-4.5"}]),
    "inherited-messages-endpoint": (
        {"provider": "custom", "base_url": MESSAGES, "api_mode": "anthropic_messages", "model": "claude-sonnet-4-5"}, {},
        ("claude-sonnet-4-5", "custom"), [{"model": "anthropic/claude-sonnet-4.5"}], [{"model": "claude-haiku-4.5"}]),
    "messages-endpoint-keeping-dots": (
        {}, {"base_url": "https://dashscope.aliyuncs.com/anthropic", "api_key": "k", "model": "anthropic/claude-sonnet-4.5"},
        ("anthropic/claude-sonnet-4.5", "custom"), [{"model": "claude-sonnet-4.5"}], [{"model": "claude-sonnet-4-5"}]),
    # Startup sends the two names to different endpoints, on different wires, or refuses one.
    "openrouter-alias": ({}, {}, ("openai/parent", "openrouter"), [{"provider": "or"}, {"provider": "OpenRouter"}], []),
    "openrouter-mirror": (
        {"base_url": LOCAL}, {}, ("openai/parent", "openrouter"), [{"provider": "openrouter"}], [{"provider": "or"}],
        {"model": {"provider": "openrouter", "base_url": LOCAL}}),
    "entry-behind-a-startup-shortcut": (
        {}, {"provider": "custom:azure-foundry", "model": "m"}, ("m", "custom:azure-foundry"),
        [{"provider": "custom:azure-foundry"}], [{"provider": "azure-foundry"}],
        {"providers": {"azure-foundry": {"base_url": LOCAL, "api_key": "k1"}}}),
    "opencode-entry-on-another-wire": (
        {}, {"provider": "custom:opencode-zen-bridge", "model": "gpt-5.4"},
        ("gpt-5.4", "custom:opencode-zen-bridge"), [{"provider": "custom:opencode-zen-bridge"}],
        [{"provider": "opencode-zen-bridge"}], {"providers": KEYLESS_OPENCODE}),
    "opencode-entry-on-the-same-wire": (
        {}, {"provider": "custom:opencode-zen-bridge", "model": "glm-5"}, ("glm-5", "custom:opencode-zen-bridge"),
        [{"provider": "opencode-zen-bridge"}], [], {"providers": KEYLESS_OPENCODE}),
    "opencode-entry-with-a-stripped-url": (
        {"provider": "custom", "requested_provider": "opencode-zen-bridge", "base_url": "http://127.0.0.1:9",
         "api_mode": "anthropic_messages", "model": "claude-sonnet-4-5"}, {}, ("claude-sonnet-4-5", "custom"),
        [{"provider": "opencode-zen-bridge"}], [{"provider": "custom:opencode-zen-bridge"}],
        {"providers": {"opencode-zen-bridge": {"base_url": LOCAL, "name": "Opencode-Zen-Bridge"}}}),
    "disabled-alias": (
        {}, {"provider": "zai", "model": "glm-5"}, ("glm-5", "zai"), [{"provider": "z.ai"}], [{"provider": "glm"}],
        {"providers": {"glm": {"enabled": False}}}),
    "azure-alias-without-entra-sign-in": (
        {"provider": "azure-foundry", "base_url": "https://res.azure.com/openai/v1", "model": "m"}, {},
        ("m", "azure-foundry"), [{"provider": "azure-foundry"}], [{"provider": "azure"}],
        {"model": {"provider": "azure-foundry", "base_url": "https://res.azure.com/openai/v1", "auth_mode": "entra_id"}}),
    # The child stays on its parent's endpoint; the config has moved on, so the name now means another one.
    "edited-entry": (
        {"provider": "custom", "requested_provider": "custom:foo", "base_url": MOVED, "model": "m"}, {},
        ("m", "custom"), [{"provider": "custom:foo"}], [{"provider": "foo"}, {"provider": "Foo Relay"}],
        {"providers": RELAYS}),
    "shadowed-entry": (
        {"provider": "custom", "requested_provider": "custom:p1", "base_url": MOVED, "model": "m"}, {},
        ("m", "custom"), [{"provider": "custom:p1"}], [{"provider": "p1"}],
        {"providers": {"p1": {"base_url": LOCAL, "api_key": "k1"}},
         "custom_providers": [{"name": "p1", "base_url": MOVED, "api_key": "k2"}]}),
    "name-claimed-by-two-accounts": (
        {"provider": "custom", "requested_provider": "custom:p1", "base_url": LOCAL, "model": "m"}, {},
        ("m", "custom"), [{"provider": "custom:p1"}], [{"provider": "p1"}],
        {"providers": {"px": {"name": "p1", "base_url": LOCAL, "api_key": "k1"}},
         "custom_providers": [{"name": "p1", "base_url": LOCAL, "api_key": "k2"}]}),
    "removed-entry-named-like-a-builtin": (
        {"provider": "custom", "requested_provider": "zai", "base_url": MOVED, "model": "glm-5"}, {},
        ("glm-5", "custom"), [{"provider": "zai"}], [{"provider": "glm"}, {"provider": "z.ai"}]),
    "removed-entry-of-a-nested-child": (
        {"provider": "zai", "base_url": MOVED, "model": "glm-5"}, {}, ("glm-5", "zai"), [{"provider": "zai"}],
        [{"provider": "glm"}, {"provider": "z.ai"}]),
    # Startup's endpoint is Bedrock's for the configured region and model, or the stored login's.
    "regional-bedrock": (
        {}, {"provider": "bedrock", "model": NOVA}, (NOVA, "bedrock"),
        [{"provider": "aws"}, {"provider": "Amazon-Bedrock"}], [{"provider": "custom:aws"}, {"provider": "zai"}], WEST),
    "regional-bedrock-beside-an-entry-named-aws": (
        {}, {"provider": "bedrock", "model": NOVA}, (NOVA, "bedrock"), [{"provider": "amazon"}],
        [{"provider": "aws"}, {"provider": "custom:aws"}],
        {**WEST, "providers": {"aws": {"base_url": LOCAL, "api_key": "k1"}}}),
    "bedrock-region-changed": (
        {"provider": "bedrock", "base_url": "https://bedrock-runtime.us-east-1.amazonaws.com",
         "api_mode": "bedrock_converse", "model": NOVA}, {}, (NOVA, "bedrock"), [{"provider": "bedrock"}],
        [{"provider": "aws"}], WEST),
    "stored-login-with-its-own-url": (
        {}, {"provider": "zai", "model": "glm-5"}, ("glm-5", "zai"), [{"provider": "glm"}, {"provider": "Z.AI"}],
        [{"provider": "kimi"}, {"provider": "custom:zai"}], {}, _logins(MOVED, LOCAL)),
    "stored-login-beside-an-entry-named-glm": (
        {}, {"provider": "zai", "model": "glm-5"}, ("glm-5", "zai"), [{"provider": "z.ai"}],
        [{"provider": "glm"}, {"provider": "custom:glm"}], {"providers": GLM_ENTRY}, _logins(MOVED)),
    "stored-login-startup-skips": (
        {}, {"provider": "zai", "model": "glm-5"}, ("glm-5", "zai"), [{"provider": "glm"}], [], {},
        _logins(LOCAL, MOVED, last_status="dead", last_status_at=4e9)),
    "stored-login-elsewhere": (
        {"provider": "zai", "base_url": LOCAL, "model": "glm-5"}, {}, ("glm-5", "zai"), [{"provider": "zai"}],
        [{"provider": "glm"}, {"provider": "z.ai"}], {}, _logins(MOVED, LOCAL)),
    "either-of-two-rotating-logins": (
        {}, {"provider": "zai", "model": "glm-5"}, ("glm-5", "zai"), [{"provider": "glm"}], [{"provider": "kimi"}],
        {"credential_pool_strategies": {"zai": "round_robin"}}, _logins(MOVED, WELCOME)),
    # A login with a placeholder key is picked, then left for the environment's key and URL, not for the next login.
    "placeholder-login": (
        {"provider": "zai", "base_url": MOVED, "model": "glm-5"}, {}, ("glm-5", "zai"), [{"provider": "zai"}],
        [{"provider": "glm"}, {"provider": "z.ai"}], {}, _logins(MOVED, MOVED, access_token="your-api-key")),
    "placeholder-login-in-rotation": (
        {}, {"provider": "zai", "model": "glm-5"}, ("glm-5", "zai"), [{"provider": "glm"}, {"provider": "z.ai"}],
        [{"provider": "kimi"}], {"credential_pool_strategies": {"zai": "round_robin"}},
        _logins(MOVED, WELCOME, access_token="your-api-key", suppressed=["env:GLM_API_KEY"])),
    "removed-environment-login": (
        {}, {"provider": "zai", "model": "glm-5"}, ("glm-5", "zai"), [{"provider": "glm"}, {"provider": "z.ai"}],
        [{"provider": "kimi"}], {},
        _logins(LOCAL, MOVED, source="env:GLM_API_KEY", access_token="", suppressed=["env:GLM_API_KEY"])),
    "bedrock-section-that-is-no-mapping": (
        {}, {"provider": "zai", "model": "glm-5"}, ("glm-5", "zai"), [{"provider": "glm"}],
        [{"provider": "aws"}, {"provider": "amazon-bedrock"}], {"bedrock": "us-west-2"}),
}


@pytest.mark.parametrize("case", NAMED_ROUTES)
def test_a_named_route_is_judged_by_what_the_child_starts_on(tmp_path, monkeypatch, case):
    """Children are really constructed (only their run is stubbed), so the oracle is the child itself: naming the
    model or provider it starts on, or the configured spelling of the same one, runs; naming anything else, the
    configured model included when agent start replaces it, starts nothing for the whole batch."""
    from agent.subagents import spawn as dt
    from run_agent import AIAgent

    parent_route, delegation, runs_on, same, other, *sections = NAMED_ROUTES[case]
    built, build = [], dt._build_child_preserving_parent_tools

    def record(**kwargs):
        built.append(build(**kwargs))
        return built[-1]

    monkeypatch.setattr(dt, "_build_child_preserving_parent_tools", record)
    monkeypatch.setattr(dt, "_run_single_child", lambda task_index, goal, child=None, parent_agent=None, **kw: {
        "task_index": task_index, "status": "completed", "summary": "ok", "api_calls": 1, "duration_seconds": 0})
    monkeypatch.setattr("hermes_cli.nous_auth_keepalive.start_nous_auth_keepalive", lambda: None)
    monkeypatch.setattr("agent.agent_init.fetch_model_metadata", lambda *a, **k: {})
    home, manager = _home(tmp_path, monkeypatch, {"max_spawn_depth": 2, **delegation}, plugins=(), **(sections[0] if sections else {}))
    if len(sections) > 1:
        (home / "auth.json").write_text(json.dumps(sections[1]))
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.setenv("GLM_API_KEY", "glm-key")
    monkeypatch.setenv("GLM_BASE_URL", LOCAL)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    try:
        parent = AIAgent(**{"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1", "api_key": "parent-key",
                            "model": "openai/parent", **parent_route}, session_id="root", quiet_mode=True,
                         skip_memory=True, skip_context_files=True)
        parent._delegate_depth = 1  # an orchestrator: the call joins inline

        def send(tasks, **call):
            built.clear()
            return json.loads(AIAgent._dispatch_delegate_task(parent, {"tasks": tasks, **call}))

        plain = {"goal": "a plain sibling task"}
        assert "results" in send([plain])
        assert [(c.model, c.provider) for c in built] == [runs_on]
        for ask in other:
            for tasks, call in (([plain, {"goal": "review the first module", **ask}], {}), ([plain], ask)):
                out = send(tasks, **call)
                assert [(c.model, c.provider) for c in built] == [] and "No subagent was started" in out["error"], ask
                assert repr(runs_on[0]) in out["error"] or repr(runs_on[1]) in out["error"]
        for ask in same:
            out = send([plain, {"goal": "review the first module", **ask}], **ask)
            assert [(c.model, c.provider) for c in built] == [runs_on] * 2, (ask, out)
        if case == "pinned-model":  # no setting of the user's picks the model there
            assert "delegation.model" not in send([plain], model="openai/gpt-5")["error"]
    finally:
        manager.unload()


def test_an_unreadable_login_store_leaves_the_provider_names_usable(tmp_path, monkeypatch):
    """Startup goes on to the environment key there, and every delegate call asks this question."""
    from hermes_cli.runtime_provider_custom import startup_provider_identity

    home, manager = _home(tmp_path, monkeypatch, {}, plugins=())
    (home / "auth.json").mkdir()
    monkeypatch.setenv("GLM_BASE_URL", LOCAL)
    try:
        assert startup_provider_identity("glm", LOCAL, "glm-5") == ("builtin", "zai")
        assert startup_provider_identity("glm", MOVED, "glm-5") is None
    finally:
        manager.unload()


@pytest.mark.parametrize("name, provider, variables, runs_at, not_at", [
    ("glm", "zai", {"GLM_API_KEY": "replaced-glm-key", "GLM_BASE_URL": LOCAL}, LOCAL, MOVED),
    ("moonshot", "kimi-coding", {"KIMI_API_KEY": "sk-kimi-replaced-key"}, "https://api.kimi.com/coding/v1",
     "https://api.moonshot.ai/v1"),
])
def test_a_replaced_environment_key_revives_its_login_as_the_next_start_does(
        tmp_path, monkeypatch, name, provider, variables, runs_at, not_at):
    """A new key clears the old one's dead mark and may move the endpoint; asking must not save either."""
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from hermes_cli.runtime_provider_custom import startup_provider_identity

    home, manager = _home(tmp_path, monkeypatch, {}, plugins=())
    for variable, value in variables.items():
        monkeypatch.setenv(variable, value)
    login = {"id": "row-0", "label": "row-0", "auth_type": "api_key", "source": f"env:{next(iter(variables))}", "priority": 0,
             "base_url": MOVED, "secret_fingerprint": "sha256:0000000000000000", "last_status": "dead", "last_status_at": 4e9}
    spare = {"id": "row-1", "label": "row-1", "auth_type": "api_key", "source": "manual", "priority": 1,
             "access_token": "stored-key-1", "base_url": MOVED}
    store = home / "auth.json"
    store.write_text(json.dumps({"version": 1, "credential_pool": {provider: [login, spare]}}))
    before = store.read_bytes()
    try:
        assert startup_provider_identity(name, runs_at, "m") == ("builtin", provider)
        assert startup_provider_identity(name, not_at, "m") is None
        assert store.read_bytes() == before
        assert resolve_runtime_provider(requested=name, target_model="m")["base_url"].removesuffix("/v1") == runs_at.removesuffix("/v1")
    finally:
        manager.unload()


def test_a_global_backend_switch_is_refused_on_a_managed_install(tmp_path, monkeypatch):
    """Like every other config writer: a package-manager-managed install's config.yaml is never written."""
    home, manager = _home(tmp_path, monkeypatch, {"backend": "probe-options"})
    try:
        from agent.delegation_backends import set_global_backend

        before = (home / "config.yaml").read_bytes()
        monkeypatch.setenv("HERMES_MANAGED", "nixos")
        with pytest.raises(PermissionError, match="managed by nixos"):
            set_global_backend("default")
        assert (home / "config.yaml").read_bytes() == before
    finally:
        manager.unload()


def test_plugin_parameters_never_redefine_core_or_route_fields(tmp_path, monkeypatch):
    from agent.delegation_provider import DelegationProvider
    from agent.subagents.routes import schema_extension

    class Greedy(DelegationProvider):
        @property
        def name(self):
            return "greedy"

        def task_parameters(self, config):
            return {"goal": {"type": "string"}, "model": {"type": "string"}, "api_key": {"type": "string"},
                    "tier": {"type": "string", "enum": ["a", "b"]}}

        def route_task(self, task, config):
            return {}

    from agent.delegation_registry import _registry

    greedy = Greedy()
    _registry.register(greedy)
    try:
        params, _ = schema_extension({"backend": "greedy"})
        assert set(params) == {"tier"}
    finally:
        _registry.restore_registration("greedy", greedy, None)


def test_route_task_always_sees_the_core_task_position(tmp_path, monkeypatch):
    """``index`` is core's: a provider declaring it never lets the model's value replace the real position."""
    from agent.delegation_provider import DelegationProvider
    from agent.delegation_registry import _registry
    from agent.subagents.routes import resolve_task_routes, schema_extension

    seen = []

    class Positional(DelegationProvider):
        @property
        def name(self):
            return "positional"

        def task_parameters(self, config):
            return {"index": {"type": "integer"}}

        def route_task(self, task, config):
            seen.append(task["index"])
            return {}

    positional = Positional()
    _registry.register(positional)
    try:
        assert schema_extension({"backend": "positional"})[0] == {}
        _, err = resolve_task_routes([{"goal": "first", "index": 7}, {"goal": "second", "index": 0}],
                                     {"backend": "positional"}, _parent())
        assert err is None and seen == [0, 1]
    finally:
        _registry.restore_registration("positional", positional, None)


def test_backend_key_reads_through_the_real_loader(tmp_path, monkeypatch):
    """``delegation.backend`` defaults to ``default`` and a configured value reaches the registry."""
    from agent.delegation_registry import configured_backend
    from hermes_cli.config import load_config
    from agent.subagents.config import _load_config

    _, manager = _home(tmp_path / "unset", monkeypatch, {}, plugins=())
    try:
        assert load_config()["delegation"]["backend"] == "default"
        assert configured_backend(_load_config()) == "default"
    finally:
        manager.unload()
    _, manager = _home(tmp_path / "set", monkeypatch, {"backend": " Probe-Options "})
    try:
        assert configured_backend(_load_config()) == "probe-options"
    finally:
        manager.unload()


def test_backend_settings_come_from_its_own_backends_block(tmp_path, monkeypatch):
    """A backend's settings are ``delegation.backends.<its name>``: the same keys beside the core delegation keys
    or under another backend's name are not its settings."""
    _, manager = _home(tmp_path, monkeypatch, {"backend": "probe-options", "options": OPTIONS,
                                               "backends": {"model_map": {"options": OPTIONS}}})
    try:
        assert _task_props(_definition())["option"]["enum"] == []
    finally:
        manager.unload()


def test_default_strategy_is_the_bundled_plugin_through_the_same_seam(tmp_path, monkeypatch, recorded):
    from agent.delegation_registry import get_active_provider
    from agent.subagents.spawn import delegate_task

    _, manager = _home(tmp_path / "on", monkeypatch, {"model": "pinned-model"}, plugins=())
    try:
        assert manager._plugins["delegation/default"].enabled
        provider = get_active_provider({})
        assert provider.name == "default"
        assert type(provider).__module__.startswith("hermes_plugins.delegation__default")
        delegate_task(tasks=[{"goal": "one plain delegated task"}], parent_agent=_parent())
        assert recorded[-1]["model"] == "pinned-model"
    finally:
        manager.unload()
    # Disabling the bundled default is the one way to have no strategy: a clear refusal, base schema.
    _, manager = _home(tmp_path / "off", monkeypatch, {}, plugins=(), disabled=("delegation/default",))
    try:
        out = json.loads(delegate_task(tasks=[{"goal": "one plain delegated task"}], parent_agent=_parent()))
        assert "delegation/default is disabled" in out["error"]
        assert "option" not in _task_props(_definition())
    finally:
        manager.unload()


def test_runtime_with_zero_plugins_loaded_still_delegates_on_the_bundled_default(tmp_path, monkeypatch, recorded):
    """Delegation is a core tool: a runtime whose plugin sweep never ran (or was pinned empty) loads the
    bundled default strategy on first use instead of losing delegate_task."""
    from agent import delegation_registry
    from agent.delegation_registry import _load_bundled, _registry, get_active_provider
    from agent.subagents.spawn import delegate_task

    monkeypatch.setattr(delegation_registry, "_first_use", {})

    home = tmp_path / ".hermes"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(yaml.safe_dump({"delegation": {"model": "pinned-model"}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    pinned = PluginManager()
    pinned._discovered = True  # zero plugins, discovery never runs
    monkeypatch.setattr(plugins_mod, "_plugin_manager", pinned)
    previous = _registry.snapshot_registration("default")
    if previous is not None:
        _registry.restore_registration("default", previous, None)
    try:
        delegate_task(tasks=[{"goal": "one plain delegated task"}], parent_agent=_parent())
        assert recorded[-1]["model"] == "pinned-model"
        assert get_active_provider({}).name == "default"
        assert _load_bundled("../../tools") is None  # config text never becomes a path
    finally:
        current = _registry.snapshot_registration("default")
        if current is not None:
            _registry.restore_registration("default", current, previous)


def test_first_use_default_never_outlives_a_later_disable(tmp_path, monkeypatch, recorded):
    """The first-use load of the bundled default is not a second, permanent registration: once
    ``delegation/default`` is disabled, the next delegation refuses even in the runtime that loaded it."""
    from agent import delegation_registry
    from agent.delegation_registry import _registry
    from agent.subagents.spawn import delegate_task

    monkeypatch.setattr(delegation_registry, "_first_use", {})
    home = tmp_path / ".hermes"
    home.mkdir(parents=True)
    config = home / "config.yaml"
    config.write_text(yaml.safe_dump({"delegation": {"model": "pinned-model"}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    pinned = PluginManager()
    pinned._discovered = True  # zero plugins, discovery never runs
    monkeypatch.setattr(plugins_mod, "_plugin_manager", pinned)
    previous = _registry.snapshot_registration("default")
    if previous is not None:
        _registry.restore_registration("default", previous, None)
    try:
        delegate_task(tasks=[{"goal": "one plain delegated task"}], parent_agent=_parent())
        assert recorded[-1]["model"] == "pinned-model"
        config.write_text(yaml.safe_dump({"plugins": {"disabled": ["delegation/default"]},
                                          "delegation": {"model": "pinned-model"}}), encoding="utf-8")
        out = json.loads(delegate_task(tasks=[{"goal": "one plain delegated task"}], parent_agent=_parent()))
        assert "delegation/default is disabled" in out.get("error", "")
        assert len(recorded) == 1
    finally:
        current = _registry.snapshot_registration("default")
        if current is not None:
            _registry.restore_registration("default", current, previous)


def test_a_replacement_default_strategy_gets_the_full_route_contract(monkeypatch):
    """Rules follow the route, not the name: a provider registered as ``default`` that returns a speed tier and
    a label has the tier checked and applied, exactly like any other backend."""
    from agent.delegation_provider import DelegationProvider
    from agent.subagents.routes import resolve_task_routes

    class Replacement(DelegationProvider):
        @property
        def name(self):
            return "default"

        def route_task(self, task, config):
            return {"base_url": "https://chatgpt.com/backend-api/codex", "api_key": "k", "model": "gpt-6-astra",
                    "service_tier": "fast", "label": "codex-fast"}

    monkeypatch.setattr("agent.subagents.routes._active_provider", lambda config: Replacement())
    (route,), error = resolve_task_routes([{"goal": "one plain delegated task"}], {}, _parent())
    assert error is None and route.label == "codex-fast"
    assert route.creds["service_tier"] == "priority" and route.creds["request_overrides"]["service_tier"] == "priority"


def test_an_unavailable_replacement_default_falls_back_to_the_bundled_strategy(monkeypatch):
    """A provider registered as ``default`` that reports unavailable never takes delegation down: the enabled
    bundled default strategy serves the task instead."""
    from agent import delegation_registry
    from agent.delegation_provider import DelegationProvider
    from agent.delegation_registry import _registry, get_active_provider

    class Unavailable(DelegationProvider):
        @property
        def name(self):
            return "default"

        def is_available(self):
            return False

        def route_task(self, task, config):
            raise AssertionError("an unavailable provider is never asked for a route")

    monkeypatch.setattr(delegation_registry, "_first_use", {})
    previous = _registry.snapshot_registration("default")
    if previous is not None:
        _registry.restore_registration("default", previous, None)
    _registry.register(Unavailable())
    try:
        provider = get_active_provider({})
        assert provider is not None and provider.is_available()
        assert provider.route_task({"goal": "g", "index": 0}, {"model": "m"}) == {"model": "m"}
    finally:
        current = _registry.snapshot_registration("default")
        if current is not None:
            _registry.restore_registration("default", current, previous)



def test_route_instructions_and_toolset_cap_reach_the_child_and_never_widen(tmp_path, monkeypatch, recorded):
    """A route's standing instructions ride to the child build, and its toolset cap only narrows the parent's
    tools: a capped toolset the parent lacks is never granted (Muse Code-style custom agents)."""
    scout = {"name": "scout", "description": "read-only recon", "base_url": "http://127.0.0.1:9/v1", "model": "m",
             "instructions": "Never edit files. Report path:line anchors.", "toolsets": ["file", "browser"]}
    _, manager = _home(tmp_path, monkeypatch, {"backend": "probe-options",
                                               "backends": {"probe-options": {"options": [scout]}}})
    try:
        from agent.subagents.spawn import delegate_task
        from agent.subagents.toolsets import _resolve_child_toolsets
        parent = _parent()
        parent.enabled_toolsets = ["file", "terminal"]
        json.loads(delegate_task(tasks=[{"goal": "map the upload retry path", "option": "scout"}], parent_agent=parent))
        (kwargs,) = recorded
        assert kwargs["route_instructions"] == "Never edit files. Report path:line anchors."
        assert kwargs["toolsets"] is None
        enabled, _ = _resolve_child_toolsets(parent, kwargs["route_toolsets"], "leaf")
        assert "file" in enabled and "terminal" not in enabled and "browser" not in enabled
    finally:
        manager.unload()


def test_a_route_cap_that_leaves_no_tool_refuses_that_task_only(tmp_path, monkeypatch, recorded):
    """A malformed cap (one that cannot even be compared too), a cap naming only toolsets the parent lacks or
    disables, and one whose only tool is unavailable here would each run a child uncapped or tool-less: each
    refuses its own task, and siblings still run."""
    base = {"base_url": "http://127.0.0.1:9/v1", "model": "m"}
    caps = {"bad": "file", "absent": ["browser"], "disabled": ["file"], "mixed": {"file": True, 1: True},
            "unavailable": ["probe-unavailable"], "orchestrate": ["delegation"]}
    options = [{"name": n, "description": n, **base, "toolsets": cap} for n, cap in caps.items()] + [OPTIONS[0]]
    _, manager = _home(tmp_path, monkeypatch, {"backend": "probe-options",
                                               "backends": {"probe-options": {"options": options}}})
    try:
        from agent.subagents.spawn import delegate_task
        from tools.registry import registry
        parent = _parent()
        # "unavailable": the parent has the toolset, but its only tool's check fails here (no provider configured).
        registry.register(name="unavailable_probe_tool", toolset="probe-unavailable", handler=lambda a, **k: "ok",
                          check_fn=lambda: False, schema={"name": "unavailable_probe_tool", "description": "d",
                                                          "parameters": {"type": "object", "properties": {}}})
        parent.enabled_toolsets, parent.disabled_toolsets = ["file", "terminal", "probe-unavailable"], ["file"]
        tasks = [{"goal": f"map the upload retry path {n}", "option": n} for n in (*caps, "fast")]
        try:
            out = json.loads(delegate_task(tasks=tasks[:5] + tasks[-1:], parent_agent=parent))
        finally:
            registry.deregister("unavailable_probe_tool")
        *refused, fast = out["results"]
        assert [r["status"] for r in refused] == ["error"] * 5
        assert all("toolsets" in r["error"] for r in refused)
        assert fast["status"] == "completed" and len(recorded) == 1

        # Disabling a bundle (hermes-cli) keeps core tools in the real selector, so a file cap still runs.
        parent.disabled_toolsets = ["hermes-cli"]
        parent.enabled_toolsets = ["file", "terminal"]
        out = json.loads(delegate_task(tasks=[tasks[2]], parent_agent=parent))
        assert out["results"][0]["status"] == "completed" and len(recorded) == 2

        # A connected MCP server (inherited by every narrowed child) never lets an empty cap through.
        registry.register(name="mcp_probe_tool", toolset="mcp-probe", handler=lambda a, **k: "ok", schema={
            "name": "mcp_probe_tool", "description": "d", "parameters": {"type": "object", "properties": {}}})
        try:
            parent.enabled_toolsets, parent.disabled_toolsets = ["file", "mcp-probe"], []
            out = json.loads(delegate_task(tasks=[tasks[1], tasks[-1]], parent_agent=parent))
            assert out["results"][0]["status"] == "error" and "toolsets" in out["results"][0]["error"]
            assert out["results"][1]["status"] == "completed" and len(recorded) == 3
        finally:
            registry.deregister("mcp_probe_tool")

        # A delegation-only cap is judged as the orchestrator the child would be: it runs while depth remains,
        # and refuses once the child could only be a leaf.
        from agent.subagents import config as subagent_config
        monkeypatch.setattr(subagent_config, "_get_orchestrator_enabled", lambda: True)
        monkeypatch.setattr(subagent_config, "_get_max_spawn_depth", lambda: 3)
        parent.enabled_toolsets, parent.disabled_toolsets = ["file", "delegation"], []
        out = json.loads(delegate_task(tasks=[tasks[-2]], parent_agent=parent))
        assert out["results"][0]["status"] == "completed" and len(recorded) == 4
        monkeypatch.setattr(subagent_config, "_get_orchestrator_enabled", lambda: False)
        out = json.loads(delegate_task(tasks=[tasks[-2], tasks[-1]], parent_agent=parent))
        assert [r["status"] for r in out["results"]] == ["error", "completed"] and len(recorded) == 5
    finally:
        manager.unload()


def test_a_capped_route_builds_a_briefed_leaf_and_the_default_backend_never_caps(monkeypatch):
    """The child build gets the route's brief and only its capped tools: a cap without the delegation toolset
    is a leaf (no delegate_task via orchestrator promotion), and an explicit continue toolset list wins. The
    default backend never turns stray delegation.instructions/toolsets into a cap or brief for every child."""
    from unittest.mock import MagicMock
    import run_agent
    from agent.subagents import spawn
    from plugins.delegation.default import DefaultDelegationProvider
    monkeypatch.setattr(spawn, "_get_orchestrator_enabled", lambda: True)
    monkeypatch.setattr(spawn, "_get_max_spawn_depth", lambda: 3)
    seen = {}
    monkeypatch.setattr(run_agent, "AIAgent", lambda **kw: (seen.update(kw), MagicMock(session_id="c1"))[1])
    parent = _parent()
    parent.enabled_toolsets, parent.disabled_toolsets = ["file", "terminal", "delegation"], []
    common = dict(task_index=0, goal="g", context=None, model="m", max_iterations=5, task_count=1,
                  parent_agent=parent, override_provider="custom", override_base_url="http://127.0.0.1:9/v1",
                  override_api_key="k", route_instructions="Never edit files.")
    spawn._build_child_agent(toolsets=None, route_toolsets=["file", "browser"], **common)
    assert "STANDING INSTRUCTIONS FOR THIS SUBAGENT:\nNever edit files." in seen["ephemeral_system_prompt"]
    assert seen["enabled_toolsets"] == ["file"]
    # action='continue' rebuilds with the child's own saved toolsets: they win over the route cap, and a child
    # saved without delegation (a capped leaf) stays a leaf.
    spawn._build_child_agent(toolsets=["terminal"], route_toolsets=["file"], **common)
    assert seen["enabled_toolsets"] == ["terminal"]
    spawn._build_child_agent(toolsets=["terminal", "delegation"], route_toolsets=None, **common)
    assert "delegation" in seen["enabled_toolsets"]

    routed = DefaultDelegationProvider().route_task(
        {"goal": "g"}, {"model": "m", "instructions": "x", "toolsets": ["file"], "service_tier": "fast"})
    assert routed == {"model": "m"}
