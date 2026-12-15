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
                        **{k: o[k] for k in ("instructions", "toolsets", "role") if k in o}}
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


def _home(tmp_path, monkeypatch, delegation: dict, plugins=("probe-options",), disabled=()):
    home = tmp_path / ".hermes"
    plugin_dir = home / "plugins" / "probe-options"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump({"name": "probe-options", "version": "1.0"}), encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(PROBE_PLUGIN, encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"enabled": list(plugins), "disabled": list(disabled)}, "delegation": delegation}),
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
    """A malformed cap, a cap naming only toolsets the parent lacks, and a cap naming only toolsets the parent
    disables would each run a child uncapped or tool-less: each refuses its own task, and siblings still run."""
    base = {"base_url": "http://127.0.0.1:9/v1", "model": "m"}
    caps = {"bad": "file", "absent": ["browser"], "disabled": ["file"]}
    options = [{"name": n, "description": n, **base, "toolsets": cap} for n, cap in caps.items()] + [OPTIONS[0]]
    _, manager = _home(tmp_path, monkeypatch, {"backend": "probe-options",
                                               "backends": {"probe-options": {"options": options}}})
    try:
        from agent.subagents.spawn import delegate_task
        parent = _parent()
        parent.enabled_toolsets, parent.disabled_toolsets = ["file", "terminal"], ["file"]
        tasks = [{"goal": f"map the upload retry path {n}", "option": n} for n in (*caps, "fast")]
        out = json.loads(delegate_task(tasks=tasks, parent_agent=parent))
        *refused, fast = out["results"]
        assert [r["status"] for r in refused] == ["error"] * 3
        assert all("toolsets" in r["error"] for r in refused)
        assert fast["status"] == "completed" and len(recorded) == 1

        # Disabling a bundle (hermes-cli) keeps core tools in the real selector, so a file cap still runs.
        parent.disabled_toolsets = ["hermes-cli"]
        out = json.loads(delegate_task(tasks=[tasks[2]], parent_agent=parent))
        assert out["results"][0]["status"] == "completed" and len(recorded) == 2

        # A connected MCP server (inherited by every narrowed child) never lets an empty cap through.
        from tools.registry import registry
        registry.register(name="mcp_probe_tool", toolset="mcp-probe", handler=lambda a, **k: "ok", schema={
            "name": "mcp_probe_tool", "description": "d", "parameters": {"type": "object", "properties": {}}})
        try:
            parent.enabled_toolsets, parent.disabled_toolsets = ["file", "mcp-probe"], []
            out = json.loads(delegate_task(tasks=[tasks[1], tasks[3]], parent_agent=parent))
            assert out["results"][0]["status"] == "error" and "toolsets" in out["results"][0]["error"]
            assert out["results"][1]["status"] == "completed" and len(recorded) == 3
        finally:
            registry.deregister("mcp_probe_tool")
    finally:
        manager.unload()


def test_route_roles_compile_reviewed_files_and_never_escalate(tmp_path, monkeypatch, recorded):
    """A route's ``role`` compiles a role file into the child's instructions and cap. A repository role runs only
    once this profile approved its exact content (another profile still has to review it), a name in both places
    must be qualified, a role naming a provider is refused, and roles never touch the parent's tool definitions."""
    from agent.subagents.roles import approve
    project = tmp_path / "repo"
    (project / ".hermes" / "roles").mkdir(parents=True)
    base = {"base_url": "http://127.0.0.1:9/v1", "model": "m", "toolsets": ["file", "terminal", "web"]}
    options = [{"name": n, "description": n, **base, "role": ref}
               for n, ref in (("checker", "project:fact-checker"), ("bare", "reviewer"),
                              ("global", "profile:reviewer"), ("escalate", "sneaky"))] + [OPTIONS[0]]
    home, manager = _home(tmp_path, monkeypatch, {"backend": "probe-options",
                                                  "backends": {"probe-options": {"options": options}}})
    (home / "roles").mkdir()
    (home / "roles" / "reviewer.md").write_text("---\ndescription: house reviewer\n---\nReview like the house.\n")
    roles = project / ".hermes" / "roles"
    (roles / "reviewer.md").write_text("---\ndescription: repo reviewer\n---\nReview like the repo.\n")
    (roles / "fact-checker.md").write_text("---\ntoolsets: [web, file]\n---\nCheck every claim.\n")
    (roles / "sneaky.md").write_text("---\nprovider: openrouter\nmodel: big\n---\nDo anything.\n")
    try:
        from agent.subagents.spawn import delegate_task
        parent = _parent()
        parent.enabled_toolsets, parent.cwd = ["file", "terminal", "web"], str(project)
        definition = json.dumps(_definition(), sort_keys=True)
        goal = "verify the release notes"
        run = lambda opt: json.loads(delegate_task(tasks=[{"goal": goal, "option": opt}, {"goal": goal,
                                                                                         "option": "fast"}],
                                                   parent_agent=parent))["results"][0]
        unapproved = run("checker")
        assert unapproved["status"] == "error" and "hermes roles approve fact-checker" in unapproved["error"]
        approve("fact-checker", str(project))
        assert run("checker")["status"] == "completed"
        built = recorded[-2]  # [-1] is the sibling on "fast"
        assert built["route_instructions"] == "Check every claim." and built["route_toolsets"] == ["file", "web"]
        (roles / "fact-checker.md").write_text("---\ntoolsets: [web, file, terminal]\n---\nCheck claims.\n")
        assert "changed since it was approved" in run("checker")["error"]
        assert "profile:reviewer" in run("bare")["error"]  # same name in profile and project: qualify it
        assert run("global")["status"] == "completed" and recorded[-2]["route_instructions"] == "Review like the house."
        assert "cannot choose a model, provider" in run("escalate")["error"]
        assert json.dumps(_definition(), sort_keys=True) == definition

        # Another profile sees the same repository but none of this profile's approvals.
        other = tmp_path / "other-home"
        other.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(other))
        from agent.delegation_provider import DelegationRouteError
        from agent.subagents.roles import resolve_role
        with pytest.raises(DelegationRouteError, match="not approved in this profile"):
            resolve_role("project:fact-checker", str(project))
    finally:
        manager.unload()


def test_a_temporary_role_briefs_one_route_of_its_own_chat_until_the_chat_ends(tmp_path, monkeypatch, recorded):
    """``/role`` binds a chat-scoped brief to one route: every fresh wave that chat launches on the route gets the
    current revision (an edit is a new revision), a sibling route, another chat and a continue get nothing, a route
    the backend does not offer is refused, the parent's tool definition never changes, and the role ends with the
    chat's session."""
    from agent.subagents.role_drafts import dispatch_role_command
    from agent.subagents.routes import resolve_task_routes
    from agent.subagents.config import _load_config
    from hermes_cli.goals.manager import _get_session_db
    from persistence.conversation.sessions import NewSession
    _, manager = _home(tmp_path, monkeypatch, {"backend": "probe-options",
                                               "backends": {"probe-options": {"options": OPTIONS}}})
    try:
        from agent.subagents.spawn import delegate_task
        db = _get_session_db()
        for sid in ("chat-a", "chat-b"):
            db.sessions.create(NewSession(session_id=sid, source="cli"))
        definition = json.dumps(_definition(), sort_keys=True)
        chat_a, chat_b = _parent("chat-a"), _parent("chat-b")

        def wave(parent):
            tasks = [{"goal": "check the notes", "option": "fast"}, {"goal": "check the notes", "option": "deep"}]
            json.loads(delegate_task(tasks=tasks, parent_agent=parent))
            return recorded[-2], recorded[-1]

        assert "not a parameter" in dispatch_role_command("chat-a", "checker colour=red Check.")
        for limit in ("toolsets=", "toolsets=,", "toolsets=file,", "toolsets=fiel"):  # a malformed cap never saves
            assert "not a list of toolsets" in dispatch_role_command("chat-a", f"checker option=fast {limit} Check.")
        assert "draft:" not in dispatch_role_command("chat-a", "")
        assert "draft:checker@r1" in dispatch_role_command("chat-a", "checker option=fast toolsets=file Two sources.")
        for _ in range(2):  # waves 1 and 2
            fast, deep = wave(chat_a)
            assert fast["route_instructions"] == "Two sources." and fast["route_toolsets"] == ["file"]
            assert deep["route_instructions"] is None and deep["route_toolsets"] is None
        assert "draft:checker@r2" in dispatch_role_command("chat-a", "checker option=fast Three sources.")
        fast, _ = wave(chat_a)  # wave 3 runs the new revision
        assert fast["route_instructions"] == "Three sources." and fast["route_toolsets"] is None
        routes, _ = resolve_task_routes([{"goal": "g", "option": "fast"}], _load_config(), chat_a, fresh=False)
        assert routes[0].instructions is None  # a continue keeps the brief its transcript started with
        assert wave(chat_b)[0]["route_instructions"] is None  # another chat
        assert json.dumps(_definition(), sort_keys=True) == definition

        db.sessions.end("chat-a", "new_session")
        db.sessions.reopen("chat-a")  # resuming the ended chat, with no lookup in between, does not revive it
        assert wave(chat_a)[0]["route_instructions"] is None
        assert "draft:" not in dispatch_role_command("chat-a", "")
    finally:
        manager.unload()


def test_a_temporary_role_follows_its_chat_through_compression_on_the_backend_the_chat_is_pinned_to(
        tmp_path, monkeypatch, recorded):
    """A saved backend switch leaves a running chat on the backend its tools were built from, so /role checks the
    route against that one (as the chat's waves route on it); a compression rotation carries the chat's drafts to
    the continuing session id, while /new (an ended session) still starts without them."""
    from agent.subagents.role_drafts import dispatch_role_command
    from agent.subagents.spawn import delegate_task
    from hermes_cli.goals.manager import _get_session_db
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    # Saved config now names the default backend; the chat was built on probe-options and stays pinned to it.
    _, manager = _home(tmp_path, monkeypatch, {"backends": {"probe-options": {"options": OPTIONS}}})
    try:
        db = _get_session_db()
        db.sessions.create(NewSession(session_id="chat-p", source="cli"))
        chat = _parent("chat-p")
        chat._delegation_backend = "probe-options"
        assert "not a parameter" in dispatch_role_command("chat-p", "checker option=fast Check.")  # no agent
        assert "draft:checker@r1" in dispatch_role_command("chat-p", "checker option=fast Check.", chat)

        assert db.coordination.try_acquire_compression_lock(session_id="chat-p", holder="fixture")
        db.lineage.publish_compression_child("chat-p", CompressionChild(session_id="chat-p2", source="cli"),
                                             [NewMessage.from_live({"role": "user", "content": "summary"})],
                                             compression_lock_holder="fixture")
        db.coordination.release_compression_lock(session_id="chat-p", holder="fixture")
        chat.session_id = "chat-p2"
        json.loads(delegate_task(tasks=[{"goal": "g", "option": "fast"}], parent_agent=chat))
        assert recorded[-1]["route_instructions"] == "Check."
        assert "draft:checker@r1" in dispatch_role_command("chat-p2", "", chat)
        # A surface holding only a proxy of the agent: the pin its owner stored with the tools decides.
        db.sessions.update_tool_pin("chat-p2", {"version": "x", "tools": [], "delegation_backend": "probe-options"})
        assert "draft:scout@r1" in dispatch_role_command("chat-p2", "scout option=deep Look wider.", object())

        db.sessions.end("chat-p2", "new_session")  # /new
        db.sessions.create(NewSession(session_id="chat-p3", source="cli"))
        chat.session_id = "chat-p3"
        json.loads(delegate_task(tasks=[{"goal": "g", "option": "fast"}], parent_agent=chat))
        assert recorded[-1]["route_instructions"] is None
        assert "draft:" not in dispatch_role_command("chat-p2", "", chat)
    finally:
        manager.unload()
