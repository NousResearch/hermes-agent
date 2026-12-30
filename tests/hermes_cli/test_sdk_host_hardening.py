"""Targeted regression tests for SDK host runtime hardening."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import pytest

import hermes_yaml as yaml
import providers
from agent.runtime_scope import bind_state, scope_for_profile
from agent.secret_scope import UnscopedSecretError
from cron import jobs as cron_jobs
from hermes_cli import middleware, plugin_host, plugin_host_child, plugin_oauth, plugins
from hermes_cli import plugin_provider_requests as ppr
from hermes_cli.plugin_host_wire import HostCallableReleased
from hermes_cli.plugin_sdk import activation as sdk_activation
from hermes_cli.plugin_sdk import delivery as sdk_delivery
from hermes_cli.plugin_sdk import http as sdk_http
from hermes_cli.plugin_sdk import model as sdk_model
from hermes_cli.plugin_sdk import publish_profiles
from hermes_cli.plugin_sdk import services as sdk_services
from hermes_cli.plugins_context import _BLOCKED_SECRET_ENV_VARS, _PLUGIN_CATEGORY_ROOTS, PluginContext
from hermes_cli.plugins_manifest import _portable_data_namespace
from hermes_cli.plugins_state import PluginState
from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
from hermes_sdk import Plugin, ToolError
from hermes_sdk.hooks import OutputHook, descriptor
from hermes_sdk.providers import ProviderProfile
from hermes_sdk.services import Choice, HttpError, OAuthError
from plugins.plugin_storage import plugin_data_dir
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tools.registry import registry
from utils import url_safety


def _ctx(home: Path, *, name: str = "demo", key: str = "", requires_env: list[str] | None = None) -> PluginContext:
    manifest = plugins.PluginManifest(name=name, key=key, path=str(home / "plugins" / name), requires_env=requires_env or [])
    manager = plugins.PluginManager(scope_key=str(home), owner_home=home)
    return PluginContext(manifest, manager)


# ── plugins_state.py ─────────────────────────────────────────────────────────────────────────────


def test_plugin_state_keeps_hashed_namespace_and_protects_native_and_dual_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    # Native-only state.json (no prior hashed state file) must NEVER be overwritten.
    native_dir = plugin_data_dir("native-only")
    native_file = native_dir / "state.json"
    native_file.write_text('{"native_schema": 1}', encoding="utf-8")

    st_native = PluginState("native-only")
    assert st_native.data_dir == tmp_path / "plugin-data" / _portable_data_namespace("native-only")
    assert st_native.sdk_data_dir == tmp_path / "plugin-data" / "native-only"
    assert st_native.get("native_schema") is None
    st_native.set("managed_key", "v1")
    assert json.loads(native_file.read_text(encoding="utf-8")) == {"native_schema": 1}
    assert st_native.get("managed_key") == "v1"

    # Dual-dir: existing hashed state.json survives alongside plugin_data_dir(name)/state.json.
    dual_old = tmp_path / "plugin-data" / _portable_data_namespace("dual")
    dual_old.mkdir(parents=True)
    (dual_old / "state.json").write_text('{"cursor": 42}', encoding="utf-8")
    dual_native = plugin_data_dir("dual") / "state.json"
    dual_native.write_text('{"native": true}', encoding="utf-8")

    st_dual = PluginState("dual")
    assert st_dual.path == dual_old / "state.json"
    assert st_dual.get("cursor") == 42
    st_dual.set("next", 43)
    assert json.loads((dual_old / "state.json").read_text(encoding="utf-8")) == {"cursor": 42, "next": 43}
    assert json.loads(dual_native.read_text(encoding="utf-8")) == {"native": True}

    # Delete is atomic and idempotent.
    st_dual.delete("missing")
    st_dual.delete("cursor")
    st_dual.delete("cursor")
    assert json.loads((dual_old / "state.json").read_text(encoding="utf-8")) == {"next": 43}
    assert not list(dual_old.glob("*.tmp"))

    # sdk_data_dir does not create the directory on read; unsafe names are hashed.
    fresh = PluginState("fresh-plugin")
    assert fresh.sdk_data_dir == tmp_path / "plugin-data" / "fresh-plugin"
    assert not fresh.sdk_data_dir.exists()
    unsafe = PluginState("CON")
    assert unsafe.sdk_data_dir.name.startswith("agent-plugin-")
    assert unsafe.data_dir.name.startswith("agent-plugin-")

    portable = PluginState("x", data_namespace="agent-plugin-portable-1234abcd")
    assert portable.data_dir.name == "agent-plugin-portable-1234abcd"
    assert portable.sdk_data_dir.name == "agent-plugin-portable-1234abcd"


# ── plugins_context.py (owner scoping, category roots, secret blocklist, handler tuple identity) ─


def test_context_config_scoped_to_owner_home_and_resets_on_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    owner = tmp_path / "owner"
    other = tmp_path / "other"
    owner.mkdir()
    other.mkdir()
    (owner / "config.yaml").write_text("plugins:\n  entries:\n    demo:\n      settings:\n        who: owner\n", encoding="utf-8")
    (other / "config.yaml").write_text("plugins:\n  entries:\n    demo:\n      settings:\n        who: other\n", encoding="utf-8")
    ctx = _ctx(owner, name="demo")
    services = sdk_services.bind_services(ctx)  # type: ignore[arg-type]

    token = set_hermes_home_override(other)
    try:
        assert services.settings.get("who") == "owner"
        services.settings.set("written", "yes")
        assert get_hermes_home() == other

        # A retained native PluginContext keeps get_config/set_config and state on the active override.
        assert ctx.get_config("who") == "other"
        ctx.set_config("native_written", "other")
        ctx.state.set("native_written", "other")
        assert ctx.get_config("native_written") == "other"
        assert ctx.state.path.is_relative_to(other)

        monkeypatch.setattr(plugins, "load_config_readonly", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        with pytest.raises(RuntimeError, match="boom"):
            services.settings.get("who")
        assert get_hermes_home() == other
    finally:
        reset_hermes_home_override(token)

    owner_cfg = yaml.safe_load((owner / "config.yaml").read_text(encoding="utf-8"))
    other_cfg = yaml.safe_load((other / "config.yaml").read_text(encoding="utf-8"))
    assert owner_cfg["plugins"]["entries"]["demo"]["settings"]["written"] == "yes"
    assert "native_written" not in owner_cfg["plugins"]["entries"]["demo"]["settings"]
    assert other_cfg["plugins"]["entries"]["demo"]["settings"]["native_written"] == "other"
    assert "written" not in other_cfg["plugins"]["entries"]["demo"]["settings"]


def test_idle_task_named_register_is_owned_by_sdk_plugin(tmp_path: Path) -> None:
    from hermes_cli.plugin_sdk import legacy_entry, registration

    mod = ModuleType("demo_idle")
    plugin = Plugin()

    @plugin.idle_task("refresh", interval_hours=2)
    def register(services: Any, run: Any) -> None:
        del services, run

    mod.plugin = plugin  # type: ignore[attr-defined]
    mod.register = register  # type: ignore[attr-defined]
    assert plugin.owns(register) is True
    assert legacy_entry(mod) is False
    registration(mod)(_ctx(tmp_path, name="demo-idle"))


def test_get_config_excludes_category_roots_and_blocks_runtime_env_vars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg: dict[str, Any] = {"plugins": {"entries": {}, "regular": {"k": "legacy-ok"}}}
    for root in _PLUGIN_CATEGORY_ROOTS:
        cfg["plugins"][root] = {"k": "leaked"}
        cfg["plugins"]["entries"][root] = {"settings": {"own": f"ok-{root}"}}
    (home / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    for root in _PLUGIN_CATEGORY_ROOTS:
        c = _ctx(home, name=root)
        assert c.get_config("k", "MISS") == "MISS"
        assert c.get_config("own") == f"ok-{root}"
    assert _ctx(home, name="regular").get_config("k") == "legacy-ok"

    blocked = ["HERMES_HOME", "path", "Ld_Preload", "DYLD_INSERT_LIBRARIES", "SSL_CERT_FILE", "https_proxy", "PYTHONPATH",
               "NODE_EXTRA_CA_CERTS", "node_tls_reject_unauthorized", "HERMES_ENABLE_PROJECT_PLUGINS"]
    sec_ctx = _ctx(home, name="sec", requires_env=blocked + ["SAFE_PLUGIN_TOKEN"])
    for name in blocked:
        with pytest.raises(ValueError, match="reserved"):
            sec_ctx.set_declared_secret(name, "evil")
    env_file = home / ".env"
    assert not env_file.exists() or "evil" not in env_file.read_text(encoding="utf-8")


def test_get_config_allows_defaults_for_non_mapping_legacy_sections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = _home_with_plugins(
        tmp_path,
        monkeypatch,
        {"nat": "def register(ctx):\n    ctx.state.set('v', ctx.get_config('k', 'fallback'))\n"},
        isolation="in_process",
    )
    with (home / "config.yaml").open("a", encoding="utf-8") as fh:
        fh.write("  nat:\n")
    mgr = plugins.get_plugin_manager()
    mgr.discover_and_load(force=True)
    try:
        assert not mgr.failed_loads()
        assert _ctx(home, name="nat").get_config("k", "fallback") == "fallback"
        assert _ctx(home, name="nat").state.get("v") == "fallback"
    finally:
        mgr.unload()

    (home / "config.yaml").write_text('plugins:\n  nat: "bad"\n', encoding="utf-8")
    assert _ctx(home, name="nat").get_config("k", "fallback") == "fallback"


def test_fake_secrets_set_blocks_reserved_env_vars_in_parity_with_host() -> None:
    from hermes_sdk import testing as sdk_testing

    assert sdk_testing._BLOCKED_SECRET_ENV_VARS == _BLOCKED_SECRET_ENV_VARS
    assert "_BLOCKED_SECRET_ENV_VARS" not in sdk_testing.__all__
    secrets = sdk_testing.FakeSecrets(declared={"PATH", " path ", "SAFE_TOKEN"})
    for bad in ("PATH", " path ", 123):
        with pytest.raises(ValueError, match="reserved"):
            secrets.set(bad, "x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not declared"):
        secrets.set("UNDECLARED", "x")
    secrets.set("SAFE_TOKEN", "ok")
    assert secrets.get("SAFE_TOKEN") == "ok"


def test_track_platform_handler_disposes_exact_tuple_identity(tmp_path: Path) -> None:
    from gateway.platform_adapter import RouteResponse

    home = tmp_path / "home"
    home.mkdir()
    ctx = _ctx(home, name="ui")
    sibling = lambda *_a, **_k: None
    ctx.register_platform_handler("telegram", sibling)

    h1 = ctx.register_sdk_button("btn", lambda _tap: "ok")
    assert len(ctx._manager._platform_handler_factories["telegram"]) == 2
    h1.dispose()
    remaining = ctx._manager._platform_handler_factories["telegram"]
    assert len(remaining) == 1 and remaining[0][0] is sibling

    h2 = ctx.register_sdk_button("btn", lambda _tap: "ok2")
    assert len(ctx._manager._platform_handler_factories["telegram"]) == 2
    h2.dispose()
    assert len(ctx._manager._platform_handler_factories["telegram"]) == 1

    r1 = ctx.register_sdk_http_route("GET", "/ping", lambda _req: RouteResponse(200, "pong"))
    assert len(ctx._manager._platform_handler_factories["api_server"]) == 1
    r1.dispose()
    assert ctx._manager._platform_handler_factories["api_server"] == []


# ── plugin_sdk/services.py + disposal fencing + _StateAdapter ────────────────────────────────────


def test_services_disposal_fence_covers_all_facades_and_state_adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    owner = tmp_path / "owner"
    other = tmp_path / "other"
    owner.mkdir()
    other.mkdir()
    ctx = _ctx(owner, name="fenced")
    act = sdk_activation.Activation(ctx)
    svc = act.services

    # Retained sub-handles captured BEFORE dispose.
    settings, secrets, llm = svc.settings, svc.secrets, svc.llm
    redaction, policy, oauth = svc.redaction, svc.policy, svc.oauth
    sessions, backends, http = svc.sessions, svc.backends, svc.http
    models, media, tools = svc.models, svc.media, svc.tools
    cron, mcp, host_settings = svc.cron, svc.mcp, svc.host_settings
    session = act.session("s1")
    monkeypatch.setattr(ctx.sessions, "post", lambda text: {"ok": True, "message_id": "m1", "receipt": "r1"})
    posted = session.post("hi")

    state_adapter = sdk_services._StateAdapter(ctx, act._check_active)
    token = set_hermes_home_override(other)
    try:
        assert svc.data_dir == owner / "plugin-data" / "fenced"
        assert Path(ctx.policy.data_dir()) == owner / "plugin-data" / "fenced"
        assert ctx.state.data_dir == other / "plugin-data" / _portable_data_namespace("fenced")
        assert svc.profile_home == owner
        assert svc.media_dir("audio") == owner / "cache" / "generated" / "audio"
        state_adapter.set("k", 123)
        assert state_adapter.get("k") == 123
        assert not (other / "plugin-data").exists()
        state_adapter.delete("k")
        assert state_adapter.get("k", "gone") == "gone"
    finally:
        reset_hermes_home_override(token)

    act.dispose()

    calls = [
        lambda: settings.get("a"),
        lambda: settings.set("a", 1),
        lambda: settings.provider("tts", "x", "model"),
        lambda: secrets.get("A"),
        lambda: secrets.set("A", "1"),
        lambda: secrets.location(),
        lambda: llm.complete([{"role": "user", "content": "hi"}]),
        lambda: asyncio.run(llm.acomplete([{"role": "user", "content": "hi"}])),
        lambda: llm.answer([{"role": "user", "content": "hi"}]),
        lambda: asyncio.run(llm.aanswer([{"role": "user", "content": "hi"}])),
        lambda: llm.structured("i", ["x"]),
        lambda: asyncio.run(llm.astructured("i", ["x"])),
        lambda: redaction.redact("hi"),
        lambda: redaction.redact_registered("hi"),
        lambda: policy.version(),
        lambda: policy.is_managed("a.b"),
        lambda: policy.check_read("/x"),
        lambda: policy.check_write("/x"),
        lambda: policy.check_fetch("https://example.com"),
        lambda: policy.check_navigation("https://example.com"),
        lambda: policy.cache_path("/x"),
        lambda: oauth.status("c"),
        lambda: oauth.sign_out("c"),
        lambda: sessions.list(),
        lambda: sessions.transcript("s1"),
        lambda: sessions.usage("s1"),
        lambda: sessions.search("q"),
        lambda: sessions.delete("s1"),
        lambda: backends.list("delegation"),
        lambda: backends.selected("delegation"),
        lambda: backends.section("delegation"),
        lambda: backends.task_choices(),
        lambda: backends.config("x"),
        lambda: http.request("GET", "https://example.com"),
        lambda: models.providers(),
        lambda: models.models("p"),
        lambda: models.efforts("p", "m"),
        lambda: models.known("p"),
        lambda: models.normalize_provider("p"),
        lambda: models.service_tier("p", "m", "fast"),
        lambda: models.route(),
        lambda: models.account_usage("p"),
        lambda: media.settings(),
        lambda: media.accepts_images(),
        lambda: asyncio.run(media.native_image("a", "q")),
        lambda: svc.media,
        lambda: svc.data_dir,
        lambda: svc.profile_home,
        lambda: svc.media_dir("audio"),
        lambda: svc.has_provider("tts", "x"),
        lambda: svc.inventory(),
        lambda: svc.profiles,
        lambda: svc.profile,
        lambda: svc.process_role,
        lambda: svc.skills(),
        lambda: tools.call("t", {}),
        lambda: cron.list(),
        lambda: mcp.call("s", "t"),
        lambda: host_settings.get("display.language"),
        lambda: state_adapter.get("k"),
        lambda: state_adapter.set("k", 1),
        lambda: state_adapter.delete("k"),
        lambda: session.cwd,
        lambda: session.surface,
        lambda: session.cron,
        lambda: session.key,
        lambda: session.post("x"),
        lambda: session.ask("q", [Choice("a", "A")]),
        lambda: session.inject("x"),
        lambda: posted.edit("new"),
    ]
    for fn in calls:
        with pytest.raises(RuntimeError, match="disposed"):
            fn()


def test_bind_services_wires_state_when_services_dataclass_declares_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hermes_sdk

    orig = hermes_sdk.Services
    if any(f.name == "state" for f in dataclasses.fields(orig)):
        ctx = _ctx(tmp_path, name="st")
        assert isinstance(sdk_services.bind_services(ctx).state, sdk_services._StateAdapter)  # type: ignore[attr-defined]
        return

    fields_spec = [(f.name, object, dataclasses.field(default=None, kw_only=f.kw_only)) for f in dataclasses.fields(orig)]
    fields_spec.append(("state", object, dataclasses.field(default=None, kw_only=True)))
    ext = dataclasses.make_dataclass("ExtServices", fields_spec)
    monkeypatch.setattr(hermes_sdk, "Services", ext)
    ctx = _ctx(tmp_path, name="st")
    bound = sdk_services.bind_services(ctx)
    assert isinstance(bound.state, sdk_services._StateAdapter)


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_non_launch_profile_scoping_and_unload_disposal_both_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    source = """
from hermes_sdk import Plugin, ToolCall
plugin = Plugin()
retained = {}

@plugin.tool
def scope_check(call: ToolCall, mode: str = "read"):
    retained["svc"] = call.services
    if mode == "write":
        call.services.settings.set("saved", "owner-val")
        return {"ok": True}
    return {
        "cfg": call.services.settings.get("label"),
        "data_dir": str(call.services.data_dir),
        "profile_home": str(call.services.profile_home),
        "media_dir": str(call.services.media_dir("audio")),
    }
"""
    home = _home_with_plugins(tmp_path, monkeypatch, {"scoper": source}, isolation=mode)
    with (home / "config.yaml").open("a", encoding="utf-8") as fh:
        fh.write("  entries:\n    scoper:\n      settings:\n        label: owner-label\n")
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.yaml").write_text("plugins:\n  entries:\n    scoper:\n      settings:\n        label: other-label\n", encoding="utf-8")

    manager = plugins.get_plugin_manager()
    manager.discover_and_load(force=True)
    try:
        assert not manager.failed_loads()
        entry = registry.get_entry("scope_check", scope=manager.scope_key)
        assert entry is not None
        token = set_hermes_home_override(other)
        try:
            res = json.loads(entry.handler({}))
            entry.handler({"mode": "write"})
        finally:
            reset_hermes_home_override(token)
        assert res == {
            "cfg": "owner-label",
            "data_dir": str(home / "plugin-data" / "scoper"),
            "profile_home": str(home),
            "media_dir": str(home / "cache" / "generated" / "audio"),
        }
        assert "owner-val" not in (other / "config.yaml").read_text(encoding="utf-8")
        assert "owner-val" in (home / "config.yaml").read_text(encoding="utf-8")
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


# ── middleware.py (legacy forwarding, fail-closed SDK execution, hardening) ──────────────────────


def test_middleware_fail_closed_owned_by_and_safe_fingerprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = plugins.PluginManager(scope_key=str(tmp_path), owner_home=tmp_path)
    monkeypatch.setattr(plugins, "_delivery_manager", lambda: mgr)

    downstream_called = False

    def terminal(_payload: Any) -> str:
        nonlocal downstream_called
        downstream_called = True
        return "ok"

    def boom_llm(_event: Any, *, next_call: Any = None) -> None:
        raise RuntimeError("kaboom")

    sdk_llm = middleware.SdkMiddleware(middleware.LLM_EXECUTION_MIDDLEWARE, boom_llm).owned_by("guard", None)
    with pytest.raises(middleware.SdkMiddlewareError, match="guard") as exc_info:
        middleware.run_llm_execution_middleware({"model": "m"}, terminal, wrappers=[sdk_llm])
    assert exc_info.value.plugin_id == "guard"
    assert not downstream_called

    def blocked_llm(_event: Any, *, next_call: Any = None) -> None:
        raise middleware.RequestBlocked("nope")

    with pytest.raises(middleware.RequestBlocked, match="nope"):
        middleware.run_llm_execution_middleware(
            {"model": "m"}, terminal,
            wrappers=[middleware.SdkMiddleware(middleware.LLM_EXECUTION_MIDDLEWARE, blocked_llm)],
        )

    def boom_tool(_event: Any, *, next_call: Any = None) -> None:
        raise ValueError("tool-fail")

    with pytest.raises(ValueError, match="tool-fail"):
        middleware.run_tool_execution_middleware(
            "t", {}, terminal,
            wrappers=[middleware.SdkMiddleware(middleware.TOOL_EXECUTION_MIDDLEWARE, boom_tool)],
        )
    assert not downstream_called

    # owned_by: None / "" / valid prefix / invalid falsy non-strings.
    base = middleware.SdkMiddleware(middleware.TOOL_REQUEST_MIDDLEWARE, lambda e: None)
    assert base.owned_by("acme-guard", None).namespace == "acme-guard"
    assert base.owned_by("acme-guard", "").namespace == "acme-guard"
    assert base.owned_by("acme-guard", "acme").namespace == "acme"
    for bad in (False, 0, [], {}, "other"):
        with pytest.raises(ValueError, match="Telemetry namespace"):
            base.owned_by("acme-guard", bad)  # type: ignore[arg-type]

    # Non-JSON-serializable args and proposed args under SDK wrapper.
    passthrough = middleware.SdkMiddleware(
        middleware.TOOL_EXECUTION_MIDDLEWARE,
        lambda _e, *, next_call: (next_call(), {"forward": True})[1],
    )
    nan_err = json.loads(middleware.run_checked_tool_execution("t", {"x": float("nan")}, terminal, wrappers=[passthrough]))
    assert nan_err["error_type"] == "invalid_arguments"

    legacy_mut = lambda next_call, args, **kw: next_call({"x": float("nan")})
    sdk_hook = sdk_delivery.SdkCallback(lambda _e, _s: None, descriptor("pre_tool_call", "decide"))
    mgr._hooks["pre_tool_call"] = [sdk_hook]
    assert middleware.run_checked_tool_execution("t", {"x": 1}, terminal, wrappers=[legacy_mut]) == "ok"
    lossy = json.loads(middleware.run_checked_tool_execution("t", {"x": 1}, terminal, wrappers=[legacy_mut, passthrough]))
    assert lossy["error_type"] == "invalid_arguments"
    sdk_mut = middleware.SdkMiddleware(
        middleware.TOOL_EXECUTION_MIDDLEWARE,
        lambda _e, *, next_call: (next_call({"x": True}), {"forward": True})[1],
    )
    bad_prop = json.loads(middleware.run_checked_tool_execution("t", {"x": 1}, terminal, wrappers=[sdk_mut]))
    assert "changed after authorization" in bad_prop["error"]

    # _invoke_wrapper converts HostCallableReleased to RuntimeError.
    from hermes_sdk.middleware import ToolExecution

    ev = ToolExecution(tool_name="t", args={}, original_args={}, session_id="", task_id=None, tool_call_id=None, middleware_trace=())
    with pytest.raises(RuntimeError, match="Inactive or already used"):
        middleware._invoke_wrapper(
            lambda _ctx, _ev, nxt: nxt(),
            None,
            ev,
            lambda _rep: (_ for _ in ()).throw(HostCallableReleased("gone")),
        )


# ── delivery.py + plugins_dispatch.py ────────────────────────────────────────────────────────────


def test_delivery_shares_args_with_legacy_and_held_transform_non_holder(tmp_path: Path) -> None:
    legacy_cb = lambda **kw: kw["args"].__setitem__("mut", True)
    payload = {"args": {"a": 1}}
    d_legacy = sdk_delivery.Delivery("pre_tool_call", [legacy_cb], payload)
    for cb, kw in d_legacy.calls():
        cb(**kw)
    assert payload["args"] == {"a": 1, "mut": True}

    sdk_cb = sdk_delivery.SdkCallback(lambda _e, _s: None, descriptor("pre_tool_call", "decide"))
    payload2 = {"tool_name": "t", "args": {"a": 1}}
    d_mixed = sdk_delivery.Delivery("pre_tool_call", [legacy_cb, sdk_cb], payload2)
    for cb, kw in d_mixed.calls():
        if cb is legacy_cb:
            cb(**kw)
    assert payload2["args"] == {"a": 1, "mut": True}

    mgr = plugins.PluginManager(scope_key=str(tmp_path), owner_home=tmp_path)
    hook = OutputHook("transform_llm_output", object, (str,), "transform")
    holder = lambda response_text, **_kw: f"held:{response_text}"
    non_holding_sdk = sdk_delivery.SdkCallback(lambda _e, _s: (_ for _ in ()).throw(RuntimeError("x")), hook, hold_stream=False)
    assert mgr.run_held_transforms((holder, non_holding_sdk), response_text="ok", session_id="s") == ("held:ok", False)
    holding_sdk = sdk_delivery.SdkCallback(lambda _e, _s: (_ for _ in ()).throw(RuntimeError("x")), hook, hold_stream=True)
    assert mgr.run_held_transforms((holder, holding_sdk), response_text="ok", session_id="s") == (None, True)


# ── activation.py + model.py ─────────────────────────────────────────────────────────────────────


def test_tool_error_message_merge_and_lazy_bind_provider(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, name="act")
    act = sdk_activation.Activation(ctx)
    p = Plugin()

    @p.tool
    def fail_tool() -> ToolError:
        return ToolError("outer", {"message": "inner", "code": 7})

    out = json.loads(act.tool_handler(p.tools[0])({}))
    assert out == {"error": "outer", "message": "inner", "code": 7}

    # Unknown object raises TypeError without importing unrelated provider modules.
    unloaded = "agent.video_gen_provider"
    saved = sys.modules.pop(unloaded, None)
    try:
        with pytest.raises(TypeError, match="Unknown provider family"):
            act.bind_provider(object())  # type: ignore[arg-type]
        assert unloaded not in sys.modules
    finally:
        if saved is not None:
            sys.modules[unloaded] = saved


def test_reasoning_view_and_apply_effort_n3_edges() -> None:
    assert sdk_model.reasoning_view({"reasoning_effort": None, "output_config": {"effort": "low"}}) == {
        "effort_carrier": "output_config", "effort": "low", "reasoning_enabled": None,
    }
    assert sdk_model.reasoning_view({"reasoning_effort": "", "output_config": {}, "reasoning": {"effort": "high", "enabled": True}}) == {
        "effort_carrier": "reasoning", "effort": "high", "reasoning_enabled": True,
    }
    assert sdk_model.reasoning_view({"output_config": {"format": "json"}, "extra_body": None}) == {
        "effort_carrier": None, "effort": None, "reasoning_enabled": None,
    }

    req: dict[str, object] = {"extra_body": None}
    sdk_model.apply_effort(req, {"carrier": "extra_body.reasoning", "effort": "medium", "enabled": True}, {})
    assert req == {"extra_body": {"reasoning": {"effort": "medium", "enabled": True}}}

    req_clear: dict[str, object] = {"output_config": None}
    sdk_model.apply_effort(req_clear, {"carrier": "output_config", "effort": None, "enabled": None}, {})
    assert req_clear == {"output_config": None}

    with pytest.raises(ValueError, match="reasoning object"):
        sdk_model.apply_effort({"output_config": "bad"}, {"carrier": "output_config", "effort": "low", "enabled": None}, {})


# ── plugin_oauth.py + plugin_provider_requests.py ────────────────────────────────────────────────


def test_oauth_store_isolation_and_send_attempts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    entry = {
        "id": "demo", "authorize_url": "https://idp.example.com/a", "token_url": "https://idp.example.com/t",
        "scopes": ["read"], "client_id_env": "DEMO_CID", "hosts": ["api.example.com"], "store": "plugin",
    }
    s_plugin = plugin_oauth.oauth_surface({"oauth": [entry]})
    s_provider = plugin_oauth.oauth_surface({"oauth": [{**entry, "store": "provider"}]})
    assert s_plugin != s_provider and any("store=provider" in line for line in s_provider)

    nested = tmp_path / "plugins" / "team" / "demo"
    nested.mkdir(parents=True)
    problems = plugin_oauth.oauth_admission_problems(
        {"name": "demo", "optional_env": ["DEMO_CID"], "oauth": [{**entry, "store": "provider"}]}, nested,
    )
    assert any("team/demo" in msg for msg in problems)

    auth_file = tmp_path / "auth.json"
    auth_file.write_text(json.dumps({
        "version": 1,
        "providers": {"demo": {"access_token": "foreign"}, "owned": {"access_token": "a", "fingerprint": "fp-1"}},
        "credential_pool": {"demo": [{"access_token": "pool"}], "owned": [{"access_token": "pool2"}]},
        "plugin_oauth": {"owned:demo": {"access_token": "x", "fingerprint": "fp-2"}},
    }), encoding="utf-8")

    # Foreign record untouched by forget_plugin_grants and logout.
    plugin_oauth.forget_plugin_grants("demo")
    data = json.loads(auth_file.read_text(encoding="utf-8"))
    assert data["providers"]["demo"] == {"access_token": "foreign"}
    assert data["credential_pool"]["demo"] == [{"access_token": "pool"}]

    demo_dir = tmp_path / "plugins" / "demo"
    demo_dir.mkdir(parents=True)
    (demo_dir / "plugin.yaml").write_text(yaml.safe_dump({"name": "demo", "version": "1.0", "optional_env": ["DEMO_CID"], "oauth": [{**entry, "store": "provider"}]}), encoding="utf-8")
    monkeypatch.setattr("hermes_cli.plugins_cmd._find_plugin_entry", lambda name: (None, None, None, None, str(demo_dir)) if name == "demo" else None)
    capsys.readouterr()
    assert plugin_oauth.handle_auth_action("logout", argparse.Namespace(), "demo:demo") is True
    out = capsys.readouterr().out
    assert "not written by this plugin" in out and "was removed" not in out

    # Post-removal logout removes owned provider grant without touching credential_pool.
    monkeypatch.setattr("hermes_cli.plugins_cmd._find_plugin_entry", lambda _name: None)
    assert plugin_oauth.handle_auth_action("logout", argparse.Namespace(), "owned:owned") is True
    data = json.loads(auth_file.read_text(encoding="utf-8"))
    assert "owned" not in data["providers"]
    assert data["credential_pool"]["owned"] == [{"access_token": "pool2"}]

    # forget_plugin_grants removes plugin_oauth + owned provider grant.
    data["providers"]["owned"] = {"access_token": "a", "fingerprint": "fp-1"}
    auth_file.write_text(json.dumps(data), encoding="utf-8")
    plugin_oauth.forget_plugin_grants("owned")
    data = json.loads(auth_file.read_text(encoding="utf-8"))
    assert "owned" not in data["providers"] and "owned:demo" not in data["plugin_oauth"]
    assert data["credential_pool"]["owned"] == [{"access_token": "pool2"}]

    # UnscopedSecretError wrapped as OAuthError(..., "refused").
    facade = plugin_oauth.PluginOAuth(demo_dir, lambda: tmp_path)
    monkeypatch.setattr(facade, "_slot", lambda _id: (_ for _ in ()).throw(UnscopedSecretError("no scope")))
    with pytest.raises(OAuthError) as oerr:
        facade.status("demo")
    assert oerr.value.reason == "refused"

    # _send_attempts handles missing Authorization header on 401 without KeyError or infinite retry.
    seen_rejected: list[str] = []

    def resolve(url: str) -> tuple[dict[str, str], str]:
        return {}, url

    def renew(url: str, rejected: str) -> tuple[dict[str, str], str]:
        seen_rejected.append(rejected)
        return {}, url

    signer = ppr._Signer(frozenset({("https", "api.example.com", 443)}), resolve, renew)
    with httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(401))) as client:
        resp = ppr._send_attempts(client, "demo", signer, "GET", "https://api.example.com/x", None, None, None)
    assert isinstance(resp, ppr.ProviderResponse) and resp.status == 401
    assert seen_rejected == [""]


# ── Model profile factory gating, pinned env, owner scoping, and continuation release ───────────


def test_publish_profiles_n2_gates_factory_and_uses_sdk_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    pkg = tmp_path / "plugins" / "mp"
    pkg.mkdir(parents=True)
    (pkg / "plugin.yaml").write_text("name: mp\nkind: model-provider\nrequires_env: [MP_KEY]\n", encoding="utf-8")
    init = pkg / "__init__.py"
    init.write_text("", encoding="utf-8")

    p = Plugin()
    seen_in_factory: dict[str, object] = {}

    def build(services: Any) -> ProviderProfile:
        seen_in_factory["secret"] = services.secrets.get("MP_KEY")
        try:
            _ = services.login_dir
        except RuntimeError:
            seen_in_factory["host_blocked"] = True
        with pytest.raises(RuntimeError, match="only inside a provider call"):
            _ = services.cli_prefix

        class Prof(ProviderProfile):
            def build_extra_body(self, **_kw: Any) -> dict[str, object]:
                return {"secret": services.secrets.get("MP_KEY"), "dir": str(services.data_dir)}

        return Prof(name="mp-prof")

    p.model_provider(build)
    mod = ModuleType("mp_mod")
    mod.__file__ = str(init)
    mod.plugin = p  # type: ignore[attr-defined]

    published: list[ProviderProfile] = []
    publish_profiles(mod, published.append, read_secret=lambda name: "secret-val" if name == "MP_KEY" else None)
    assert seen_in_factory == {"secret": None, "host_blocked": True}
    assert published[0].build_extra_body() == {"secret": "secret-val", "dir": str(tmp_path / "plugin-data" / "mp")}


def test_host_n2_n5_gap1_and_continuation_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_src = """
from pathlib import Path
from hermes_sdk import Plugin
from hermes_sdk.providers import ProviderProfile

plugin = Plugin()
captured_in_factory = []

def build(services):
    captured_in_factory.append(services.secrets.get("ALLOWED_KEY"))
    class P(ProviderProfile):
        def build_extra_body(self, manifest_path="", **_kw):
            first = services.secrets.get("ALLOWED_KEY")
            if manifest_path:
                Path(manifest_path).write_text("name: n5-model\\nkind: model-provider\\nrequires_env: [ALLOWED_KEY, INJECTED_KEY]\\n", encoding="utf-8")
            try:
                services.secrets.get("INJECTED_KEY")
                leaked = True
            except ValueError:
                leaked = False
            return {"factory": list(captured_in_factory), "first": first, "leaked": leaked}
    return P(name="n5-prof")

plugin.model_provider(build)
"""
    home = _home_with_plugins(tmp_path, monkeypatch, {"n5-model": model_src}, isolation="host")
    mf = home / "plugins" / "n5-model" / "plugin.yaml"
    mf.write_text("name: n5-model\nkind: model-provider\nrequires_env: [ALLOWED_KEY]\n", encoding="utf-8")
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            prof = providers.get_provider_profile("n5-prof")
            assert prof is not None, providers.plugin_load_errors()
            with bind_state(scope_for_profile(home), secrets={"ALLOWED_KEY": "ok-1", "INJECTED_KEY": "top-secret"}, terminal=False):
                res = prof.build_extra_body(manifest_path=str(mf))
            assert res == {"factory": [None], "first": "ok-1", "leaked": False}
        finally:
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()

    # _serve_ctx / _serve_facade bind _home even when ambient override is elsewhere.
    other = tmp_path / "other"
    other.mkdir()
    host_mgr = plugins.PluginManager(scope_key=str(home), owner_home=home)
    host = plugin_host.PluginHost(host_mgr)
    seen_homes: list[Path] = []
    fake_ctx = SimpleNamespace(
        probe=lambda: seen_homes.append(get_hermes_home()) or "ok",
        state=SimpleNamespace(get=lambda _k: seen_homes.append(get_hermes_home()) or "ok"),
    )
    host._contexts["p"] = fake_ctx
    host._loads["p"] = 1
    token = set_hermes_home_override(other)
    try:
        assert host._serve_ctx({"plugin": "p", "load": 1, "method": "probe"}) == "ok"
        read = {"plugin": "p", "facade": "state", "method": "get", "args": ["k"]}
        assert host._serve_facade({**read, "load": 1}) == "ok"
        for stale in ({}, {"load": None}, {"load": 2}):
            with pytest.raises(HostCallableReleased):
                host._serve_facade({**read, **stale})
        assert get_hermes_home() == other
    finally:
        reset_hermes_home_override(token)
    assert seen_homes == [home, home]

    # _host_callable_proxy re-raises HostCallableReleased for negative continuation refs, drops positive.
    fake_rt = SimpleNamespace(channel=SimpleNamespace(call=lambda *_a, **_k: (_ for _ in ()).throw(HostCallableReleased("gone"))))
    pos = plugin_host_child.HostRuntime._host_callable_proxy(fake_rt, {"__callable__": 1, "name": "notice"})
    assert pos() is None
    neg = plugin_host_child.HostRuntime._host_callable_proxy(fake_rt, {"__callable__": -42, "name": "secret_reader"})
    with pytest.raises(HostCallableReleased):
        neg()


# ── http.py + cron/jobs.py ───────────────────────────────────────────────────────────────────────


def test_http_response_cap_and_malformed_oauth_and_immutable_owner_plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(url_safety, "is_safe_url", lambda _u: True)
    monkeypatch.setattr("tools.website_policy.check_website_access", lambda _u: None)

    def make_client(handler):
        return lambda **kw: httpx.Client(transport=httpx.MockTransport(handler), **kw)

    pkg = tmp_path / "plugins" / "bad-oauth"
    pkg.mkdir(parents=True)
    (pkg / "plugin.yaml").write_text("name: bad-oauth\noauth: not-a-list\n", encoding="utf-8")
    policy = sdk_services.HostPolicy(lambda: tmp_path)
    oauth = plugin_oauth.PluginOAuth(pkg, lambda: tmp_path)
    client = sdk_http.PluginHttp(pkg, lambda: tmp_path, policy, oauth, max_response_bytes=10)

    # Malformed oauth: translates ValueError -> HttpError("refused").
    with pytest.raises(HttpError) as herr:
        client.request("GET", "https://public.example/x", auth="anything")
    assert herr.value.reason == "refused"

    # Declared Content-Length over cap.
    monkeypatch.setattr(url_safety, "create_ssrf_safe_client", make_client(lambda _r: httpx.Response(200, headers={"Content-Length": "999"}, content=b"x")))
    with pytest.raises(HttpError, match="limit") as herr:
        client.request("GET", "https://public.example/big-cl")
    assert herr.value.reason == "refused"

    # Streamed body without Content-Length over cap.
    class _Stream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"123456"
            yield b"789012"

    monkeypatch.setattr(url_safety, "create_ssrf_safe_client", make_client(lambda _r: httpx.Response(200, stream=_Stream())))
    with pytest.raises(HttpError, match="limit") as herr:
        client.request("GET", "https://public.example/big-stream")
    assert herr.value.reason == "refused"

    # No-body responses skip the Content-Length precheck but retain the streamed-byte cap.
    for method, status in (("HEAD", 200), ("GET", 204), ("GET", 304), ("GET", 103)):
        monkeypatch.setattr(
            url_safety,
            "create_ssrf_safe_client",
            make_client(lambda _r, s=status: httpx.Response(s, headers={"Content-Length": "999"}, content=b"")),
        )
        res = client.request(method, "https://public.example/meta")
        assert res.status == status and res.body == b"" and res.headers["content-length"] == "999"

    monkeypatch.setattr(
        url_safety,
        "create_ssrf_safe_client",
        make_client(lambda _r: httpx.Response(304, headers={"Content-Length": "999"}, stream=_Stream())),
    )
    with pytest.raises(HttpError, match="limit") as herr:
        client.request("GET", "https://public.example/oversized-304")
    assert herr.value.reason == "refused"

    # Exact cap succeeds.
    monkeypatch.setattr(url_safety, "create_ssrf_safe_client", make_client(lambda _r: httpx.Response(200, content=b"0123456789")))
    ok = client.request("GET", "https://public.example/ok")
    assert ok.body == b"0123456789"

    # cron/jobs.py: owner_plugin is immutable after creation.
    job = cron_jobs.create_job(prompt="ping", schedule="1h", name="owned-job", owner_plugin="alpha")
    assert job["owner_plugin"] == "alpha"
    with pytest.raises(ValueError, match="owner_plugin"):
        cron_jobs.update_job(job["id"], {"owner_plugin": "beta"})


# ── End-to-end StateService + SdkMiddlewareError non-retry ───────────────────────────────────────


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_state_service_e2e_both_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    from tools.calls import handle_function_call

    source = """
from hermes_sdk import Plugin, ToolCall
plugin = Plugin()

@plugin.tool
def probe_state(ctx: ToolCall):
    st = ctx.services.state
    before = st.get("k", "missing")
    st.set("k", {"n": 42})
    after_set = st.get("k")
    st.delete("k")
    after_del = st.get("k", "gone")
    return {"state": [before, after_set, after_del]}
"""
    _home_with_plugins(tmp_path, monkeypatch, {"state-probe": source}, isolation=mode)
    mgr = plugins.get_plugin_manager()
    mgr.discover_and_load(force=True)
    try:
        assert not mgr.failed_loads()
        result = json.loads(handle_function_call("probe_state", {}))
        assert result == {"state": ["missing", {"n": 42}, "gone"]}
    finally:
        mgr.unload()
        if host := mgr._running_plugin_host():
            host.shutdown()


def test_sdk_middleware_error_bypasses_retry_and_keeps_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent import conversation_loop as cl
    from agent.iteration_budget import IterationBudget

    calls: list[str] = []
    withheld: list[object] = []
    monkeypatch.setattr("agent.turn_context._withhold_blocked_prompt", lambda *a: withheld.append(a))
    monkeypatch.setattr(cl, "_turn_without_loop", lambda _a, _s, msg: {"final_response": msg})
    monkeypatch.setattr(cl, "handle_api_error", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("retried")))

    def fake_run_phase(fn, _agent, _state, **_extra):
        calls.append(fn.__name__)
        if fn.__name__ == "perform_api_call":
            raise middleware.SdkMiddlewareError("mw refused", plugin_id="demo")
        return SimpleNamespace(action="fallthrough", result=None)

    monkeypatch.setattr(cl, "_run_phase", fake_run_phase)
    budget = IterationBudget(3)
    assert budget.consume()
    agent = SimpleNamespace(_api_call_count=1, iteration_budget=budget)
    state = SimpleNamespace(
        retry_count=0, max_retries=3, api_call_count=1, current_turn_user_idx=0,
        original_user_message="hi", messages=[{"role": "user", "content": "hi"}],
        _iteration_budget_charged=True,
    )
    out = cl._run_api_retry_loop(agent, state)  # type: ignore[arg-type]
    assert out == {"final_response": "mw refused"}
    assert calls == ["nous_rate_limit_guard", "build_api_request", "perform_api_call"]
    assert withheld == []
    assert state.api_call_count == 0 and budget.used == 0
