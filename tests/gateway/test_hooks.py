"""Tests for gateway/hooks.py — HOOK.yaml directories as a config adapter on the plugin hook bus."""

from unittest.mock import patch

import pytest

import gateway.hooks as gh
from gateway.config import Platform
from gateway.hooks import HookRegistry
from gateway.platforms.event import MessageEvent
from gateway.run_inbound_hooks import GatewayInboundHooksMixin
from gateway.session import SessionSource
from hermes_cli.plugins import PluginManager


def _create_hook(hooks_dir, hook_name, events, handler_code):
    """Helper to create a hook directory with HOOK.yaml and handler.py."""
    hook_dir = hooks_dir / hook_name
    hook_dir.mkdir(parents=True)
    (hook_dir / "HOOK.yaml").write_text(
        f"name: {hook_name}\n"
        f"description: Test hook\n"
        f"events: {events}\n"
    )
    (hook_dir / "handler.py").write_text(handler_code)
    return hook_dir


@pytest.fixture
def bus(tmp_path):
    """A fresh plugin manager as the active profile's bus, HOOKS_DIR pointed at tmp_path."""
    manager = PluginManager(scope_key=str(tmp_path / "home"))
    with patch("gateway.hooks.HOOKS_DIR", tmp_path), patch("gateway.hooks._active_manager", return_value=manager):
        yield manager


def _seed(manager, registrations):
    """Register in-memory handlers for *manager* the way discover_and_load would."""
    registry = HookRegistry()
    registry._registrations = [(event, gh._bus_callback(event, fn)) for event, fn in registrations]
    gh._by_manager[manager] = registry
    return registry


class TestDiscoverAndLoad:
    def test_loads_valid_hook(self, tmp_path):
        _create_hook(tmp_path, "my-hook", '["agent:start"]',
                      "def handle(event_type, context):\n    pass\n")

        reg = HookRegistry()
        with patch("gateway.hooks.HOOKS_DIR", tmp_path):
            reg.discover_and_load()

        assert len(reg.loaded_hooks) == 1
        assert reg.loaded_hooks[0]["name"] == "my-hook"
        assert "agent:start" in reg.loaded_hooks[0]["events"]


    def test_skips_no_events(self, tmp_path):
        hook_dir = tmp_path / "empty-hook"
        hook_dir.mkdir()
        (hook_dir / "HOOK.yaml").write_text("name: empty\nevents: []\n")
        (hook_dir / "handler.py").write_text("def handle(e, c): pass\n")

        reg = HookRegistry()
        with patch("gateway.hooks.HOOKS_DIR", tmp_path):
            reg.discover_and_load()

        assert len(reg.loaded_hooks) == 0

    def test_first_use_registers_handlers_on_the_plugin_bus(self, tmp_path, bus):
        _create_hook(tmp_path, "bus-hook", '["agent:start", "command:*"]',
                      "def handle(event_type, context):\n    pass\n")

        assert gh.ProfileHookRegistries().loaded_hooks[0]["name"] == "bus-hook"

        assert len(bus._hooks["agent:start"]) == 1
        assert len(bus._hooks["command:*"]) == 1


class TestFire:

    @pytest.mark.asyncio
    async def test_fire_calls_async_handler(self, tmp_path, bus):
        _create_hook(tmp_path, "async-hook", "['agent:end']",
                     "async def handle(event_type, context):\n"
                     "    context.setdefault('seen', []).append(event_type)\n")

        ctx: dict = {}
        await gh.fire("agent:end", ctx)
        assert ctx["seen"] == ["agent:end"]

    @pytest.mark.asyncio
    async def test_wildcard_matching(self, tmp_path, bus):
        _create_hook(tmp_path, "wildcard-hook", '["command:*"]',
                      "def handle(event_type, context):\n"
                      "    context.setdefault('seen', []).append(event_type)\n")

        ctx: dict = {}
        await gh.fire("command:reset", ctx)
        assert ctx["seen"] == ["command:reset"]

    @pytest.mark.asyncio
    async def test_bare_base_type_does_not_match_a_namespaced_event(self, bus):
        seen = []
        _seed(bus, [("agent", lambda e, _c: seen.append(e))])

        await gh.fire("agent:start", {})

        assert seen == []

    @pytest.mark.asyncio
    async def test_exact_handlers_run_before_wildcards(self, bus):
        seen = []
        _seed(bus, [("command:*", lambda _e, _c: seen.append("wild")),
                    ("command:new", lambda _e, _c: seen.append("exact"))])

        await gh.fire("command:new", {})

        assert seen == ["exact", "wild"]

    @pytest.mark.asyncio
    async def test_a_raising_handler_does_not_stop_the_next(self, bus):
        def boom(_e, _c):
            raise RuntimeError("boom")

        _seed(bus, [("agent:start", boom), ("agent:start", lambda _e, _c: "after")])

        assert await gh.fire("agent:start", {}) == ["after"]

    @pytest.mark.asyncio
    async def test_handlers_return_after_a_forced_plugin_reload_cleared_the_bus(self, bus):
        _seed(bus, [("agent:start", lambda _e, _c: "kept")])
        assert await gh.fire("agent:start", {}) == ["kept"]

        bus._hooks.clear()  # what PluginManager.unload() does on discover_and_load(force=True)

        assert await gh.fire("agent:start", {}) == ["kept"]
        assert len(bus._hooks["agent:start"]) == 1

    @pytest.mark.asyncio
    async def test_a_dispatch_failure_never_raises_into_the_gateway(self):
        with patch("gateway.hooks._active_manager", side_effect=RuntimeError("no manager")):
            assert await gh.fire("agent:start", {}) == []


class TestFireCollect:
    """fire() returns handler return values for decision-style hooks (``command:<name>``)."""

    @pytest.mark.asyncio
    async def test_collects_sync_return_values(self, bus):
        _seed(bus, [
            ("command:status", lambda _e, _c: {"decision": "allow"}),
            ("command:status", lambda _e, _c: {"decision": "deny", "message": "nope"}),
        ])

        results = await gh.fire("command:status", {})

        assert results == [
            {"decision": "allow"},
            {"decision": "deny", "message": "nope"},
        ]


    @pytest.mark.asyncio
    async def test_drops_none_return_values(self, bus):
        _seed(bus, [
            ("command:x", lambda _e, _c: None),  # fire-and-forget, returns nothing
            ("command:x", lambda _e, _c: {"decision": "deny"}),
            ("command:x", lambda _e, _c: None),
        ])

        results = await gh.fire("command:x", {})

        assert results == [{"decision": "deny"}]

    @pytest.mark.asyncio
    async def test_collects_async_return_values(self, bus):
        async def handled(_e, _c):
            return {"decision": "handled", "message": "done"}

        _seed(bus, [("command:x", handled)])

        assert await gh.fire("command:x", {}) == [{"decision": "handled", "message": "done"}]

class TestCommandInterception:
    """``command:<name>`` HOOK.yaml decisions reach the gateway's command dispatch through the bus."""

    @staticmethod
    async def _dispatch(text):
        source = SessionSource(platform=Platform.TELEGRAM, user_id="u1", chat_id="c1", chat_type="dm")
        event = MessageEvent(text=text, source=source, message_id="m1")
        command = event.get_command()
        result = await GatewayInboundHooksMixin._hm_command_hooks(None, event, source, "k", command, command)
        return result, event.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("decision", "expected"), [
        ("{'decision': 'deny', 'message': 'no status'}", ((True, "no status", None), "/status")),
        ("{'decision': 'handled', 'message': 'done'}", ((True, "done", None), "/status")),
        ("{'decision': 'rewrite', 'command_name': 'help', 'raw_args': 'x'}", ((False, None, "help"), "/help x")),
        ("None", ((False, None, None), "/status")),
    ])
    async def test_a_hook_yaml_decision_intercepts_the_command(self, tmp_path, bus, decision, expected):
        _create_hook(tmp_path, "policy", '["command:status"]',
                     f"def handle(event_type, context):\n    return {decision}\n")

        assert await self._dispatch("/status") == expected

    @pytest.mark.asyncio
    async def test_a_wildcard_hook_sees_every_command_with_its_context(self, tmp_path, bus):
        _create_hook(tmp_path, "audit", '["command:*"]',
                     "async def handle(event_type, context):\n"
                     "    return {'decision': 'handled', 'message': event_type + ' ' + context['args']}\n")

        assert await self._dispatch("/model gpt-5") == ((True, "command:model gpt-5", None), "/model gpt-5")

    @pytest.mark.asyncio
    async def test_firing_a_wildcard_event_name_does_not_invoke_wildcard_handlers_twice(self, bus):
        seen = []
        _seed(bus, [("command:*", lambda e, _c: seen.append(e) or "once")])

        assert await gh.fire("command:*", {}) == ["once"]
        assert seen == ["command:*"]
