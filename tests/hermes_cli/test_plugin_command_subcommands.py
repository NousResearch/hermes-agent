"""Tests for plugin slash-command subcommand registration, catalog export, and completion."""

from __future__ import annotations

import contextlib
import itertools
import json
import logging
import sys
from types import SimpleNamespace

from prompt_toolkit.document import Document

from hermes_cli import gateway_plugin_commands
from hermes_cli.commands_completion import (
    SlashCommandAutoSuggest,
    SlashCommandCompleter,
    cli_slash_completer,
)
from hermes_cli.gateway_client import GatewayClientError
from hermes_cli.plugin_validate import validate_plugin_dir
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from hermes_cli.plugins_context import (
    _MAX_PLUGIN_SUBCOMMAND_DESC_CHARS,
    _MAX_PLUGIN_SUBCOMMAND_NAME_CHARS,
    _MAX_PLUGIN_SUBCOMMANDS,
    normalize_plugin_subcommands,
)
from plugins.context_engine import _EngineCollector
from tui_gateway.command_discovery import (
    clear_command_catalog_cache,
    command_catalog,
    slash_completions,
)
from tui_gateway.contracts.tools_commands import CommandsCatalogResult


class _BadStr:
    def __str__(self) -> str:
        raise RuntimeError("boom")


class _ExplodingIterable:
    def __iter__(self):
        yield "first"
        raise RuntimeError("broken generator")


class TestNormalizePluginSubcommands:
    def test_accepts_strings_tuples_dicts_generators_and_dict_keys(self):
        result = normalize_plugin_subcommands([
            "status",
            ("reauth", "Refresh browser SSO"),
            ("only-name",),
            ["open", "Open dashboard", "ignored-extra"],
            {"name": "doctor", "description": "Run diagnostics"},
            {"value": "restart-reauth", "description": "Restart and re-authenticate"},
            {"name": "", "value": "fallback-empty", "description": 123},
            {"name": None, "value": "fallback-none", "description": None},
        ])
        assert result == (
            ("status", ""),
            ("reauth", "Refresh browser SSO"),
            ("only-name", ""),
            ("open", "Open dashboard"),
            ("doctor", "Run diagnostics"),
            ("restart-reauth", "Restart and re-authenticate"),
            ("fallback-empty", "123"),
            ("fallback-none", ""),
        )

        # Generators and dict_keys are accepted as ordered iterables.
        assert normalize_plugin_subcommands(x for x in ("Alpha", "Beta")) == (
            ("alpha", ""),
            ("beta", ""),
        )
        assert normalize_plugin_subcommands({"one": 1, "two": 2}.keys()) == (
            ("one", ""),
            ("two", ""),
        )

    def test_sanitizes_control_chars_ansi_overlong_leading_slash_and_hostile_iterables(self):
        long_desc = "x" * (_MAX_PLUGIN_SUBCOMMAND_DESC_CHARS + 5000)
        too_long_name = "a" * (_MAX_PLUGIN_SUBCOMMAND_NAME_CHARS + 1)
        result = normalize_plugin_subcommands([
            "  Status ",
            ("STATUS", "duplicate ignored"),
            ("reauth", "line1\n\tline2\x1b[31m\x07\x9b\u202e   spaced"),
            "",
            "/leading-slash",
            "has space",
            "has\u00a0nbsp",
            "bad\x07ctrl",
            "bad\x7fdel",
            "bad\x9bc1",
            "bad\u202ebidi",
            "bad\u200bzwsp",
            too_long_name,
            ("ok", long_desc),
            ("bad-desc", _BadStr()),
            123,
            {"value": None, "description": "bad"},
            (),
        ])
        assert result == (
            ("status", ""),
            ("reauth", "line1 line2[31m spaced"),
            ("ok", "x" * _MAX_PLUGIN_SUBCOMMAND_DESC_CHARS),
            ("bad-desc", ""),
        )

        # Infinite invalid/duplicate generators terminate cleanly via scan cap.
        assert normalize_plugin_subcommands(itertools.repeat("")) == ()
        assert normalize_plugin_subcommands(itertools.repeat("dup")) == (("dup", ""),)
        assert normalize_plugin_subcommands(_ExplodingIterable()) == (("first", ""),)

    def test_rejects_scalars_and_caps_count(self):
        assert normalize_plugin_subcommands(None) == ()
        assert normalize_plugin_subcommands("status") == ()
        assert normalize_plugin_subcommands(b"status") == ()
        assert normalize_plugin_subcommands(bytearray(b"status")) == ()
        assert normalize_plugin_subcommands(memoryview(b"status")) == ()
        assert normalize_plugin_subcommands({"status": "desc"}) == ()
        assert normalize_plugin_subcommands(42) == ()

        many = [f"cmd-{i}" for i in range(_MAX_PLUGIN_SUBCOMMANDS + 20)]
        capped = normalize_plugin_subcommands(many)
        assert len(capped) == _MAX_PLUGIN_SUBCOMMANDS
        assert capped[0] == ("cmd-0", "")
        assert capped[-1] == (f"cmd-{_MAX_PLUGIN_SUBCOMMANDS - 1}", "")


class TestRegisterCommandSubcommands:
    def test_infers_options_argument_mode_respects_overrides_and_warns_on_scalar(self, caplog):
        mgr = PluginManager()
        ctx = PluginContext(PluginManifest(name="demo", source="user"), mgr)

        ctx.register_command(
            "gw",
            lambda a: a,
            description="Gateway controls",
            args_hint="[status|reauth]",
            subcommands=[
                {"value": "status", "description": "Show gateway health"},
                ("reauth", "Refresh SSO"),
            ],
        )
        ctx.register_command(
            "search",
            lambda a: a,
            description="Search items",
            args_hint="<query>",
            argument_mode="mixed",
            subcommands=["recent", "saved"],
        )
        ctx.register_command(
            "text-explicit",
            lambda a: a,
            description="Explicit text mode kept",
            argument_mode="text",
            subcommands=["one"],
        )
        ctx.register_command(
            "invalid-mode",
            lambda a: a,
            description="Invalid mode falls back to options",
            argument_mode="bogus",
            subcommands=["one"],
        )
        ctx.register_command(
            "bad-subs",
            lambda a: a,
            description="Falls back to text when subcommands empty",
            args_hint="<arg>",
            subcommands=["", "has space"],
        )
        ctx.register_command("plain", lambda a: a, description="No subcommands")
        with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
            ctx.register_command("scalar-warn", lambda a: a, description="Scalar", subcommands="status")

        assert mgr._plugin_commands["gw"]["subcommands"] == (
            ("status", "Show gateway health"),
            ("reauth", "Refresh SSO"),
        )
        assert mgr._plugin_commands["gw"]["argument_mode"] == "options"
        assert mgr._plugin_commands["search"]["argument_mode"] == "mixed"
        assert mgr._plugin_commands["text-explicit"]["argument_mode"] == "text"
        assert mgr._plugin_commands["invalid-mode"]["argument_mode"] == "options"
        assert mgr._plugin_commands["bad-subs"]["subcommands"] == ()
        assert mgr._plugin_commands["bad-subs"]["argument_mode"] == "text"
        assert mgr._plugin_commands["plain"]["subcommands"] == ()
        assert mgr._plugin_commands["plain"]["argument_mode"] is None
        assert mgr._plugin_commands["scalar-warn"]["subcommands"] == ()
        assert "non-sequence subcommands" in caplog.text

        # Re-registering replaces subcommands.
        ctx.register_command("gw", lambda a: a, description="Updated", subcommands=["open"])
        assert mgr._plugin_commands["gw"]["subcommands"] == (("open", ""),)

    def test_context_engine_register_command_parity_and_retired_guard(self, monkeypatch):
        from hermes_cli import plugins as plugins_mod

        mgr = PluginManager()
        monkeypatch.setattr(plugins_mod, "get_plugin_manager", lambda: mgr)
        engine_ctx = _EngineCollector("demo-engine")
        engine_ctx.register_command(
            "eng-ctl",
            lambda a: a,
            description="Engine controls",
            busy_policy="dispatch",
            subcommands=[("stats", "Show stats"), "compact"],
        )
        # Retired built-in name ('sessions') is rejected just like PluginContext.register_command.
        engine_ctx.register_command("sessions", lambda a: a, subcommands=["list"])

        assert "sessions" not in mgr._plugin_commands
        assert mgr._plugin_commands["eng-ctl"]["subcommands"] == (
            ("stats", "Show stats"),
            ("compact", ""),
        )
        assert mgr._plugin_commands["eng-ctl"]["argument_mode"] == "options"
        assert mgr._plugin_commands["eng-ctl"]["busy_policy"] == "dispatch"

    def test_plugin_validate_accepts_subcommands_kwarg(self, tmp_path):
        plugin_dir = tmp_path / "valid_subs"
        plugin_dir.mkdir()
        (plugin_dir / "plugin.yaml").write_text(
            "name: valid_subs\nversion: 0.1.0\ndescription: Validation fixture\n",
            encoding="utf-8",
        )
        (plugin_dir / "__init__.py").write_text(
            "def register(ctx):\n"
            "    ctx.register_command(\n"
            "        'demo-cmd',\n"
            "        lambda args: args,\n"
            "        description='Demo',\n"
            "        subcommands=['status', ('refresh', 'Refresh state')],\n"
            "    )\n",
            encoding="utf-8",
        )
        report = validate_plugin_dir(plugin_dir)
        assert report.ok


class TestPluginSubcommandCompletion:
    def _patch_registry(self, monkeypatch, commands):
        from hermes_cli import plugins as plugins_mod

        monkeypatch.setattr(plugins_mod, "get_plugin_commands", lambda: dict(commands))

    def test_completer_and_autosuggest_for_plugin_subcommands(self, monkeypatch):
        self._patch_registry(
            monkeypatch,
            {
                "llm-gateway": {
                    "handler": lambda a: a,
                    "description": "Manage gateway",
                    "subcommands": (
                        ("status", "Show health"),
                        ("reauth", "Refresh XL SSO"),
                        ("restart-reauth", "Restart and refresh SSO"),
                    ),
                }
            },
        )
        completer = SlashCommandCompleter()

        all_items = list(completer.get_completions(Document("/llm-gateway "), None))
        assert [(c.text, c.display_meta_text) for c in all_items] == [
            ("status", "Show health"),
            ("reauth", "Refresh XL SSO"),
            ("restart-reauth", "Restart and refresh SSO"),
        ]

        filtered = list(completer.get_completions(Document("/llm-gateway RE"), None))
        assert [c.text for c in filtered] == ["reauth", "restart-reauth"]

        # Exact match is not re-offered; second-word args do not trigger first-arg subcommands.
        assert list(completer.get_completions(Document("/llm-gateway status"), None)) == []
        assert list(completer.get_completions(Document("/llm-gateway status extra"), None)) == []

        # Underscore spelling resolves to hyphenated registered command (Hermes dispatch parity).
        alt_spelling = list(completer.get_completions(Document("/llm_gateway st"), None))
        assert [c.text for c in alt_spelling] == ["status"]

        # Command filter blocks both canonical and folded spellings (no bypass via '_' / '-').
        blocked = SlashCommandCompleter(command_filter=lambda cmd: cmd != "/llm-gateway")
        assert list(blocked.get_completions(Document("/llm-gateway "), None)) == []
        assert list(blocked.get_completions(Document("/llm_gateway "), None)) == []

        # AutoSuggest ghosts plugin subcommands inline across trailing space, prefix, case, and folded spelling.
        suggester = SlashCommandAutoSuggest(completer=completer)
        assert suggester.get_suggestion(None, Document("/llm-gateway ")).text == "status"
        assert suggester.get_suggestion(None, Document("/llm-gateway st")).text == "atus"
        assert suggester.get_suggestion(None, Document("/llm-gateway ST")).text == "atus"
        assert suggester.get_suggestion(None, Document("/llm_gateway st")).text == "atus"
        assert suggester.get_suggestion(None, Document("/llm-gateway status")) is None
        assert SlashCommandAutoSuggest(completer=blocked).get_suggestion(None, Document("/llm-gateway st")) is None
        assert SlashCommandAutoSuggest(completer=blocked).get_suggestion(None, Document("/llm_gateway st")) is None

    def test_builtin_commands_never_query_plugin_registry_and_skill_chains_stay_intact(self, monkeypatch):
        from hermes_cli import plugins as plugins_mod

        def _boom():
            raise AssertionError("Built-in command argument completion must not query plugin registry")

        monkeypatch.setattr(plugins_mod, "get_plugin_commands", _boom)

        completer = SlashCommandCompleter(
            skill_commands_provider=lambda: {
                "/skill-a": {"name": "skill-a", "description": "Skill A"},
                "/skill-b": {"name": "skill-b", "description": "Skill B"},
            }
        )
        # Built-ins without SUBCOMMANDS (e.g. /help, /btw) do not touch get_plugin_commands().
        assert list(completer.get_completions(Document("/help "), None)) == []
        assert SlashCommandAutoSuggest(completer=completer).get_suggestion(None, Document("/help ")) is None

        # Stacked skill chain without plugins still completes /skill-b.
        self._patch_registry(monkeypatch, {})
        stacked = list(completer.get_completions(Document("/skill-a /sk"), None))
        assert [c.text for c in stacked] == ["/skill-b"]

    def test_plugin_command_shadowing_skill_prefers_plugin_subcommands(self, monkeypatch):
        self._patch_registry(
            monkeypatch,
            {
                "twin": {
                    "handler": lambda a: a,
                    "description": "Plugin twin",
                    "subcommands": (("inspect", "Inspect plugin"),),
                }
            },
        )
        completer = SlashCommandCompleter(
            skill_commands_provider=lambda: {
                "/twin": {"name": "twin", "description": "Skill twin"},
                "/other-skill": {"name": "other-skill", "description": "Other skill"},
            }
        )
        items = list(completer.get_completions(Document("/twin "), None))
        assert [(c.text, c.display_meta_text) for c in items] == [("inspect", "Inspect plugin")]
        # Second-arg slash token must not leak stacked-skill completions under a plugin command.
        assert list(completer.get_completions(Document("/twin inspect /oth"), None)) == []

    def test_gateway_provider_and_hyphen_underscore_siblings_do_not_bleed(self, monkeypatch):
        from hermes_cli import plugins as plugins_mod

        def _boom():
            raise AssertionError("CLI attached to gateway must not read local plugin registry")

        monkeypatch.setattr(plugins_mod, "get_plugin_commands", _boom)

        completer = SlashCommandCompleter(
            plugin_commands_provider=lambda: {"my-tool": "Tool A", "my_tool": "Tool B"},
            plugin_subcommands_provider=lambda: {"my-tool": (("status", ""), ("reauth", ""))},
        )
        assert [c.text for c in completer.get_completions(Document("/my-tool r"), None)] == ["reauth"]
        # Sibling 'my_tool' registered with no subcommands must NOT borrow 'my-tool's subcommands.
        assert list(completer.get_completions(Document("/my_tool "), None)) == []

        # Older caller with plugin_commands_provider but no subcommands provider also stays off local registry.
        legacy_completer = SlashCommandCompleter(plugin_commands_provider=lambda: {"my-tool": "Tool A"})
        assert list(legacy_completer.get_completions(Document("/my-tool "), None)) == []

        # Failing provider degrades quietly to ().
        failing = SlashCommandCompleter(
            plugin_subcommands_provider=lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        )
        assert list(failing.get_completions(Document("/my-tool "), None)) == []

    def test_cli_slash_completer_wires_gateway_plugin_subcommands(self, monkeypatch):
        fake_cli = SimpleNamespace(_command_available=lambda _c: True)
        monkeypatch.setattr("cli._session_skill_commands", lambda _cli: {})
        monkeypatch.setattr("cli.get_skill_bundles", dict)
        monkeypatch.setattr(gateway_plugin_commands, "names", lambda _cli: {"gw": "Gateway"})
        monkeypatch.setattr(
            gateway_plugin_commands,
            "subcommands",
            lambda _cli: {"gw": (("status", ""), ("reauth", ""))},
        )

        completer = cli_slash_completer(fake_cli)
        assert [c.text for c in completer.get_completions(Document("/gw "), None)] == [
            "status",
            "reauth",
        ]


class TestCommandDiscoveryAndGatewayCatalog:
    def test_catalog_exports_subcommands_invalidates_cache_respects_shadowing_and_scope(self, monkeypatch):
        from hermes_cli import plugins as plugins_mod

        clear_command_catalog_cache()
        mgr = PluginManager()
        mgr._discovered = True
        ctx = PluginContext(PluginManifest(name="demo", source="user"), mgr)
        ctx.register_command(
            "gw",
            lambda a: a,
            description="Gateway",
            subcommands=[
                ("status", "Show health"),
                ("reauth", "Refresh SSO"),
            ],
        )
        ctx.register_command(
            "shadowed",
            lambda a: a,
            description="Shadowed by quick_commands",
            subcommands=[("secret", "Should not export")],
        )

        monkeypatch.setattr(plugins_mod, "get_plugin_manager", lambda: mgr)
        plugin_calls = 0

        def _get_plugin_commands():
            nonlocal plugin_calls
            plugin_calls += 1
            return dict(mgr._plugin_commands)

        monkeypatch.setattr(plugins_mod, "get_plugin_commands", _get_plugin_commands)
        cfg = {"quick_commands": {"shadowed": {"type": "alias", "target": "/help"}}}
        monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: cfg)

        def _load_cfg():
            return cfg

        cat = command_catalog(load_cfg=_load_cfg)
        # Validate against the gateway OpenRPC contract model.
        CommandsCatalogResult.model_validate(cat)
        assert cat["sub"]["/gw"] == ["status", "reauth"]
        assert cat["commands"]["/gw"]["argument_mode"] == "options"
        # quick_commands shadows plugin command in catalog sub, while plugin_commands keeps listing it.
        assert "/shadowed" not in cat["sub"]
        assert "shadowed" in cat["plugin_commands"]

        # Same load_cfg callable hits the catalog cache while plugin_tag is unchanged.
        calls_before_hit = plugin_calls
        assert command_catalog(load_cfg=_load_cfg)["sub"]["/gw"] == ["status", "reauth"]
        assert plugin_calls == calls_before_hit

        # Hot-updating plugin subcommands invalidates _plugin_registration_tag and rebuilds immediately.
        mgr._plugin_commands["gw"]["subcommands"] = (("status", "Show health"), ("open", "Open UI"))
        cat_after = command_catalog(load_cfg=_load_cfg)
        assert cat_after["sub"]["/gw"] == ["status", "open"]
        assert plugin_calls > calls_before_hit

        # slash_completions returns option rows with descriptions and kind='command'
        # even when a skill shares a subcommand's name ('/status'), and suppresses quick-shadowed plugins.
        monkeypatch.setattr(
            "agent.skill_commands.get_interactive_skill_commands",
            lambda: {"/status": {"name": "status", "description": "Status skill"}},
        )
        monkeypatch.setattr("agent.skill_bundles.get_skill_bundles", dict)
        res = slash_completions("/gw ")
        assert res["replace_from"] == 4
        assert res["items"] == [
            {"text": "status", "display": "status", "meta": "Show health", "kind": "command"},
            {"text": "open", "display": "open", "meta": "Open UI", "kind": "command"},
        ]
        assert slash_completions("/shadowed ")["items"] == []

        # Profile scope isolates slash_completions so profile B never sees profile A's plugin subcommands.
        active_profile = {"name": "A"}
        profile_plugins = {
            "A": {"only-a": {"description": "A cmd", "subcommands": (("a-sub", "From A"),)}},
            "B": {"only-b": {"description": "B cmd", "subcommands": (("b-sub", "From B"),)}},
        }
        monkeypatch.setattr(plugins_mod, "get_plugin_commands", lambda: dict(profile_plugins[active_profile["name"]]))

        @contextlib.contextmanager
        def _scope_b():
            prev = active_profile["name"]
            active_profile["name"] = "B"
            try:
                yield
            finally:
                active_profile["name"] = prev

        assert slash_completions("/only-b ", scope=_scope_b())["items"] == [
            {"text": "b-sub", "display": "b-sub", "meta": "From B", "kind": "command"}
        ]
        assert slash_completions("/only-a ", scope=_scope_b())["items"] == []

    def test_gateway_plugin_commands_reads_invalidates_and_handles_edge_cases(self, monkeypatch):
        calls = []

        class FakeConn:
            closed = False
            epoch = 1

            def call_tagged(self, method, **_kwargs):
                calls.append(method)
                return (
                    {
                        "plugin_commands": {"gw": "Gateway", "my_tool": "Bare", "model": "Fake built-in"},
                        "plugin_busy_commands": [],
                        "sub": {
                            "/gw": ["status", "", 123, "reauth"],
                            "/model": ["list"],
                        },
                        "pairs": [],
                        "skills": {},
                    },
                    self.epoch,
                )

        conn = FakeConn()
        cli = SimpleNamespace(session_id="sess-1", _gateway_session_open=True)
        monkeypatch.setattr("hermes_cli.gateway_side.connection_for", lambda _cli: conn)

        assert gateway_plugin_commands.subcommands(cli) == {
            "gw": (("status", ""), ("reauth", "")),
            "my_tool": (),
        }
        # Cached: second read plus names() reuse the same single commands.catalog RPC.
        assert gateway_plugin_commands.names(cli)["gw"] == "Gateway"
        assert calls == ["commands.catalog"]

        gateway_plugin_commands.invalidate(cli)
        assert gateway_plugin_commands.subcommands(cli)["gw"] == (("status", ""), ("reauth", ""))
        assert calls == ["commands.catalog", "commands.catalog"]

        # Hung-up connection or GatewayClientError degrades cleanly to {}.
        conn.closed = True
        assert gateway_plugin_commands.subcommands(cli) == {}
        conn.closed = False

        def _fail(*_args, **_kwargs):
            raise GatewayClientError("offline")

        monkeypatch.setattr(conn, "call_tagged", _fail)
        gateway_plugin_commands.invalidate(cli)
        assert gateway_plugin_commands.subcommands(cli) == {}

        # Off-gateway returns None so SlashCommandCompleter falls back to local registry.
        monkeypatch.setattr("hermes_cli.gateway_side.connection_for", lambda _cli: None)
        assert gateway_plugin_commands.subcommands(cli) is None


class TestPluginHostIsolationSubcommands:
    def test_register_command_subcommands_survive_plugin_host_ipc(self, tmp_path, monkeypatch):
        """plugins.isolation=host must forward lists, generators, dict_keys, and choice dicts cleanly."""
        hermes_home = tmp_path / "hermes_home"
        plugin_dir = hermes_home / "plugins" / "hosted_subs"
        plugin_dir.mkdir(parents=True)
        (plugin_dir / "plugin.yaml").write_text(
            "name: hosted_subs\nversion: 0.1.0\ndescription: Host-isolated subcommands fixture\n",
            encoding="utf-8",
        )
        (plugin_dir / "__init__.py").write_text(
            "def register(ctx):\n"
            "    ctx.register_command(\n"
            "        'hosted-cmd',\n"
            "        lambda args: f'ok:{args}',\n"
            "        description='Hosted command',\n"
            "        subcommands=[\n"
            "            {'value': 'status', 'description': 'Check hosted status', 'handler': lambda: None},\n"
            "            ('reload', 'Reload hosted state'),\n"
            "        ],\n"
            "    )\n"
            "    ctx.register_command(\n"
            "        'hosted-gen',\n"
            "        lambda args: args,\n"
            "        description='Generator subcommands',\n"
            "        subcommands=((k, f'Run {k}') for k in ('alpha', 'beta')),\n"
            "    )\n"
            "    actions = {'start': 1, 'stop': 2}\n"
            "    ctx.register_command(\n"
            "        'hosted-keys',\n"
            "        lambda args: args,\n"
            "        description='dict_keys subcommands',\n"
            "        subcommands=actions.keys(),\n"
            "    )\n",
            encoding="utf-8",
        )
        (hermes_home / "config.yaml").write_text(
            json.dumps({
                "plugins": {
                    "enabled": ["hosted_subs"],
                    "isolation": "host",
                }
            }),
            encoding="utf-8",
        )
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        mgr = PluginManager(str(hermes_home))
        try:
            mgr.discover_and_load()
            assert not any("hosted_subs" in mod for mod in sys.modules)
            assert mgr._plugin_commands["hosted-cmd"]["subcommands"] == (
                ("status", "Check hosted status"),
                ("reload", "Reload hosted state"),
            )
            assert mgr._plugin_commands["hosted-cmd"]["argument_mode"] == "options"
            assert mgr._plugin_commands["hosted-gen"]["subcommands"] == (
                ("alpha", "Run alpha"),
                ("beta", "Run beta"),
            )
            assert mgr._plugin_commands["hosted-gen"]["argument_mode"] == "options"
            assert mgr._plugin_commands["hosted-keys"]["subcommands"] == (
                ("start", ""),
                ("stop", ""),
            )
            assert mgr._plugin_commands["hosted-keys"]["argument_mode"] == "options"
        finally:
            mgr.unload()
            mgr._plugin_host().shutdown()

    def test_capturing_context_without_forward_does_not_leak_register_command(self):
        """Category loaders using _CapturingContext(forward=False) must still suppress register_command."""
        from hermes_cli.plugin_host_child import _CapturingContext

        forwarded = []

        class FakeRuntime:
            def ctx_call(self, plugin_key, method, *args, **kwargs):
                forwarded.append((plugin_key, method, args, kwargs))

        ctx = _CapturingContext(
            FakeRuntime(),  # type: ignore[arg-type]
            "cat_plugin",
            {"methods": ["register_command", "register_context_engine"]},
            "register_context_engine",
            object,
            [],
            forward=False,
        )
        assert ctx.register_command("leaked", lambda a: a, subcommands=["a"]) is None
        assert forwarded == []
