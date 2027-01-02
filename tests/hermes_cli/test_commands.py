"""Tests for the central command registry and autocomplete."""

from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document

from hermes_cli.commands import COMMAND_REGISTRY, COMMANDS_BY_CATEGORY, CommandDef, GATEWAY_KNOWN_COMMANDS, RETIRED_COMMANDS, command_desktop_meta, gateway_help_lines, infer_argument_mode, resolve_command
from hermes_cli.commands_completion import SlashCommandAutoSuggest, SlashCommandCompleter
from hermes_cli.commands_platforms import (_clamp_command_names, _CMD_NAME_LIMIT, discord_skill_commands_by_category, _sanitize_telegram_name, slack_app_manifest, _SLACK_MAX_SLASH_COMMANDS, slack_native_slashes, _slack_registrable_names, _SLACK_RESERVED_COMMANDS, slack_slash_command_pattern, slack_subcommand_map, _SLACK_VIA_HERMES_ONLY, telegram_bot_commands, telegram_menu_commands)


def _completions(completer: SlashCommandCompleter, text: str):
    return list(
        completer.get_completions(
            Document(text=text),
            CompleteEvent(completion_requested=True),
        )
    )


# ---------------------------------------------------------------------------
# CommandDef registry tests
# ---------------------------------------------------------------------------

class TestCommandRegistry:

    def test_gateway_only_exactly_when_the_cli_has_no_handler(self):
        """``gateway_only`` hides a command from CLI /help and completion, so it must mean the CLI
        cannot run it: /discard was flagged although the CLI has a working /discard <admission_id>."""
        from cli import HermesCLI
        wrong = [cmd.name for cmd in COMMAND_REGISTRY
                 if cmd.gateway_only != (HermesCLI._slash_handler(cmd.name) is None)]
        assert wrong == []
        assert "/discard" in COMMANDS_BY_CATEGORY["Session"]



    def test_no_duplicate_canonical_names(self):
        names = [cmd.name for cmd in COMMAND_REGISTRY]
        assert len(names) == len(set(names)), f"Duplicate names: {[n for n in names if names.count(n) > 1]}"

    def test_no_alias_collides_with_canonical_name(self):
        """An alias must not shadow another command's canonical name."""
        canonical_names = {cmd.name for cmd in COMMAND_REGISTRY}
        for cmd in COMMAND_REGISTRY:
            for alias in cmd.aliases:
                if alias in canonical_names:
                    # reset -> new is intentional (reset IS an alias for new)
                    target = next(c for c in COMMAND_REGISTRY if c.name == alias)
                    # This should only happen if the alias points to the same entry
                    assert resolve_command(alias).name == cmd.name or alias == cmd.name, \
                        f"Alias '{alias}' of '{cmd.name}' shadows canonical '{target.name}'"

    def test_skills_desktop_meta_limits_exec_to_review_subcommands(self):
        # #98330: /skills mixes desktop-relevant write-approval review verbs with CLI-hub
        # mutations; desktop_subcommands exposes only the review slice to the desktop
        # surface (completion + exec) without widening the whole family.
        skills = resolve_command("skills")
        assert skills is not None
        assert skills.desktop is None
        assert command_desktop_meta(skills) == {
            "argument_mode": "options",
            "desktop": None,
            "desktop_subcommands": ["pending", "approve", "reject", "diff", "approval"],
        }
        assert set(skills.desktop_subcommands or ()) <= set(skills.subcommands)

    def test_suggestions_desktop_meta_is_bare_only(self):
        # A shared-gateway local session runs only the bare /suggestions read; its verbs schedule
        # cron jobs that deliver to a messaging chat. The bare-only rule is its own field (Desktop
        # builds released before it ignore it), and it keeps the argument picker closed on Desktop.
        suggestions = resolve_command("suggestions")
        assert suggestions is not None
        assert suggestions.desktop_subcommands is None
        assert command_desktop_meta(suggestions) == {
            "argument_mode": None,
            "desktop": None,
            "desktop_bare_only": True,
        }

    def test_no_command_sends_an_empty_desktop_subcommand(self):
        # Desktop builds older than `desktop_bare_only` drop "" from the allowlist and read the
        # empty list as deny-all: sending one would hide the whole command, not just its verbs.
        for cmd in COMMAND_REGISTRY:
            assert "" not in (cmd.desktop_subcommands or ()), cmd.name

    def test_empty_desktop_subcommand_scope_serializes_as_deny_all(self):
        assert command_desktop_meta(
            CommandDef("demo", "Demo", "Session", desktop_subcommands=())
        ) == {
            "argument_mode": None,
            "desktop": None,
            "desktop_subcommands": [],
        }


    def test_argument_mode_infers_text_from_any_args_hint(self):
        assert infer_argument_mode(CommandDef("demo", "Demo", "Session", args_hint="<prompt>")) == "text"


# ---------------------------------------------------------------------------
# resolve_command tests
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Derived dicts (backwards compat)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Gateway helpers
# ---------------------------------------------------------------------------

class TestGatewayKnownCommands:

    def test_clear_is_gateway_alias_of_new(self):
        """`/clear` in a gateway context resolves to the /new session reset;
        CLI resolution keeps the terminal-clear meaning (#40123)."""
        from hermes_cli.commands import resolve_gateway_command
        assert resolve_command("clear").name == "clear"
        assert resolve_gateway_command("clear").name == "new"
        assert resolve_gateway_command("/clear").name == "new"
        assert resolve_gateway_command("clear").busy_policy == "interrupt_then_dispatch"

    def test_gateway_known_commands_include_clear(self):
        from hermes_cli.commands import GATEWAY_KNOWN_COMMANDS
        assert "clear" in GATEWAY_KNOWN_COMMANDS

    def test_cli_clear_survives_cli_only_exclusion(self):
        """`clear` stays cli_only in CLI dispatch terms — only gateway
        resolution re-maps it, so existing exclusion invariants hold by
        skipping names a gateway lookup resolves to another command."""
        from hermes_cli.commands import resolve_gateway_command
        lines = gateway_help_lines()
        joined = "\n".join(lines)
        import re as _re
        for cmd in COMMAND_REGISTRY:
            if cmd.cli_only and not cmd.gateway_config_gate:
                if resolve_gateway_command(cmd.name) is not None:
                    continue
                pattern = rf'`/{_re.escape(cmd.name)}(?![-_\w])'
                assert not _re.search(pattern, joined), \
                    f"cli_only command /{cmd.name} should not be in gateway help"

    def test_includes_config_gated_cli_only(self):
        """Commands with gateway_config_gate are always in GATEWAY_KNOWN_COMMANDS."""
        for cmd in COMMAND_REGISTRY:
            if cmd.gateway_config_gate:
                assert cmd.name in GATEWAY_KNOWN_COMMANDS, \
                    f"config-gated command '{cmd.name}' should be in GATEWAY_KNOWN_COMMANDS"


class TestGatewayHelpLines:

    def test_excludes_cli_only_commands_without_config_gate(self):
        import re
        from hermes_cli.commands import resolve_gateway_command
        lines = gateway_help_lines()
        joined = "\n".join(lines)
        for cmd in COMMAND_REGISTRY:
            if cmd.cli_only and not cmd.gateway_config_gate:
                # /clear re-maps to /new on messaging surfaces (#40123): its
                # gateway alias note on the /new line is intentional.
                if resolve_gateway_command(cmd.name) is not None:
                    continue
                # Word-boundary match so `/reload` doesn't match `/reload-mcp`
                pattern = rf'`/{re.escape(cmd.name)}(?![-_\w])'
                assert not re.search(pattern, joined), \
                    f"cli_only command /{cmd.name} should not be in gateway help"



class TestTelegramBotCommands:

    def test_no_hyphens_in_command_names(self):
        """Telegram does not support hyphens in command names."""
        for name, _ in telegram_bot_commands():
            assert "-" not in name, f"Telegram command '{name}' contains a hyphen"

    def test_unicode_dashes_folded_to_hyphen(self, monkeypatch):
        """Stubbed registry entry with em/en dashes comes back hyphenated."""
        fake = CommandDef(name="dashy", description="does a \u2014 b \u2013 c",
                          category="Session")
        monkeypatch.setattr("hermes_cli.commands_platforms._gateway_available_commands",
                            lambda: [fake])
        monkeypatch.setattr("hermes_cli.commands_platforms._iter_plugin_command_entries",
                            lambda: iter([]))
        assert ("dashy", "does a - b - c") in telegram_bot_commands(
            include_plugins=False)

    def test_includes_builtin_commands_with_required_args(self):
        """Built-in arg-taking commands (e.g. /queue, /steer, /bg, /btw)
        are now included because their handlers return usage text when
        invoked without arguments — issue #24312."""
        names = {name for name, _ in telegram_bot_commands()}
        assert "bg" in names
        assert "btw" in names
        assert "queue" in names
        assert "steer" in names



class TestSkillBundleGatewayCatalogs:
    def test_telegram_menu_omits_bundle_shadowed_by_builtin_alias(self, monkeypatch):
        monkeypatch.setattr("hermes_cli.commands_platforms._gateway_bundles", lambda: [
            ("/reset", {"description": "My reset bundle"}), ("/snapshot", {"description": "Snapshot"}),
            ("/research", {"description": "Research"})])
        menu, _ = telegram_menu_commands(max_commands=1000)
        assert ("research", "Research") in menu
        assert not {"reset", "snapshot"}.intersection(dict(menu))

    def test_bundle_is_advertised_on_telegram_and_discord_with_precedence(self, tmp_path, monkeypatch):
        bundle_dir = tmp_path / "skill-bundles"
        bundle_dir.mkdir()
        (bundle_dir / "research.yaml").write_text(
            "name: Research\ndescription: Combined research skills\nskills: [one, two]\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("HERMES_BUNDLES_DIR", str(bundle_dir))
        monkeypatch.setattr(
            "hermes_cli.commands_platforms._gateway_available_commands", list
        )
        monkeypatch.setattr(
            "hermes_cli.commands_platforms._iter_plugin_command_entries", lambda: iter([])
        )
        monkeypatch.setattr(
            "hermes_cli.commands_platforms._iter_gateway_skills",
            lambda _platform: iter([
                ("/research", {"description": "A plain skill"}, ()),
            ]),
        )

        menu, hidden = telegram_menu_commands()
        assert ("research", "Combined research skills") in menu
        assert hidden == 0
        assert [name for name, _ in menu].count("research") == 1

        categories, uncategorized, hidden = discord_skill_commands_by_category(set())
        assert ("research", "Combined research skills", "/research") in uncategorized
        assert hidden == 1
        assert not categories



class TestSlackSubcommandMap:

    def test_excludes_cli_only_without_config_gate(self):
        from hermes_cli.commands import resolve_gateway_command
        mapping = slack_subcommand_map()
        for cmd in COMMAND_REGISTRY:
            if cmd.cli_only and not cmd.gateway_config_gate:
                # /clear re-maps to /new on messaging surfaces (#40123).
                if resolve_gateway_command(cmd.name) is not None:
                    continue
                assert cmd.name not in mapping


class TestSlackNativeSlashes:
    """Slack native slash command generation — registers the most-used
    COMMAND_REGISTRY entries as first-class Slack slashes within Slack's
    25-per-app cap; the rest stay reachable via ``/hermes <command>``."""


    def test_names_respect_slack_limits(self):
        for name, _desc, _hint in slack_native_slashes():
            # Slack: lowercase a-z, 0-9, hyphens, underscores; max 32 chars
            assert len(name) <= 32, f"slash {name!r} exceeds 32 chars"
            assert name == name.lower()
            for ch in name:
                assert ch.isalnum() or ch in "-_", f"invalid char {ch!r} in {name!r}"


    def test_telegram_parity(self):
        """Every Telegram bot command must be registerable on Slack too.

        This catches the old behavior where Slack users couldn't invoke
        commands like /btw natively. If a future command surfaces on
        Telegram but not Slack (because of Slack's 25-slash cap), this
        test fails loudly so we can curate the list rather than silently
        dropping parity.

        Slack-reserved built-in commands (e.g. /status) are excluded
        from parity checks since they cannot be registered on Slack.
        """
        slack_names = {n for n, _d, _h in slack_native_slashes()}
        tg_names = {n for n, _d in telegram_bot_commands()}
        # Some Telegram names have underscores where Slack uses hyphens
        # (e.g. set_home vs sethome). Normalize both sides for comparison.
        def _norm(s: str) -> str:
            return s.replace("-", "_").replace("__", "_").strip("_")

        slack_norm = {_norm(n) for n in slack_names}
        tg_norm = {_norm(n) for n in tg_names}
        reserved_norm = {_norm(n) for n in _SLACK_RESERVED_COMMANDS}
        # Commands deliberately routed through /hermes <command> on Slack only
        # (Slack's 25-slash cap) are expected to be absent from native slashes.
        via_hermes_norm = {_norm(n) for n in _SLACK_VIA_HERMES_ONLY}
        # Messaging-only aliases (/clear) never take a canonical's slot; at the cap they are
        # reached as /hermes <alias> (test_gateway_aliases_never_displace_a_native_canonical).
        alias_norm = {_norm(a) for cmd in COMMAND_REGISTRY for a in cmd.gateway_aliases}
        missing = (tg_norm - slack_norm) - reserved_norm - via_hermes_norm - alias_norm
        assert not missing, (
            f"commands on Telegram but missing from Slack native slashes: {sorted(missing)}"
        )

    def test_gateway_aliases_never_displace_a_native_canonical(self, monkeypatch):
        """Review of #123942: emitting /clear right after /new pushed the last canonical
        (/usage) out of the 50-slash list. A messaging-only alias may only take a spare slot."""
        from dataclasses import replace

        import hermes_cli.commands_platforms as platforms

        alias_names = {a for cmd in COMMAND_REGISTRY for a in cmd.gateway_aliases}
        assert alias_names  # /clear
        # Canonical names only: with spare slots a gateway alias may take one ahead of a regular
        # alias (e.g. /q), but it must never cost a canonical command its native slot.
        # (CLI-only /clear is a registry name too, so gateway-alias names are excluded.)
        canonical = {cmd.name for cmd in COMMAND_REGISTRY} - alias_names
        with_aliases = [n for n, _, _ in slack_native_slashes() if n in canonical]
        # Native or not, `/hermes clear` reaches the session reset.
        assert slack_subcommand_map()["clear"] == "/clear"
        # An app that declared /clear still gets an answer, whatever the manifest cap leaves out.
        assert slack_slash_command_pattern().match("/clear")
        registry = [replace(cmd, gateway_aliases=()) for cmd in platforms._gateway_available_commands()]
        monkeypatch.setattr(platforms, "_gateway_available_commands", lambda: registry)
        without_aliases = [n for n, _, _ in slack_native_slashes()]
        assert not alias_names & set(without_aliases)
        assert with_aliases == [n for n in without_aliases if n in canonical]

    def test_gateway_aliases_never_displace_a_telegram_menu_builtin(self):
        """The Telegram menu is capped too (60 by default): aliases follow every built-in."""
        names = [n for n, _ in telegram_bot_commands(include_plugins=False)]
        alias_names = {a for cmd in COMMAND_REGISTRY for a in cmd.gateway_aliases}
        aliases = [n for n in names if n in alias_names]
        assert "clear" in aliases and names[len(names) - len(aliases):] == aliases

    def test_clear_takes_a_spare_native_slot_without_a_name_hint(self, monkeypatch):
        import hermes_cli.commands_platforms as platforms

        monkeypatch.setattr(platforms, "_SLACK_MAX_SLASH_COMMANDS", 200)
        hints = {n: hint for n, _, hint in slack_native_slashes()}
        assert hints["new"] == "[name]"
        assert hints["clear"] == ""
        entry = next(e for e in slack_app_manifest()["features"]["slash_commands"]
                     if e["command"] == "/clear")
        assert "usage_hint" not in entry


    def test_via_hermes_only_never_return_as_native_slashes(self, monkeypatch):
        """Demotion is the generator's filter, not a side effect of slot order:
        over a fixed registry with room to spare, a demoted command never takes
        a native slot, and taking it off the demotion set puts it back."""
        from hermes_cli import commands_platforms

        registry = [CommandDef(n, f"{n} command", "Session") for n in ("alpha", "beta", "gamma")]
        monkeypatch.setattr(commands_platforms, "_gateway_available_commands", lambda: registry)
        monkeypatch.setattr(commands_platforms, "_iter_plugin_command_entries", list)

        monkeypatch.setattr(commands_platforms, "_SLACK_VIA_HERMES_ONLY", frozenset({"beta"}))
        assert [n for n, _d, _h in slack_native_slashes()] == ["hermes", "alpha", "gamma"]

        monkeypatch.setattr(commands_platforms, "_SLACK_VIA_HERMES_ONLY", frozenset())
        assert [n for n, _d, _h in slack_native_slashes()] == ["hermes", "alpha", "beta", "gamma"]


    def test_every_demoted_name_still_resolves_via_hermes(self):
        """Demotion must not mean removal: every _SLACK_VIA_HERMES_ONLY
        name has to stay reachable through the /hermes handler, or the
        parity exemption above would be hiding a dead command."""
        subcommands = slack_subcommand_map()
        dead = sorted(_SLACK_VIA_HERMES_ONLY - subcommands.keys())
        assert not dead, f"demoted names unreachable via /hermes: {dead}"


    def test_plugin_commands_win_slots_at_the_cap_ahead_of_aliases(self, monkeypatch):
        """At the cap, plugin commands claim the remaining slots before generated
        aliases: a dropped plugin command loses its only dedicated entry point,
        while an alias stays reachable via its canonical slash and /hermes."""
        from hermes_cli import commands_platforms

        registry = [CommandDef("alpha", "Alpha", "Session", aliases=("al",)),
                    CommandDef("beta", "Beta", "Session", aliases=("be",))]
        monkeypatch.setattr(commands_platforms, "_gateway_available_commands", lambda: registry)
        monkeypatch.setattr(commands_platforms, "_SLACK_VIA_HERMES_ONLY", frozenset())
        monkeypatch.setattr(commands_platforms, "_SLACK_MAX_SLASH_COMMANDS", 5)
        monkeypatch.setattr(
            commands_platforms, "_iter_plugin_command_entries",
            lambda: [("plug-alpha", "First plugin command", ""),
                     ("plug-beta", "Second plugin command", "")])

        native = [n for n, _d, _h in slack_native_slashes()]
        assert native == ["hermes", "alpha", "beta", "plug-alpha", "plug-beta"]


    def test_matcher_universe_stays_uncapped_for_grandfathered_apps(self):
        """The adapter's slash matcher is built from the uncapped registrable
        universe, not the capped manifest list: an app created under Slack's
        older 50-command cap keeps its extra commands declared and delivered,
        and capping the matcher alongside the manifest would leave those
        arriving with nobody answering (#124762)."""
        universe = set(_slack_registrable_names())
        manifest = {n for n, _d, _h in slack_native_slashes()}
        assert manifest <= universe, "manifest names outside the matcher universe"
        demoted = universe & _SLACK_VIA_HERMES_ONLY
        assert demoted, "grandfathered demoted names left the matcher universe"
        assert demoted <= set(slack_subcommand_map()), (
            "matcher-answered names with no /hermes route: "
            f"{sorted(demoted - set(slack_subcommand_map()))}"
        )
        assert len(universe) > _SLACK_MAX_SLASH_COMMANDS
        pattern = slack_slash_command_pattern()
        assert pattern.match("/hermes")
        assert pattern.match("/version")  # demoted for the manifest, still answerable at runtime
        # Renamed since the app was created: the gateway answers with the rename notice.
        unanswered = {n for n in RETIRED_COMMANDS if not pattern.match(f"/{n}")}
        assert not unanswered, f"retired names an older app still declares: {sorted(unanswered)}"
        assert not pattern.match("/topic")  # Slack built-in, never ours
        assert not pattern.match("/hermes-evil")  # alternation must anchor at the name boundary


class TestSlackAppManifest:
    """Generated Slack app manifest (used by `hermes slack manifest`)."""


    def test_each_slash_has_required_fields(self):
        m = slack_app_manifest()
        for entry in m["features"]["slash_commands"]:
            assert entry["command"].startswith("/")
            assert "description" in entry
            assert "url" in entry
            # should_escape must be present (Slack defaults to True which
            # HTML-escapes args — we want the raw text)
            assert "should_escape" in entry


    def test_manifest_never_exceeds_slacks_25_command_ceiling(self):
        """Slack rejects a manifest whose app would hold more than 25 slash
        commands outright ("Too many commands. Each app can have up to 25
        commands associated with it."), so the generator must never emit one."""
        assert _SLACK_MAX_SLASH_COMMANDS == 25
        m = slack_app_manifest()
        assert len(m["features"]["slash_commands"]) <= _SLACK_MAX_SLASH_COMMANDS



# ---------------------------------------------------------------------------
# Config-gated gateway commands
# ---------------------------------------------------------------------------

class TestGatewayConfigGate:
    """Tests for the gateway_config_gate mechanism on CommandDef."""



    def test_config_gate_excluded_from_help_when_off(self, tmp_path, monkeypatch):
        """When the config gate is falsy, the command should not appear in help."""
        # Write a config with the gate off (default)
        config_file = tmp_path / "config.yaml"
        config_file.write_text("display:\n  tool_progress_command: false\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))

        lines = gateway_help_lines()
        joined = "\n".join(lines)
        assert "`/verbose" not in joined


    def test_config_gate_included_in_slack_when_on(self, tmp_path, monkeypatch):
        config_file = tmp_path / "config.yaml"
        config_file.write_text("display:\n  tool_progress_command: true\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))

        mapping = slack_subcommand_map()
        assert "verbose" in mapping


# ---------------------------------------------------------------------------
# Autocomplete (SlashCommandCompleter)
# ---------------------------------------------------------------------------

class TestSlashCommandCompleter:
    # -- basic prefix completion -----------------------------------------


    # -- exact-match trailing space --------------------------------------


    # -- non-slash input returns nothing ---------------------------------


    # -- skill commands via provider ------------------------------------

    def test_skill_commands_are_completed_from_provider(self):
        completer = SlashCommandCompleter(
            skill_commands_provider=lambda: {
                "/gif-search": {"description": "Search for GIFs across providers"},
            }
        )

        completions = _completions(completer, "/gif")

        assert len(completions) == 1
        assert completions[0].text == "gif-search"
        assert completions[0].display_text == "/gif-search"
        assert completions[0].display_meta_text == "⚡ Search for GIFs across providers"


    def test_skill_provider_exception_is_swallowed(self):
        """A broken provider should not crash autocomplete."""
        completer = SlashCommandCompleter(
            skill_commands_provider=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        # Should return builtin matches only, no crash
        completions = _completions(completer, "/he")
        texts = {item.text for item in completions}
        assert "help" in texts


# ── Stacked slash-skill completion ──────────────────────────────────────


def _stacked_completer(**extra_skills):
    skills = {
        "/skill-a": {"description": "Skill A"},
        "/skill-b": {"description": "Skill B"},
        "/skill-c": {"description": "Skill C"},
        **extra_skills,
    }
    return SlashCommandCompleter(skill_commands_provider=lambda: skills)


class TestStackedSkillCompletion:
    """Second+ leading skill tokens keep getting completions (stacked
    slash-skill invocations, Claude Code v2.1.199 port follow-up)."""


    def test_no_completions_for_instruction_text(self):
        assert _completions(_stacked_completer(), "/skill-a do the") == []
        assert _completions(_stacked_completer(), "/skill-a ") == []


    def test_cap_stops_completions(self):
        skills = {f"/stk-{i}": {"description": f"S{i}"} for i in range(8)}
        completer = SlashCommandCompleter(skill_commands_provider=lambda: skills)
        text = " ".join(f"/stk-{i}" for i in range(5)) + " /stk-"
        assert _completions(completer, text) == []


# ── SUBCOMMANDS extraction ──────────────────────────────────────────────




# ── Subcommand tab completion ───────────────────────────────────────────


class TestSubcommandCompletion:


    def test_tools_enable_skips_already_listed(self, monkeypatch):
        """If the user already typed a name, don't suggest it again."""
        monkeypatch.setattr(
            "tools.toolsets._get_platform_tools",
            lambda *_a, **_k: set(),
        )
        monkeypatch.setattr("hermes_cli.config.load_config", dict)
        monkeypatch.setattr(
            "tools.toolsets._get_plugin_toolset_keys",
            lambda: set(),
        )

        completions = _completions(SlashCommandCompleter(), "/tools enable discord ")
        texts = {c.text for c in completions}
        assert "discord" not in texts


    def _fake_gateway(self, monkeypatch, platforms):
        """Patch load_gateway_config with a fake whose connected platforms are
        the keys of `platforms` (name -> home as None or a (chat_id, name) tuple).
        """
        from types import SimpleNamespace

        enums = {name: SimpleNamespace(value=name) for name in platforms}
        homes = {
            name: (None if home is None else SimpleNamespace(chat_id=home[0], name=home[1]))
            for name, home in platforms.items()
        }
        fake = SimpleNamespace(
            get_connected_platforms=lambda: list(enums.values()),
            get_home_channel=lambda p: homes[p.value],
        )
        monkeypatch.setattr("gateway.config.load_gateway_config", lambda: fake)

    def test_handoff_completes_connected_platforms(self, monkeypatch):
        """`/handoff ` offers connected platforms, with or without a home channel."""
        self._fake_gateway(
            monkeypatch,
            {
                "telegram": ("123", "Me"),
                "discord": None,  # no home channel yet -> still listed
            },
        )

        texts = {c.text for c in _completions(SlashCommandCompleter(), "/handoff ")}
        assert texts == {"telegram", "discord"}


# ── Ghost text (SlashCommandAutoSuggest) ────────────────────────────────


def _suggestion(text: str, completer=None) -> str | None:
    """Get ghost text suggestion for given input."""
    suggest = SlashCommandAutoSuggest(completer=completer)
    doc = Document(text=text)

    class FakeBuffer:
        pass

    result = suggest.get_suggestion(FakeBuffer(), doc)
    return result.text if result else None


class TestGhostText:
    def test_command_name_suggestion(self):
        """/he → 'lp'"""
        assert _suggestion("/he") == "lp"


    # -- stacked slash-skill ghost text -----------------------------------


    def test_stacked_skill_ghost_text_skips_used(self):
        completer = SlashCommandCompleter(
            skill_commands_provider=lambda: {
                "/alpha": {"description": "A"},
                "/beta": {"description": "B"},
            }
        )
        assert _suggestion("/alpha /a", completer=completer) is None
        assert _suggestion("/alpha /b", completer=completer) == "eta"


# ---------------------------------------------------------------------------
# Telegram command name sanitization
# ---------------------------------------------------------------------------


class TestSanitizeTelegramName:
    """Tests for _sanitize_telegram_name() — Telegram requires [a-z0-9_] only."""

    def test_hyphens_replaced_with_underscores(self):
        assert _sanitize_telegram_name("my-skill-name") == "my_skill_name"


    def test_consecutive_underscores_collapsed(self):
        assert _sanitize_telegram_name("a---b") == "a_b"
        assert _sanitize_telegram_name("a-+-b") == "a_b"

    def test_leading_trailing_underscores_stripped(self):
        assert _sanitize_telegram_name("-leading") == "leading"
        assert _sanitize_telegram_name("trailing-") == "trailing"
        assert _sanitize_telegram_name("-both-") == "both"

    def test_names_that_would_lose_letters_are_omitted(self):
        """``/中文helper`` is registered under its Unicode slug; advertising ``/helper`` would
        answer "Unknown command", so mixed-script names are left out of the menu (#12351)."""
        assert _sanitize_telegram_name("中文helper") == ""
        assert _sanitize_telegram_name("小说拆条") == ""
        assert _sanitize_telegram_name("plan+review") == "planreview"  # punctuation-only loss keeps the entry


# ---------------------------------------------------------------------------
# Telegram command name clamping (32-char limit)
# ---------------------------------------------------------------------------


class TestClampTelegramNames:
    """Tests for _clamp_command_names() — 32-char enforcement + collision."""


    def test_collision_between_entries_gets_incrementing_digits(self):
        # Two long names that truncate to the same 32-char prefix
        base = "y" * 40
        entries = [(base + "_alpha", "d1"), (base + "_beta", "d2")]
        result = _clamp_command_names(entries, set())
        assert len(result) == 2
        assert result[0][0] == "y" * _CMD_NAME_LIMIT
        assert result[1][0] == "y" * (_CMD_NAME_LIMIT - 1) + "0"


    def test_all_digits_exhausted_drops_entry(self):
        prefix = "w" * _CMD_NAME_LIMIT
        # Reserve the plain truncation + all 10 digit slots
        reserved = {prefix} | {"w" * (_CMD_NAME_LIMIT - 1) + str(d) for d in range(10)}
        long_name = "w" * 50
        result = _clamp_command_names([(long_name, "d")], reserved)
        assert result == []


class TestClampCommandNamesTriples:
    """Tests for _clamp_command_names with 3-tuples (name, desc, cmd_key).

    Skill entries pass through _clamp_command_names as 3-tuples so the
    original cmd_key survives name truncation.  Before the fix in PR #18951,
    the code stripped cmd_key into a side-dict keyed by the *original*
    (name, desc) pair — after truncation the lookup key no longer matched,
    silently losing the cmd_key.
    """

    def test_collision_preserves_cmd_key(self):
        prefix = "x" * _CMD_NAME_LIMIT
        long = "x" * 50
        result = _clamp_command_names(
            [(long, "desc", "/long-skill")], reserved={prefix},
        )
        assert len(result) == 1
        name, _desc, key = result[0]
        assert name == "x" * (_CMD_NAME_LIMIT - 1) + "0"
        assert key == "/long-skill"


class TestGatewaySkillCollector:
    """_collect_gateway_skill_entries: shared plugin+skill collector for Telegram/Discord."""

    def test_long_skill_name_clamped_but_cmd_key_retained(self, tmp_path):
        from unittest.mock import patch
        from hermes_cli.commands_platforms import _collect_gateway_skill_entries

        long_name = "this-is-a-very-long-skill-name-that-exceeds-limit"
        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()
        fake_cmds = {
            f"/{long_name}": {
                "name": long_name,
                "description": "A skill with a long name",
                "skill_md_path": f"{skills_dir.resolve()}/{long_name}/SKILL.md",
            },
        }
        with (
            patch("agent.skill_commands.get_skill_commands", return_value=fake_cmds),
            patch("tools.skills_tool.SKILLS_DIR", skills_dir),
            patch("agent.skill_utils.get_external_skills_dirs", return_value=[]),
        ):
            entries, hidden = _collect_gateway_skill_entries(
                platform="discord", max_slots=100, reserved_names=set(), desc_limit=100,
            )
        assert hidden == 0
        name, _desc, cmd_key, raw_name = entries[0]
        assert len(name) == _CMD_NAME_LIMIT
        assert cmd_key == f"/{long_name}", "cmd_key must survive name clamping"
        assert raw_name == long_name

    def test_cap_trims_skills_only(self, tmp_path):
        from unittest.mock import patch
        from hermes_cli.commands_platforms import _collect_gateway_skill_entries

        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()
        fake_cmds = {
            f"/skill-{i:03d}": {
                "name": f"skill-{i:03d}",
                "description": f"Skill {i}",
                "skill_md_path": f"{skills_dir.resolve()}/skill-{i:03d}/SKILL.md",
            }
            for i in range(20)
        }
        with (
            patch("agent.skill_commands.get_skill_commands", return_value=fake_cmds),
            patch("tools.skills_tool.SKILLS_DIR", skills_dir),
            patch("hermes_cli.plugins.get_plugin_commands", return_value={"plug": {"description": "p"}}),
        ):
            entries, hidden = _collect_gateway_skill_entries(
                platform="discord", max_slots=5, reserved_names=set(), desc_limit=100,
            )
        assert [e[0] for e in entries] == ["plug", "skill-000", "skill-001", "skill-002", "skill-003"]
        assert hidden == 16


class TestTelegramMenuCommands:
    """Integration: telegram_menu_commands enforces the 32-char limit."""


    def test_external_dir_skills_included_in_telegram_menu(self, tmp_path, monkeypatch):
        """External skills (``skills.external_dirs``) must appear in the Telegram menu.

        Regression test for #8110 — external skills were visible to the
        agent and CLI but silently excluded from gateway slash menus
        because ``_collect_gateway_skill_entries`` only accepted skills
        whose path started with ``SKILLS_DIR``.

        Also verifies the trailing-slash boundary: a directory that
        simply shares a prefix with a configured ``external_dirs`` entry
        (``/tmp/my-skills-extra`` vs ``/tmp/my-skills``) must NOT be
        admitted.
        """
        from unittest.mock import patch

        local_dir = tmp_path / "skills"
        local_dir.mkdir()
        external_dir = tmp_path / "my-skills"
        external_dir.mkdir()
        lookalike_dir = tmp_path / "my-skills-extra"
        lookalike_dir.mkdir()

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        (tmp_path / "config.yaml").write_text(
            f"skills:\n  external_dirs:\n    - {external_dir}\n"
        )

        fake_cmds = {
            "/local-one": {
                "name": "local-one",
                "description": "Local",
                "skill_md_path": f"{local_dir}/local-one/SKILL.md",
                "skill_dir": f"{local_dir}/local-one",
            },
            "/morning-briefing": {
                "name": "morning-briefing",
                "description": "External skill",
                "skill_md_path": f"{external_dir}/morning-briefing/SKILL.md",
                "skill_dir": f"{external_dir}/morning-briefing",
            },
            "/lookalike-skill": {
                "name": "lookalike-skill",
                "description": "Lives in a sibling dir that shares a prefix",
                "skill_md_path": f"{lookalike_dir}/lookalike-skill/SKILL.md",
                "skill_dir": f"{lookalike_dir}/lookalike-skill",
            },
        }

        with (
            patch("agent.skill_commands.get_skill_commands", return_value=fake_cmds),
            patch("tools.skills_tool.SKILLS_DIR", local_dir),
            patch(
                "agent.skill_utils.get_external_skills_dirs",
                return_value=[external_dir],
            ),
        ):
            menu, _ = telegram_menu_commands(max_commands=100)

        menu_names = {n for n, _ in menu}
        assert "local_one" in menu_names, "local skill must appear"
        assert "morning_briefing" in menu_names, (
            "external skill from skills.external_dirs must appear (fixes #8110)"
        )
        assert "lookalike_skill" not in menu_names, (
            "prefix-match sibling directories must not be admitted"
        )

    def test_special_chars_in_skill_names_sanitized(self, tmp_path, monkeypatch):
        """Skills with +, /, or other special chars produce valid Telegram names."""
        from unittest.mock import patch
        import re

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))

        fake_skills_dir = str(tmp_path / "skills")
        fake_cmds = {
            "/jellyfin-+-jellystat-24h-summary": {
                "name": "Jellyfin + Jellystat 24h Summary",
                "description": "Test",
                "skill_md_path": f"{fake_skills_dir}/jellyfin/SKILL.md",
                "skill_dir": f"{fake_skills_dir}/jellyfin",
            },
            "/sonarr-v3/v4-api": {
                "name": "Sonarr v3/v4 API",
                "description": "Test",
                "skill_md_path": f"{fake_skills_dir}/sonarr/SKILL.md",
                "skill_dir": f"{fake_skills_dir}/sonarr",
            },
        }
        with (
            patch("agent.skill_commands.get_skill_commands", return_value=fake_cmds),
            patch("tools.skills_tool.SKILLS_DIR", tmp_path / "skills"),
        ):
            (tmp_path / "skills").mkdir(exist_ok=True)
            menu, _ = telegram_menu_commands(max_commands=100)

        # Every name must match Telegram's [a-z0-9_] requirement
        tg_valid = re.compile(r"^[a-z0-9_]+$")
        for name, _ in menu:
            assert tg_valid.match(name), f"Invalid Telegram command name: {name!r}"

    def test_empty_sanitized_names_excluded(self, tmp_path, monkeypatch):
        """Skills whose names sanitize to empty string are silently dropped."""
        from unittest.mock import patch

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))

        fake_skills_dir = str(tmp_path / "skills")
        fake_cmds = {
            "/+++": {
                "name": "+++",
                "description": "All special chars",
                "skill_md_path": f"{fake_skills_dir}/bad/SKILL.md",
                "skill_dir": f"{fake_skills_dir}/bad",
            },
            "/valid-skill": {
                "name": "valid-skill",
                "description": "Normal skill",
                "skill_md_path": f"{fake_skills_dir}/valid/SKILL.md",
                "skill_dir": f"{fake_skills_dir}/valid",
            },
        }
        with (
            patch("agent.skill_commands.get_skill_commands", return_value=fake_cmds),
            patch("tools.skills_tool.SKILLS_DIR", tmp_path / "skills"),
        ):
            (tmp_path / "skills").mkdir(exist_ok=True)
            menu, _ = telegram_menu_commands(max_commands=100)

        menu_names = {n for n, _ in menu}
        # The valid skill should be present, the empty one should not
        assert "valid_skill" in menu_names
        # No empty string in menu names
        assert "" not in menu_names

    def test_configured_priority_promotes_skill_into_last_menu_slot(
        self, tmp_path, monkeypatch
    ):
        """A prioritized dynamic skill must not be trimmed behind alphabetical peers."""
        from unittest.mock import patch

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        local_dir = tmp_path / "skills"
        local_dir.mkdir()
        fake_cmds = {
            "/aaa-skill": {
                "name": "aaa-skill",
                "description": "Alphabetically first",
                "skill_md_path": f"{local_dir}/aaa-skill/SKILL.md",
                "skill_dir": f"{local_dir}/aaa-skill",
            },
            "/gym": {
                "name": "gym",
                "description": "GymPilot",
                "skill_md_path": f"{local_dir}/gym/SKILL.md",
                "skill_dir": f"{local_dir}/gym",
            },
        }
        fake_plugins = {
            "plugin-one": {"description": "Plugin one"},
            "plugin-two": {"description": "Plugin two"},
        }
        fake_core = [
            ("core_one", "Core one"),
            ("core_two", "Core two"),
        ]
        menu_cfg = {"max_commands": 2, "priority_mode": "prepend", "priority": ["gym"]}

        with (
            patch("hermes_cli.commands_platforms.telegram_bot_commands", return_value=fake_core),
            patch("agent.skill_commands.get_skill_commands", return_value=fake_cmds),
            patch("hermes_cli.plugins.get_plugin_commands", return_value=fake_plugins),
            patch("tools.skills_tool.SKILLS_DIR", local_dir),
            patch("hermes_cli.commands_platforms._telegram_command_menu_config", return_value=menu_cfg),
        ):
            menu, hidden = telegram_menu_commands(max_commands=len(fake_core))

        menu_names = [name for name, _description in menu]
        assert len(menu_names) == len(fake_core)
        assert menu_names[0] == "gym"
        assert "aaa_skill" not in menu_names
        assert hidden == 4

    def test_default_core_priority_does_not_promote_same_named_skill(
        self, tmp_path, monkeypatch
    ):
        """Built-in defaults must not elevate a dynamic command across tiers."""
        from unittest.mock import patch

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        local_dir = tmp_path / "skills"
        local_dir.mkdir()
        fake_cmds = {
            "/aaa-skill": {
                "name": "aaa-skill",
                "description": "Alphabetically first skill",
                "skill_md_path": f"{local_dir}/aaa-skill/SKILL.md",
                "skill_dir": f"{local_dir}/aaa-skill",
            },
            "/platforms": {
                "name": "platforms",
                "description": "Dynamic platforms skill",
                "skill_md_path": f"{local_dir}/platforms/SKILL.md",
                "skill_dir": f"{local_dir}/platforms",
            },
        }
        fake_core = [("core_one", "Core one")]
        menu_cfg = {"max_commands": 2, "priority_mode": "prepend", "priority": []}

        with (
            patch("hermes_cli.commands_platforms.telegram_bot_commands", return_value=fake_core),
            patch("agent.skill_commands.get_skill_commands", return_value=fake_cmds),
            patch("tools.skills_tool.SKILLS_DIR", local_dir),
            patch("hermes_cli.commands_platforms._telegram_command_menu_config", return_value=menu_cfg),
        ):
            menu, hidden = telegram_menu_commands(max_commands=2)

        assert menu == fake_core + [("aaa_skill", "Alphabetically first skill")]
        assert hidden == 1

    def test_long_configured_skill_priority_survives_telegram_clamping(
        self, tmp_path, monkeypatch
    ):
        """Priority matches the original skill key after its menu name is clamped."""
        from unittest.mock import patch

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        local_dir = tmp_path / "skills"
        local_dir.mkdir()
        long_name = "x" * 40
        fake_cmds = {
            f"/{long_name}": {
                "name": long_name,
                "description": "Long prioritized skill",
                "skill_md_path": f"{local_dir}/{long_name}/SKILL.md",
                "skill_dir": f"{local_dir}/{long_name}",
            },
        }
        fake_core = [("core_one", "Core one")]
        menu_cfg = {
            "max_commands": 1,
            "priority_mode": "replace",
            "priority": [long_name],
        }

        with (
            patch("hermes_cli.commands_platforms.telegram_bot_commands", return_value=fake_core),
            patch("agent.skill_commands.get_skill_commands", return_value=fake_cmds),
            patch("tools.skills_tool.SKILLS_DIR", local_dir),
            patch("hermes_cli.commands_platforms._telegram_command_menu_config", return_value=menu_cfg),
        ):
            menu, hidden = telegram_menu_commands(max_commands=1)

        assert menu == [("x" * 32, "Long prioritized skill")]
        assert hidden == 1

    def test_long_configured_plugin_priority_survives_telegram_clamping(
        self, tmp_path, monkeypatch
    ):
        """Plugin priority also matches the original name after clamping."""
        from unittest.mock import patch

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        local_dir = tmp_path / "skills"
        local_dir.mkdir()
        long_name = "p" * 40
        fake_plugins = {long_name: {"description": "Long prioritized plugin"}}
        menu_cfg = {
            "max_commands": 1,
            "priority_mode": "replace",
            "priority": [long_name],
        }

        with (
            patch("hermes_cli.plugins.get_plugin_commands", return_value=fake_plugins),
            patch("agent.skill_commands.get_skill_commands", return_value={}),
            patch("tools.skills_tool.SKILLS_DIR", local_dir),
            patch("hermes_cli.commands_platforms._telegram_command_menu_config", return_value=menu_cfg),
        ):
            menu, hidden = telegram_menu_commands(max_commands=1)

        assert menu == [("p" * 32, "Long prioritized plugin")]
        assert hidden > 0

    def test_argument_requiring_plugin_is_excluded_from_telegram_menu(
        self, tmp_path, monkeypatch
    ):
        """Telegram omits plugins that cannot be invoked without a payload."""
        from unittest.mock import patch

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        local_dir = tmp_path / "skills"
        local_dir.mkdir()
        fake_plugins = {
            "no-arg": {"description": "No argument"},
            "needs-arg": {"description": "Needs argument", "args_hint": "<value>"},
        }

        with (
            patch("hermes_cli.plugins.get_plugin_commands", return_value=fake_plugins),
            patch("agent.skill_commands.get_skill_commands", return_value={}),
            patch("tools.skills_tool.SKILLS_DIR", local_dir),
        ):
            menu, _hidden = telegram_menu_commands(max_commands=100)

        menu_names = {name for name, _description in menu}
        assert "no_arg" in menu_names
        assert "needs_arg" not in menu_names

    def test_scalar_configured_priority_is_accepted_as_one_command(self):
        """The config CLI's scalar value form must work for a single priority."""
        from unittest.mock import patch
        from hermes_cli.commands_platforms import _telegram_command_menu_config

        raw_config = {
            "platforms": {
                "telegram": {
                    "extra": {
                        "command_menu": {"priority": "gym", "priority_mode": "prepend"}
                    }
                }
            }
        }

        with patch("hermes_cli.config.read_raw_config", return_value=raw_config):
            menu_cfg = _telegram_command_menu_config()

        assert menu_cfg["priority"] == ["gym"]
        assert menu_cfg["priority_mode"] == "prepend"


# ---------------------------------------------------------------------------
# Discord skill commands grouped by category
# ---------------------------------------------------------------------------


class TestDiscordSkillCommandsByCategory:
    """Tests for discord_skill_commands_by_category() — /skill group registration."""


    def test_no_legacy_25x25_cap(self, tmp_path, monkeypatch):
        """The old nested-layout caps (25 groups × 25 skills/group) are gone.

        The live caller flattens categories into a single autocomplete list,
        which Discord fetches dynamically — the per-command 8KB payload
        concern from the old nested layout (#11321, #10259) no longer applies.
        Guards against accidentally re-introducing the caps, which would
        silently drop skills in the 26th+ alphabetical category (the exact
        failure mode users were hitting with 29 category dirs on real
        installs).
        """
        from unittest.mock import patch

        fake_skills_dir = str(tmp_path / "skills")

        # Build 30 categories (> old _MAX_GROUPS=25) each with 30 skills
        # (> old _MAX_PER_GROUP=25).
        fake_cmds = {}
        for c in range(30):
            cat = f"cat{c:02d}"  # cat00, cat01, ..., cat29 — 30 categories
            for s in range(30):
                name = f"skill-{c:02d}-{s:02d}"
                skill_subdir = tmp_path / "skills" / cat / name
                skill_subdir.mkdir(parents=True, exist_ok=True)
                (skill_subdir / "SKILL.md").write_text("---\nname: x\n---\n", encoding="utf-8")
                fake_cmds[f"/{name}"] = {
                    "name": name,
                    "description": f"Category {cat} skill {s}",
                    "skill_md_path": f"{fake_skills_dir}/{cat}/{name}/SKILL.md",
                }

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        with (
            patch("agent.skill_commands.get_skill_commands", return_value=fake_cmds),
            patch("tools.skills_tool.SKILLS_DIR", tmp_path / "skills"),
        ):
            categories, _uncategorized, hidden = discord_skill_commands_by_category(
                reserved_names=set(),
            )

        # Every category should be present — no 25-group cap
        assert len(categories) == 30, (
            f"expected all 30 categories, got {len(categories)} "
            f"(cap from old nested layout must be removed)"
        )
        # Every skill in every category must be present — no 25-per-group cap
        for cat_name, entries in categories.items():
            assert len(entries) == 30, (
                f"category {cat_name}: expected 30 skills, got {len(entries)} "
                f"(cap from old nested layout must be removed)"
            )
        # Nothing should be reported hidden for the cap reason (the only
        # legitimate hidden reason now is name clamp collisions, which
        # don't happen here since all names are unique).
        assert hidden == 0

    def test_external_dirs_skills_included(self, tmp_path, monkeypatch):
        """Skills in ``skills.external_dirs`` must appear in /skill autocomplete.

        #18741 fixed this for the flat ``discord_skill_commands`` collector
        but left ``discord_skill_commands_by_category`` (the live caller for
        Discord's ``/skill`` command) still filtering by
        ``SKILLS_DIR`` prefix only. Regression guard that both collectors
        now accept external-dir skills.
        """
        from unittest.mock import patch

        local_skills_dir = tmp_path / "local-skills"
        external_dir = tmp_path / "external-skills"

        (local_skills_dir / "creative" / "local-skill").mkdir(parents=True)
        (local_skills_dir / "creative" / "local-skill" / "SKILL.md").write_text("", encoding="utf-8")

        (external_dir / "mlops" / "external-skill").mkdir(parents=True)
        (external_dir / "mlops" / "external-skill" / "SKILL.md").write_text("", encoding="utf-8")

        fake_cmds = {
            "/local-skill": {
                "name": "local-skill",
                "description": "Local",
                "skill_md_path": str(local_skills_dir / "creative" / "local-skill" / "SKILL.md"),
            },
            "/external-skill": {
                "name": "external-skill",
                "description": "External",
                "skill_md_path": str(external_dir / "mlops" / "external-skill" / "SKILL.md"),
            },
        }
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        with (
            patch("agent.skill_commands.get_skill_commands", return_value=fake_cmds),
            patch("tools.skills_tool.SKILLS_DIR", local_skills_dir),
            patch(
                "agent.skill_utils.get_external_skills_dirs",
                return_value=[external_dir],
            ),
        ):
            categories, uncategorized, hidden = discord_skill_commands_by_category(
                reserved_names=set(),
            )

        # Local skill → grouped under "creative"
        assert "creative" in categories
        assert any(n == "local-skill" for n, _d, _k in categories["creative"])
        # External skill → grouped under its own top-level dir "mlops"
        assert "mlops" in categories, (
            "external-dir skills must be included — the old SKILLS_DIR-only "
            "prefix check was broken for by_category (completes #18741)"
        )
        assert any(n == "external-skill" for n, _d, _k in categories["mlops"])
        assert uncategorized == []
        assert hidden == 0


# ---------------------------------------------------------------------------
# Plugin slash command integration
# ---------------------------------------------------------------------------

class TestPluginCommandEnumeration:
    """Plugin commands registered via ctx.register_command() must be surfaced
    by every gateway enumerator (Telegram menu, Slack subcommand map, etc.).
    """

    def _patch_plugin_commands(self, monkeypatch, commands):
        """Monkeypatch hermes_cli.plugins.get_plugin_commands() to a fixed dict."""
        from hermes_cli import plugins as _plugins_mod

        monkeypatch.setattr(
            _plugins_mod, "get_plugin_commands", lambda: dict(commands)
        )


    def test_plugin_command_with_hyphens_sanitized_for_telegram(self, monkeypatch):
        """Plugin names containing hyphens must be underscore-normalized for Telegram."""
        self._patch_plugin_commands(monkeypatch, {
            "my-plugin-cmd": {
                "handler": lambda _a: "ok",
                "description": "desc",
                "args_hint": "",
                "plugin": "p",
            }
        })
        names = {name for name, _desc in telegram_bot_commands()}
        assert "my_plugin_cmd" in names
        assert "my-plugin-cmd" not in names


    def test_plugin_enumerator_handles_missing_plugin_manager(self, monkeypatch):
        """Enumerators must never raise when plugin discovery raises."""
        from hermes_cli import plugins as _plugins_mod

        def _boom():
            raise RuntimeError("plugin system down")

        monkeypatch.setattr(_plugins_mod, "get_plugin_commands", _boom)

        # Both calls should succeed and just return the built-in set.
        tg_names = {name for name, _desc in telegram_bot_commands()}
        slack_names = set(slack_subcommand_map())
        assert "status" in tg_names
        assert "status" in slack_names
