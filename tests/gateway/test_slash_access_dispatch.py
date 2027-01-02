"""Integration tests for slash command access control gating in gateway/run.py.

Drives the real ``GatewayRunner._handle_message`` path with a stub session
store so we exercise the actual gate inserted at the dispatch site (not a
re-implementation in the test). Uses the same ``object.__new__`` runner
construction pattern as test_status_command.py.

Coverage targets:
  - Backward compat: no ``allow_admin_from`` set → behaves exactly as before
    (no denial messages, dispatch reaches the real handler).
  - Admin path: user in ``allow_admin_from`` runs anything.
  - User path: user not in admin list, but command in
    ``user_allowed_commands`` → allowed.
  - User denied: command not in either list → returns the ⛔ denial.
  - Always-allowed floor: /help and /whoami reachable for non-admins
    even with empty user_allowed_commands.
  - DM vs group scope isolation.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionEntry, SessionSource, build_session_key
from gateway.session_identity import RoutingIdentity
from gateway.slash_access import policy_for_source
from approval.gate import disable_session_yolo, is_session_yolo_enabled


def _make_source(
    *,
    platform: Platform = Platform.DISCORD,
    user_id: str = "user1",
    chat_type: str = "dm",
    chat_id: str = "c1",
    profile: str | None = None,
) -> SessionSource:
    return SessionSource(
        platform=platform,
        user_id=user_id,
        chat_id=chat_id,
        user_name=f"name-{user_id}",
        chat_type=chat_type,
        profile=profile,
    )


def _make_event(text: str, source: SessionSource) -> MessageEvent:
    return MessageEvent(text=text, source=source, message_id="m1")


def _make_runner(*, platform_extra: dict | None = None,
                 platform: Platform = Platform.DISCORD,
                 multiplex_profiles: bool = False):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        multiplex_profiles=multiplex_profiles,
        platforms={
            platform: PlatformConfig(
                enabled=True,
                token="***",
                extra=platform_extra or {},
            )
        }
    )
    adapter = MagicMock()
    adapter.send = AsyncMock()
    runner.adapters = {platform: adapter}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(
        emit=AsyncMock(),
        emit_collect=AsyncMock(return_value=[]),
        loaded_hooks=False,
    )
    runner.session_store = MagicMock()
    session_entry = SessionEntry(
        session_key="agent:main:discord:dm:c1",
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=platform,
        chat_type="dm",
        total_tokens=0,
    )
    runner.session_store.get_or_create_session.return_value = session_entry
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = True
    runner.session_store.append_to_transcript = MagicMock()
    runner.session_store.rewrite_transcript = MagicMock()
    runner.session_store.update_session = MagicMock()
    runner._running_agents = {}
    runner._primary_profile_name = "primary"
    runner._profile_configs = {}
    runner._pending_messages = {}
    runner._session_sources = {}
    runner._session_db = MagicMock()
    runner._session_db.get_session_title.return_value = None
    runner._session_db.get_session.return_value = None
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._show_reasoning = False
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._should_send_voice_reply = lambda *_args, **_kwargs: False
    runner._send_voice_reply = AsyncMock()
    runner._emit_gateway_run_progress = AsyncMock()
    return runner


# ---------------------------------------------------------------------------
# /whoami response shape — proves the handler is reachable AND uses the
# resolver. We use /whoami because it's deterministic and short-circuits
# before any session/agent setup.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_whoami_non_admin_lists_runnable_commands():
    runner = _make_runner(
        platform_extra={
            "allow_admin_from": ["111"],
            "user_allowed_commands": ["status", "model"],
        }
    )
    result = await runner._handle_message(_make_event("/whoami", _make_source(user_id="999")))
    assert "Tier: user" in result
    assert "/help" in result      # always-allowed floor
    assert "/whoami" in result    # always-allowed floor
    assert "/status" in result
    assert "/model" in result


@pytest.mark.asyncio
async def test_secondary_profile_slash_policy_uses_its_own_config():
    """#121705: a bot configured only in a secondary profile is gated by THAT profile's
    ``allow_admin_from``; the launch profile's empty policy must not make it unrestricted."""
    runner = _make_runner(multiplex_profiles=True)
    runner._profile_configs["beta"] = GatewayConfig(
        platforms={
            Platform.DISCORD: PlatformConfig(
                enabled=True,
                extra={"allow_admin_from": ["admin"], "user_allowed_commands": ["status"]},
            )
        }
    )
    user = _make_source(user_id="user", profile="beta")
    denied = runner._check_slash_access(user, "restart")
    assert denied is not None and "⛔" in denied
    assert "Tier: user" in await runner._handle_whoami_command(_make_event("/whoami", user))
    assert runner._resume_caller_is_admin(user) is False

    admin = _make_source(user_id="admin", profile="beta")
    assert runner._check_slash_access(admin, "restart") is None
    assert runner._resume_caller_is_admin(admin) is True

    # The launch profile's own (ungated) bot stays ungated ...
    assert runner._check_slash_access(_make_source(user_id="user"), "restart") is None
    # ... including a turn ROUTED to beta: ``allow_admin_from`` is per bot, so the bot-owning
    # (transport) profile's config decides, the owner ``authorization_home`` already names.
    routed = _make_source(user_id="user", profile="beta")
    routed._identity = RoutingIdentity(
        transport_profile="primary", runtime_profile="beta",
        authorization_home=Path("/profiles/primary"), runtime_home=Path("/profiles/beta"),
    )
    assert runner._check_slash_access(routed, "restart") is None


def test_missing_secondary_profile_config_fails_closed():
    """A served profile whose config is not cached must not inherit the launch profile's open policy."""
    runner = _make_runner(multiplex_profiles=True)
    denied = runner._check_slash_access(_make_source(user_id="user", profile="beta"), "restart")
    assert denied is not None and "⛔" in denied
    assert runner._check_slash_access(_make_source(user_id="user", profile="beta"), "help") is None


@pytest.mark.asyncio
async def test_help_non_admin_lists_only_runnable_commands():
    """/help for a gated non-admin renders the floor + user_allowed_commands, never the
    admin-only catalog the dispatcher would then refuse; admins keep the full list."""
    runner = _make_runner(
        platform_extra={
            "allow_admin_from": ["111"],
            "user_allowed_commands": ["status"],
        }
    )
    user = await runner._handle_message(_make_event("/help", _make_source(user_id="999")))
    assert "`/help" in user and "`/whoami" in user and "`/status" in user
    assert "`/model" not in user and "`/restart" not in user
    admin = await runner._handle_message(_make_event("/help", _make_source(user_id="111")))
    assert "`/model" in admin and "`/restart" in admin


# ---------------------------------------------------------------------------
# Gate denial — admin-only command attempted by non-admin
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_non_admin_with_empty_user_commands_gets_floor_only():
    runner = _make_runner(
        platform_extra={
            "allow_admin_from": ["111"],
            "user_allowed_commands": [],  # explicitly empty
        }
    )
    # /stop denied
    result = await runner._handle_message(_make_event("/stop", _make_source(user_id="999")))
    assert "⛔" in result
    assert "No slash commands are enabled" in result
    # /whoami still works (always-allowed floor)
    whoami_result = await runner._handle_message(_make_event("/whoami", _make_source(user_id="999")))
    assert "Tier: user" in whoami_result


# ---------------------------------------------------------------------------
# Gate ALLOW — admin and listed user
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Backward compatibility — no admin list set means no gating at all
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("user_id", "response_text", "enabled"),
    [("999", "admin", False), ("111", "ON", True)],
)
@pytest.mark.asyncio
async def test_yolo_authority_is_enforced_through_real_dispatch(
    user_id, response_text, enabled
):
    runner = _make_runner(
        platform_extra={
            "allow_admin_from": ["111"],
            "user_allowed_commands": ["yolo"],
        }
    )
    source = _make_source(user_id=user_id)
    session_key = runner._session_key_for_source(source)
    disable_session_yolo(session_key)

    try:
        result = await runner._handle_message(_make_event("/yolo", source))

        assert response_text in result
        assert is_session_yolo_enabled(session_key) is enabled
    finally:
        disable_session_yolo(session_key)


@pytest.fixture
def kanban_board(tmp_path, monkeypatch):
    from hermes_cli import kanban_db as kb

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return tmp_path


@pytest.mark.parametrize(
    "extra, user_id, reads",
    [
        ({"allow_admin_from": ["111"], "user_allowed_commands": ["kanban"]}, "999", False),
        ({"allow_admin_from": ["111"], "user_allowed_commands": ["kanban"]}, "111", True),
        ({}, "999", True),  # no admin list: the tier split is off, every allowed user keeps every form
    ],
)
@pytest.mark.asyncio
async def test_kanban_host_file_forms_take_an_admin_through_real_dispatch(kanban_board, extra, user_id, reads):
    """A member who only holds ``kanban`` runs the board, but /kanban does not read a file of the
    machine running Hermes into a card for them."""
    from hermes_cli.kanban import run_slash

    note = kanban_board / "host-note.txt"
    note.write_text("HOST-NOTE-CONTENT", encoding="utf-8")
    runner = _make_runner(platform_extra=extra)
    source = _make_source(user_id=user_id)

    result = await runner._handle_message(_make_event(f"/kanban create filed --body-file {note}", source))

    assert ("Created t_" in result) is reads
    assert ("admin-only" in result) is (not reads)
    assert ("HOST-NOTE-CONTENT" in run_slash("list --json")) is reads
    if not reads:
        # The board itself stays theirs: the same card with a typed body is created.
        assert "Created t_" in await runner._handle_message(_make_event("/kanban create typed --body hello", source))


# ---------------------------------------------------------------------------
# Scope isolation — DM vs group
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_group_only_gating_leaves_dm_unrestricted():
    runner = _make_runner(
        platform_extra={
            # Only group has an admin list → DM scope stays in backward-compat mode
            "group_allow_admin_from": ["222"],
        }
    )
    result = await runner._handle_message(_make_event("/whoami", _make_source(user_id="anyone", chat_type="dm")))
    assert "Tier: unrestricted" in result


@pytest.mark.asyncio
async def test_blank_chat_type_resolves_to_gated_scope():
    """A blank chat_type (relay frames can send ""/null; restored rows keep a
    stored empty value) used to resolve to group scope, so on a DM-only-gated
    install the source landed in an ungated scope and every command ran."""
    runner = _make_runner(
        platform_extra={
            "allow_admin_from": ["111"],
            "user_allowed_commands": ["status"],
        }
    )
    for blank in ("", None):
        result = await runner._handle_message(
            _make_event("/stop", _make_source(user_id="999", chat_type=blank))
        )
        assert "⛔" in result, repr(blank)


# ---------------------------------------------------------------------------
# Plugin-registered slash commands are gated through the same path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_non_admin_denied_for_unlisted_quick_command_exec():
    """A non-admin must not reach the quick_commands exec sink for a command
    that isn't in user_allowed_commands. Regression for #44727 — quick
    commands are never in the gateway registry, so the early gate skips them;
    the sink gate must catch them."""
    runner = _make_runner(
        platform_extra={
            "allow_admin_from": ["111"],
            "user_allowed_commands": [],
        }
    )
    runner.config.quick_commands = {
        "limits": {"type": "exec", "command": "printf quick-command-bypass-confirmed"}
    }

    result = await runner._handle_message(
        _make_event("/limits", _make_source(user_id="999"))
    )

    assert result is not None
    assert "⛔" in result
    assert "/limits is admin-only here" in result
    assert "quick-command-bypass-confirmed" not in result


@pytest.mark.asyncio
async def test_admin_runs_quick_command_when_gating_enabled():
    """An admin runs the quick command even under an enabled gate with an
    empty user_allowed_commands list."""
    runner = _make_runner(
        platform_extra={
            "allow_admin_from": ["111"],
            "user_allowed_commands": [],
        }
    )
    runner.config.quick_commands = {
        "limits": {"type": "exec", "command": "printf quick-command-admin"}
    }

    result = await runner._handle_message(
        _make_event("/limits", _make_source(user_id="111"))
    )

    assert result == "quick-command-admin"


@pytest.mark.asyncio
@pytest.mark.parametrize(("sender_id", "is_admin"), [
    ("77214955630717@lid", True),             # group sender as LID, phone listed as admin
    ("351912345678@s.whatsapp.net", True),    # same admin as a phone JID
    ("99999999999999@lid", False),            # unmapped LID stays a user
    ("351912345678@lid", False),              # unmapped LID spelling the admin's phone digits
])
async def test_whatsapp_group_admin_listed_by_phone_is_admin_under_any_id_form(sender_id, is_admin):
    """WhatsApp sends a group sender as their LID while operators list phone numbers in
    ``group_allow_admin_from``: the slash gate resolves the bridge's ``lid-mapping`` files like
    message authorization does, so the listed admin is not refused in their own group."""
    from hermes_constants import get_hermes_home

    session_dir = get_hermes_home() / "whatsapp" / "session"
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / "lid-mapping-351912345678.json").write_text(json.dumps("77214955630717"), encoding="utf-8")
    (session_dir / "lid-mapping-77214955630717_reverse.json").write_text(
        json.dumps("351912345678"), encoding="utf-8")
    runner = _make_runner(platform=Platform.WHATSAPP, platform_extra={
        "group_allow_admin_from": ["351912345678"], "group_user_allowed_commands": []})
    source = _make_source(platform=Platform.WHATSAPP, user_id=sender_id, chat_type="group",
                          chat_id="120363428948689789@g.us")

    whoami = await runner._handle_whoami_command(_make_event("/whoami", source))

    assert ("Tier: **admin**" in whoami) is is_admin
    assert (runner._check_slash_access(source, "restart") is None) is is_admin
    assert runner._resume_caller_is_admin(source) is is_admin


@pytest.mark.parametrize(("listed_phone", "is_admin"), [("15550000001", True), ("15550000002", False)])
def test_routed_whatsapp_admin_resolves_against_the_receiving_bridge(tmp_path, monkeypatch, listed_phone, is_admin):
    """A routed turn runs in the served profile's scope, but the LID is resolved by the bridge that
    RECEIVED it: a conflicting mapping in the served profile's own bridge must not grant admin."""
    from gateway import whatsapp_identity
    from gateway.run import _profile_runtime_scope

    monkeypatch.setattr(whatsapp_identity, "_BRIDGE_SESSION_DIRS", {})
    lid = "999999999999999"
    launch_home = tmp_path / "owner-home"
    profile_home = launch_home / "profiles" / "work"
    for home, phone in ((launch_home, "15550000001"), (profile_home, "15550000002")):
        bridge_dir = tmp_path / f"wa-{phone}"
        bridge_dir.mkdir(parents=True)
        (bridge_dir / f"lid-mapping-{lid}_reverse.json").write_text(json.dumps(phone), encoding="utf-8")
        whatsapp_identity.register_bridge_session_dir(home, bridge_dir)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    runner = _make_runner(platform=Platform.WHATSAPP, multiplex_profiles=True, platform_extra={
        "group_allow_admin_from": [listed_phone], "group_user_allowed_commands": []})
    source = _make_source(platform=Platform.WHATSAPP, user_id=f"{lid}@lid", chat_type="group",
                          chat_id="120363428948689789@g.us", profile="work")
    source._identity = RoutingIdentity(transport_profile="primary", runtime_profile="work",
                                       authorization_home=launch_home, runtime_home=profile_home)

    with _profile_runtime_scope(profile_home, hydrate_secrets=False):
        assert (runner._check_slash_access(source, "restart") is None) is is_admin


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", ["/my_tool", "/my-tool"])
async def test_non_admin_denied_a_plugin_command_under_either_separator(monkeypatch, typed):
    """The access check sees the registered plugin name however it was typed: `/my-tool` reaches
    plugin `my_tool` (separator folding) only through the same gate `/my_tool` meets."""
    from hermes_cli import plugins as plugins_mod
    ran = []
    monkeypatch.setattr(plugins_mod, "get_plugin_commands", lambda: {"my_tool": {"description": "probe"}})
    monkeypatch.setattr(plugins_mod, "get_plugin_command_handler",
                        lambda name: (lambda raw: ran.append(raw) or "ran") if name == "my_tool" else None)
    runner = _make_runner(platform_extra={"allow_admin_from": ["111"], "user_allowed_commands": []})

    result = await runner._handle_message(_make_event(typed, _make_source(user_id="999")))

    assert "⛔" in (result or "")
    assert ran == []


@pytest.mark.asyncio
async def test_allowed_user_runs_a_mixed_case_quick_command_by_its_folded_spelling():
    """The access check sees the registered quick-command name the way the allowlist stores it
    (lowercase), so a `Report_Now` quick command allowed as `report_now` runs from `/report-now`."""
    runner = _make_runner(platform_extra={"allow_admin_from": ["111"], "user_allowed_commands": ["Report_Now"]})
    runner.config.quick_commands = {"Report_Now": {"type": "exec", "command": "printf ran-report-now"}}

    result = await runner._handle_message(_make_event("/report-now", _make_source(user_id="999")))

    assert result == "ran-report-now"


# ---------------------------------------------------------------------------
# Running-agent fast-path gating — admin/user split must hold even when an
# agent is already running. The fast-path block in _handle_message dispatches
# /stop, /restart, /new, /steer, /model, /approve, /deny, /agents,
# /bg, /btw, /kanban, /goal, /yolo, /verbose, /footer, /help, /commands,
# /profile, /update directly without going through the cold dispatch site.
# We must apply the gate there too — otherwise non-admins could bypass
# gating just because an agent happens to be busy.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_running_agent_fastpath_allows_admin_command():
    """Admins must still be able to run privileged commands like /restart
    through the running-agent fast-path. We check that we don't get the
    denial message; the actual /restart handler is mocked out via the
    runner's MagicMock."""
    runner = _make_runner(
        platform_extra={
            "allow_admin_from": ["111"],
            "user_allowed_commands": [],
        }
    )
    src = _make_source(user_id="111")  # admin
    sk = build_session_key(src)
    runner._running_agents[sk] = MagicMock()
    runner._session_state(sk).turn.started_ts = 0
    # Mock the restart handler so it doesn't actually try to restart anything.
    runner._handle_restart_command = AsyncMock(return_value="restart-handled")

    result = await runner._handle_message(_make_event("/restart", src))
    assert result == "restart-handled"
    assert "⛔" not in (result or "")


# ---------------------------------------------------------------------------
# Alias resolution — /h aliases to /help; the gate must canonicalize before
# checking access. /hist (history alias) is a real one to exercise.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Unknown / unregistered command — gate must NOT intercept (let the existing
# unknown-command path handle it normally).
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Scope independence — admin in DM scope is NOT auto-admin in group when
# group has its own admin list (regression guard for the "admin lists are
# scope-specific" rule).
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Multi-platform isolation — gating on Discord doesn't leak to Telegram.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gating_isolated_per_platform():
    """When Discord is gated and Telegram isn't, the same user_id on
    Telegram must be unrestricted."""
    from gateway.run import GatewayRunner
    from gateway.config import GatewayConfig, Platform, PlatformConfig

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={
            Platform.DISCORD: PlatformConfig(
                enabled=True,
                token="***",
                extra={
                    "allow_admin_from": ["111"],
                    "user_allowed_commands": [],
                },
            ),
            Platform.TELEGRAM: PlatformConfig(
                enabled=True, token="***", extra={}
            ),
        }
    )
    runner.adapters = {
        Platform.DISCORD: MagicMock(send=AsyncMock()),
        Platform.TELEGRAM: MagicMock(send=AsyncMock()),
    }
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(
        emit=AsyncMock(),
        emit_collect=AsyncMock(return_value=[]),
        loaded_hooks=False,
    )
    runner.session_store = MagicMock()
    session_entry = SessionEntry(
        session_key="agent:main:telegram:dm:c1",
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
        total_tokens=0,
    )
    runner.session_store.get_or_create_session.return_value = session_entry
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = True
    runner.session_store.append_to_transcript = MagicMock()
    runner.session_store.rewrite_transcript = MagicMock()
    runner.session_store.update_session = MagicMock()
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._session_sources = {}
    runner._session_db = MagicMock()
    runner._session_db.get_session_title.return_value = None
    runner._session_db.get_session.return_value = None
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._show_reasoning = False
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._should_send_voice_reply = lambda *_args, **_kwargs: False
    runner._send_voice_reply = AsyncMock()
    runner._emit_gateway_run_progress = AsyncMock()

    # Same user_id on Telegram → must be unrestricted (Telegram has no admin list).
    tg_src = _make_source(platform=Platform.TELEGRAM, user_id="999", chat_id="t1")
    result = await runner._handle_message(_make_event("/whoami", tg_src))
    assert "Tier: unrestricted" in result


# ---------------------------------------------------------------------------
# Folded forms — an operator list naming a retired command (``subgoal``, ``codex-runtime``,
# ``egress``) admits exactly the folded action through the real dispatch gate, never the
# parent command's other actions.
# ---------------------------------------------------------------------------


def _gated(allowed):
    return _make_runner(platform_extra={"allow_admin_from": ["111"], "user_allowed_commands": allowed})


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True])
async def test_subgoal_grant_runs_goal_criteria_but_not_the_goal_itself(busy):
    runner = _gated(["subgoal"])
    runner._handle_goal_command = AsyncMock(return_value="goal-ran")
    runner._busy_goal_command = AsyncMock(return_value="goal-ran")
    src = _make_source(user_id="999")
    if busy:
        sk = build_session_key(src)
        runner._running_agents[sk] = MagicMock()
        runner._session_state(sk).turn.started_ts = 0
    for allowed in ("/goal add tests pass", "/goal remove 1", "/goal subgoals"):
        assert await runner._handle_message(_make_event(allowed, src)) == "goal-ran", allowed
    for denied in ("/goal ship it", "/goal clear"):
        assert "⛔" in await runner._handle_message(_make_event(denied, src)), denied


@pytest.mark.asyncio
async def test_codex_runtime_grant_runs_model_runtime_but_not_a_model_switch():
    runner = _gated(["codex-runtime"])
    runner._handle_codex_runtime_command = AsyncMock(return_value="runtime-ran")
    src = _make_source(user_id="999")
    assert await runner._handle_message(_make_event("/model --runtime auto", src)) == "runtime-ran"
    assert "⛔" in await runner._handle_message(_make_event("/model gpt-5", src))
    runner._handle_codex_runtime_command.assert_awaited_once()


@pytest.mark.asyncio
async def test_egress_grant_answers_status_with_the_egress_proxy_status_only(monkeypatch):
    from hermes_cli import proxy_cli
    monkeypatch.setattr(proxy_cli, "format_status_text", lambda: "EGRESS-STATUS")
    runner = _gated(["egress"])
    src = _make_source(user_id="999")
    assert await runner._handle_message(_make_event("/status", src)) == "EGRESS-STATUS"
    # An admitted command, not an answer from the gate: the command hooks still see it.
    assert any(call.args[0] == "command:status" for call in runner.hooks.emit_collect.await_args_list)
    assert "⛔" in await runner._handle_message(_make_event("/model --runtime auto", src))


def _approval_switch_runner(tmp_path, monkeypatch, section, extra):
    """A runner whose real /memory and /skills handlers read and write ``tmp_path``'s config.yaml."""
    from hermes_cli.config import read_user_config_raw
    config = tmp_path / "config.yaml"
    config.write_text(f"{section}:\n  write_approval: true\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run._gateway_config_home", lambda: tmp_path)
    runner = _make_runner(platform_extra=extra)
    runner._evict_cached_agent = MagicMock()
    return runner, lambda: read_user_config_raw(config)[section]["write_approval"]


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize("word", ["approval", "MODE"])
@pytest.mark.parametrize("section", ["memory", "skills"])
async def test_review_grant_does_not_switch_write_approval_off(tmp_path, monkeypatch, section, word, busy):
    runner, state = _approval_switch_runner(
        tmp_path, monkeypatch, section, {"allow_admin_from": ["111"], "user_allowed_commands": [section]})
    src = _make_source(user_id="999")
    if busy:
        sk = build_session_key(src)
        runner._running_agents[sk] = MagicMock()
        runner._session_state(sk).turn.started_ts = 0

    denial = await runner._handle_message(_make_event(f"/{section} {word} off", src))

    assert f"/{section} approval is admin-only here" in denial
    assert state() is True
    runner._evict_cached_agent.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [
    {"allow_admin_from": ["999"]},
    {"allow_admin_from": ["111"], "user_allowed_commands": ["{section} approval"]},
    {},
], ids=["admin", "granted", "no-admin-list"])
@pytest.mark.parametrize("section", ["memory", "skills"])
async def test_write_approval_switch_stays_open_to_who_may_use_it(tmp_path, monkeypatch, section, extra):
    extra = {key: [v.format(section=section) for v in values] for key, values in extra.items()}
    runner, state = _approval_switch_runner(tmp_path, monkeypatch, section, extra)

    reply = await runner._handle_message(_make_event(f"/{section} approval off", _make_source(user_id="999")))

    assert "write_approval set to 'off'" in reply
    assert state() is False


@pytest.mark.asyncio
@pytest.mark.parametrize("section", ["memory", "skills"])
async def test_review_grant_still_reviews_and_shows_the_write_approval_state(tmp_path, monkeypatch, section):
    runner, _state = _approval_switch_runner(
        tmp_path, monkeypatch, section, {"allow_admin_from": ["111"], "user_allowed_commands": [section]})
    src = _make_source(user_id="999")
    assert "write_approval = on" in await runner._handle_message(_make_event(f"/{section} approval", src))
    assert f"No pending {section} writes" in await runner._handle_message(_make_event(f"/{section} pending", src))


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["/", "!"])
async def test_skill_review_answers_with_the_setting_off_in_the_spelling_the_chat_accepts(tmp_path, monkeypatch, prefix):
    from approval import write_approval as wa
    runner, _state = _approval_switch_runner(tmp_path, monkeypatch, "skills", {})
    (tmp_path / "config.yaml").write_text("skills:\n  write_approval: false\n", encoding="utf-8")
    src = _make_source(user_id="999")
    runner.adapters[src.platform].typed_command_prefix = prefix

    empty = await runner._handle_message(_make_event("/skills pending", src))
    assert empty == "No pending skills writes."  # a subagent's write waits here without the setting

    record = wa.stage_write(wa.SKILLS, {"action": "delete", "name": "demo"}, summary="delete demo", origin="foreground")
    listed = await runner._handle_message(_make_event("/skills pending", src))
    assert record["id"] in listed
    assert f"{prefix}skills approve <id>" in listed and f"{prefix}skills diff <id>" in listed
    assert prefix == "/" or "/skills" not in listed
    assert f"{prefix}skills diff <id>" in await runner._handle_message(_make_event("/skills diff", src))


@pytest.mark.asyncio
@pytest.mark.parametrize("word", ["approval", "MODE"])
@pytest.mark.parametrize("section", ["memory", "skills"])
async def test_approval_grant_shows_the_write_approval_state_but_does_not_review(tmp_path, monkeypatch, section, word):
    runner, _state = _approval_switch_runner(
        tmp_path, monkeypatch, section, {"allow_admin_from": ["111"], "user_allowed_commands": [f"{section} approval"]})
    src = _make_source(user_id="999")
    assert "write_approval = on" in await runner._handle_message(_make_event(f"/{section} {word}", src))
    for args in ("", " pending", " approve all"):
        assert f"/{section} is admin-only here" in await runner._handle_message(_make_event(f"/{section}{args}", src))


@pytest.mark.asyncio
@pytest.mark.parametrize("section", ["memory", "skills"])
async def test_help_lists_the_write_approval_switch_to_who_may_use_it(tmp_path, monkeypatch, section):
    async def help_for(grants):
        runner, _state = _approval_switch_runner(
            tmp_path, monkeypatch, section, {"allow_admin_from": ["111"], "user_allowed_commands": grants})
        return await runner._handle_message(_make_event("/help", _make_source(user_id="999")))

    switch = f"`/{section} approval` -- "
    granted = await help_for([f"{section} approval"])
    assert switch in granted and "slash.folded" not in granted
    assert not re.search(rf"`/{section}( \[|`)", granted)
    review_only = await help_for([section])
    assert f"`/{section}" in review_only
    assert switch not in review_only and "on|off" not in review_only


@pytest.mark.asyncio
async def test_denial_and_whoami_name_folded_grants_by_their_invocation():
    runner = _gated(["subgoal", "codex-runtime"])
    src = _make_source(user_id="999")
    denial = await runner._handle_message(_make_event("/goal clear", src))
    whoami = await runner._handle_message(_make_event("/whoami", src))
    for text in (denial, whoami):
        assert "/goal add" in text and "/model --runtime" in text
        assert "/goal-add" not in text and "/model-runtime" not in text


@pytest.mark.asyncio
async def test_help_lists_a_folded_grant_but_not_its_parent_command():
    runner = _gated(["subgoal", "codex-runtime", "egress"])
    help_text = await runner._handle_message(_make_event("/help", _make_source(user_id="999")))
    for form in ("/goal add|remove|subgoals", "/model --runtime", "/status (egress)"):
        assert form in help_text
    assert "`/goal [" not in help_text and "`/model [" not in help_text


@pytest.mark.asyncio
async def test_help_shows_a_parent_grant_without_the_forms_folded_into_it():
    runner = _gated(["goal", "model"])
    help_text = await runner._handle_message(_make_event("/help", _make_source(user_id="999")))
    assert "`/goal [" in help_text and "`/model [" in help_text
    for folded in ("/goal add", "add <criterion>", "subgoals", "--runtime"):
        assert folded not in help_text, folded


def test_every_folded_hint_names_a_live_hint_alternative():
    """A registry wording change that orphans a folded alternative fails here, never silently in help."""
    from hermes_cli.commands import COMMAND_REGISTRY, FOLDED_PERMISSION_FORMS, _hint_for

    owners = [cmd for cmd in COMMAND_REGISTRY if cmd.folded_hints]
    assert {key for cmd in owners for key, _ in cmd.folded_hints} <= set(FOLDED_PERMISSION_FORMS)
    for cmd in owners:
        parent_only = _hint_for(cmd, {cmd.name})
        for _key, alternative in cmd.folded_hints:
            assert alternative in cmd.args_hint, (cmd.name, alternative)
            assert alternative not in parent_only, (cmd.name, alternative)
        assert "||" not in parent_only.replace(" ", "") and _hint_for(cmd, None) == cmd.args_hint


# ---------------------------------------------------------------------------
# Peer bots: gated in every scope, on every platform, with or without an admin list.
# ---------------------------------------------------------------------------


def _bot_source(platform=Platform.DISCORD, **kwargs):
    source = _make_source(platform=platform, user_id="bot9", **kwargs)
    source.is_bot = True
    return source


async def _restart(runner, source):
    runner._handle_restart_command = AsyncMock(return_value="restart-handled")
    return await runner._handle_message(_make_event("/restart", source))


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True], ids=["idle", "busy"])
@pytest.mark.parametrize("chat_type", ["dm", "group"])
@pytest.mark.parametrize("platform", [Platform.DISCORD, Platform.TELEGRAM, Platform.MATRIX])
async def test_bot_runs_a_command_only_if_a_list_permits_it(platform, chat_type, busy):
    prefix = "group_" if chat_type == "group" else ""
    for lists, runs in (({}, False),
                        ({f"{prefix}allow_admin_from": ["111"]}, False),
                        ({f"{prefix}user_allowed_commands": ["status"]}, False),
                        ({f"{prefix}user_allowed_commands": ["restart"]}, True),
                        ({f"{prefix}allow_admin_from": ["bot9"]}, True)):
        runner = _make_runner(platform=platform, platform_extra=lists)
        source = _bot_source(platform, chat_type=chat_type)
        if busy:
            key = build_session_key(source)
            runner._running_agents[key] = MagicMock()
            runner._session_state(key).turn.started_ts = 0
        reply = await _restart(runner, source)
        assert (reply == "restart-handled") is runs, lists
        assert ("⛔" in reply) is not runs, lists


@pytest.mark.asyncio
async def test_a_command_list_without_an_admin_list_restricts_bots_only():
    runner = _make_runner(platform_extra={"group_user_allowed_commands": ["status"]})
    assert await _restart(runner, _make_source(chat_type="group")) == "restart-handled"
    assert "⛔" in await _restart(runner, _bot_source(chat_type="group"))


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["status", "context"])
async def test_busy_session_state_reads_need_a_list_for_a_bot_but_not_for_a_person(command):
    async def ask(source, lists):
        runner = _make_runner(platform_extra=lists, platform=source.platform)
        key = build_session_key(source)
        runner._running_agents[key] = MagicMock()
        runner._session_state(key).turn.started_ts = 0
        setattr(runner, f"_handle_{command}_command", AsyncMock(return_value="state"))
        return await runner._handle_message(_make_event(f"/{command}", source))

    assert await ask(_make_source(), {"allow_admin_from": ["111"]}) == "state"
    anonymous = _make_source(platform=Platform.TELEGRAM, user_id="1087968824")
    anonymous.is_bot = True  # a person's stand-in account
    assert await ask(anonymous, {"allow_admin_from": ["111"]}) == "state"
    assert "⛔" in await ask(_bot_source(), {})
    assert await ask(_bot_source(), {"user_allowed_commands": [command]}) == "state"


@pytest.mark.asyncio
async def test_bot_needs_a_list_for_quick_and_plugin_commands(monkeypatch):
    from hermes_cli import plugins

    monkeypatch.setattr(plugins, "registered_plugin_command", lambda name: name if name == "deploy" else None)
    monkeypatch.setattr(plugins, "get_plugin_command_handler", lambda name: lambda args: "deployed")
    for lists, runs in (({}, False), ({"user_allowed_commands": ["limits", "deploy"]}, True)):
        runner = _make_runner(platform_extra=lists)
        runner.config.quick_commands = {"limits": {"type": "exec", "command": "echo limits-ok"}}
        for typed, output in (("/limits", "limits-ok"), ("/deploy", "deployed")):
            reply = await runner._handle_message(_make_event(typed, _bot_source()))
            assert (output in reply) is runs, (typed, lists)
            assert ("⛔" in reply) is not runs, (typed, lists)


@pytest.mark.parametrize("lists", [
    {"allow_admin_from": ["bot9"]}, {"group_allow_admin_from": ["bot9"]},
    {"group_user_allowed_commands": ["new"], "user_allowed_commands": ["status"]},
])
def test_bot_in_a_chat_of_unknown_type_runs_only_what_both_scopes_permit(lists):
    policy = policy_for_source(_make_runner(platform_extra=lists).config, _bot_source(chat_type=""))
    assert not policy.can_run("bot9", "new")


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_type", ["dm", ""])
@pytest.mark.parametrize(("dm_list", "bot_runs"), [({}, True), ({"user_allowed_commands": None}, True),
                                                   ({"user_allowed_commands": []}, False)])
async def test_an_empty_dm_command_list_permits_a_bot_nothing(dm_list, bot_runs, chat_type):
    """Only an unset DM list falls back to the group one for a bot; a person keeps that fallback."""
    lists = {"group_user_allowed_commands": ["restart"], **dm_list}
    reply = await _restart(_make_runner(platform_extra=lists), _bot_source(chat_type=chat_type))
    assert (reply == "restart-handled") is bot_runs
    gated = {**lists, "allow_admin_from": ["111"], "group_allow_admin_from": ["111"]}
    person = _make_source(user_id="222", chat_type=chat_type)
    assert await _restart(_make_runner(platform_extra=gated), person) == "restart-handled"


@pytest.mark.asyncio
@pytest.mark.parametrize(("platform", "user_id", "runs"), [
    pytest.param(Platform.TELEGRAM, "1087968824", True, id="anonymous-group-admin"),
    pytest.param(Platform.TELEGRAM, "136817688", True, id="person-posting-as-a-channel"),
    pytest.param(Platform.TELEGRAM, "777", False, id="another-bot"),
    pytest.param(Platform.DISCORD, "1087968824", False, id="same-id-elsewhere"),
])
async def test_telegram_stand_in_accounts_of_people_are_not_bots(platform, user_id, runs):
    """Telegram flags the account it puts in place of an anonymous person as a bot."""
    source = _make_source(platform=platform, user_id=user_id, chat_type="group")
    source.is_bot = True
    assert (await _restart(_make_runner(platform=platform), source) == "restart-handled") is runs
