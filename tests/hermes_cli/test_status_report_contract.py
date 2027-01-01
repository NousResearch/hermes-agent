"""Contract: the CLI, gateway and TUI /status renderers report the SAME common facts.

Every surface renders through ``hermes_cli.status_report.build_status_fields``; each keeps
its own header, labels (the gateway is i18n) and extras. This test feeds the three real
renderers the same session facts and asserts every common value appears in each output —
a contract between one builder and three renderers, not a snapshot of any layout.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.model_metadata import _ANTHROPIC_FAST_MODE_MODELS
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionEntry, SessionSource
from hermes_cli.cli_session_mixin import CLISessionMixin

SESSION_ID = "status-contract-7f3a"
MODEL = "vendor/distinctive-model-9000"
PROVIDER = "distinctive-provider"
TITLE = "Distinctive status title"
CREATED = datetime(2031, 3, 14, 15, 9)
UPDATED = datetime(2031, 3, 15, 1, 5)
TOKENS = 1_234_567
HOME = "~/.hermes-status-contract"

COMMON_VALUES = (
    SESSION_ID, MODEL, PROVIDER, TITLE,
    CREATED.strftime("%Y-%m-%d %H:%M"), UPDATED.strftime("%Y-%m-%d %H:%M"), f"{TOKENS:,}",
)


def _meta() -> dict:
    return {"title": TITLE, "started_at": CREATED.timestamp(), "updated_at": UPDATED.timestamp()}


def _agent():
    return SimpleNamespace(model=MODEL, provider=PROVIDER, session_total_tokens=TOKENS, reasoning_config=None)


def _render_cli(agent=None, service_tier=None) -> str:
    db = MagicMock()
    db.get_session.return_value = _meta()
    rendered: list[str] = []
    cli = SimpleNamespace(
        _session_db=db, session_id=SESSION_ID, session_start=datetime(2000, 1, 1), agent=agent or _agent(),
        provider=PROVIDER, model=MODEL, _agent_running=True, reasoning_config=None, show_reasoning=None,
        session_key="", _get_status_bar_snapshot=dict, service_tier=service_tier,
        _console_print=lambda text, **_kw: rendered.append(text),
    )
    CLISessionMixin._show_session_status(cli)
    return "\n".join(rendered)


def _render_gateway(agent=None, reasoning=None, service_tier=None) -> str:
    from gateway.run import GatewayRunner

    source = SessionSource(platform=Platform.TELEGRAM, user_id="u1", chat_id="c1", user_name="t", chat_type="dm")
    entry = SessionEntry(session_key="telegram:c1", session_id=SESSION_ID, created_at=CREATED, updated_at=UPDATED,
                         platform=Platform.TELEGRAM, chat_type="dm", total_tokens=0)
    runner = object.__new__(GatewayRunner)
    runner.adapters = {}
    runner._running_agents = {"telegram:c1": agent or _agent()}
    # What a session `/reasoning` and `/fast` store; /status reads them back through the turn's resolvers.
    if reasoning is not None:
        runner._set_session_reasoning_override("telegram:c1", reasoning)
    if service_tier is not None:
        runner._set_session_service_tier_override("telegram:c1", service_tier)
    runner._queue_depth = lambda *_a, **_k: 0
    runner._run_in_executor_with_context = AsyncMock(return_value=False)
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = entry
    runner._session_db = None
    # Token totals come from the SQLite row (never from SessionEntry); model route from the live agent.
    runner._status_session_db_facts = AsyncMock(return_value=(TITLE, {}, TOKENS, {}))
    event = MessageEvent(text="/status", source=source, message_id="m1")
    return asyncio.run(runner._handle_status_command(event))


def _render_tui(agent=None) -> str:
    from tui_gateway import server

    store = SimpleNamespace(sessions=SimpleNamespace(
        get=lambda key: SimpleNamespace(as_session_row=_meta) if key == SESSION_ID else None))

    session = {
        "agent": agent or _agent(), "session_key": SESSION_ID, "history": [], "history_lock": threading.Lock(),
        "history_version": 0, "running": True, "attached_images": [], "image_counter": 0, "cols": 80,
        "slash_worker": None, "show_reasoning": False, "tool_progress_mode": "all",
    }
    server._sessions["status-contract-sid"] = session
    try:
        with patch.object(server, "_get_db", lambda: store), \
                patch.object(server, "_persistence_for", lambda db: contextlib.nullcontext(db)):
            resp = server.handle_request(
                {"id": "1", "method": "session.status", "params": {"session_id": "status-contract-sid"}})
    finally:
        server._sessions.pop("status-contract-sid", None)
    return resp["result"]["output"]


def test_three_status_surfaces_report_the_same_common_fields():
    with patch("hermes_constants.display_hermes_home", return_value=HOME), \
         patch("approval.context._get_approval_mode", side_effect=RuntimeError("n/a")):
        outputs = {"cli": _render_cli(), "gateway": _render_gateway(), "tui": _render_tui()}

    for surface, text in outputs.items():
        for value in COMMON_VALUES:
            assert value in text, f"{surface} /status lost {value!r}:\n{text}"
    # Path is English-only (the gateway catalog has no path line); running flag is per-surface wording.
    assert HOME in outputs["cli"] and HOME in outputs["tui"]
    assert "Agent Running: Yes" in outputs["cli"] and "Agent Running: Yes" in outputs["tui"]
    assert "Yes" in outputs["gateway"]


# A model Anthropic fast mode accepts, on the first-party route (sent) or a local relay (dropped).
FAST_MODEL = min(_ANTHROPIC_FAST_MODE_MODELS)
ANTHROPIC = {"provider": "anthropic", "base_url": "https://api.anthropic.com", "api_mode": "anthropic_messages"}
RELAY = {"provider": "custom", "base_url": "http://127.0.0.1:8080/v1", "api_mode": "chat_completions"}


@pytest.mark.parametrize(("reasoning", "tier", "route", "level", "gateway_level", "mode"), [
    ({"enabled": True, "effort": "high"}, "priority", ANTHROPIC, "high", "high", "fast"),
    (None, None, ANTHROPIC, "default", "default", "normal"),
    ({"enabled": False}, "auto", ANTHROPIC, "off", "none (disabled)", "auto"),
    # The profile asks for fast, but the relay never gets it: /status must not read as Fast being on.
    ({"enabled": True, "effort": "low"}, "priority", RELAY, "low", "low", "fast (not available on this route)"),
    (None, "ultrafast", ANTHROPIC, "default", "default", "ultrafast (not available on this route)"),
])
def test_three_status_surfaces_report_the_same_reasoning_and_fast_mode(reasoning, tier, route, level,
                                                                       gateway_level, mode):
    """Regression for #179885: every /status names the level and /fast tier the next turn runs, right
    after the model; a tier the route does not carry is named as unavailable, never as on."""
    agent = SimpleNamespace(model=FAST_MODEL, session_total_tokens=TOKENS, reasoning_config=reasoning,
                            service_tier=tier, **route)
    with patch("hermes_constants.display_hermes_home", return_value=HOME), \
         patch("approval.context._get_approval_mode", side_effect=RuntimeError("n/a")):
        cli = _render_cli(agent, service_tier=tier).splitlines()
        tui = _render_tui(agent).splitlines()
        gateway = _render_gateway(agent, reasoning, tier).splitlines()

    for surface, lines, label in (("cli", cli, "{}: {}"), ("tui", tui, "{}: {}"), ("gateway", gateway, "**{}:** {}")):
        shown = level if surface != "gateway" else gateway_level
        model_at = next(i for i, line in enumerate(lines) if FAST_MODEL in line)
        assert lines[model_at + 1:model_at + 3] == [label.format("Reasoning", shown), label.format("Fast mode", mode)], (
            f"{surface} /status:\n" + "\n".join(lines))


def test_policy_usage_section_on_every_status_surface(monkeypatch):
    """A provider whose ``account_usage_policy()`` opts into ``show_in_status`` gets the same pooled
    allowance section on CLI, TUI and gateway /status; providers without a policy get none."""
    from datetime import UTC, timedelta

    import providers
    from agent import account_usage
    from providers.base import ProviderProfile

    class Pooled(ProviderProfile):
        def account_usage_policy(self):
            return {"display_mode": "persistent", "show_in_status": True, "summary_label": "Pooled plan"}

        def fetch_account_usage(self, *, base_url=None, api_key=None):
            return account_usage.AccountUsageSnapshot(
                PROVIDER, "test", datetime.now(UTC),
                windows=(account_usage.AccountUsageWindow("Monthly", 25.4, datetime.now(UTC) + timedelta(days=3)),),
                model_shares=(("model-x", 100.0),))

    monkeypatch.setattr(providers, "_REGISTRY", dict(providers._REGISTRY))
    monkeypatch.setattr(providers, "_ALIASES", dict(providers._ALIASES))
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)
    providers.register_provider(Pooled(name=PROVIDER))
    with patch("hermes_constants.display_hermes_home", return_value=HOME), \
         patch("approval.context._get_approval_mode", side_effect=RuntimeError("n/a")):
        for render in (_render_cli, _render_tui, _render_gateway):
            text = render()
            assert "Pooled plan: 25.4% used (74.6% remaining)" in text, text
            assert text.count("model-x: 100.0%") == 1
