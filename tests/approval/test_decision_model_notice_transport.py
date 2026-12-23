"""The decision gate's notices reach a surface: the notice registry, and each surface's sender.

The registry is the approval registry's sibling, so the tests are the same shape: register, look up,
unregister, and a callback that raises must not disturb the gate. The gateway side is exercised
through the real transport with a stubbed adapter and loop, the CLI side through its line printer
with a stubbed ``cli`` module. Synthetic text and chat ids only; nothing reaches the network.
"""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from approval import context as approval_context
from approval import decision_model, decision_model_notify, gate
from approval import notices
from gateway.config import Platform
from gateway.session import SessionSource

SESSION = "test-decision-model-notice-transport"
CHAT = "chat-1"


@pytest.fixture(autouse=True)
def _quiet_bootstrap(monkeypatch):
    """Answer the interrupted-update probe before the gateway package can load.

    Importing ``gateway.run`` runs ``hermes_bootstrap``'s interrupted-pull recovery, which stats the
    live install's git directory; this sandbox refuses that read, so the probe says "nothing to do".
    """
    import hermes_cli._early_recovery as early_recovery
    monkeypatch.setattr(early_recovery, "restore_interrupted_pull", lambda *_a, **_k: False)


@pytest.fixture(autouse=True)
def _clean_registries():
    gate.clear_session(SESSION)
    notices.unregister_gateway_notice(SESSION)
    yield
    gate.clear_session(SESSION)
    notices.unregister_gateway_notice(SESSION)


# ── the registry ────────────────────────────────────────────────────────────────────────────────


def test_register_lookup_and_unregister():
    callback = MagicMock()
    assert notices._gateway_notice_cb(SESSION) is None

    notices.register_gateway_notice(SESSION, callback)

    assert notices._gateway_notice_cb(SESSION) is callback
    notices.unregister_gateway_notice(SESSION)
    assert notices._gateway_notice_cb(SESSION) is None


def test_clear_session_drops_the_notice_callback():
    notices.register_gateway_notice(SESSION, MagicMock())

    gate.clear_session(SESSION)

    assert notices._gateway_notice_cb(SESSION) is None


def test_the_notice_registry_is_separate_from_the_approval_registry():
    notice, approval = MagicMock(), MagicMock()
    notices.register_gateway_notice(SESSION, notice)
    gate.register_gateway_notify(SESSION, approval)
    try:
        assert notices._gateway_notice_cb(SESSION) is notice
        assert gate._gateway_notify_cb(SESSION) is approval
    finally:
        gate.unregister_gateway_notify(SESSION)


# ── deliver ────────────────────────────────────────────────────────────────────────────────────


def test_deliver_forwards_the_exact_text():
    sent: list[str] = []
    notices.register_gateway_notice(SESSION, sent.append)

    assert decision_model_notify.deliver(SESSION, "line one\nline two") is True
    assert sent == ["line one\nline two"]


def test_deliver_without_a_callback_is_false():
    assert decision_model_notify.deliver(SESSION, "anything") is False


def test_a_raising_callback_is_swallowed():
    def boom(_text):
        raise RuntimeError("the chat is gone")

    notices.register_gateway_notice(SESSION, boom)

    assert decision_model_notify.deliver(SESSION, "anything") is False


def test_the_gate_is_unaffected_by_a_raising_notice_callback(monkeypatch):
    """A model pass still passes when the notice transport is broken."""
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", SESSION)
    monkeypatch.setattr(gate, "save_permanent_allowlist", lambda *_a, **_k: None)
    config = {"mode": "manual", "decision_model": {
        "enabled": True, "enforce": True, "policy": ["Never delete files outside the workspace."],
        "pass_threshold": 0.2, "prompt_threshold": 0.7, "prompt_band": True,
        "auto_pass_classes": ["recursive delete"], "read_prefixes": []}}
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: config)
    monkeypatch.setattr(decision_model, "score_command", lambda *_a, **_k: {
        "gate": 0.05, "rules": {"rule_0": 0.12}, "latency_ms": 1, "model": "stub-model",
        "policy_sha256": decision_model.policy_digest(config["decision_model"]["policy"])})
    token = approval_context.set_current_session_key(SESSION)
    notices.register_gateway_notice(SESSION, lambda _text: (_ for _ in ()).throw(RuntimeError("gone")))
    try:
        result = gate.check_all_command_guards(
            "rm -rf build", "local", approval_callback=MagicMock(return_value="deny"))
    finally:
        approval_context.reset_current_session_key(token)

    assert result["approved"] is True
    assert result["decision_model_approved"] is True


# ── the gateway turn runner's sender ──────────────────────────────────────────────────────────


def _turn(adapter):
    """A turn shaped like the runner's: only the fields the approval transport and a send read."""
    source = SessionSource(platform=Platform.TELEGRAM, user_id="user-1", chat_id=CHAT, chat_type="dm")
    ctx = SimpleNamespace(
        session_key=SESSION, session_id="session-1", source=source,
        _loop_for_step=None, _status_chat_id=CHAT, _status_thread_metadata={},
        _status_adapter_pinned=adapter, _status_adapter_resolver=None,
        _run_still_current=lambda: True,
    )
    return SimpleNamespace(_ctx=ctx, _runner=None, _approval_notify_sync=MagicMock())


def test_the_runner_transport_posts_the_notice_through_the_adapter(monkeypatch):
    from gateway import run as gateway_run
    from gateway.run_turn_runner_approval_transport import approval_transport

    adapter = MagicMock()
    adapter.send = AsyncMock(return_value={"success": True})
    scheduled: list = []
    monkeypatch.setattr(gateway_run, "safe_schedule_threadsafe",
                        lambda coro, loop=None, **_kw: (scheduled.append(coro), coro)[1])

    transport = approval_transport(_turn(adapter))

    assert transport.notice("the decision model passed this") is True
    assert len(scheduled) == 1
    asyncio.run(scheduled[0])

    adapter.send.assert_awaited_once()
    args, kwargs = adapter.send.await_args
    assert args == (CHAT, "the decision model passed this")
    assert "metadata" in kwargs


def test_the_runner_transport_refuses_a_turn_with_no_chat_adapter(monkeypatch):
    """The turn's adapter is resolved per send, so the closure answers for the chat it has now."""
    from gateway import run as gateway_run
    from gateway.run_turn_runner_approval_transport import approval_transport

    scheduled: list = []
    monkeypatch.setattr(gateway_run, "safe_schedule_threadsafe",
                        lambda coro, loop=None, **_kw: (scheduled.append(coro), coro)[1])

    transport = approval_transport(_turn(None))

    assert transport.notice("text") is False
    assert scheduled == []


def test_a_failed_send_is_swallowed(monkeypatch):
    from gateway import run as gateway_run

    adapter = MagicMock()
    adapter.send = AsyncMock(side_effect=RuntimeError("not connected"))
    scheduled: list = []
    monkeypatch.setattr(gateway_run, "safe_schedule_threadsafe",
                        lambda coro, loop=None, **_kw: (scheduled.append(coro), coro)[1])
    from gateway.run_turn_runner_approval_transport import approval_transport

    assert approval_transport(_turn(adapter)).notice("text") is True
    asyncio.run(scheduled[0])  # the send raising is the sender's own problem, never the gate's


def test_a_bot_speaking_chat_is_not_told(monkeypatch):
    """``automatic_notices_allowed``: a message from a known bot gets no notice back."""
    from gateway import run as gateway_run

    adapter = MagicMock()
    adapter.send = AsyncMock()
    turn = _turn(adapter)
    turn._ctx.source = SimpleNamespace(
        platform=Platform.TELEGRAM, chat_id=CHAT, thread_id=None, is_bot=True, profile=None)
    scheduled: list = []
    monkeypatch.setattr(gateway_run, "safe_schedule_threadsafe",
                        lambda coro, loop=None, **_kw: (scheduled.append(coro), coro)[1])
    from gateway.run_turn_runner_approval_transport import approval_transport

    approval_transport(turn).notice("text")
    asyncio.run(scheduled[0])

    adapter.send.assert_not_awaited()


# ── the classic CLI's printer ─────────────────────────────────────────────────────────────────


def _cli_surface():
    """A stand-in CLI session carrying the mixin's own printer, bound to it (it reads no state)."""
    from hermes_cli.cli_modal_mixin import CLIModalMixin

    class Surface:
        _gate_notice = CLIModalMixin._gate_notice

    return Surface()


def test_the_cli_printer_uses_the_prompt_output_function(monkeypatch):
    printed: list[str] = []
    monkeypatch.setitem(sys.modules, "cli", SimpleNamespace(
        _cprint=printed.append, _DIM="\x1b[2m", _RST="\x1b[0m"))

    _cli_surface()._gate_notice("the decision model passed this")

    assert len(printed) == 1
    assert "the decision model passed this" in printed[0]


def test_the_cli_printer_skips_an_empty_notice(monkeypatch):
    printed: list[str] = []
    monkeypatch.setitem(sys.modules, "cli", SimpleNamespace(
        _cprint=printed.append, _DIM="", _RST=""))

    _cli_surface()._gate_notice("   ")

    assert printed == []


def test_the_cli_branch_registers_its_printer_for_the_session(monkeypatch):
    """``_command_guards`` publishes the CLI's printer as the session's notice surface, once."""
    printed: list[str] = []
    monkeypatch.setitem(sys.modules, "cli", SimpleNamespace(
        _cprint=printed.append, _DIM="", _RST=""))

    notices._register_cli_notice(_cli_surface()._gate_notice, SESSION)

    assert decision_model_notify.deliver(SESSION, "the decision model has not answered") is True
    assert printed and "has not answered" in printed[0]


def test_a_callback_that_owns_no_printer_registers_nothing():
    class Surface:
        def approval(self, _data):
            return "deny"

    notices._register_cli_notice(Surface().approval, SESSION)

    assert notices._gateway_notice_cb(SESSION) is None
