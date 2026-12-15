"""Tapback exec approvals for PhotonAdapter: 👍 approves once, 👎 denies.

The sidecar and the approval gate are stubbed; inbound tapbacks go straight to ``_dispatch_inbound``.
"""
from __future__ import annotations

from typing import Any

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.base import ExecApprovalPrompt
from gateway.platforms.event import MessageEvent
from plugins.platforms.photon import approval as approval_mod
from plugins.platforms.photon.adapter import PhotonAdapter

CHAT = "+15551234567"
SESSION = "agent:main:photon:dm:+15551234567"
THUMBS_UP = "\U0001f44d"
THUMBS_DOWN = "\U0001f44e"

_ALL_ACTIONS = [
    ("Allow Once", "once", "primary"), ("Allow Session", "session", ""),
    ("Always Allow", "always", ""), ("Deny", "deny", "danger"),
]
_DENY_ONLY = [("Deny", "deny", "danger")]


class _Env:
    """Adapter plus everything its stubs recorded."""

    def __init__(self, adapter: PhotonAdapter):
        self.adapter = adapter
        self.sent: list[dict[str, Any]] = []
        self.routed: list[MessageEvent] = []
        self.resolved: list[tuple[Any, ...]] = []
        self.resolve_count = 1
        self.refusal: str | None = None
        self.next_id = 0


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> _Env:
    monkeypatch.setenv("PHOTON_PROJECT_ID", "test-project-id")
    monkeypatch.setenv("PHOTON_PROJECT_SECRET", "test-project-secret")
    adapter = PhotonAdapter(PlatformConfig(enabled=True, token="", extra={}))
    adapter.set_authorization_check(lambda *_a, **_k: True)
    e = _Env(adapter)

    async def fake_call(path: str, body: dict[str, Any]) -> dict[str, Any]:
        e.next_id += 1
        e.sent.append(body)
        return {"ok": True, "messageId": f"prompt-{e.next_id}"}

    async def fake_handle(event: MessageEvent) -> None:
        e.routed.append(event)

    def fake_resolve(session_key, choice, request_id, **kwargs):
        e.resolved.append((session_key, choice, request_id, kwargs.get("actor_id")))
        return e.resolve_count

    monkeypatch.setattr(adapter, "_sidecar_call", fake_call)
    monkeypatch.setattr(adapter, "handle_message", fake_handle)
    monkeypatch.setattr(approval_mod, "approval_refusal", lambda *_a, **_k: e.refusal)
    monkeypatch.setattr("approval.gate.resolve_gateway_approval_card", fake_resolve)
    return e


def _prompt(actions=_ALL_ACTIONS, session_key: str = SESSION, request_id: str = "req-1") -> ExecApprovalPrompt:
    return ExecApprovalPrompt(
        chat_id=CHAT, session_key=session_key, text="Run `rm -rf build`?", actions=list(actions),
        command="rm -rf build", description="dangerous command", smart_denied=False, request_id=request_id)


def _tapback(emoji: str, target_id: str = "prompt-1", sender: str = CHAT, space: str = CHAT) -> dict[str, Any]:
    return {
        "messageId": "evt-1", "space": {"id": space, "type": "dm", "phone": CHAT}, "sender": {"id": sender},
        "content": {"type": "reaction", "emoji": emoji, "targetMessageId": target_id,
                    "targetDirection": "outbound", "targetText": "Run it?"},
        "timestamp": "2026-06-11T10:00:00.000Z",
    }


async def _send_prompt(env: _Env, **kwargs: Any) -> None:
    result = await env.adapter._send_exec_approval_prompt(_prompt(**kwargs))
    assert result.success


def test_photon_supports_exec_approval_buttons() -> None:
    assert PhotonAdapter.supports_exec_approval_buttons() is True


@pytest.mark.asyncio
async def test_prompt_text_has_tapback_and_typed_legend(env: _Env) -> None:
    await _send_prompt(env)

    text = env.sent[0]["text"]
    assert "rm -rf build" in text
    assert "👍" in text and "👎" in text
    assert "/approve session" in text and "/approve always" in text and "/deny" in text


@pytest.mark.asyncio
async def test_deny_only_prompt_does_not_explain_approving(env: _Env) -> None:
    await _send_prompt(env, actions=_DENY_ONLY)

    text = env.sent[0]["text"]
    assert "👎" in text and "/deny" in text
    assert "👍" not in text and "/approve" not in text


@pytest.mark.asyncio
async def test_thumbs_up_approves_once_as_the_tapper(env: _Env) -> None:
    await _send_prompt(env)

    await env.adapter._dispatch_inbound(_tapback(THUMBS_UP))

    assert env.resolved == [(SESSION, "once", "req-1", CHAT)]
    assert env.routed == []


@pytest.mark.asyncio
@pytest.mark.parametrize("emoji", [THUMBS_UP + "️", THUMBS_UP + "\U0001f3fd"])
async def test_thumbs_up_variants_approve(env: _Env, emoji: str) -> None:
    await _send_prompt(env)

    await env.adapter._dispatch_inbound(_tapback(emoji))

    assert [r[1] for r in env.resolved] == ["once"]


@pytest.mark.asyncio
async def test_thumbs_down_denies(env: _Env) -> None:
    await _send_prompt(env)

    await env.adapter._dispatch_inbound(_tapback(THUMBS_DOWN))

    assert env.resolved == [(SESSION, "deny", "req-1", CHAT)]


@pytest.mark.asyncio
async def test_dm_chat_guid_matches_prompt_chat(env: _Env) -> None:
    await _send_prompt(env)

    await env.adapter._dispatch_inbound(_tapback(THUMBS_UP, space=f"any;-;{CHAT}"))

    assert [r[1] for r in env.resolved] == ["once"]


@pytest.mark.asyncio
async def test_tapback_from_another_chat_is_consumed_without_resolving(env: _Env) -> None:
    await _send_prompt(env)

    await env.adapter._dispatch_inbound(_tapback(THUMBS_UP, space="+15550000000"))

    assert env.resolved == [] and env.routed == []


@pytest.mark.asyncio
async def test_other_emoji_is_consumed_without_resolving(env: _Env) -> None:
    await _send_prompt(env)

    await env.adapter._dispatch_inbound(_tapback("❤️"))

    assert env.resolved == [] and env.routed == []


@pytest.mark.asyncio
async def test_tapback_on_other_message_still_routes_to_agent(env: _Env) -> None:
    await _send_prompt(env)
    env.adapter._record_sent_message("ordinary-reply")

    await env.adapter._dispatch_inbound(_tapback(THUMBS_UP, target_id="ordinary-reply"))

    assert env.resolved == []
    assert [e.text for e in env.routed] == [f"reaction:added:{THUMBS_UP}"]


@pytest.mark.asyncio
async def test_expired_prompt_is_not_resolved(env: _Env) -> None:
    await _send_prompt(env)
    env.adapter._approval_prompts["prompt-1"].expires_at = 0.0

    await env.adapter._dispatch_inbound(_tapback(THUMBS_UP))

    assert env.resolved == [] and env.routed == []
    assert "expired" in env.sent[-1]["text"].lower()


@pytest.mark.asyncio
async def test_thumbs_up_on_deny_only_prompt_is_not_resolved(env: _Env) -> None:
    await _send_prompt(env, actions=_DENY_ONLY)

    await env.adapter._dispatch_inbound(_tapback(THUMBS_UP))
    assert env.resolved == []

    await env.adapter._dispatch_inbound(_tapback(THUMBS_DOWN))
    assert [r[1] for r in env.resolved] == ["deny"]


@pytest.mark.asyncio
async def test_unauthorized_sender_is_not_resolved(env: _Env) -> None:
    await _send_prompt(env)
    env.adapter.set_authorization_check(lambda *_a, **_k: False)

    await env.adapter._dispatch_inbound(_tapback(THUMBS_UP, sender="+15559999999"))

    assert env.resolved == [] and env.routed == []


@pytest.mark.asyncio
async def test_approval_refusal_blocks_resolve_and_tells_the_tapper(env: _Env) -> None:
    await _send_prompt(env)
    env.refusal = "Alice"

    await env.adapter._dispatch_inbound(_tapback(THUMBS_UP))

    assert env.resolved == []
    assert "Alice" in env.sent[-1]["text"]
    assert env.adapter._approval_prompts["prompt-1"].resolved is False


@pytest.mark.asyncio
async def test_resolving_nothing_is_treated_as_expired(env: _Env) -> None:
    await _send_prompt(env)
    env.resolve_count = 0

    await env.adapter._dispatch_inbound(_tapback(THUMBS_UP))
    sent_after_first = len(env.sent)
    await env.adapter._dispatch_inbound(_tapback(THUMBS_UP))

    assert len(env.resolved) == 1
    assert "expired" in env.sent[-1]["text"].lower()
    assert len(env.sent) == sent_after_first
    assert env.routed == []


@pytest.mark.asyncio
async def test_settled_prompt_ignores_later_tapbacks(env: _Env) -> None:
    await _send_prompt(env)

    await env.adapter._dispatch_inbound(_tapback(THUMBS_UP))
    await env.adapter._dispatch_inbound(_tapback(THUMBS_DOWN))

    assert [r[1] for r in env.resolved] == ["once"]
    assert env.routed == []


@pytest.mark.asyncio
async def test_new_prompt_replaces_old_one_for_same_session(env: _Env) -> None:
    await _send_prompt(env, request_id="req-1")
    await _send_prompt(env, request_id="req-2")
    env.adapter._record_sent_message("prompt-1")

    await env.adapter._dispatch_inbound(_tapback(THUMBS_UP, target_id="prompt-1"))
    assert env.resolved == []
    assert [e.text for e in env.routed] == [f"reaction:added:{THUMBS_UP}"]

    await env.adapter._dispatch_inbound(_tapback(THUMBS_UP, target_id="prompt-2"))
    assert env.resolved == [(SESSION, "once", "req-2", CHAT)]


@pytest.mark.asyncio
async def test_failed_send_registers_nothing(env: _Env, monkeypatch: pytest.MonkeyPatch) -> None:
    async def boom(path: str, body: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("sidecar down")

    monkeypatch.setattr(env.adapter, "_sidecar_call", boom)

    result = await env.adapter._send_exec_approval_prompt(_prompt())

    assert result.success is False
    assert env.adapter._approval_prompts == {}
