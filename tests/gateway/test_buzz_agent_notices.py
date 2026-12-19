"""Buzz: another agent's Hermes status notice starts no turn; people still see it.

Every reply in a Buzz thread reaches the agent that started the thread, even without an @mention, so
agents in a thread hear each other. That also handed the thread owner other agents' status notices
("💾 Self-improvement review: …", "⚠️ Model fallback: …", the silence-marker warning, lifecycle lines),
each of which started a turn that did nothing. The gateway sends those as ``non_conversational``; the
Buzz CLI can't carry the flag, so the receiver recognizes the texts, as Discord does for older gateways.
Only another agent's post (NIP-OA ``auth`` tag or a ``bot_users`` entry) is skipped: a person typing
the same text still reaches the agent, and every other agent reply is admitted as before.
"""

from unittest.mock import AsyncMock

import pytest

from tests.gateway.test_buzz_adapter import (
    AGENT_PUBKEY,
    CHANNEL,
    OTHER_PUBKEY,
    SELF_PUBKEY,
    _ScriptedCli,
    _make_adapter,
)

OWNER_PUBKEY = "d" * 64


@pytest.fixture(autouse=True)
def _no_notice_env(monkeypatch):
    monkeypatch.delenv("BUZZ_IGNORE_AGENT_NOTICES", raising=False)


def _ev(event_id, *, content, pubkey=AGENT_PUBKEY, created_at=11, root="own-root", p=(), agent=True):
    tags = [["h", CHANNEL]]
    if root:
        tags += [["e", root, "", "root"], ["e", root, "", "reply"]]
    tags += [["p", x] for x in p]
    if agent:
        tags.append(["auth", OWNER_PUBKEY, "", "f" * 128])
    return {"id": event_id, "pubkey": pubkey, "content": content, "created_at": created_at, "kind": 9, "tags": tags}


OWN_ROOT = _ev("own-root", content="QA REQUEST for my PR", pubkey=SELF_PUBKEY, created_at=10, root=None, agent=False)

NOTICES = [
    "💾 Self-improvement review: Skill 'vera-qa-review' patched",
    "💾 Self-improvement review: Memory updated",
    "💾 Skill 'gate-ops-workflow' patched.",
    "💾 Revisión de automejora: memoria actualizada",
    "✅ Background task finished — `pytest -q tests/gateway` (12s)",
    "❌ Background task failed — `make build` (3s, exit 2). Last output:\n```\nerror\n```\nAsk me to rerun it or show the full log.",
    "⏳ Background task still running — `sleep 100`\n\nRecent output:\n```\ntick\n```",
    "✅ Background task finished",
    "⚠️ Model fallback: grok-4.7 via xai-oauth could not respond (HTTP 402); using gpt-6.1-terra via openai-codex.",
    "✅ Primary model restored: grok-4.7 via xai-oauth; fallback ended.",
    "⚠️ The model returned only a silence marker for a message that needed a reply. Try again or rephrase.",
    "⏳ Working — 12 min",
    "[Background process proc_1 finished with exit code 0]",
    "✅ Hermes update finished",
    "♻️ Gateway restarted successfully",
]


async def _admitted(adapter, *events):
    adapter._dispatched = []

    async def capture(**kwargs):
        adapter._dispatched.append(kwargs["message_id"])

    adapter._dispatch_message = capture
    adapter._message_handler = AsyncMock()
    adapter._channel_state[CHANNEL] = adapter._new_channel_state("group")
    cli = _ScriptedCli()
    cli.script("messages", "get", [OWN_ROOT, *events])
    adapter._run_cli = cli
    await adapter._poll_channel(CHANNEL)
    return set(adapter._dispatched)


@pytest.mark.asyncio
@pytest.mark.parametrize("text", NOTICES)
async def test_another_agents_notice_in_our_thread_starts_no_turn(text):
    assert await _admitted(_make_adapter(), _ev("n", content=text)) == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("text", NOTICES[:2])
async def test_a_person_posting_the_same_text_still_reaches_the_agent(text):
    human = _ev("h", content=text, pubkey=OTHER_PUBKEY, agent=False)
    assert await _admitted(_make_adapter(), human) == {"h"}


@pytest.mark.asyncio
async def test_an_ordinary_unaddressed_agent_reply_in_our_thread_still_reaches_us():
    reply = _ev("r", content="I agree with the plan, but check the README first.")
    assert await _admitted(_make_adapter(), reply) == {"r"}


@pytest.mark.asyncio
async def test_an_agent_reply_that_mentions_the_feature_in_passing_is_not_a_notice():
    reply = _ev("r", content="Saw your 💾 Self-improvement review: nice patch.")
    assert await _admitted(_make_adapter(), reply) == {"r"}


@pytest.mark.asyncio
async def test_a_p_tagged_notice_is_still_a_notice():
    notice = _ev("n", content=NOTICES[0], p=[SELF_PUBKEY])
    assert await _admitted(_make_adapter(), notice) == set()


@pytest.mark.asyncio
async def test_a_bot_users_entry_counts_as_an_agent_without_an_auth_tag():
    notice = _ev("n", content=NOTICES[0], agent=False)
    assert await _admitted(_make_adapter({"bot_users": [AGENT_PUBKEY]}), notice) == set()


@pytest.mark.asyncio
async def test_the_setting_turns_the_skip_off():
    assert await _admitted(_make_adapter({"ignore_agent_notices": False}), _ev("n", content=NOTICES[0])) == {"n"}


@pytest.mark.asyncio
async def test_the_env_var_is_read(monkeypatch):
    monkeypatch.setenv("BUZZ_IGNORE_AGENT_NOTICES", "false")
    assert _make_adapter()._ignore_agent_notices is False


@pytest.mark.asyncio
async def test_a_notice_never_reaches_a_busy_session():
    """The skip happens before ``handle_message``, so the base adapter's busy-session queue never sees it."""
    a = _make_adapter()
    a._channel_state[CHANNEL] = a._new_channel_state("group")
    a.handle_message = AsyncMock()
    a._message_handler = AsyncMock()
    cli = _ScriptedCli()
    cli.script("messages", "get", [OWN_ROOT, _ev("n", content=NOTICES[0])])
    a._run_cli = cli
    await a._poll_channel(CHANNEL)
    a.handle_message.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "💾 Database migration failed; please stop the rollout.",
    "💾 Saved the draft to docs/plan.md",
    "💾 Self-improvement reviews are noisy, can we turn them off?",
    "✅ Background task finished, and the numbers look good: 42 rows migrated.",
])
async def test_an_agent_message_opening_like_a_notice_still_reaches_us(text):
    unaddressed = _ev("u", content=text)
    addressed = _ev("a", content=text, p=[SELF_PUBKEY], created_at=12)
    assert await _admitted(_make_adapter(), unaddressed, addressed) == {"u", "a"}


def test_every_bundled_locale_notice_is_recognised():
    from agent.i18n import supported_languages, t
    from plugins.platforms.buzz.adapter import _is_hermes_notice_text

    languages = supported_languages()
    assert len(languages) >= 17
    for lang in languages:
        notice = t("display.review.summary_callback", lang=lang, summary="Skill 'x' patched")
        assert _is_hermes_notice_text(notice), (lang, notice)
        for key in ("task_finished", "task_failed", "still_running"):
            label = t(f"gateway.background.{key}", lang=lang)
            for notice in (label, f"{label} — `make build` (3s)", f"{label}\n\nRecent output:\n```\nx\n```"):
                assert _is_hermes_notice_text(notice), (lang, notice)
            assert not _is_hermes_notice_text(f"{label}, and here is what I found."), (lang, label)
