"""Behavior-contract tests for Buzz persisted thread participation.

Follow-up to #75826: Buzz 0.3.0 emits in-thread replies with NIP-10 tag
``["e", <root_id>, "", "reply"]`` pointing to the human-authored thread root
rather than the agent's reply event, so ``reply_to_is_own`` is False and
follow-ups are dropped under ``require_mention=True`` (and in-memory
``event_meta`` is lost across restarts).

These tests exercise the real ``BuzzAdapter`` against an isolated ``HERMES_HOME``
with synthetic NIP-10 events shaped like live Buzz relay traffic.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_buzz_module():
    path = REPO_ROOT / "plugins" / "platforms" / "buzz" / "adapter.py"
    spec = importlib.util.spec_from_file_location("plugin_adapter_buzz_participation", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_buzz_mod = _load_buzz_module()
BuzzAdapter = _buzz_mod.BuzzAdapter

CHANNEL = "ccc2bc1a-7a82-5a8f-8c4e-57a070cbe7cd"
DM_CHANNEL = "11111111-2222-3333-4444-555555555555"
SELF_PUBKEY = "9fd5c7ba6d3ef224da78f541e0fcb9c50f72cc63edb19aae76ac6a0474dfa860"
HUMAN_PUBKEY = "b" * 64
OTHER_AGENT_PUBKEY = "d" * 64
UNAUTH_PUBKEY = "e" * 64
ROOT_EVT = "a" * 64
OTHER_ROOT_EVT = "f" * 64


@pytest.fixture(autouse=True)
def _clean_buzz_env(monkeypatch, tmp_path):
    for var in (
        "BUZZ_RELAY_URL", "BUZZ_CHANNELS", "BUZZ_HOME_CHANNEL",
        "BUZZ_POLL_INTERVAL", "BUZZ_CLI_PATH", "BUZZ_CREDENTIALS_FILE",
        "BUZZ_ALLOWED_USERS", "BUZZ_ALLOW_ALL_USERS", "BUZZ_PRIVATE_KEY",
        "BUZZ_REQUIRE_MENTION", "BUZZ_THREAD_REQUIRE_MENTION",
        "BUZZ_REPLY_IN_THREAD", "BUZZ_REPLY_TO_MODE", "BUZZ_TRANSPORT",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(_buzz_mod, "_DEFAULT_CREDENTIALS_DIR", tmp_path / "no-creds")
    yield


class _CapturingCli:
    def __init__(self, event_id: str = "evt-agent-reply"):
        self.calls: list[tuple[list[str], str | None]] = []
        self._event_id = event_id

    async def __call__(self, args, *, input_text=None):
        self.calls.append((list(args), input_text))
        if args[:2] == ["messages", "send"]:
            return 0, json.dumps({"accepted": True, "event_id": self._event_id}), ""
        return 0, "[]", ""


def _make_adapter(extra=None, *, chat_type: str = "group", channel: str = CHANNEL):
    from gateway.config import PlatformConfig

    cfg = PlatformConfig(
        enabled=True,
        extra={"relay_url": "https://test.relay", **(extra or {})},
    )
    adapter = BuzzAdapter(cfg)
    adapter._self_pubkey = SELF_PUBKEY
    adapter._self_npub = _buzz_mod.hex_to_npub(SELF_PUBKEY)
    adapter._display_name = "Chip"
    adapter._private_key = "nsec1test"
    adapter._channel_state[channel] = adapter._new_channel_state(chat_type)
    adapter._dispatched = []

    async def capture(**kwargs):
        adapter._dispatched.append(kwargs)

    adapter._dispatch_message = capture
    adapter._message_handler = AsyncMock()
    adapter._run_cli = _CapturingCli()
    return adapter


def _buzz_event(
    event_id: str,
    *,
    content: str,
    pubkey: str = HUMAN_PUBKEY,
    channel: str = CHANNEL,
    root: str | None = None,
    reply_to: str | None = None,
    p_tags: list[str] | None = None,
    created_at: int = 1000,
) -> dict:
    tags: list[list[str]] = [["h", channel]]
    if root:
        tags.append(["e", root, "", "root"])
    if reply_to:
        tags.append(["e", reply_to, "", "reply"])
    for pk in p_tags or []:
        tags.append(["p", pk])
    return {
        "id": event_id,
        "pubkey": pubkey,
        "content": content,
        "created_at": created_at,
        "kind": 9,
        "tags": tags,
    }


class TestBuzzThreadParticipation:

    @pytest.mark.asyncio
    async def test_buzz_030_root_anchored_followup_dispatches_without_mention(self):
        """Buzz 0.3.0 tags follow-ups with lone ['e', <root>, '', 'reply'] pointing at the human root."""
        adapter = _make_adapter()
        state = adapter._channel_state[CHANNEL]

        # 1. Human opens thread by mentioning the agent.
        opener = _buzz_event(ROOT_EVT, content="@Chip what is 2+2?", p_tags=[SELF_PUBKEY], created_at=100)
        await adapter._handle_event(CHANNEL, state, opener)
        assert [d["message_id"] for d in adapter._dispatched] == [ROOT_EVT]

        # 2. Agent replies in-thread anchored to ROOT_EVT.
        res = await adapter.send(CHANNEL, "It is 4.", reply_to=ROOT_EVT)
        assert res.success is True

        # 3. Human follows up without @Chip; Buzz 0.3.0 emits lone reply tag pointing to ROOT_EVT.
        followup = _buzz_event("followup-1", content="And times 3?", reply_to=ROOT_EVT, created_at=101)
        await adapter._handle_event(CHANNEL, state, followup)

        assert [d["message_id"] for d in adapter._dispatched] == [ROOT_EVT, "followup-1"]
        assert adapter._dispatched[1]["thread_id"] == ROOT_EVT

    @pytest.mark.asyncio
    async def test_participation_persists_across_adapter_restart(self):
        """Fresh adapter instance (empty event_meta) still admits follow-ups via buzz_threads.json."""
        adapter1 = _make_adapter()
        res = await adapter1.send(CHANNEL, "First reply in thread", reply_to=ROOT_EVT)
        assert res.success is True

        # Simulate container restart: brand-new adapter with empty in-memory caches.
        adapter2 = _make_adapter()
        state2 = adapter2._channel_state[CHANNEL]
        assert state2["event_meta"] == {}

        followup = _buzz_event("post-restart-followup", content="still following?", reply_to=ROOT_EVT, created_at=200)
        await adapter2._handle_event(CHANNEL, state2, followup)

        assert [d["message_id"] for d in adapter2._dispatched] == ["post-restart-followup"]
        assert adapter2._dispatched[0]["thread_id"] == ROOT_EVT

    @pytest.mark.asyncio
    async def test_other_member_p_tag_suppresses_thread_followup(self):
        """Pinging another agent inside a participated thread must not wake this agent."""
        adapter = _make_adapter()
        state = adapter._channel_state[CHANNEL]
        assert (await adapter.send(CHANNEL, "Initial answer", reply_to=ROOT_EVT)).success

        # Explicitly p-tags another member without tagging self -> dropped.
        to_other = _buzz_event(
            "to-other-agent",
            content="@OtherAgent can you double check this?",
            reply_to=ROOT_EVT,
            p_tags=[OTHER_AGENT_PUBKEY],
            created_at=105,
        )
        await adapter._handle_event(CHANNEL, state, to_other)
        assert adapter._dispatched == []

        # P-tagging BOTH self and another member -> still dispatches.
        to_both = _buzz_event(
            "to-both-agents",
            content="@Chip and @OtherAgent compare notes",
            reply_to=ROOT_EVT,
            p_tags=[SELF_PUBKEY, OTHER_AGENT_PUBKEY],
            created_at=106,
        )
        await adapter._handle_event(CHANNEL, state, to_both)
        assert [d["message_id"] for d in adapter._dispatched] == ["to-both-agents"]

    @pytest.mark.asyncio
    async def test_unparticipated_thread_and_top_level_stay_gated(self):
        adapter = _make_adapter()
        state = adapter._channel_state[CHANNEL]
        assert (await adapter.send(CHANNEL, "In root A", reply_to=ROOT_EVT)).success

        other_thread = _buzz_event("foreign-followup", content="hello?", reply_to=OTHER_ROOT_EVT, created_at=110)
        top_level = _buzz_event("top-level-chatter", content="anyone here?", created_at=111)
        await adapter._handle_event(CHANNEL, state, other_thread)
        await adapter._handle_event(CHANNEL, state, top_level)
        assert adapter._dispatched == []

    @pytest.mark.asyncio
    async def test_thread_require_mention_opt_out_and_require_mention_precedence(self, monkeypatch):
        """thread_require_mention=true gates participated threads; require_mention=false remains outer gate."""
        adapter = _make_adapter(extra={"thread_require_mention": True})
        state = adapter._channel_state[CHANNEL]
        assert (await adapter.send(CHANNEL, "In thread", reply_to=ROOT_EVT)).success

        # Unmentioned follow-up is dropped when thread_require_mention=true.
        await adapter._handle_event(
            CHANNEL, state, _buzz_event("gated-followup", content="follow up", reply_to=ROOT_EVT, created_at=120)
        )
        assert adapter._dispatched == []

        # Explicit @mention still dispatches.
        await adapter._handle_event(
            CHANNEL, state,
            _buzz_event("explicit-followup", content="@Chip follow up", reply_to=ROOT_EVT, p_tags=[SELF_PUBKEY], created_at=121),
        )
        assert [d["message_id"] for d in adapter._dispatched] == ["explicit-followup"]

        # Env var overrides extra.
        monkeypatch.setenv("BUZZ_THREAD_REQUIRE_MENTION", "true")
        env_adapter = _make_adapter()
        assert env_adapter.thread_require_mention is True

        # require_mention=false keeps free-listening even when thread_require_mention=true.
        free_adapter = _make_adapter(extra={"require_mention": False, "thread_require_mention": True})
        free_state = free_adapter._channel_state[CHANNEL]
        await free_adapter._handle_event(
            CHANNEL, free_state, _buzz_event("free-followup", content="free reply", reply_to=ROOT_EVT, created_at=122)
        )
        assert [d["message_id"] for d in free_adapter._dispatched] == ["free-followup"]

    def test_yaml_bridge_exports_thread_require_mention(self, monkeypatch):
        monkeypatch.delenv("BUZZ_THREAD_REQUIRE_MENTION", raising=False)
        _buzz_mod._apply_yaml_config({}, {"extra": {"thread_require_mention": True}})
        assert os.environ["BUZZ_THREAD_REQUIRE_MENTION"] == "true"

    @pytest.mark.asyncio
    async def test_allowlist_still_blocks_unauthorized_user_in_participated_thread(self):
        adapter = _make_adapter(extra={"allowed_users": [HUMAN_PUBKEY]})
        state = adapter._channel_state[CHANNEL]
        assert (await adapter.send(CHANNEL, "In thread", reply_to=ROOT_EVT)).success

        intruder = _buzz_event("intruder-followup", content="run rm -rf", pubkey=UNAUTH_PUBKEY, reply_to=ROOT_EVT, created_at=130)
        await adapter._handle_event(CHANNEL, state, intruder)
        assert adapter._dispatched == []

    @pytest.mark.asyncio
    async def test_media_reply_marks_thread_while_flat_and_dm_do_not(self, tmp_path):
        img = tmp_path / "chart.png"
        img.write_bytes(b"\x89PNG fake")

        adapter = _make_adapter()
        assert (await adapter.send_image(CHANNEL, str(img), caption="chart", reply_to=ROOT_EVT)).success
        assert ROOT_EVT in adapter._threads

        # Flat mode does not thread, so must not mark OTHER_ROOT_EVT.
        flat_adapter = _make_adapter(extra={"reply_in_thread": False})
        assert (await flat_adapter.send(CHANNEL, "flat reply", reply_to=OTHER_ROOT_EVT)).success
        assert OTHER_ROOT_EVT not in flat_adapter._threads

        # DM sends do not pollute channel thread participation state.
        dm_adapter = _make_adapter(chat_type="dm", channel=DM_CHANNEL)
        assert (await dm_adapter.send(DM_CHANNEL, "dm reply", reply_to="dm-root-evt")).success
        assert "dm-root-evt" not in dm_adapter._threads

    @pytest.mark.asyncio
    async def test_seed_channel_records_prior_own_threaded_replies(self):
        """Cold-start history seeding recovers participation in threads the agent already replied to."""
        adapter = _make_adapter()
        own_reply = _buzz_event(
            "prior-own-reply",
            content="Earlier answer",
            pubkey=SELF_PUBKEY,
            root=ROOT_EVT,
            reply_to=ROOT_EVT,
            created_at=90,
        )

        async def seeded_cli(args, *, input_text=None):
            if args[:2] == ["messages", "get"]:
                return 0, json.dumps([own_reply]), ""
            return 0, "[]", ""

        adapter._run_cli = seeded_cli
        await adapter._seed_channel(CHANNEL, chat_type="group")
        assert ROOT_EVT in adapter._threads

        followup = _buzz_event("after-seed-followup", content="thanks, one more thing", reply_to=ROOT_EVT, created_at=95)
        await adapter._handle_event(CHANNEL, adapter._channel_state[CHANNEL], followup)
        assert [d["message_id"] for d in adapter._dispatched] == ["after-seed-followup"]

    @pytest.mark.asyncio
    async def test_seed_channel_ignores_own_reactions_deletes_and_malformed_kinds(self):
        """Own NIP-25 reactions (kind 7 👀) or NIP-09 deletes (kind 5) carry e-tags but are not thread replies."""
        adapter = _make_adapter()
        housekeeping = [
            {"id": "own-reaction", "pubkey": SELF_PUBKEY, "content": "👀", "created_at": 80, "kind": 7, "tags": [["h", CHANNEL], ["e", ROOT_EVT]]},
            {"id": "own-delete", "pubkey": SELF_PUBKEY, "content": "", "created_at": 81, "kind": 5, "tags": [["h", CHANNEL], ["e", OTHER_ROOT_EVT]]},
            {"id": "bad-kind", "pubkey": SELF_PUBKEY, "content": "x", "created_at": 82, "kind": "not-an-int", "tags": [["h", CHANNEL], ["e", ROOT_EVT]]},
        ]

        async def seeded_cli(args, *, input_text=None):
            return (0, json.dumps(housekeeping), "") if args[:2] == ["messages", "get"] else (0, "[]", "")

        adapter._run_cli = seeded_cli
        await adapter._seed_channel(CHANNEL, chat_type="group")
        assert ROOT_EVT not in adapter._threads
        assert OTHER_ROOT_EVT not in adapter._threads

    @pytest.mark.asyncio
    async def test_direct_reply_to_own_message_preserves_main_behavior_and_malformed_p_tag_ignored(self):
        """Direct reply-to-own keeps main's behavior even with a 3rd-party p-tag; malformed p-tags don't suppress thread follow-ups."""
        adapter = _make_adapter(extra={"thread_require_mention": True})
        state = adapter._channel_state[CHANNEL]
        sent = await adapter.send(CHANNEL, "⚠️ Dangerous command requires approval", reply_to=ROOT_EVT)
        assert sent.success and sent.message_id == "evt-agent-reply"

        # Direct reply to our own message that also p-tags a colleague still dispatches (backward-compatible with main).
        cc_colleague = _buzz_event(
            "reply-to-us-with-cc",
            content="Looks good, go ahead — cc @Alice",
            root=ROOT_EVT,
            reply_to="evt-agent-reply",
            p_tags=[OTHER_AGENT_PUBKEY],
            created_at=140,
        )
        await adapter._handle_event(CHANNEL, state, cc_colleague)
        assert [d["message_id"] for d in adapter._dispatched] == ["reply-to-us-with-cc"]

        # Direct reply to our prompt with /approve dispatches even with thread_require_mention=True.
        approve = _buzz_event(
            "approve-reply",
            content="/approve session",
            root=ROOT_EVT,
            reply_to="evt-agent-reply",
            created_at=141,
        )
        await adapter._handle_event(CHANNEL, state, approve)
        assert [d["message_id"] for d in adapter._dispatched] == ["reply-to-us-with-cc", "approve-reply"]

        # Malformed non-64-hex p-tag on a participated-thread follow-up is ignored rather than suppressing dispatch.
        thread_adapter = _make_adapter()
        thread_state = thread_adapter._channel_state[CHANNEL]
        assert (await thread_adapter.send(CHANNEL, "Joined thread", reply_to=ROOT_EVT)).success
        malformed_p = _buzz_event(
            "malformed-p-followup",
            content="still here?",
            reply_to=ROOT_EVT,
            p_tags=["not-a-64-hex-pubkey"],
            created_at=142,
        )
        await thread_adapter._handle_event(CHANNEL, thread_state, malformed_p)
        assert [d["message_id"] for d in thread_adapter._dispatched] == ["malformed-p-followup"]

    @pytest.mark.asyncio
    async def test_multiplex_secondary_profile_isolates_flag_and_threads_file(self, monkeypatch, tmp_path):
        """Under multiplex scope, os.environ's default-profile flag does not leak and buzz_threads.json stays per-profile."""
        from agent.secret_scope import reset_secret_scope, set_multiplex_active, set_secret_scope
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        default_home = tmp_path / "default-home"
        secondary_home = tmp_path / "secondary-home"
        default_home.mkdir()
        secondary_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(default_home))
        monkeypatch.setenv("BUZZ_THREAD_REQUIRE_MENTION", "true")

        set_multiplex_active(True)
        sec_token = set_secret_scope({})
        home_token = set_hermes_home_override(secondary_home)
        try:
            scoped_adapter = _make_adapter()
            assert scoped_adapter.thread_require_mention is False
            assert (await scoped_adapter.send(CHANNEL, "Scoped reply", reply_to=ROOT_EVT)).success
            assert (secondary_home / "buzz_threads.json").is_file()
            assert not (default_home / "buzz_threads.json").exists()
        finally:
            reset_hermes_home_override(home_token)
            reset_secret_scope(sec_token)
            set_multiplex_active(False)
