"""Contract tests for off-thread, cached memory-egress redaction (#175168)."""
from __future__ import annotations

from collections import OrderedDict, namedtuple
import json
import os
import threading
import time

import pytest

import agent.memory_manager as mm
import agent.redact as redact_mod
from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from agent.redact import REDACTION_UNAVAILABLE
from agent.redact_secret_sources import publish_secret_source_values
from agent.redact_vault_values import clear_vault_redaction_values, register_vault_redaction_value

_SECRET = "sk-proj-abc123def456ghi789jkl012"
_OPAQUE = "Ab8RN6Jx2kq9Zs0VwT4yLm3PbQe7HcUfGdA1nX5oIr"


class _Recorder(MemoryProvider):
    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.synced: list[tuple[str, str, str, list | None, dict | None]] = []
        self.prefetched: list[str] = []
        self.ended: list[list] = []

    @property
    def name(self) -> str:
        return "recorder"

    def initialize(self, session_id: str = "", **kw) -> None:
        pass

    def is_available(self) -> bool:
        return True

    def system_prompt_block(self) -> str:
        return ""

    def get_tool_schemas(self) -> list[dict]:
        return []

    def sync_turn(
        self, user_content: str, assistant_content: str, *,
        session_id: str = "", messages=None, turn_author=None, **kw,
    ) -> None:
        self.events.append(("sync", session_id))
        self.synced.append((user_content, assistant_content, session_id, messages, turn_author))

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        self.events.append(("prefetch", session_id))
        self.prefetched.append(query)

    def on_session_end(self, messages: list[dict]) -> None:
        self.events.append(("end", len(messages)))
        self.ended.append(messages)

    def on_session_switch(self, new_session_id: str, **kw) -> None:
        self.events.append(("switch", new_session_id))


def _make_manager() -> tuple[MemoryManager, _Recorder]:
    mgr, rec = MemoryManager(), _Recorder()
    mgr.add_provider(rec)
    return mgr, rec


def test_sync_all_returns_while_redaction_is_blocked_and_delivers_scrubbed_turn(monkeypatch):
    """sync_all must return immediately instead of running _redact_for_provider on the turn thread."""
    entered = threading.Event()
    release = threading.Event()
    real_scrub = mm._scrub

    def blocked_scrub(text: str, *, urls: bool = True) -> str:
        entered.set()
        release.wait(timeout=2.0)
        return real_scrub(text, urls=urls)

    monkeypatch.setattr(mm, "_scrub", blocked_scrub)
    mgr, rec = _make_manager()
    try:
        messages = [{"role": "tool", "content": f"export OPENAI_API_KEY={_SECRET}"}]
        mgr.sync_all("hi", f"reply {_SECRET}", session_id="s1", messages=messages)
        # On main, sync_all blocks inside blocked_scrub until the 0.5s wait expires, so release is not yet set
        # and entered was already set on the caller thread; off-thread returns before release is set.
        returned_before_release = not release.is_set() and entered.wait(timeout=1.0)
        assert returned_before_release is True
        # Confirm worker is actually waiting on release (not already finished on caller thread)
        assert rec.synced == []
        release.set()
        assert mgr.flush_pending(timeout=5.0) is True
        assert len(rec.synced) == 1
        assert _SECRET not in repr(rec.synced)
        assert _SECRET in messages[0]["content"]
    finally:
        release.set()
        mgr.shutdown_all()


def test_queue_prefetch_all_returns_while_redaction_is_blocked_and_delivers_scrubbed_query(monkeypatch):
    """queue_prefetch_all also redacts off the turn thread."""
    entered = threading.Event()
    release = threading.Event()
    real_scrub = mm._scrub

    def blocked_scrub(text: str, *, urls: bool = True) -> str:
        entered.set()
        release.wait(timeout=2.0)
        return real_scrub(text, urls=urls)

    monkeypatch.setattr(mm, "_scrub", blocked_scrub)
    mgr, rec = _make_manager()
    try:
        mgr.queue_prefetch_all(f"recall {_SECRET}", session_id="s1")
        assert entered.wait(timeout=1.0)
        assert rec.prefetched == []
        release.set()
        assert mgr.flush_pending(timeout=5.0) is True
        assert len(rec.prefetched) == 1
        assert _SECRET not in rec.prefetched[0]
    finally:
        release.set()
        mgr.shutdown_all()


def test_post_sync_nested_mutations_to_messages_and_turn_author_do_not_leak(monkeypatch):
    """Mutating messages (top-level and nested containers) or turn_author right after sync_all
    must never change what the background worker redacts and delivers."""
    entered = threading.Event()
    release = threading.Event()
    real_scrub = mm._scrub

    def gated_scrub(text: str, *, urls: bool = True) -> str:
        entered.set()
        release.wait(timeout=2.0)
        return real_scrub(text, urls=urls)

    monkeypatch.setattr(mm, "_scrub", gated_scrub)
    mgr, rec = _make_manager()
    try:
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "original prompt"}]},
            {
                "role": "assistant",
                "content": "running tool",
                "tool_calls": [{"function": {"name": "terminal", "arguments": '{"cmd": "orig"}'}}],
            },
        ]
        author = {"id": "u1", "name": "OriginalAuthor", "is_bot": False}
        mgr.sync_all("hi", "ok", session_id="s1", messages=messages, turn_author=author)
        assert entered.wait(timeout=1.0)

        # Mutate every container level in place while worker is blocked
        messages[0]["content"][0]["text"] = "MUTATED_PART"
        messages[1]["tool_calls"][0]["function"]["arguments"] = '{"cmd": "MUTATED_ARG"}'
        messages.append({"role": "user", "content": "MUTATED_APPEND"})
        author["name"] = "MUTATED_AUTHOR"

        release.set()
        assert mgr.flush_pending(timeout=5.0) is True
        assert len(rec.synced) == 1
        _, _, _, synced_msgs, synced_author = rec.synced[0]
        assert synced_msgs is not None and len(synced_msgs) == 2
        assert synced_msgs[0]["content"][0]["text"] == "original prompt"
        assert synced_msgs[1]["tool_calls"][0]["function"]["arguments"] == '{"cmd": "orig"}'
        assert synced_author == {"id": "u1", "name": "OriginalAuthor", "is_bot": False}
    finally:
        release.set()
        mgr.shutdown_all()


def test_commit_session_boundary_async_isolates_nested_message_dict_mutations(monkeypatch):
    """commit_session_boundary_async snapshots nested message dicts so post-call mutation cannot race on_session_end."""
    entered = threading.Event()
    release = threading.Event()
    real_scrub = mm._scrub

    def gated_scrub(text: str, *, urls: bool = True) -> str:
        entered.set()
        release.wait(timeout=2.0)
        return real_scrub(text, urls=urls)

    monkeypatch.setattr(mm, "_scrub", gated_scrub)
    mgr, rec = _make_manager()
    try:
        messages = [{"role": "user", "content": [{"type": "text", "text": "old session text"}]}]
        mgr.commit_session_boundary_async(messages, new_session_id="s2", parent_session_id="s1")
        assert entered.wait(timeout=1.0)
        messages[0]["content"][0]["text"] = "MUTATED_AFTER_BOUNDARY"
        release.set()
        assert mgr.flush_pending(timeout=5.0) is True
        assert len(rec.ended) == 1
        assert rec.ended[0][0]["content"][0]["text"] == "old session text"
    finally:
        release.set()
        mgr.shutdown_all()


def test_warm_followup_reuses_pass1_and_pass2_caches_and_preserves_bidirectional_learned_masking(monkeypatch):
    """Warm follow-ups skip re-scrubbing unchanged clean AND changed rows, while preserving
    cross-message learned-token masking in both directions."""
    scrub_calls: list[str] = []
    real_scrub = mm._scrub

    def counting_scrub(text: str, *, urls: bool = True) -> str:
        scrub_calls.append(text)
        return real_scrub(text, urls=urls)

    monkeypatch.setattr(mm, "_scrub", counting_scrub)
    mgr, rec = _make_manager()
    try:
        opaque2 = "Zx9QP4Mv7kr2Wt6YnB8cHj1DfSg5LaEuCeK3pV0mTw"
        tool_with_secret = json.dumps({"output": json.dumps({"api_key": _OPAQUE, "ok": True})})
        messages = [
            {"role": "user", "content": "check config"},
            {"role": "tool", "content": tool_with_secret},
            {"role": "assistant", "content": f"earlier bare mention of {opaque2}"},
        ]

        # Turn 1 (cold): learns _OPAQUE from tool_with_secret and masks bare echo in assistant reply
        mgr.sync_all("turn1", f"key is {_OPAQUE}", session_id="s1", messages=messages)
        assert mgr.flush_pending(timeout=5.0) is True
        assert _OPAQUE not in repr(rec.synced[0])
        assert opaque2 in repr(rec.synced[0])  # opaque2 is not yet known to be a secret

        # Turn 2 (warm, same learned set): only brand-new strings call _scrub; old clean & changed rows are cached
        scrub_calls.clear()
        messages.append({"role": "user", "content": "thanks"})
        messages.append({"role": "assistant", "content": f"confirming {_OPAQUE}"})
        mgr.sync_all("thanks", f"confirming {_OPAQUE}", session_id="s1", messages=messages)
        assert mgr.flush_pending(timeout=5.0) is True
        assert tool_with_secret not in scrub_calls
        assert "check config" not in scrub_calls
        assert set(scrub_calls) == {"thanks", f"confirming {_OPAQUE}"}
        assert _OPAQUE not in repr(rec.synced[1])

        # Turn 3 introduces a brand-new secret opaque2 -> Pass 2 recomputes and masks the earlier Turn-1 bare mention too
        tool_with_secret2 = json.dumps({"output": json.dumps({"api_key": opaque2})})
        messages.append({"role": "tool", "content": tool_with_secret2})
        mgr.sync_all("turn3", "done", session_id="s1", messages=messages)
        assert mgr.flush_pending(timeout=5.0) is True
        assert _OPAQUE not in repr(rec.synced[2])
        assert opaque2 not in repr(rec.synced[2])
    finally:
        mgr.shutdown_all()


def test_cache_invalidates_on_plugin_pattern_vault_and_secret_source_updates(tmp_path, monkeypatch):
    """Dynamic additions to plugin patterns, vault values, or secret sources invalidate the sync cache."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    mgr, rec = _make_manager()
    plugin_tok = "acmetok_9876543210abcdef12345678"
    vault_pw = "VaultPassDynamicInvalidation99"
    source_pw = "SecretSourceDynamicInvalidation88"
    messages = [{"role": "tool", "content": f"p={plugin_tok} v={vault_pw} s={source_pw}"}]
    try:
        # Turn 1: none of the three are registered yet -> cached as clean
        mgr.sync_all("t1", "ok", session_id="s1", messages=messages)
        assert mgr.flush_pending(timeout=5.0) is True
        assert plugin_tok in repr(rec.synced[0])
        assert vault_pw in repr(rec.synced[0])
        assert source_pw in repr(rec.synced[0])

        # 1. Plugin pattern registered -> Turn 2 invalidates and masks plugin_tok
        redact_mod.register_redaction_patterns([r"acmetok_[A-Za-z0-9]{16,}"], source="test-async-cache")
        mgr.sync_all("t2", f"bare {plugin_tok}", session_id="s1", messages=messages)
        assert mgr.flush_pending(timeout=5.0) is True
        assert plugin_tok not in repr(rec.synced[1])

        # 2. Vault value registered -> Turn 3 invalidates and masks vault_pw
        register_vault_redaction_value(vault_pw)
        mgr.sync_all("t3", f"bare {vault_pw}", session_id="s1", messages=messages)
        assert mgr.flush_pending(timeout=5.0) is True
        assert vault_pw not in repr(rec.synced[2])

        # 3. Secret-source value published -> Turn 4 invalidates and masks source_pw
        publish_secret_source_values(home, {"DB_PASSWORD": source_pw}, origin="test-async-cache")
        mgr.sync_all("t4", f"bare {source_pw}", session_id="s1", messages=messages)
        assert mgr.flush_pending(timeout=5.0) is True
        assert source_pw not in repr(rec.synced[3])
    finally:
        redact_mod._reset_plugin_redaction_patterns()
        clear_vault_redaction_values()
        publish_secret_source_values(home, {}, origin="test-async-cache")
        mgr.shutdown_all()


def test_vault_and_secret_source_cleared_before_worker_runs_are_still_masked(tmp_path, monkeypatch):
    """Exact secrets active when sync_all/queue_prefetch_all/commit_session_boundary_async were
    called stay masked in full even if they contain a credential-shaped piece (which _scrub would
    otherwise partially alter first) and are cleared before the background worker executes."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    entered = threading.Event()
    release = threading.Event()
    real_scrub = mm._scrub

    def gated_scrub(text: str, *, urls: bool = True) -> str:
        entered.set()
        release.wait(timeout=2.0)
        return real_scrub(text, urls=urls)

    monkeypatch.setattr(mm, "_scrub", gated_scrub)
    vault_pw = f"p@ss {_SECRET} tail-Word77"
    source_pw = "https://u:pw123456@host/x secretTail55"
    mgr, rec = _make_manager()
    try:
        register_vault_redaction_value(vault_pw)
        publish_secret_source_values(home, {"APP_SECRET": source_pw}, origin="test-cleared")
        mgr.sync_all(
            "hi", f"echo {vault_pw} {source_pw}", session_id="s1",
            messages=[{"role": "tool", "content": f"dump {vault_pw} {source_pw}"}],
        )
        mgr.queue_prefetch_all(f"query {vault_pw} {source_pw}", session_id="s1")
        mgr.commit_session_boundary_async(
            [{"role": "tool", "content": f"end {vault_pw} {source_pw}"}],
            new_session_id="s2",
        )
        assert entered.wait(timeout=1.0)
        # Clear both registries BEFORE the worker runs _scrub
        clear_vault_redaction_values()
        publish_secret_source_values(home, {}, origin="test-cleared")
        release.set()
        assert mgr.flush_pending(timeout=5.0) is True
        assert len(rec.synced) == 1 and len(rec.prefetched) == 1 and len(rec.ended) == 1
        for payload in (repr(rec.synced[0]), rec.prefetched[0], repr(rec.ended[0])):
            assert "p@ss" not in payload
            assert "tail-Word77" not in payload
            assert "secretTail55" not in payload
            assert _SECRET not in payload
            assert "pw123456" not in payload
    finally:
        release.set()
        clear_vault_redaction_values()
        publish_secret_source_values(home, {}, origin="test-cleared")
        mgr.shutdown_all()


def test_redaction_failure_in_worker_fails_closed_for_sync_and_prefetch(monkeypatch):
    """An unexpected exception in background redaction never delivers raw text and leaves the worker usable."""
    should_fail = True
    real_scrub = mm._scrub

    def flaky_scrub(text: str, *, urls: bool = True) -> str:
        if should_fail:
            raise RuntimeError("redactor exploded")
        return real_scrub(text, urls=urls)

    monkeypatch.setattr(mm, "_scrub", flaky_scrub)
    mgr, rec = _make_manager()
    try:
        mgr.sync_all("hi", f"raw {_SECRET}", session_id="s1", messages=[{"role": "user", "content": _SECRET}])
        mgr.queue_prefetch_all(f"raw {_SECRET}", session_id="s1")
        assert mgr.flush_pending(timeout=5.0) is True
        assert rec.synced == []
        assert rec.prefetched == []

        should_fail = False
        mgr.sync_all("next", "healthy", session_id="s1")
        assert mgr.flush_pending(timeout=5.0) is True
        assert len(rec.synced) == 1 and rec.synced[0][0] == "next"
    finally:
        mgr.shutdown_all()


def test_redaction_unavailable_is_never_cached_across_turns(monkeypatch):
    """A transient REDACTION_UNAVAILABLE result must not poison subsequent turns."""
    fail_once = {"flag": True}
    real_scrub = mm._scrub

    def transient_scrub(text: str, *, urls: bool = True) -> str:
        if fail_once["flag"] and text == "clean note":
            return REDACTION_UNAVAILABLE
        return real_scrub(text, urls=urls)

    monkeypatch.setattr(mm, "_scrub", transient_scrub)
    mgr, rec = _make_manager()
    try:
        messages = [{"role": "user", "content": "clean note"}]
        mgr.sync_all("t1", "ok", session_id="s1", messages=messages)
        assert mgr.flush_pending(timeout=5.0) is True
        assert rec.synced[0][3][0]["content"] == REDACTION_UNAVAILABLE

        fail_once["flag"] = False
        mgr.sync_all("t2", "ok", session_id="s1", messages=messages)
        assert mgr.flush_pending(timeout=5.0) is True
        assert rec.synced[1][3][0]["content"] == "clean note"
    finally:
        mgr.shutdown_all()


def test_cold_redaction_finishes_before_shutdown_drain_without_breaking_wedged_provider_timeout(monkeypatch):
    """shutdown_all waits for active local redaction longer than _SYNC_DRAIN_TIMEOUT_S so a cold
    long-chat turn is not dropped, while a wedged provider still times out at _SYNC_DRAIN_TIMEOUT_S."""
    real_scrub = mm._scrub
    entered = threading.Event()
    release = threading.Event()

    def slow_cold_scrub(text: str, *, urls: bool = True) -> str:
        if not entered.is_set():
            entered.set()
            release.wait(timeout=1.0)
        return real_scrub(text, urls=urls)

    monkeypatch.setattr(mm, "_SYNC_DRAIN_TIMEOUT_S", 0.08)
    monkeypatch.setattr(mm, "_REDACT_DRAIN_TIMEOUT_S", 2.0)
    monkeypatch.setattr(mm, "_scrub", slow_cold_scrub)

    mgr, rec = _make_manager()
    mgr.sync_all("cold turn", "reply", session_id="s-cold", messages=[{"role": "user", "content": "hello"}])
    assert entered.wait(timeout=1.0)
    threading.Timer(0.2, release.set).start()
    mgr.shutdown_all()
    assert rec.events == [("sync", "s-cold")]
    assert mgr.shutdown_drain_state["status"] == "drained"
    assert mgr.shutdown_drain_state["abandoned_writes"] == 0


def test_two_queued_cold_turns_both_deliver_before_shutdown_while_provider_budget_stays_total(monkeypatch):
    """Two distinct cold turns queued behind a non-trivial provider both drain cleanly on
    shutdown_all(), drawing redaction time from _REDACT_DRAIN_TIMEOUT_S and sharing one total
    _SYNC_DRAIN_TIMEOUT_S budget across provider calls."""
    real_scrub = mm._scrub
    scrub1_entered = threading.Event()
    scrub1_release = threading.Event()
    scrub2_entered = threading.Event()
    scrub2_release = threading.Event()
    prov1_entered = threading.Event()
    prov1_release = threading.Event()

    def gated_scrub(text: str, *, urls: bool = True) -> str:
        if text == "cold-turn-1" and not scrub1_entered.is_set():
            scrub1_entered.set()
            scrub1_release.wait(timeout=2.0)
        elif text == "cold-turn-2" and not scrub2_entered.is_set():
            scrub2_entered.set()
            scrub2_release.wait(timeout=2.0)
        return real_scrub(text, urls=urls)

    class _SlowTurn1Provider(_Recorder):
        def sync_turn(self, user_content, assistant_content, *, session_id="", messages=None, turn_author=None, **kw):
            if user_content == "cold-turn-1":
                prov1_entered.set()
                prov1_release.wait(timeout=2.0)
            super().sync_turn(user_content, assistant_content, session_id=session_id, messages=messages, turn_author=turn_author, **kw)

    monkeypatch.setattr(mm, "_SYNC_DRAIN_TIMEOUT_S", 0.12)
    monkeypatch.setattr(mm, "_REDACT_DRAIN_TIMEOUT_S", 2.0)
    monkeypatch.setattr(mm, "_scrub", gated_scrub)

    mgr, rec = MemoryManager(), _SlowTurn1Provider()
    mgr.add_provider(rec)
    mgr.sync_all("cold-turn-1", "r1", session_id="s1", messages=[{"role": "user", "content": "alpha-1"}])
    mgr.sync_all("cold-turn-2", "r2", session_id="s2", messages=[{"role": "user", "content": "beta-2"}])
    assert scrub1_entered.wait(timeout=1.0)

    def _drive() -> None:
        # Turn 1 redaction > _SYNC_DRAIN_TIMEOUT_S, then short provider I/O, then Turn 2 cold redaction > _SYNC_DRAIN_TIMEOUT_S
        threading.Timer(0.18, scrub1_release.set).start()
        assert prov1_entered.wait(timeout=1.5)
        threading.Timer(0.04, prov1_release.set).start()
        assert scrub2_entered.wait(timeout=1.5)
        threading.Timer(0.18, scrub2_release.set).start()

    driver = threading.Thread(target=_drive, daemon=True)
    driver.start()
    try:
        mgr.shutdown_all()
        driver.join(timeout=3.0)
    finally:
        scrub1_release.set()
        prov1_release.set()
        scrub2_release.set()
    assert rec.events == [("sync", "s1"), ("sync", "s2")]
    assert mgr.shutdown_drain_state["status"] == "drained"
    assert mgr.shutdown_drain_state["abandoned_writes"] == 0


def test_inline_session_switch_and_session_end_wait_for_local_redaction_only(monkeypatch):
    """Inline on_session_switch / on_session_end wait for queued local redaction (not provider
    I/O), while commit_session_boundary_async serializes sync -> end -> switch with no deadlock."""
    real_scrub = mm._scrub

    def _run_with_gated_scrub(action):
        entered = threading.Event()
        release = threading.Event()
        order: list[str] = []

        def slow_first_scrub(text: str, *, urls: bool = True) -> str:
            if text == "old turn" and not entered.is_set():
                entered.set()
                release.wait(timeout=2.0)
                order.append("redacted")
            return real_scrub(text, urls=urls)

        monkeypatch.setattr(mm, "_scrub", slow_first_scrub)
        mgr, rec = _make_manager()
        try:
            mgr.sync_all("old turn", "reply", session_id="old", messages=[{"role": "user", "content": "old"}])
            assert entered.wait(timeout=1.0)
            threading.Timer(0.05, release.set).start()
            action(mgr, order)
            assert mgr.flush_pending(timeout=5.0) is True
            return order, rec.events
        finally:
            release.set()
            mgr.shutdown_all()

    # 1. Inline on_session_switch waits until queued local redaction finishes
    order1, _ev1 = _run_with_gated_scrub(
        lambda m, o: (m.on_session_switch("new", reset=True), o.append("switched"))
    )
    assert order1 == ["redacted", "switched"]

    # 2. Inline on_session_end waits until queued local redaction finishes
    order2, _ev2 = _run_with_gated_scrub(
        lambda m, o: (m.on_session_end([{"role": "user", "content": "old"}]), o.append("ended"))
    )
    assert order2 == ["redacted", "ended"]

    # 3. Worker-thread commit_session_boundary_async preserves sync -> end -> switch with no deadlock
    _order3, ev3 = _run_with_gated_scrub(
        lambda m, _o: m.commit_session_boundary_async([{"role": "user", "content": "old"}], new_session_id="new")
    )
    assert ev3 == [("sync", "old"), ("end", 1), ("switch", "new")]


def test_inline_session_switch_and_end_do_not_block_on_hung_provider(monkeypatch):
    """A slow or hung provider inside sync_turn must not stall inline /undo, /resume, or
    compression hooks (even when a second turn is queued behind it)."""
    in_provider = threading.Event()
    release_provider = threading.Event()

    class _HungProvider(_Recorder):
        def sync_turn(self, user_content, assistant_content, *, session_id="", messages=None, turn_author=None, **kw):
            in_provider.set()
            release_provider.wait(timeout=5.0)
            super().sync_turn(user_content, assistant_content, session_id=session_id, messages=messages, turn_author=turn_author, **kw)

    monkeypatch.setattr(mm, "_SYNC_DRAIN_TIMEOUT_S", 0.2)
    mgr, provider = MemoryManager(), _HungProvider()
    mgr.add_provider(provider)
    try:
        mgr.sync_all("turn-1", "reply-1", session_id="old")
        assert in_provider.wait(timeout=1.0)
        mgr.sync_all("turn-2", "reply-2", session_id="old")  # queued behind hung provider

        t0 = time.monotonic()
        mgr.on_session_switch("new")
        mgr.on_session_end([{"role": "user", "content": "old"}])
        mgr.on_session_switch("new-2")
        elapsed = time.monotonic() - t0
        assert elapsed < 0.5, f"Inline hooks stalled on hung provider for {elapsed:.2f}s"
    finally:
        release_provider.set()
        mgr.shutdown_all()


def test_uncopyable_objects_and_cyclic_containers_never_crash_caller_or_drop_sync():
    """Locks, generators, and modules pass through without raising TypeError in _snapshot_for_egress;
    cyclic containers fail closed to REDACTION_UNAVAILABLE without crashing sync_all."""
    mgr, rec = _make_manager()
    try:
        lock = threading.Lock()
        gen = (i for i in range(1))
        Pair = namedtuple("Pair", ["a", "b"])
        od = OrderedDict([("k", "v")])
        weird = [{"role": "user", "content": f"key {_SECRET}", "lock": lock, "gen": gen, "mod": os, "od": od, "pair": Pair("x", "y")}]
        mgr.sync_all("hi", "ok", session_id="s-weird", messages=weird)
        mgr.queue_prefetch_all("follow-up", session_id="s-weird")

        cyclic: dict = {"role": "user", "content": "loop"}
        cyclic["self"] = cyclic
        mgr.sync_all("hi2", "ok2", session_id="s-cycle", messages=[cyclic])

        assert mgr.flush_pending(timeout=5.0) is True
        assert len(rec.synced) == 2
        assert len(rec.prefetched) == 1
        assert _SECRET not in repr(rec.synced[0])
        assert rec.synced[0][3][0]["lock"] is lock
        assert isinstance(rec.synced[0][3][0]["od"], OrderedDict)
        assert isinstance(rec.synced[0][3][0]["pair"], Pair)
        assert rec.synced[1][3][0]["self"] == REDACTION_UNAVAILABLE
    finally:
        mgr.shutdown_all()


def test_session_reset_clears_sync_redaction_cache(monkeypatch):
    """on_session_switch(reset=True) clears the generational cache so the new session starts clean."""
    scrub_calls: list[str] = []
    real_scrub = mm._scrub

    def counting_scrub(text: str, *, urls: bool = True) -> str:
        scrub_calls.append(text)
        return real_scrub(text, urls=urls)

    monkeypatch.setattr(mm, "_scrub", counting_scrub)
    mgr, _rec = _make_manager()
    try:
        msg = [{"role": "user", "content": "carried prompt"}]
        mgr.sync_all("t1", "ok", session_id="s1", messages=msg)
        assert mgr.flush_pending(timeout=5.0) is True

        scrub_calls.clear()
        mgr.on_session_switch("s2", reset=True)
        mgr.sync_all("t2", "ok", session_id="s2", messages=msg)
        assert mgr.flush_pending(timeout=5.0) is True
        assert "carried prompt" in scrub_calls
    finally:
        mgr.shutdown_all()
