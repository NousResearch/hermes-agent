"""Dead Telegram DM-topic origin must not be re-adopted as a delivery lane.

The routing table (``telegram_dm_topic_bindings``) is authoritative: the adapter prunes a row when
the Bot API reports the topic gone. A pruned topic must resolve to top-level (no thread_id) with no
delivery error; a live topic must keep its thread; an unknown lookup (store unavailable) must fail
open and keep the thread. Slack's stale-thread heuristic is unaffected.

Regression guard (round 3): a missing binding row is NOT proof a thread is dead unless the chat is a
private DM with ``telegram_dm_topic_mode`` ENABLED for the routed profile. Missing mode rows, non-DM
chats, and group/forum origins must fail open (keep thread).
"""

from contextlib import contextmanager

import pytest

from cron import scheduler_delivery as sd


TELEGRAM_ORIGIN = {"platform": "telegram", "chat_id": "987654321", "thread_id": "70003"}


def _job(deliver, origin):
    return {"id": "test", "name": "t", "deliver": deliver, "origin": origin, "enabled": True}


def _resolved(job):
    targets = sd._resolve_delivery_targets(job)
    assert len(targets) == 1
    return targets[0]


class _FakeRouting:
    def __init__(self, *, topic_mode_enabled, binding_present, profile_name="default"):
        self.topic_mode_enabled = topic_mode_enabled
        self.binding_present = binding_present
        self.profile_name = profile_name
        self.topic_mode_queries = []
        self.binding_queries = []

    def is_topic_mode_enabled(self, *, chat_id, user_id, profile_name="default"):
        self.topic_mode_queries.append({"chat_id": chat_id, "user_id": user_id, "profile_name": profile_name})
        # Public contract of is_topic_mode_enabled: returns False (never raises) without
        # topic tables or on read errors, and True only for an enabled mode row of this user.
        return self.topic_mode_enabled is True

    def get_topic_binding(self, *, chat_id, thread_id, profile_name="default"):
        self.binding_queries.append({"chat_id": chat_id, "thread_id": thread_id, "profile_name": profile_name})
        if self.binding_present == "error":
            raise RuntimeError("simulated binding read failure")
        if not self.binding_present:
            return None
        return {"chat_id": chat_id, "thread_id": thread_id, "profile_name": profile_name}


def _install_fake_topic_store(monkeypatch, *, topic_mode_enabled, binding_present, profile_name="default"):
    """Install a fake routing store so _telegram_dm_topic_binding_exists runs end-to-end."""
    routing = _FakeRouting(topic_mode_enabled=topic_mode_enabled, binding_present=binding_present, profile_name=profile_name)

    class FakeStore:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    fake_store = FakeStore()
    fake_store.routing = routing

    monkeypatch.setattr("hermes_cli.profiles.get_active_profile_name", lambda: profile_name)
    monkeypatch.setattr("hermes_constants.get_routing_process_hermes_home", lambda: "fake-routing-home")

    import persistence_assembly

    @contextmanager
    def _open(scope):
        yield fake_store

    monkeypatch.setattr(persistence_assembly, "open_persistence", lambda scope: _open(scope))
    monkeypatch.setattr(persistence_assembly, "profile_scope", lambda **kw: kw)
    return routing


def _fake_telegram_entry(monkeypatch, send_calls, *, sender_result=None):
    """Register a deterministic telegram entry stub that records calls (no plugin discovery)."""
    from gateway.platform_registry import PlatformEntry, platform_registry
    import hermes_cli.plugins as hp

    async def fake_sender(pconfig, chat_id, message, *, thread_id=None,
                          media_files=None, force_document=False, caption=None, **kw):
        send_calls.append({"chat_id": chat_id, "thread_id": thread_id, "message": message})
        if sender_result is not None:
            return sender_result
        return {"success": True, "chat_id": chat_id, "message_id": "1.2"}

    entry = PlatformEntry(
        name="telegram", label="Telegram",
        adapter_factory=lambda *a, **kw: None, check_fn=lambda: True,
        standalone_sender_fn=fake_sender,
    )
    real_get = platform_registry.get
    monkeypatch.setattr(platform_registry, "get",
                        lambda name: entry if str(name).lower() == "telegram" else real_get(name))
    monkeypatch.setattr(hp, "discover_plugins", lambda *a, **k: None)
    return entry

def _deliver_one_telegram(job, monkeypatch, tmp_path, *, send_calls):
    """Drive _deliver_result for a single telegram target through a fake sender."""
    home = tmp_path / "hermes-home"
    home.mkdir(exist_ok=True)
    (home / "config.yaml").write_text(
        "platforms:\n  telegram:\n    enabled: true\n    token: test-token\n"
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    _fake_telegram_entry(monkeypatch, send_calls)
    job = dict(job)
    err = sd._deliver_result(job, "hello")
    return err, job


def test_pruned_telegram_dm_topic_resolves_top_level_no_delivery_error(monkeypatch, tmp_path):
    """Pruned binding (topic deleted) in an ENABLED topic-mode DM chat -> drop dead thread."""
    routing = _install_fake_topic_store(monkeypatch, topic_mode_enabled=True, binding_present=False)

    # Resolution: the dead topic thread is NOT adopted.
    target = _resolved(_job("telegram:987654321", TELEGRAM_ORIGIN))
    assert target["platform"] == "telegram"
    assert target["chat_id"] == "987654321"
    assert target["thread_id"] is None

    # Delivery: goes to chat top-level (no thread_id) and records no delivery error.
    send_calls = []
    err, job = _deliver_one_telegram(_job("telegram:987654321", TELEGRAM_ORIGIN), monkeypatch, tmp_path,
                                     send_calls=send_calls)
    assert err is None
    assert job.get("_delivery_reached_none") is not True
    assert len(send_calls) == 1
    assert send_calls[0]["chat_id"] == "987654321"
    assert send_calls[0]["thread_id"] is None
    # Confirm we actually consulted the topic-mode + binding path (end-to-end).
    assert routing.topic_mode_queries
    assert routing.binding_queries
    assert all(
        q == {"chat_id": "987654321", "thread_id": "70003", "profile_name": "default"}
        for q in routing.binding_queries
    )


def test_live_telegram_dm_topic_keeps_thread(monkeypatch):
    """Live binding (topic still exists) in enabled topic-mode DM chat -> keep the thread."""
    routing = _install_fake_topic_store(monkeypatch, topic_mode_enabled=True, binding_present=True)

    target = _resolved(_job("telegram:987654321", TELEGRAM_ORIGIN))
    assert target["platform"] == "telegram"
    assert target["chat_id"] == "987654321"
    assert target["thread_id"] == "70003"
    assert routing.binding_queries


def test_unknown_telegram_dm_topic_lookup_fails_open_keeps_thread(monkeypatch):
    """Lookup failure/unknown (binding read error) -> fail open, keep the thread."""
    _install_fake_topic_store(monkeypatch, topic_mode_enabled=True, binding_present="error")

    # The helper itself reports unknown.
    assert sd._origin_thread_is_stale(dict(TELEGRAM_ORIGIN)) is False

    target = _resolved(_job("telegram:987654321", TELEGRAM_ORIGIN))
    assert target["platform"] == "telegram"
    assert target["chat_id"] == "987654321"
    assert target["thread_id"] == "70003"


def test_slack_origin_unaffected_by_telegram_binding_check(monkeypatch):
    """Slack stale-thread heuristic is unchanged and never consults the Telegram binding check."""
    def _boom(origin):
        raise AssertionError("telegram binding check must not run for slack origins")
    monkeypatch.setattr(sd, "_telegram_dm_topic_binding_exists", _boom)

    # Stale Slack home-chat thread is still dropped.
    monkeypatch.setattr(sd, "_get_home_target_chat_id", lambda platform: "C_HOME")
    stale = {"platform": "slack", "chat_id": "C_HOME", "thread_id": "1700000000.000100"}
    assert sd._origin_thread_is_stale(stale) is True
    target = _resolved(_job("slack:C_HOME", stale))
    assert target["thread_id"] is None

    # Genuine Slack thread on a non-home chat is still inherited.
    monkeypatch.setattr(sd, "_get_home_target_chat_id", lambda platform: "C_OTHER_HOME")
    real = {"platform": "slack", "chat_id": "C_CHAN", "thread_id": "1700000000.000200"}
    assert sd._origin_thread_is_stale(real) is False
    target = _resolved(_job("slack:C_CHAN", real))
    assert target["thread_id"] == "1700000000.000200"


def test_missing_binding_in_non_topic_mode_chat_is_kept(monkeypatch):
    """Regression: missing binding row but topic mode NOT enabled -> not a managed DM topic; keep thread."""
    routing = _install_fake_topic_store(monkeypatch, topic_mode_enabled=False, binding_present=False)

    origin = {"platform": "telegram", "chat_id": "123456789", "thread_id": "70001", "chat_type": "dm"}
    assert sd._origin_thread_is_stale(origin) is False
    target = _resolved(_job("telegram:123456789", origin))
    assert target["thread_id"] == "70001"
    # We checked topic mode but must NOT have treated missing binding as stale.
    assert routing.topic_mode_queries
    assert routing.binding_queries == []


def test_missing_topic_mode_table_fails_open_keeps_thread(monkeypatch):
    """Missing telegram_dm_topic_mode table / read error -> fail open (keep thread)."""
    _install_fake_topic_store(monkeypatch, topic_mode_enabled="missing_table", binding_present=False)

    origin = {"platform": "telegram", "chat_id": "123456789", "thread_id": "70001"}
    assert sd._origin_thread_is_stale(origin) is False
    target = _resolved(_job("telegram:123456789", origin))
    assert target["thread_id"] == "70001"


def test_topic_mode_read_error_fails_open_keeps_thread(monkeypatch):
    """Topic-mode read exception -> fail open (keep thread)."""
    _install_fake_topic_store(monkeypatch, topic_mode_enabled="error", binding_present=False)

    origin = {"platform": "telegram", "chat_id": "123456789", "thread_id": "70001"}
    assert sd._origin_thread_is_stale(origin) is False
    target = _resolved(_job("telegram:123456789", origin))
    assert target["thread_id"] == "70001"


def test_group_or_negative_chat_id_origin_never_checked_against_dm_bindings(monkeypatch):
    """Group/forum origins are never DM topic bindings; keep thread and do not consult store."""
    def _boom(*a, **k):
        raise AssertionError("routing store must not be consulted for group/forum origins")
    import persistence_assembly
    monkeypatch.setattr(persistence_assembly, "open_persistence", lambda scope: (_ for _ in ()).throw(AssertionError("no store")))

    # Explicit group chat_type (even with positive-looking id) must be kept.
    group_typed = {"platform": "telegram", "chat_id": "987654321", "thread_id": "42", "chat_type": "group"}
    assert sd._origin_thread_is_stale(group_typed) is False
    assert _resolved(_job("telegram:987654321", group_typed))["thread_id"] == "42"

    supergroup = {"platform": "telegram", "chat_id": "987654321", "thread_id": "42", "chat_type": "supergroup"}
    assert sd._origin_thread_is_stale(supergroup) is False

    channel = {"platform": "telegram", "chat_id": "987654321", "thread_id": "42", "chat_type": "channel"}
    assert sd._origin_thread_is_stale(channel) is False

    # Negative chat id (forum/supergroup) must be kept and not checked.
    forum = {"platform": "telegram", "chat_id": "-1001234567890", "thread_id": "42"}
    assert sd._origin_thread_is_stale(forum) is False
    assert _resolved(_job("telegram:-1001234567890", forum))["thread_id"] == "42"


def test_pruned_binding_in_enabled_topic_mode_dm_drops_to_top_level_no_slack_fallback(monkeypatch, tmp_path):
    """Pruned binding in an ENABLED DM topic-mode chat -> top-level, never Slack thread fallback."""
    _install_fake_topic_store(monkeypatch, topic_mode_enabled=True, binding_present=False)

    # Even if Slack home has a thread configured, a dead Telegram topic must NOT inherit it.
    monkeypatch.setattr(sd, "_get_home_target_thread_id", lambda platform: "999" if platform == "slack" else None)
    monkeypatch.setattr(sd, "_get_home_target_chat_id", lambda platform: "C_SLACK" if platform == "slack" else "")

    origin = {"platform": "telegram", "chat_id": "123456789", "thread_id": "70002", "chat_type": "dm"}
    assert sd._origin_thread_is_stale(origin) is True
    assert sd._origin_delivery_thread(origin) is None

    target = _resolved(_job("telegram:123456789", origin))
    assert target["platform"] == "telegram"
    assert target["chat_id"] == "123456789"
    assert target["thread_id"] is None

    # Delivery also goes top-level.
    send_calls = []
    err, _ = _deliver_one_telegram(_job("telegram:123456789", origin), monkeypatch, tmp_path, send_calls=send_calls)
    assert err is None
    assert len(send_calls) == 1
    assert send_calls[0]["thread_id"] is None
