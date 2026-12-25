"""Soft usage caps: a session leaves a subscription login at its cap, and the check never holds up a request."""
import threading
import time
from types import SimpleNamespace

import pytest

from agent import credential_pool_usage_caps as caps
from agent.agent_runtime_helpers import recover_with_credential_pool
from hermes_cli.auth import read_credential_pool, write_credential_pool
from tests.waiting import wait_until

MODEL = "claude-opus-5-5"
NATIVE = "https://api.anthropic.com"
WEEK = time.time() + 3 * 86400


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes_home"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)  # no login is auto-discovered from the real home
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
    for var in ("ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    for state in (caps._cache, caps._failed_at, caps._refreshing, caps._warned_at, caps._guard_stuck):
        state.clear()
    monkeypatch.setattr(caps, "_guard_open_until", 0.0)
    _config(monkeypatch, seven_day=80)


def _config(monkeypatch, **section):
    from agent import credential_pool

    monkeypatch.setattr(credential_pool, "_load_config_safe",
                        lambda: {"credential_pool_usage_caps": {"anthropic": section}})


def _usage(monkeypatch, **used):
    monkeypatch.setattr(caps, "read_usage", lambda entry, **_kwargs: (
        {"seven_day": (used[entry.label], WEEK)} if used.get(entry.label) is not None else None))


def _session(*labels, rows=None):
    """A live session on the first login; ``rows`` overrides stored fields per label."""
    from agent.credential_pool import load_pool

    write_credential_pool("anthropic", [
        dict(id=f"row-{label}", label=label, source="manual:hermes_pkce", auth_type="oauth", priority=index,
             access_token=f"fixture-access-{label}", refresh_token=f"fixture-refresh-{label}", base_url=NATIVE,
             expires_at_ms=int((time.time() + 8 * 3600) * 1000)) | (rows or {}).get(label, {})
        for index, label in enumerate(labels)])
    pool = load_pool("anthropic")
    agent = SimpleNamespace(_credential_pool=pool, provider="anthropic", model=MODEL, base_url=NATIVE,
                            _credential_pool_revert_id=None, swaps=[], swapped_keys=[],
                            _is_entitlement_failure=lambda context, status: False)

    def swap(target):
        agent.swaps.append(target.label)
        agent.swapped_keys.append(target.runtime_api_key)
        agent._credential_pool_entry_id, agent.api_key = target.id, target.runtime_api_key
        return True

    agent._swap_credential = swap
    agent._credential_pool_entry_id = f"row-{labels[0]}"
    agent.api_key = _status(pool, labels[0]).runtime_api_key
    return agent, pool


def _saved(label):
    return next(row for row in read_credential_pool("anthropic") if row["label"] == label)


def _status(pool, label):
    return next(entry for entry in pool.entries() if entry.label == label)


def test_a_login_at_its_cap_is_benched_until_the_window_resets_and_the_session_moves_on(monkeypatch):
    agent, pool = _session("main", "backup")
    _usage(monkeypatch, main=81.0, backup=10.0)
    assert caps.enforce_usage_caps(agent) is True
    assert agent.swaps == ["backup"] and agent._credential_pool_revert_id == "row-main"
    benched = _status(pool, "main")
    assert benched.last_status == "exhausted" and benched.last_error_reason == "usage_cap"
    assert benched.last_error_reset_at == WEEK
    assert pool.select(model="claude-opus-5-5").label == "backup"


def test_under_the_cap_unknown_usage_and_an_unconfigured_provider_change_nothing(monkeypatch):
    agent, pool = _session("main", "backup")
    _usage(monkeypatch, main=79.0, backup=10.0)
    assert caps.enforce_usage_caps(agent) is False
    _usage(monkeypatch, main=None, backup=10.0)
    assert caps.enforce_usage_caps(agent) is False
    _usage(monkeypatch, main=99.0, backup=10.0)
    from agent import credential_pool

    monkeypatch.setattr(credential_pool, "_load_config_safe", dict)
    assert caps.enforce_usage_caps(agent) is False
    assert agent.swaps == [] and _status(pool, "main").last_status != "exhausted"


def test_a_per_account_cap_overrides_the_provider_cap_and_nothing_is_benched_when_all_are_capped(monkeypatch):
    _config(monkeypatch, seven_day=80, accounts={"backup": {"seven_day": 50}})
    agent, pool = _session("main", "backup")
    _usage(monkeypatch, main=90.0, backup=60.0)  # backup is under 80 but over its own 50
    assert caps.enforce_usage_caps(agent) is False
    assert agent.swaps == [] and _status(pool, "main").last_status != "exhausted"


def test_a_hanging_usage_read_costs_the_cap_not_the_request(monkeypatch):
    monkeypatch.setattr(caps, "_GUARD_BUDGET_SECONDS", 0.3)
    monkeypatch.setattr(caps, "_GUARD_SETTLE_SECONDS", 0.0)
    agent, _pool = _session("main", "backup")
    release, reads = threading.Event(), []

    def hang(entry, **_kwargs):
        reads.append(entry.label)
        release.wait(30)
        return {"seven_day": (99.0 if entry.label == "main" else 10.0, WEEK)}

    monkeypatch.setattr(caps, "read_usage", hang)
    started = time.monotonic()
    assert caps.enforce_usage_caps(agent) is False
    assert time.monotonic() - started < 2.0  # the budget, not the hang
    assert caps.enforce_usage_caps(agent) is False and reads == ["main"]  # switched off: no second helper
    release.set()  # the read was only slow: the check switches itself back on
    deadline = time.monotonic() + 5
    while caps.guard_state() != {"off_for": 0.0, "stuck": 0} and time.monotonic() < deadline:
        time.sleep(0.02)
    assert agent.swaps == []  # the late decision was dropped
    assert caps.enforce_usage_caps(agent) is True and agent.swaps == ["backup"]


def test_concurrent_turns_through_the_real_usage_read_and_cache_never_block(monkeypatch):
    from agent import account_usage

    monkeypatch.setattr(caps, "_CACHE_TTL_SECONDS", 0.02)  # cache hits and misses both happen
    window = SimpleNamespace(label="Current week", used_percent=10.0, reset_at=None)
    monkeypatch.setattr(account_usage, "_fetch_anthropic_account_usage",
                        lambda api_key=None: SimpleNamespace(windows=[window]))
    agent, _pool = _session("main", "backup")
    finished = []

    def turn(index):
        for _ in range(40):
            caps.enforce_usage_caps(agent)
        finished.append(index)

    threads = [threading.Thread(target=turn, args=(index,), daemon=True) for index in range(12)]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 30
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    assert len(finished) == 12 and caps.guard_state() == {"off_for": 0.0, "stuck": 0}


def _endpoint(monkeypatch, **used):
    """Fake usage endpoint behind the real ``read_usage``: one weekly window per login."""
    from datetime import UTC, datetime

    from agent import account_usage

    def fetch(api_key=None):
        label = next(label for label in used if api_key == f"fixture-access-{label}")
        window = SimpleNamespace(label="Current week", used_percent=used[label],
                                 reset_at=datetime.fromtimestamp(WEEK, tz=UTC))
        return SimpleNamespace(windows=[window])

    monkeypatch.setattr(account_usage, "_fetch_anthropic_account_usage", fetch)


def _check(agent):
    """One request's check, then let the usage reads it started land in the cache."""
    moved = caps.enforce_usage_caps(agent)
    for thread in list(getattr(caps, "_refreshing", {}).values()):
        thread.join(5)
    return moved


def test_every_login_over_its_cap_through_the_real_usage_read_keeps_the_session(monkeypatch):
    _endpoint(monkeypatch, main=95.0, backup=95.0)
    agent, pool = _session("main", "backup")
    assert [_check(agent) for _ in range(4)] == [False] * 4
    assert agent.swaps == [] and pool._current_id != "row-backup"
    assert all(_status(pool, label).last_status != "exhausted" for label in ("main", "backup"))


def test_an_unread_login_becomes_a_target_once_the_check_has_read_it_under_its_cap(monkeypatch):
    _endpoint(monkeypatch, main=95.0, backup=10.0)
    agent, pool = _session("main", "backup")
    assert _check(agent) is False and _status(pool, "main").last_status != "exhausted"  # main not read yet
    assert _check(agent) is True and agent.swaps == ["backup"]  # main over its cap: backup read, then chosen
    assert _status(pool, "main").last_error_reason == "usage_cap"


def _clock(monkeypatch):
    """Wall clock of the caps module that a test can move forward; returns the offset holder."""
    offset = [0.0]
    monkeypatch.setattr(caps, "time", SimpleNamespace(
        time=lambda: time.time() + offset[0], monotonic=time.monotonic, sleep=time.sleep))
    return offset


def test_requests_further_apart_than_the_cache_ttl_still_move_the_session(monkeypatch):
    _endpoint(monkeypatch, main=95.0, backup=10.0)
    offset = _clock(monkeypatch)
    agent, pool = _session("main", "backup")
    caps._cache["row-main"] = (time.time(), {"seven_day": (95.0, WEEK)})
    moved = []
    for _ in range(6):  # one request every 4 minutes
        moved.append(_check(agent))
        offset[0] += 240
    assert moved[0] is True and agent.swaps[0] == "backup"
    assert _status(pool, "main").last_error_reason == "usage_cap"


def test_a_slow_candidate_read_keeps_the_session_within_the_guard_budget(monkeypatch):
    from datetime import UTC, datetime

    from agent import account_usage

    release = threading.Event()

    def fetch(api_key=None):
        if api_key == "fixture-access-backup":
            release.wait(30)
        window = SimpleNamespace(label="Current week", used_percent=10.0,
                                 reset_at=datetime.fromtimestamp(WEEK, tz=UTC))
        return SimpleNamespace(windows=[window])

    monkeypatch.setattr(account_usage, "_fetch_anthropic_account_usage", fetch)
    agent, pool = _session("main", "backup")
    caps._cache["row-main"] = (time.time(), {"seven_day": (95.0, WEEK)})
    started = time.monotonic()
    try:
        assert caps.enforce_usage_caps(agent) is False
        assert time.monotonic() - started < caps._GUARD_BUDGET_SECONDS
        assert agent.swaps == [] and _status(pool, "main").last_status != "exhausted"
        assert caps.guard_state() == {"off_for": 0.0, "stuck": 0}  # the wait ended inside the budget
    finally:
        release.set()
        for thread in list(caps._refreshing.values()):
            thread.join(5)


def test_an_old_under_cap_reading_never_makes_a_login_a_swap_target(monkeypatch):
    _endpoint(monkeypatch, main=95.0, backup=95.0)
    agent, pool = _session("main", "backup")
    caps._cache["row-backup"] = (time.time() - 6 * 3600, {"seven_day": (10.0, WEEK)})
    assert [_check(agent) for _ in range(4)] == [False] * 4
    assert agent.swaps == [] and pool._current_id != "row-backup"
    assert all(_status(pool, label).last_status != "exhausted" for label in ("main", "backup"))


SPENT = {"reason": "usage_limit_reached", "message": "usage limit reached", "subscription_window": "seven_day",
         "reset_at": WEEK}  # what the provider says when it refuses the whole login
OTHER_ENDPOINT_KEY = {"source": "manual", "auth_type": "api_key", "base_url": "https://other.example/anthropic",
                      "access_token": "fixture-key", "refresh_token": None, "expires_at_ms": None}


def _reject(agent):
    """The provider refuses the login in use; True when the session moved to another one."""
    return recover_with_credential_pool(agent, status_code=429, has_retried_429=True, error_context=SPENT)[0]


@pytest.mark.parametrize("other_endpoint", [False, True])
def test_a_soft_capped_login_is_the_last_resort_until_the_provider_rejects_it_too(monkeypatch, other_endpoint):
    from agent.credential_pool import load_pool

    _usage(monkeypatch, main=81.0, backup=10.0)
    labels = ("main", "backup", "elsewhere") if other_endpoint else ("main", "backup")
    agent, pool = _session(*labels, rows={"elsewhere": OTHER_ENDPOINT_KEY})
    assert caps.enforce_usage_caps(agent) is True and agent.swaps == ["backup"]
    wait_until(lambda: _saved("main").get("last_error_reason") == "usage_cap", what="the bench is saved")
    assert load_pool("anthropic").select(model=MODEL, endpoint_url=NATIVE).label == "backup"  # still preferred

    assert _reject(agent) is True and agent.swaps == ["backup", "main"]  # rotation
    assert load_pool("anthropic").select(model=MODEL, endpoint_url=NATIVE).label == "main"  # a new session
    assert pool.next_available_at(model=MODEL, endpoint_url=NATIVE) is None
    assert pool.limit_state([MODEL]) is None and not pool.token_is_blocked("fixture-access-main", model=MODEL)

    assert _reject(agent) is False and agent.swaps == ["backup", "main"]
    assert load_pool("anthropic").select(model=MODEL, endpoint_url=NATIVE) is None


def test_a_soft_cap_never_replaces_a_rejection_another_process_recorded(monkeypatch):
    from agent.credential_pool import load_pool

    _usage(monkeypatch, main=81.0, backup=10.0)
    agent, pool = _session("main", "backup")
    load_pool("anthropic").mark_exhausted_and_rotate(
        status_code=429, error_context=SPENT, credential_id="row-main", failure_reason="rate_limit", model=MODEL)
    assert _status(pool, "main").last_status != "exhausted"  # this session has not seen it yet
    assert caps.enforce_usage_caps(agent) is True and agent.swaps == ["backup"]
    for thread in threading.enumerate():
        if thread.name == "usage-caps-save":
            thread.join(10)
    assert _saved("main")["failure_reason"] == "rate_limit"
    assert _reject(agent) is False and agent.swaps == ["backup"]


@pytest.mark.parametrize("rejected, kept", [
    ({"last_status": "exhausted", "last_error_reset_at": WEEK, "failure_reason": "rate_limit"}, "rate_limit"),
    ({"last_status": "exhausted", "last_error_reset_at": time.time() - 60, "failure_reason": "rate_limit"}, "usage_cap"),
    ({"last_status": "dead", "failure_reason": "auth"}, "auth"),
])
def test_saving_a_newer_soft_cap_keeps_a_live_rejection_already_in_the_store(rejected, kept):
    from hermes_cli.auth import _merge_disk_cooldown_state

    row, now = {"id": "row-main", "access_token": "fixture-access-main"}, time.time()
    capped = row | {"last_status": "exhausted", "last_status_at": now, "last_error_reset_at": WEEK,
                    "failure_reason": "usage_cap"}
    stored = row | {"last_status_at": now - 120} | rejected
    assert _merge_disk_cooldown_state(capped, stored, "anthropic")["failure_reason"] == kept


def _expired_backup(monkeypatch, refresh):
    """A backup login whose stored token has expired; the usage endpoint refuses the expired token."""
    from datetime import UTC, datetime

    from agent import account_usage, anthropic_credentials

    def fetch(api_key=None):
        if api_key == "fixture-access-backup":
            raise OSError("401")
        window = SimpleNamespace(label="Current week", used_percent=95.0 if api_key == "fixture-access-main" else 10.0,
                                 reset_at=datetime.fromtimestamp(WEEK, tz=UTC))
        return SimpleNamespace(windows=[window])

    monkeypatch.setattr(account_usage, "_fetch_anthropic_account_usage", fetch)
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_oauth_pure", refresh)
    agent, pool = _session("main", "backup", rows={"backup": {"expires_at_ms": int((time.time() - 3600) * 1000)}})
    caps._cache["row-main"] = (time.time(), {"seven_day": (95.0, WEEK)})
    return agent, pool


def _renewed(refresh_token, **_kwargs):
    assert refresh_token == "fixture-refresh-backup"
    return {"access_token": "fixture-access-renewed", "refresh_token": "fixture-refresh-renewed",
            "expires_at_ms": int((time.time() + 8 * 3600) * 1000)}


def test_an_idle_login_with_an_expired_token_is_renewed_and_becomes_the_target(monkeypatch):
    monkeypatch.setattr(caps, "_GUARD_BUDGET_SECONDS", 30.0)  # deadlines, not delays: the renewal decides
    monkeypatch.setattr(caps, "_TARGET_WAIT_SECONDS", 20.0)
    agent, _pool = _expired_backup(monkeypatch, _renewed)
    assert caps.enforce_usage_caps(agent) is True
    assert agent.swaps == ["backup"] and agent.swapped_keys == ["fixture-access-renewed"]


def test_a_hanging_token_renewal_leaves_the_request_and_the_pool_free(monkeypatch):
    posting, release = threading.Event(), threading.Event()

    def slow(refresh_token, **kwargs):
        posting.set()
        release.wait(30)
        return _renewed(refresh_token, **kwargs)

    monkeypatch.setattr(caps, "_TARGET_WAIT_SECONDS", 0.2)
    agent, pool = _expired_backup(monkeypatch, slow)
    try:
        assert caps.enforce_usage_caps(agent) is False and posting.wait(10)
        assert not release.is_set() and caps.guard_state() == {"off_for": 0.0, "stuck": 0}
        assert pool._lock.acquire(timeout=1)  # the renewal does not hold the session's pool
        pool._lock.release()
    finally:
        release.set()
    wait_until(lambda: "row-backup" in caps._cache, what="the renewed login's reading")
    assert caps.enforce_usage_caps(agent) is True and agent.swapped_keys == ["fixture-access-renewed"]


def test_a_busy_auth_store_delays_saving_the_bench_not_the_request(monkeypatch):
    from hermes_cli.auth import _auth_store_lock

    _usage(monkeypatch, main=81.0, backup=10.0)
    agent, pool = _session("main", "backup")
    held, release = threading.Event(), threading.Event()

    def other_process():
        with _auth_store_lock():
            held.set()
            release.wait(30)

    holder = threading.Thread(target=other_process, daemon=True)
    holder.start()
    try:
        assert held.wait(10)
        started = time.monotonic()
        assert caps.enforce_usage_caps(agent) is True and agent.swaps == ["backup"]
        assert time.monotonic() - started < caps._GUARD_BUDGET_SECONDS
        assert _status(pool, "main").last_error_reason == "usage_cap"
        assert _saved("main").get("last_status") != "exhausted"  # the lock is still held
    finally:
        release.set()
    wait_until(lambda: _saved("main").get("last_error_reason") == "usage_cap", timeout=20, what="the bench is saved")


def test_background_work_stays_in_the_profile_of_the_session(monkeypatch, tmp_path):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    monkeypatch.setattr(caps, "_GUARD_BUDGET_SECONDS", 30.0)
    monkeypatch.setattr(caps, "_TARGET_WAIT_SECONDS", 20.0)
    token = set_hermes_home_override(tmp_path / "profile_home")
    try:
        agent, _pool = _expired_backup(monkeypatch, _renewed)
        assert caps.enforce_usage_caps(agent) is True
        wait_until(lambda: _saved("main").get("last_error_reason") == "usage_cap", what="the bench is saved")
        assert _saved("backup")["access_token"] == "fixture-access-renewed"
    finally:
        reset_hermes_home_override(token)
    assert read_credential_pool("anthropic") == []


def test_only_a_read_subscription_login_on_the_same_endpoint_is_a_target(monkeypatch):
    _config(monkeypatch, accounts={"main": {"seven_day": 80}})
    rows = {"elsewhere": OTHER_ENDPOINT_KEY, "far": {"base_url": "https://other.example/anthropic"},
            "key": OTHER_ENDPOINT_KEY | {"base_url": NATIVE}}
    agent, _pool = _session("main", "elsewhere", "far", "key", "unread", "backup", rows=rows)
    _usage(monkeypatch, main=81.0, far=10.0)
    assert caps.enforce_usage_caps(agent) is False and agent.swaps == []
    _usage(monkeypatch, main=81.0, far=10.0, backup=10.0)
    assert caps.enforce_usage_caps(agent) is True and agent.swaps == ["backup"]
