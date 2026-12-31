"""A pooled Kanban worker's card waits for the first account that can work again."""
import json
import os
import time
from types import SimpleNamespace

import pytest

from agent.credential_pool import CredentialPool, PooledCredential
from agent.turn_failure_copy import limit_reset_copy
from gateway import session_kanban
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from tests.gateway.test_kanban_result_exit import _bound_claim
from tests.hermes_cli.test_kanban_rate_limit_hold import _exited_status, _run_metadata

POOL_HERE = "https://api.example.com/v1"
POOL_THERE = "https://other.example.com/v1"


def _pool_entry(name, reset, endpoint=POOL_HERE):
    return PooledCredential(
        provider="anthropic", id=name, label=name, auth_type="api_key", priority=0,
        source="manual", access_token="fixture-" + name, base_url=endpoint,
        model_cooldowns={"model-a": reset, "model-b": time.time() + 60},
    )


def _pooled_run(monkeypatch, context, pool, last, *, reason="rate_limit", provider="anthropic",
                fallback=False, final_response=None):
    agent = SimpleNamespace(provider=provider, model="model-a", base_url=POOL_HERE,
                            _credential_pool=pool, _fallback_activated=fallback)
    result = {"failed": True, "failure_reason": reason, "failure_resets_at": last}
    if final_response is not None:
        result["final_response"] = final_response
    monkeypatch.setattr(session_kanban, "_run_task_turns", lambda *_: result)
    frame = {"policy": {"kanban_json": json.dumps(context)}}
    assert session_kanban.run_worker_turns(agent, frame, []) is result
    assert result["failure_resets_at"] == last
    with kbc.connect() as conn:
        row = conn.execute(
            "SELECT payload FROM task_events WHERE run_id=? AND kind='worker_result'",
            (context["run_id"],),
        ).fetchone()
    return json.loads(row[0])


def _local_throttle(name, now):
    entry = _pool_entry(name, now + 21600)
    entry.model_cooldowns = {}
    entry.last_status = "exhausted"
    entry.last_status_at = time.time()
    entry.last_error_code = 429
    return entry


def _dead_worker(monkeypatch, context):
    """Make the harness's own pid the claimed worker, then let the crash sweep book it."""
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setattr(kb, "_claimer_id", lambda: "private-host:dispatcher")
    return context["task_id"], os.getpid()


@pytest.mark.parametrize("delays", [(7200, 21600), (21600, 7200)])
def test_pooled_worker_holds_until_the_first_account_reopens(tmp_path, monkeypatch, delays):
    """+2h/+6h in either order: the guard holds at +7199s and releases at +7200s."""
    _, context = _bound_claim(tmp_path, monkeypatch)
    now = int(time.time())
    pool = CredentialPool("anthropic", [
        _pool_entry("first", now + delays[0]),
        _pool_entry("last", now + delays[1]),
        _pool_entry("other", now + 120, POOL_THERE),
    ])
    with kbc.connect() as conn:
        tid, pid = _dead_worker(monkeypatch, context)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (pid, tid))
        receipt = _pooled_run(monkeypatch, context, pool, now + delays[1])
        assert receipt["exit_code"] == kb.KANBAN_RATE_LIMIT_EXIT_CODE
        kbd._record_worker_exit(pid, _exited_status(receipt["exit_code"]))
        kbd.detect_crashed_workers(conn)
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "ready"
        assert _run_metadata(conn, context["run_id"])["quota_resets_at"] == now + 7200
        monkeypatch.setattr(time, "time", lambda: now + 7199)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        monkeypatch.setattr(time, "time", lambda: now + 7200)
        assert kbd.check_respawn_guard(conn, tid) is None


@pytest.mark.parametrize("account, model", [(7200, 14400), (14400, 7200), (-1, 14400)])
def test_pooled_worker_waits_for_both_holds_on_the_winning_credential(
    tmp_path, monkeypatch, account, model,
):
    """The later of one credential's account and model holds is its real reopening."""
    _, context = _bound_claim(tmp_path, monkeypatch)
    now = int(time.time())
    first = _pool_entry("first", now + model)
    first.last_status = "exhausted"
    first.last_error_reset_at = now + account
    empty = _pool_entry("empty", now + 60)
    empty.access_token = ""
    pool = CredentialPool("anthropic", [first, empty, _pool_entry("last", now + 18000)])
    assert _pooled_run(monkeypatch, context, pool, now + 18000)["failure_resets_at"] == now + 14400


@pytest.mark.parametrize("case", ["missing", "available", "wrong-endpoint", "wrong-provider",
                                  "past", "invalid", "infinite", "error", "timeout", "last-earlier"])
def test_pooled_worker_keeps_the_last_reset_without_a_route_recovery(tmp_path, monkeypatch, case):
    _, context = _bound_claim(tmp_path, monkeypatch)
    now = int(time.time())
    rows = [_pool_entry("one", now + 7200, POOL_THERE if case == "wrong-endpoint" else POOL_HERE)]
    if case == "available":
        rows.append(_pool_entry("free", now - 1))
    pool = None if case == "missing" else CredentialPool("anthropic", rows)
    bad = {"past": now - 1, "invalid": "unknown", "infinite": float("inf")}
    if case in bad:
        rows[0].model_cooldowns["model-a"] = bad[case]
    if case == "error":
        def unavailable(**_kwargs):
            raise ValueError("bad cooldown")
        monkeypatch.setattr(pool, "next_available_deadline", unavailable)
    last = now + (3600 if case == "last-earlier" else 21600)
    receipt = _pooled_run(monkeypatch, context, pool, last,
                          provider="openai" if case == "wrong-provider" else "anthropic",
                          reason="timeout" if case == "timeout" else "rate_limit")
    assert receipt["failure_resets_at"] == last


@pytest.mark.parametrize("last", [None, "unreadable", 1, float("inf")])
def test_pooled_worker_uses_the_pools_reset_when_the_receipt_has_none(tmp_path, monkeypatch, last):
    _, context = _bound_claim(tmp_path, monkeypatch)
    first = int(time.time()) + 7200
    pool = CredentialPool("anthropic", [_pool_entry("one", first)])
    assert _pooled_run(monkeypatch, context, pool, last)["failure_resets_at"] == first


def test_earlier_local_backoff_leaves_the_card_undated(tmp_path, monkeypatch):
    """A local TTL can reopen before another account's 6h window: stamping the 6h window would
    keep the card benched past the first attempt that could work."""
    _, context = _bound_claim(tmp_path, monkeypatch)
    now = int(time.time())
    pool = CredentialPool("anthropic", [
        _local_throttle("local", now),
        _pool_entry("window", now + 21600),
    ])
    assert _pooled_run(monkeypatch, context, pool, now + 21600).get("failure_resets_at") is None


def test_a_last_reset_before_the_local_backoff_is_kept(tmp_path, monkeypatch):
    """The worker's own future reset wins when it is earlier than the route's retry timer."""
    _, context = _bound_claim(tmp_path, monkeypatch)
    now = int(time.time())
    pool = CredentialPool("anthropic", [
        _local_throttle("local", now),
        _pool_entry("window", now + 21600),
    ])
    assert _pooled_run(monkeypatch, context, pool, now + 600)["failure_resets_at"] == now + 600


def test_reset_sentence_does_not_restore_a_cleared_window(tmp_path, monkeypatch):
    """``Limit resets at ...`` in the worker's text must not re-assert the window an earlier
    local retry timer already beat; the receipt marker keeps the guard on short backoff."""
    _, context = _bound_claim(tmp_path, monkeypatch)
    now = int(time.time())
    line = limit_reset_copy(now + 21600, now=now)
    pool = CredentialPool("anthropic", [
        _local_throttle("local", now),
        _pool_entry("window", now + 21600),
    ])
    with kbc.connect() as conn:
        tid, pid = _dead_worker(monkeypatch, context)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (pid, tid))
        receipt = _pooled_run(
            monkeypatch, context, pool, now + 21600,
            final_response=f"The request was rate limited.\n\n{line}")
        assert receipt.get("failure_resets_at_cleared") is True
        assert "failure_resets_at" not in receipt
        kbd._record_worker_exit(pid, _exited_status(receipt["exit_code"]))
        kbd.detect_crashed_workers(conn)
        assert "quota_resets_at" not in _run_metadata(conn, context["run_id"])
        monkeypatch.setattr(time, "time", lambda: now + 21600 - 1)
        assert kbd.check_respawn_guard(conn, tid) is None


def test_fallback_activated_worker_keeps_its_undated_reset(tmp_path, monkeypatch):
    """The attached pool serves the fallback route; its 6h window must not date the card."""
    _, context = _bound_claim(tmp_path, monkeypatch)
    now = int(time.time())
    pool = CredentialPool("anthropic", [_pool_entry("fallback", now + 21600)])
    assert "failure_resets_at" not in _pooled_run(monkeypatch, context, pool, None, fallback=True)


@pytest.mark.parametrize("kind", ["account", "transient", "quota", "entitlement"])
def test_pooled_worker_does_not_turn_a_local_backoff_into_a_reset(tmp_path, monkeypatch, kind):
    """A local retry timer is not a provider reset: leave the undated receipt to backoff."""
    _, context = _bound_claim(tmp_path, monkeypatch)
    entry = _pool_entry("only", time.time() + 30)
    pool = CredentialPool("anthropic", [entry])
    if kind == "account":
        entry.model_cooldowns = {}
        pool._mark_exhausted(entry, 429, {}, persist=False, failure_reason="rate_limit")
    else:
        entry.model_cooldown_kinds = {"model-a": kind}
    assert pool.next_available_at(model="model-a") is not None
    assert _pooled_run(monkeypatch, context, pool, None).get("failure_resets_at") is None
