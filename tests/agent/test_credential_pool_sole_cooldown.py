"""Sole-credential cooldown: a pool with nothing to rotate to should not bench
its only key for an hour on a transient throttle (429/403/5xx).

Regression for the case where removing fallbacks / running a single API key
turned a transient rate-limit into an hour of hard failures.
"""

from __future__ import annotations

import json
import time

def _write_auth_store(tmp_path, payload: dict) -> None:
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

def _entry(
    error_code: int,
    *,
    age_seconds: float,
    cred_id: str = "cred-1",
    priority: int = 0,
    failure_reason: str | None = None,
    access_token: str = "***",
) -> dict:
    entry = {
        "id": cred_id,
        "label": cred_id,
        "auth_type": "api_key",
        "priority": priority,
        "source": "manual",
        "access_token": access_token,
        "base_url": "https://openrouter.ai/api/v1",
        "last_status": "exhausted",
        "last_status_at": time.time() - age_seconds,
        "last_error_code": error_code,
    }
    if failure_reason is not None:
        entry["failure_reason"] = failure_reason
    return entry

def _load(tmp_path, monkeypatch, entries: list[dict]):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    _write_auth_store(
        tmp_path,
        {"version": 1, "credential_pool": {"openrouter": entries}},
    )
    from agent.credential_pool import load_pool

    return load_pool("openrouter")

def test_sole_credential_429_recovers_after_short_cooldown(tmp_path, monkeypatch):
    """A single 429-throttled key recovers within ~1 min, not 1 hour.

    Exhausted 90s ago: under the old 1-hour TTL this stays benched (and a
    single-key pool would have nothing to return); the sole-credential short
    cooldown lets it recover.
    """
    pool = _load(tmp_path, monkeypatch, [_entry(429, age_seconds=90)])
    entry = pool.select()
    assert entry is not None
    assert entry.id == "cred-1"
    assert entry.last_status == "ok"

def test_sole_credential_403_recovers_after_short_cooldown(tmp_path, monkeypatch):
    """403 (edge-throttle variant, hits the catch-all default TTL) also recovers."""
    pool = _load(tmp_path, monkeypatch, [_entry(403, age_seconds=90)])
    entry = pool.select()
    assert entry is not None
    assert entry.last_status == "ok"

def test_sole_credential_billing_403_keeps_full_bench(tmp_path, monkeypatch):
    """A 403 classified as BILLING must keep the full bench, not the 60s cooldown.

    Providers overload 403: OpenRouter returns it for `key limit exceeded` and
    xAI for a spending-limit block, both of which `error_classifier` maps to
    FailoverReason.billing. Status alone can't tell those from an edge
    throttle, so retrying a spent account every 60s just re-fails forever.
    The classified reason rides along on the entry and wins over the status.
    """
    pool = _load(
        tmp_path,
        monkeypatch,
        [_entry(403, age_seconds=90, failure_reason="billing")],
    )
    assert pool.has_available() is False
    assert pool.select() is None

def test_sole_credential_402_keeps_full_bench(tmp_path, monkeypatch):
    """402 (billing/quota) is genuine exhaustion — a quick retry can't help, so
    the sole-credential short cooldown must NOT apply."""
    pool = _load(tmp_path, monkeypatch, [_entry(402, age_seconds=90)])
    assert pool.has_available() is False
    assert pool.select() is None

def test_sole_credential_next_available_at_uses_short_cooldown(tmp_path, monkeypatch):
    """next_available_at must also honour the sole-credential short cooldown.

    Without this, the fallback restore gate in agent_runtime_helpers waits an
    hour for a 60s cooldown, keeping the agent on a fallback provider far
    longer than necessary.
    """
    from agent.credential_pool import EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS

    pool = _load(tmp_path, monkeypatch, [_entry(429, age_seconds=10)])
    next_at = pool.next_available_at()
    assert next_at is not None
    # Should be ~60s from exhaustion, not ~3600s.  The entry was exhausted 10s
    # ago, so the remaining wait is ~50s.
    remaining = next_at - time.time()
    assert remaining < EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS, (
        f"next_available_at returned {remaining:.0f}s remaining — expected < "
        f"{EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS}s (sole-credential cooldown)"
    )
    assert remaining < 300, (
        f"next_available_at returned {remaining:.0f}s — should be seconds, not hours"
    )

def test_multi_key_429_keeps_full_bench(tmp_path, monkeypatch):
    """With more than one distinct live key there IS something to rotate to, so the
    short cooldown must not kick in — both recently-throttled keys stay benched."""
    pool = _load(
        tmp_path,
        monkeypatch,
        [
            _entry(429, age_seconds=90, cred_id="cred-1", priority=0, access_token="test-key-1"),
            _entry(429, age_seconds=90, cred_id="cred-2", priority=1, access_token="test-key-2"),
        ],
    )
    assert pool.has_available() is False
    assert pool.select() is None


def test_twin_entries_sharing_one_key_429_recovers_after_short_cooldown(tmp_path, monkeypatch):
    """Two rows sharing one key are one rotation option, not two (#169551)."""
    from agent.credential_pool import EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS
    from agent.credential_pool_selection import eligible_pool_entries

    pool = _load(tmp_path, monkeypatch, [
        _entry(429, age_seconds=90, cred_id="explicit", priority=0, access_token="test-shared-key"),
        _entry(429, age_seconds=90, cred_id="twin", priority=1, access_token="test-shared-key"),
    ])
    assert len(eligible_pool_entries(pool.entries())) == 2
    assert pool.has_available()
    entry = pool.select()
    assert entry is not None and entry.last_status == "ok"

    recent = _load(tmp_path, monkeypatch, [
        _entry(429, age_seconds=10, cred_id="explicit", priority=0, access_token="test-shared-key"),
        _entry(429, age_seconds=10, cred_id="twin", priority=1, access_token="test-shared-key"),
    ])
    next_at = recent.next_available_at()
    assert next_at is not None
    assert 0 < next_at - time.time() < EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS


def test_twin_entries_repeated_transient_throttle_uses_sole_cap(tmp_path, monkeypatch):
    """The second transient strike would otherwise bench both rows for two minutes."""
    from agent.credential_pool import EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS
    from agent.credential_pool_selection import eligible_pool_entries

    token = "test-shared-key"
    rows = [
        _entry(429, age_seconds=90, cred_id="explicit", priority=0, access_token=token),
        _entry(429, age_seconds=90, cred_id="twin", priority=1, access_token=token),
    ]
    for row in rows:
        row.update(cooldown_kind="transient", transient_strikes=1, transient_at=time.time() - 90)
    pool = _load(tmp_path, monkeypatch, rows)
    assert pool.select() is not None
    real_time = time.time
    offset = [0.0]
    monkeypatch.setattr(time, "time", lambda: real_time() + offset[0])
    pool.mark_exhausted_and_rotate(
        status_code=429, api_key_hint=token,
        error_context={"message": "Too many requests"}, failure_reason="rate_limit",
    )
    assert all(entry.transient_strikes == 2 for entry in pool.entries())
    assert not eligible_pool_entries(pool.entries())
    assert pool.select() is None
    offset[0] += EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS + 1
    assert len(eligible_pool_entries(pool.entries())) == 2
    assert pool.select() is not None


def test_twin_entries_keep_billing_bench_and_explicit_provider_reset(tmp_path, monkeypatch):
    """Counting twins as one does not lift a confirmed billing bench or provider reset."""
    from agent.credential_pool_selection import eligible_pool_entries

    for error_code, failure_reason, reset_at in ((402, "billing", None), (429, None, time.time() + 600)):
        rows = [
            _entry(error_code, age_seconds=90, cred_id="explicit", priority=0,
                   access_token="test-shared-key", failure_reason=failure_reason),
            _entry(error_code, age_seconds=90, cred_id="twin", priority=1,
                   access_token="test-shared-key", failure_reason=failure_reason),
        ]
        if reset_at is not None:
            for row in rows:
                row["last_error_reset_at"] = reset_at
        pool = _load(tmp_path, monkeypatch, rows)
        assert not eligible_pool_entries(pool.entries())
        assert pool.select() is None


def test_keyless_live_entries_fall_back_to_entry_counting():
    """Absent runtime keys must not collapse into one rotation option."""
    from agent.credential_pool import PooledCredential
    from agent.credential_pool_selection import sole_credential

    rows = [
        PooledCredential.from_dict("openrouter", _entry(429, age_seconds=90, cred_id="empty-1", access_token="")),
        PooledCredential.from_dict("openrouter", _entry(429, age_seconds=90, cred_id="empty-2", access_token="")),
    ]
    assert not sole_credential(rows)


# ── #82154: UNVERIFIED billing must not keep the one-hour bench ──────────────
# Anthropic's "out of extra usage" 400 is ambiguous: the same body is returned
# when the server-side content filter rejects part of the request, leaving the
# credential perfectly healthy. An hour-long bench on that verdict blocks a
# healthy key and (sole-credential case) replays the stored error for the full
# hour — making a real fix look like it did not work.

def test_sole_credential_unverified_billing_400_recovers_quickly(tmp_path, monkeypatch):
    """An unverified billing 400 gets the short transient cooldown, not the
    one-hour billing bench."""
    pool = _load(
        tmp_path,
        monkeypatch,
        [_entry(400, age_seconds=90, failure_reason="billing_unverified")],
    )
    entry = pool.select()
    assert entry is not None
    assert entry.last_status == "ok"

def test_multi_key_unverified_billing_400_recovers_quickly(tmp_path, monkeypatch):
    """The short cooldown applies regardless of pool size: a content-filter
    rejection fails identically on EVERY credential, so benching each rotated
    key for an hour would take the whole pool offline for nothing."""
    pool = _load(
        tmp_path,
        monkeypatch,
        [
            _entry(400, age_seconds=90, cred_id="cred-1", priority=0,
                   failure_reason="billing_unverified"),
            _entry(400, age_seconds=90, cred_id="cred-2", priority=1,
                   failure_reason="billing_unverified"),
        ],
    )
    entry = pool.select()
    assert entry is not None
    assert entry.last_status == "ok"

def test_unverified_billing_ttl_values(tmp_path, monkeypatch):
    """Direct TTL contract: confirmed billing keeps the full bench; a true 402
    wins over a stray unverified tag."""
    from agent.credential_pool import EXHAUSTED_TTL_DEFAULT_SECONDS, _exhausted_ttl

    assert (
        _exhausted_ttl(400, sole_credential=True, failure_reason="billing")
        == EXHAUSTED_TTL_DEFAULT_SECONDS
    )
    assert (
        _exhausted_ttl(402, sole_credential=True, failure_reason="billing_unverified")
        == EXHAUSTED_TTL_DEFAULT_SECONDS
    )
