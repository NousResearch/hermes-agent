"""A per-model cooldown's kind is recorded, never inferred from the time it has left (#156399).

A year-long entitlement bench ("this plan lacks the model") must keep sparing model-less callers
(usage reader, status, diagnostics) for its whole life, across a persist round-trip.
"""
import json
import time

import pytest

from agent.credential_pool_model_cooldowns import COOLDOWN_KIND_ENTITLEMENT, model_cooldown_until

CODEX_MODEL = "gpt-5.3-codex"
FAKE_KEY_A = "fixture-a"


@pytest.fixture
def pool(tmp_path, monkeypatch):
    root = tmp_path / "hermes-root"
    root.mkdir()
    (tmp_path / "fakehome").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
    (root / "auth.json").write_text(json.dumps({"credential_pool": {"openai-codex": [
        {"id": "cred-0", "label": "acct-0", "auth_type": "oauth", "priority": 0, "source": "manual",
         "access_token": FAKE_KEY_A, "refresh_token": "rt-0", "expires_at_ms": 4_000_000_000_000},
    ]}}))
    from agent.credential_pool import load_pool
    return load_pool("openai-codex")


def _advance_clock(monkeypatch, seconds):
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + seconds)


@pytest.mark.parametrize("days_later", [183, 300, 364])
def test_entitlement_kind_holds_for_the_whole_bench(pool, monkeypatch, days_later):
    """The kind is recorded, not inferred from time left, so late in its year the bench
    still spares model-less callers and still blocks its own model."""
    pool.mark_exhausted_and_rotate(
        status_code=400, api_key_hint=FAKE_KEY_A, credential_id="cred-0", failure_reason="model_entitlement",
        model=CODEX_MODEL,
    )
    assert pool.entries()[0].model_cooldown_kinds == {CODEX_MODEL: COOLDOWN_KIND_ENTITLEMENT}
    from agent.credential_pool import load_pool
    reloaded = load_pool("openai-codex")  # the kind survives a persist round-trip
    _advance_clock(monkeypatch, days_later * 24 * 3600)
    entry = reloaded.entries()[0]
    assert model_cooldown_until(entry, None) is None
    assert reloaded.peek() is not None
    assert model_cooldown_until(entry, CODEX_MODEL) is not None
    assert reloaded.select(model=CODEX_MODEL) is None
    assert reloaded.limit_state([CODEX_MODEL]) is None  # not a window: the picker says nothing


def _seed_benched_row(pool_fixture_root, now):
    (pool_fixture_root / "auth.json").write_text(json.dumps({"credential_pool": {"openai-codex": [
        {"id": "cred-0", "label": "acct-0", "auth_type": "oauth", "priority": 0, "source": "manual",
         "access_token": FAKE_KEY_A, "refresh_token": "rt-0", "expires_at_ms": 4_000_000_000_000,
         "model_cooldowns": {CODEX_MODEL: now + 300 * 86400},
         "model_cooldown_kinds": {CODEX_MODEL: COOLDOWN_KIND_ENTITLEMENT},
         "last_status": "exhausted", "last_status_at": now - 60, "last_error_code": 429,
         "last_error_reset_at": now + 3600},
    ]}}))


def test_reset_elsewhere_leaves_no_orphan_kind_on_save(pool, tmp_path):
    """A live pool adopting another writer's `hermes auth reset` drops the cleared cooldowns' kinds
    with them, so its next save never writes an orphan entitlement kind back."""
    from agent.credential_pool import load_pool
    from hermes_cli.auth import read_credential_pool

    _seed_benched_row(tmp_path / "hermes-root", time.time())
    live = load_pool("openai-codex")
    assert live.reclaim("cred-0", model=CODEX_MODEL) is None
    load_pool("openai-codex").reset_statuses()  # another writer resets the login
    assert live.reclaim("cred-0", model=CODEX_MODEL) is not None
    live._persist()
    row = read_credential_pool("openai-codex")[0]
    assert not row.get("model_cooldowns")
    assert not row.get("model_cooldown_kinds")
    assert not live.entries()[0].model_cooldown_kinds
