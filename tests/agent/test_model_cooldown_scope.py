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
