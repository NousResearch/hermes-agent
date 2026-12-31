"""A model cooldown benches one model on a login, never the login itself (#156377, #127917).

Real ``agent.credential_pool`` against a real temp auth store.
"""
import json
import time

import pytest

ENTITLED = "gpt-5.5"
FOREIGN = "claude-opus-4-6"


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "hermes-root"
    root.mkdir()
    (tmp_path / "fakehome").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("HERMES_HOME", str(root))
    import hermes_constants
    hermes_constants._default_hermes_root_memo = None  # type: ignore[attr-defined]
    return root


def _codex_row(token, cooldowns, source="manual:device_code"):
    return {"id": "acct", "label": "acct", "auth_type": "oauth", "priority": 0, "source": source,
            "access_token": token, "refresh_token": "rt-" + token,
            "base_url": "https://chatgpt.com/backend-api/codex", "model_cooldowns": cooldowns}


def test_entitlement_bench_refuses_only_its_model(home):
    """One entitlement 400 for another vendor's model used to make a model-less caller (status,
    usage, diagnostics) see no Codex login for a year."""
    (home / "auth.json").write_text(json.dumps(
        {"version": 1, "credential_pool": {"openai-codex": [_codex_row("tok-a", {})]}}))
    from agent.credential_pool import load_pool

    pool = load_pool("openai-codex")
    pool.mark_exhausted_and_rotate(
        status_code=400, failure_reason="model_entitlement", model=FOREIGN,
        error_context={"message": f"The '{FOREIGN}' model is not supported when using Codex with a ChatGPT account."})

    fresh = load_pool("openai-codex")
    assert fresh.entries()[0].model_cooldowns[FOREIGN] > time.time() + 300 * 86400  # the bench itself stays
    assert fresh.select(model=FOREIGN) is None
    assert fresh.has_available() and fresh.select() is not None
    assert fresh.select(model=ENTITLED) is not None


def test_rate_window_is_capped_at_the_longest_real_window(home):
    """A 429 naming a reset months out benches the model for at most eight days."""
    from agent.credential_pool_model_cooldowns import MODEL_WINDOW_COOLDOWN_CAP_SECONDS

    key = "sk-ant-api03-synthetic-test-key-0000"
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": [{
        "id": "seat", "label": "seat", "auth_type": "api_key", "priority": 0, "source": "manual",
        "access_token": key}]}}))
    from agent.credential_pool import load_pool

    pool = load_pool("anthropic")
    pool.mark_exhausted_and_rotate(
        status_code=429, api_key_hint=key, failure_reason="rate_limit", model="claude-sonnet-4-5",
        error_context={"message": "rate limit", "reset_at": time.time() + 90 * 86400})
    until = pool.entries()[0].model_cooldowns["claude-sonnet-4-5"]
    assert until <= time.time() + MODEL_WINDOW_COOLDOWN_CAP_SECONDS
    assert pool.select() is None  # a model-less caller still honours a rate window


def test_relogin_clears_the_model_bench(home):
    """A completed login writes a fresh token pair to the singleton; the seeded row used to keep (and
    the disk merge re-apply) its year-long bench, so re-login did not help."""
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "active_provider": "openai-codex",
        "providers": {"openai-codex": {"tokens": {"access_token": "tok-new", "refresh_token": "rt-new"},
                                       "auth_mode": "chatgpt"}},
        "credential_pool": {"openai-codex": [
            _codex_row("tok-old", {ENTITLED: time.time() + 365 * 86400}, source="device_code")]}}))
    from agent.credential_pool import load_pool

    assert load_pool("openai-codex").select(model=ENTITLED) is not None
    rows = json.loads((home / "auth.json").read_text())["credential_pool"]["openai-codex"]
    assert not any(row.get("model_cooldowns") for row in rows)


def test_unchanged_token_keeps_the_model_bench(home):
    """Control: an ordinary reload (same token on both sides) keeps the bench."""
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "active_provider": "openai-codex",
        "providers": {"openai-codex": {"tokens": {"access_token": "tok-old", "refresh_token": "rt-tok-old"},
                                       "auth_mode": "chatgpt"}},
        "credential_pool": {"openai-codex": [
            _codex_row("tok-old", {ENTITLED: time.time() + 365 * 86400}, source="device_code")]}}))
    from agent.credential_pool import load_pool

    pool = load_pool("openai-codex")
    assert pool.select(model=ENTITLED) is None
    assert pool.select(model="gpt-5.4") is not None


def test_replaced_env_key_drops_the_old_keys_model_bench(home, monkeypatch):
    """A borrowed env row is stored without its secret, only a fingerprint: a new key in the env is a
    new credential, and the disk merge must not copy the old key's bench back onto it."""
    from agent.credential_pool import load_pool

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-synthetic-old-key-0000")
    pool = load_pool("anthropic")
    pool.mark_exhausted_and_rotate(
        status_code=429, api_key_hint="sk-ant-api03-synthetic-old-key-0000", failure_reason="rate_limit",
        model="claude-sonnet-4-5", error_context={"message": "rate limit"})
    assert load_pool("anthropic").select(model="claude-sonnet-4-5") is None

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-synthetic-new-key-0000")
    load_pool("anthropic")  # the reload that notices the new key and persists the cleared row
    assert load_pool("anthropic").select(model="claude-sonnet-4-5") is not None


def test_monthly_usage_allowance_keeps_its_reset(home):
    """A usage-window bench is a plan allowance that can be monthly: its reset stands; only 429 windows cap at 8 days."""
    (home / "auth.json").write_text(json.dumps(
        {"version": 1, "credential_pool": {"openai-codex": [_codex_row("tok-a", {})]}}))
    from agent.credential_pool import load_pool
    from agent.credential_pool_model_cooldowns import FAILURE_REASON_USAGE_WINDOW

    reset = time.time() + 20 * 86400
    pool = load_pool("openai-codex")
    pool.mark_exhausted_and_rotate(status_code=402, failure_reason=FAILURE_REASON_USAGE_WINDOW, model=ENTITLED,
                                   error_context={"message": "monthly allowance spent", "reset_at": reset})
    assert pool.entries()[0].model_cooldowns[ENTITLED] == pytest.approx(reset, abs=5)
    assert pool.select() is None  # still a window: a model-less caller honours it


def test_stale_writer_keeps_a_replaced_keys_model_cooldown(home, monkeypatch):
    """Two pools on one store: B (the replaced env key) records a 429 model cooldown; A, loaded
    before the key changed, then only moves a row. A's write must not read B's newer fingerprint
    as a fresh login of its own and erase B's cooldown."""
    from agent.credential_pool import load_pool

    old, new, model = "sk-ant-api03-synthetic-old-key-0000", "sk-ant-api03-synthetic-new-key-0000", "claude-sonnet-4-5"
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": [{
        "id": "seat", "label": "seat", "auth_type": "api_key", "priority": 0, "source": "manual",
        "access_token": "sk-ant-api03-synthetic-seat-key-0000"}]}}))
    monkeypatch.setenv("ANTHROPIC_API_KEY", old)
    stale = load_pool("anthropic")
    env_id = next(e.id for e in stale.entries() if e.source == "env:ANTHROPIC_API_KEY")

    monkeypatch.setenv("ANTHROPIC_API_KEY", new)
    fresh = load_pool("anthropic")
    fresh.mark_exhausted_and_rotate(status_code=429, api_key_hint=new, credential_id=env_id,
                                    failure_reason="rate_limit", model=model, error_context={"message": "rate limit"})

    stale.move_entry(env_id, 0)  # a priority-only change, persisted from the stale snapshot
    row = next(r for r in json.loads((home / "auth.json").read_text())["credential_pool"]["anthropic"]
               if r["id"] == env_id)
    assert (row.get("model_cooldowns") or {}).get(model, 0) > time.time()
    assert next(e for e in load_pool("anthropic").entries() if e.id == env_id).model_cooldowns.get(model)


def test_writer_that_replaced_the_key_still_drops_the_old_bench(home, monkeypatch):
    """Control for the stale-writer rule: the pool that itself read the old key and saw the new one is a re-login."""
    from agent.credential_pool import load_pool

    model = "claude-sonnet-4-5"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-synthetic-old-key-0000")
    pool = load_pool("anthropic")
    pool.mark_exhausted_and_rotate(status_code=429, api_key_hint="sk-ant-api03-synthetic-old-key-0000",
                                   failure_reason="rate_limit", model=model, error_context={"message": "rate limit"})
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-synthetic-new-key-0000")
    relogged = load_pool("anthropic")
    relogged.move_entry(relogged.entries()[0].id, 0)
    assert load_pool("anthropic").select(model=model) is not None


def _twin_seats(home, **twin_fields):
    """Two rows backed by one key; *twin_fields* preloads the second row's benches."""
    seats = [{"id": name, "label": name, "auth_type": "api_key", "priority": priority, "source": "manual",
              "access_token": "fake-shared-key"} for priority, name in enumerate(("seat", "twin"))]
    seats[1].update(twin_fields)
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": seats}}))


def _refuse(pool, reason):
    pool.mark_exhausted_and_rotate(
        status_code=429 if reason == "rate_limit" else 400, api_key_hint="fake-shared-key", credential_id="seat",
        failure_reason=reason, model="claude-sonnet-4-5", error_context={"message": reason})


@pytest.mark.parametrize("order", [("model_entitlement", "rate_limit"), ("rate_limit", "model_entitlement")])
def test_bench_kind_follows_the_expiry_that_wins(home, order):
    """A 429 still in flight when the entitlement rejection lands keeps the year-long expiry, so it must
    not relabel it a window: a model-less caller would then refuse the whole login for a year."""
    _twin_seats(home)
    from agent.credential_pool import load_pool
    from agent.credential_pool_errors import COOLDOWN_KIND_ENTITLEMENT

    pool = load_pool("anthropic")
    for reason in order:
        _refuse(pool, reason)

    fresh = load_pool("anthropic")
    assert [e.id for e in fresh.entries()] == ["seat", "twin"]
    for entry in fresh.entries():
        assert entry.model_cooldowns["claude-sonnet-4-5"] > time.time() + 300 * 86400
        assert entry.model_cooldown_kinds["claude-sonnet-4-5"] == COOLDOWN_KIND_ENTITLEMENT
    assert fresh.select() is not None
    assert fresh.select(model="claude-sonnet-4-5") is None


@pytest.mark.parametrize("stored_kind", [True, False], ids=["with-kind", "kindless-legacy-row"])
def test_late_429_leaves_a_same_key_rows_longer_bench_labelled(home, stored_kind):
    """Each row sharing the key decides for itself: the clean row takes the 429, the row already benched
    for a year keeps reading as an entitlement, whether or not its kind was ever recorded."""
    from agent.credential_pool_errors import COOLDOWN_KIND_ENTITLEMENT

    until = time.time() + 365 * 86400
    kinds = {"model_cooldown_kinds": {"claude-sonnet-4-5": COOLDOWN_KIND_ENTITLEMENT}} if stored_kind else {}
    _twin_seats(home, model_cooldowns={"claude-sonnet-4-5": until}, **kinds)
    from agent.credential_pool import load_pool
    from agent.credential_pool_model_cooldowns import is_entitlement_bench

    _refuse(load_pool("anthropic"), "rate_limit")

    seat, twin = load_pool("anthropic").entries()
    assert seat.model_cooldowns["claude-sonnet-4-5"] < until
    assert not is_entitlement_bench(seat, "claude-sonnet-4-5", seat.model_cooldowns["claude-sonnet-4-5"], time.time())
    assert twin.model_cooldowns["claude-sonnet-4-5"] == pytest.approx(until)
    assert is_entitlement_bench(twin, "claude-sonnet-4-5", until, time.time())
