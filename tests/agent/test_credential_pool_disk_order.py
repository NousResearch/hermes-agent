"""A long-lived pool's runtime writes must not revert a newer pool order on disk.

Every pool flush rewrites each row it holds, ``priority`` included. A process that loaded the
pool before another runtime rotated it (round robin) or before the operator reordered it
(``hermes auth priority``) would otherwise put its stale order back on its next cooldown write.
Deliberate reorders (``move_entry``, a round-robin pick) stay authoritative.
"""

import base64
import json
import threading
import time

import pytest

IDS = ("alpha", "beta", "gamma")
OPERATOR_ORDER = [("gamma", 0), ("alpha", 1), ("beta", 2)]


def _row(cid: str, priority: int) -> dict:
    return {"id": cid, "label": cid, "priority": priority, "auth_type": "api_key",
            "source": "manual", "access_token": f"key-{cid}"}


def _seed(home, provider: str, ids=IDS) -> None:
    (home / "auth.json").write_text(json.dumps(
        {"version": 1, "credential_pool": {provider: [_row(cid, i) for i, cid in enumerate(ids)]}}))


def _rows(home, provider: str) -> list[dict]:
    return json.loads((home / "auth.json").read_text())["credential_pool"][provider]


def _disk_order(home, provider: str) -> list[tuple[str, int]]:
    return sorted(((r["id"], r["priority"]) for r in _rows(home, provider)), key=lambda p: p[1])


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A root home holding three Anthropic API keys, and a named profile that borrows them."""
    monkeypatch.setenv("HOME", str(tmp_path))  # keep host ~/.claude credentials out of the pool
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    root = tmp_path / "hermes"
    (root / "profiles" / "forge").mkdir(parents=True)
    for home in (root, root / "profiles" / "forge"):
        (home / "config.yaml").write_text("")
    monkeypatch.setenv("HERMES_HOME", str(root))
    _seed(root, "anthropic")
    return root


@pytest.mark.parametrize("stale_home", ["", "profiles/forge"], ids=["owned", "borrowed-root"])
def test_stale_cooldown_write_keeps_operator_reorder(root, monkeypatch, stale_home):
    from agent.credential_pool import load_pool

    monkeypatch.setenv("HERMES_HOME", str(root / stale_home))
    stale = load_pool("anthropic")  # a long-running gateway, loaded before the reorder
    monkeypatch.setenv("HERMES_HOME", str(root))
    load_pool("anthropic").move_entry("gamma", 0)  # `hermes auth priority anthropic gamma 1`
    monkeypatch.setenv("HERMES_HOME", str(root / stale_home))

    next_entry = stale.mark_exhausted_and_rotate(status_code=429, credential_id="alpha")

    assert _disk_order(root, "anthropic") == OPERATOR_ORDER
    assert next(r for r in _rows(root, "anthropic") if r["id"] == "alpha")["last_status"] == "exhausted"
    # The stale pool follows the operator's order from this write on, in memory too.
    assert next_entry.id == "gamma"
    assert [e.id for e in stale.entries()] == ["gamma", "alpha", "beta"]
    assert stale.select().id == "gamma"
    assert _disk_order(root, "anthropic") == OPERATOR_ORDER


def test_stale_cooldown_write_keeps_concurrent_round_robin_order(root):
    from agent.credential_pool import load_pool

    _seed(root, "openrouter", ids=("cred-1", "cred-2"))
    (root / "config.yaml").write_text("credential_pool_strategies:\n  openrouter: round_robin\n")
    rotating = load_pool("openrouter")
    stale = load_pool("openrouter")

    assert rotating.select().id == "cred-1"
    assert _disk_order(root, "openrouter") == [("cred-2", 0), ("cred-1", 1)]

    stale.mark_exhausted_and_rotate(status_code=429, credential_id="cred-1")

    assert _disk_order(root, "openrouter") == [("cred-2", 0), ("cred-1", 1)]
    assert next(r for r in _rows(root, "openrouter") if r["id"] == "cred-1")["last_status"] == "exhausted"


def test_explicit_move_entry_from_stale_pool_still_writes_its_order(root):
    from agent.credential_pool import load_pool

    stale = load_pool("anthropic")
    load_pool("anthropic").move_entry("gamma", 0)

    stale.move_entry("beta", 0)  # the later deliberate reorder wins, as one consistent order

    assert _disk_order(root, "anthropic") == [("beta", 0), ("alpha", 1), ("gamma", 2)]
    assert [e.id for e in stale.entries()] == ["beta", "alpha", "gamma"]


def test_round_robin_pick_still_rotates_disk_order(root):
    from agent.credential_pool import load_pool

    _seed(root, "openrouter", ids=("cred-1", "cred-2", "cred-3"))
    (root / "config.yaml").write_text("credential_pool_strategies:\n  openrouter: round_robin\n")
    pool = load_pool("openrouter")

    assert [pool.select().id for _ in range(4)] == ["cred-1", "cred-2", "cred-3", "cred-1"]
    assert _disk_order(root, "openrouter") == [("cred-2", 0), ("cred-3", 1), ("cred-1", 2)]


def _jwt(account: str, expires_in: float) -> str:
    def part(payload: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")

    claims = {"exp": time.time() + expires_in, "sub": account,
              "https://api.openai.com/auth": {"chatgpt_account_id": account}}
    return f"{part({'alg': 'none'})}.{part(claims)}.sig"


def _operator_moves_gamma_first(home, provider: str) -> None:
    """Another process's `hermes auth priority <provider> gamma 1`, written straight to the store."""
    store = json.loads((home / "auth.json").read_text())
    order = dict(OPERATOR_ORDER)
    for row in store["credential_pool"][provider]:
        row["priority"] = order.get(row["id"], row["priority"])
    (home / "auth.json").write_text(json.dumps(store))


@pytest.mark.parametrize("stale_home", ["", "profiles/forge"], ids=["owned", "borrowed-root"])
def test_contended_refresh_save_keeps_operator_reorder(root, monkeypatch, stale_home):
    """A refresh that finds the pool lock taken saves the rotated pair without it; that save keeps the order too."""
    import hermes_cli.auth as auth_mod
    from agent.credential_pool import load_pool

    store = json.loads((root / "auth.json").read_text())
    store["credential_pool"]["openai-codex"] = [
        {"id": cid, "label": cid, "priority": i, "auth_type": "oauth", "source": "manual:device_code",
         "access_token": _jwt(cid, 7200), "refresh_token": f"rt-{cid}"} for i, cid in enumerate(IDS)]
    (root / "auth.json").write_text(json.dumps(store))
    monkeypatch.setenv("HERMES_HOME", str(root / stale_home))
    stale = load_pool("openai-codex")  # a long-running gateway, loaded before the reorder
    _operator_moves_gamma_first(root, "openai-codex")
    held, release, unlocked_saves = threading.Event(), threading.Event(), []

    def hold_pool_lock():  # another session of this process is selecting when the POST returns
        with stale._lock:
            held.set()
            release.wait(10)

    def fake_refresh(access_token, refresh_token, **_kw):
        threading.Thread(target=hold_pool_lock, daemon=True).start()
        assert held.wait(10)
        return {"access_token": _jwt("alpha", 7200), "refresh_token": refresh_token + "-next"}

    save_unlocked = stale._save_rotation_unlocked

    def spy(*args, **kwargs):
        try:
            save_unlocked(*args, **kwargs)
            unlocked_saves.append(_disk_order(root, "openai-codex"))
        finally:
            release.set()

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", fake_refresh)
    monkeypatch.setattr(stale, "_save_rotation_unlocked", spy)

    refreshed = stale._refresh_entry(next(e for e in stale.entries() if e.id == "alpha"), force=True)

    assert refreshed is not None and refreshed.refresh_token == "rt-alpha-next"
    assert next(r for r in _rows(root, "openai-codex") if r["id"] == "alpha")["refresh_token"] == "rt-alpha-next"
    assert unlocked_saves == [OPERATOR_ORDER]  # the save made without the pool lock
    assert _disk_order(root, "openai-codex") == OPERATOR_ORDER
    assert [e.id for e in stale.entries()] == ["gamma", "alpha", "beta"]


@pytest.mark.parametrize("stale_home", ["", "profiles/forge"], ids=["owned", "borrowed-root"])
def test_select_after_expired_cooldown_follows_operator_reorder(root, monkeypatch, stale_home):
    """Lifting an elapsed cooldown writes the pool; the pick that follows uses the order that write kept."""
    from agent.credential_pool import load_pool

    store = json.loads((root / "auth.json").read_text())
    store["credential_pool"]["anthropic"][0].update(
        last_status="exhausted", last_status_at=time.time() - 7 * 86400, last_error_code=429)
    (root / "auth.json").write_text(json.dumps(store))
    monkeypatch.setenv("HERMES_HOME", str(root / stale_home))
    stale = load_pool("anthropic")
    assert next((e.id, e.last_status) for e in stale.entries()) == ("alpha", "exhausted")
    _operator_moves_gamma_first(root, "anthropic")

    assert stale.select().id == "gamma"

    assert [e.id for e in stale.entries()] == ["gamma", "alpha", "beta"]
    assert _disk_order(root, "anthropic") == OPERATOR_ORDER
    assert next(r for r in _rows(root, "anthropic") if r["id"] == "alpha")["last_status"] == "ok"


def test_env_seed_on_load_keeps_concurrent_operator_reorder(root, monkeypatch):
    """Seeding an env key on load is not a reorder: a move made between the read and the seed write stays."""
    import agent.credential_pool.seeding as pool_mod

    _seed(root, "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env-seeded")
    seed_from_env = pool_mod._seed_from_env

    def seed_then_operator_moves(provider, entries, *, offline=False):
        result = seed_from_env(provider, entries, offline=offline)
        _operator_moves_gamma_first(root, provider)  # lands after load_pool read the rows
        return result

    monkeypatch.setattr(pool_mod, "_seed_from_env", seed_then_operator_moves)

    pool = pool_mod.load_pool("openrouter")

    seeded = [r["id"] for r in _rows(root, "openrouter") if r.get("source") == "env:OPENROUTER_API_KEY"]
    assert len(seeded) == 1
    assert _disk_order(root, "openrouter") == [*OPERATOR_ORDER, (seeded[0], 3)]
    assert [e.id for e in pool.entries()] == ["gamma", "alpha", "beta", seeded[0]]


def test_prune_on_load_keeps_concurrent_operator_reorder(root, monkeypatch):
    """Dropping a seeded row whose backing login is gone still removes it, without undoing a concurrent move."""
    import agent.credential_pool.seeding as pool_mod

    store = json.loads((root / "auth.json").read_text())
    store["credential_pool"]["anthropic"].append(  # seeded from a ~/.hermes/.anthropic_oauth.json that is gone
        {**_row("gone", 3), "auth_type": "oauth", "source": "hermes_pkce", "refresh_token": "rt-gone"})
    (root / "auth.json").write_text(json.dumps(store))
    seed_from_env = pool_mod._seed_from_env

    def seed_then_operator_moves(provider, entries, *, offline=False):
        result = seed_from_env(provider, entries, offline=offline)
        _operator_moves_gamma_first(root, provider)
        return result

    monkeypatch.setattr(pool_mod, "_seed_from_env", seed_then_operator_moves)

    pool = pool_mod.load_pool("anthropic")

    assert _disk_order(root, "anthropic") == OPERATOR_ORDER
    assert [e.id for e in pool.entries()] == ["gamma", "alpha", "beta"]


def test_cooldown_recovery_skips_row_the_root_marked_dead(root, monkeypatch):
    """Lifting a cooldown writes the pool; a row that write found dead on the root is not handed out."""
    from agent.credential_pool import load_pool

    store = json.loads((root / "auth.json").read_text())
    store["credential_pool"]["anthropic"][0].update(
        last_status="exhausted", last_status_at=time.time() - 7 * 86400, last_error_code=429)
    (root / "auth.json").write_text(json.dumps(store))
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "forge"))
    stale = load_pool("anthropic")  # borrows the root's rows
    _operator_moves_gamma_first(root, "anthropic")
    store = json.loads((root / "auth.json").read_text())
    next(r for r in store["credential_pool"]["anthropic"] if r["id"] == "gamma").update(
        access_token="key-gamma-rotated", last_status="dead", last_status_at=time.time(), last_error_code=401)
    (root / "auth.json").write_text(json.dumps(store))

    picked = stale.select()

    assert (picked.id, picked.last_status) == ("alpha", "ok")
    assert _disk_order(root, "anthropic") == OPERATOR_ORDER
    assert next(r for r in _rows(root, "anthropic") if r["id"] == "gamma")["last_status"] == "dead"


def test_non_tail_prune_on_load_keeps_concurrent_operator_reorder(root, monkeypatch):
    """Pruning a seeded row that has a surviving row after it closes the priority gap on top of the store's order."""
    import agent.credential_pool.seeding as pool_mod

    store = json.loads((root / "auth.json").read_text())
    store["credential_pool"]["anthropic"] += [
        {**_row("gone", 3), "auth_type": "oauth", "source": "hermes_pkce", "refresh_token": "rt-gone"},
        {**_row("env-key", 4), "source": "env:ANTHROPIC_API_KEY"}]
    (root / "auth.json").write_text(json.dumps(store))
    seed_from_env = pool_mod._seed_from_env

    def seed_then_operator_moves(provider, entries, *, offline=False):
        result = seed_from_env(provider, entries, offline=offline)
        _operator_moves_gamma_first(root, provider)
        return result

    monkeypatch.setattr(pool_mod, "_seed_from_env", seed_then_operator_moves)

    pool = pool_mod.load_pool("anthropic")

    assert _disk_order(root, "anthropic") == [*OPERATOR_ORDER, ("env-key", 3)]
    assert [e.id for e in pool.entries()] == ["gamma", "alpha", "beta", "env-key"]


def test_load_still_normalizes_gapped_priorities_on_disk(root):
    """Priorities that are already gapped in the store are a load-time fix, written as this load's order."""
    import agent.credential_pool.seeding as pool_mod

    store = json.loads((root / "auth.json").read_text())
    for row, priority in zip(store["credential_pool"]["anthropic"], (5, 2, 9)):
        row["priority"] = priority
    (root / "auth.json").write_text(json.dumps(store))

    pool = pool_mod.load_pool("anthropic")

    assert _disk_order(root, "anthropic") == [("beta", 0), ("alpha", 1), ("gamma", 2)]
    assert [e.id for e in pool.entries()] == ["beta", "alpha", "gamma"]
