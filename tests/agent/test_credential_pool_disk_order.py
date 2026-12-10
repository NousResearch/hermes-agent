"""A long-lived pool's runtime writes must not revert a newer pool order on disk.

Every pool flush rewrites each row it holds, ``priority`` included. A process that loaded the
pool before another runtime rotated it (round robin) or before the operator reordered it
(``hermes auth priority``) would otherwise put its stale order back on its next cooldown write.
Deliberate reorders (``move_entry``, a round-robin pick) stay authoritative.
"""

import json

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
