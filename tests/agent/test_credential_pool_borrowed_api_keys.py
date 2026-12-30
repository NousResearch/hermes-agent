"""A named profile that reads the default profile's stored API keys never saves a copy of them by using them."""
from __future__ import annotations

import json

import pytest

PROVIDER = "openrouter"


def _key(row_id, priority=0, **extra):
    return {"id": row_id, "label": row_id, "auth_type": "api_key", "priority": priority, "source": "manual",
            "access_token": f"fixture-{row_id}", **extra}


@pytest.fixture
def homes(tmp_path, monkeypatch):
    root = tmp_path / "root"
    work = root / "profiles" / "work"
    work.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_HOME", str(work))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    import hermes_constants
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    return root, work


def _save(home, *rows):
    (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": {PROVIDER: list(rows)}}))


def _rows(home):
    path = home / "auth.json"
    return json.loads(path.read_text())["credential_pool"].get(PROVIDER, []) if path.exists() else []


@pytest.mark.parametrize("strategy", ["fill_first", "round_robin"])
def test_a_spent_default_key_is_benched_at_its_owner_and_not_copied(homes, strategy):
    from agent.credential_pool import load_pool
    root, work = homes
    _save(root, _key("a"), _key("b", 1))
    (work / "config.yaml").write_text(json.dumps({"credential_pool_strategies": {PROVIDER: strategy}}))

    pool = load_pool(PROVIDER)
    spent = pool.select().id
    assert pool.mark_exhausted_and_rotate(status_code=429, credential_id=spent).id != spent

    assert _rows(work) == []
    assert {r["id"]: r.get("last_status") for r in _rows(root)}[spent] == "exhausted"
    _save(root, _key("a", access_token="fixture-replaced"))
    assert [e.access_token for e in load_pool(PROVIDER).entries()] == ["fixture-replaced"]


def test_a_profile_with_a_key_in_its_own_env_still_saves_that_keys_cooldown(homes, monkeypatch):
    from agent.credential_pool import load_pool
    root, work = homes
    _save(root, _key("a"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-own")
    own = next(e for e in load_pool(PROVIDER).entries() if e.source.startswith("env:"))
    load_pool(PROVIDER).mark_exhausted_and_rotate(status_code=429, credential_id=own.id)
    assert next(r for r in _rows(work) if r["source"].startswith("env:"))["last_status"] == "exhausted"
    assert [r.get("last_status") for r in _rows(root)] == [None]


def test_reordering_in_a_profile_still_leaves_the_defaults_order_alone(homes):
    from agent.credential_pool import load_pool
    root, work = homes
    _save(root, _key("a"), _key("b", 1))
    load_pool(PROVIDER).move_entry("b", 0)
    assert [r["id"] for r in sorted(_rows(work), key=lambda r: r["priority"])] == ["b", "a"]
    assert [(r["id"], r["priority"]) for r in _rows(root)] == [("a", 0), ("b", 1)]
