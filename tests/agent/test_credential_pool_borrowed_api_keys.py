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


@pytest.mark.parametrize("root_has_env_key", [False, True])
@pytest.mark.parametrize("strategy", ["fill_first", "round_robin"])
def test_a_spent_default_key_is_benched_at_its_owner_and_not_copied(homes, strategy, root_has_env_key):
    from agent.credential_pool import load_pool
    root, work = homes
    env_row = {"id": "e", "label": "e", "auth_type": "api_key", "priority": 2, "source": "env:OPENROUTER_API_KEY",
               "secret_fingerprint": "sha256:0123456789abcdef"}
    _save(root, _key("a"), _key("b", 1), *([env_row] if root_has_env_key else []))
    (work / "config.yaml").write_text(json.dumps({"credential_pool_strategies": {PROVIDER: strategy}}))

    pool = load_pool(PROVIDER)
    spent = pool.select().id
    assert pool.mark_exhausted_and_rotate(status_code=429, credential_id=spent).id != spent

    assert _rows(work) == []
    assert {r["id"]: r.get("last_status") for r in _rows(root)}[spent] == "exhausted"
    _save(root, _key("a", access_token="fixture-replaced"))
    assert [e.access_token for e in load_pool(PROVIDER).entries()] == ["fixture-replaced"]


def test_a_write_from_a_borrower_changes_only_what_is_the_owners(homes, monkeypatch):
    """The borrower's own env key keeps its cooldown at home, and its endpoint never lands on the default's key."""
    from dataclasses import replace

    from agent.credential_pool import load_pool
    root, work = homes
    _save(root, _key("a"))
    pool = load_pool(PROVIDER)
    row = pool.entries()[0]
    pool._replace_entry(row, replace(row, base_url="http://work-host/v1"))
    pool.mark_exhausted_and_rotate(status_code=429, credential_id="a")
    assert [(r.get("last_status"), r.get("base_url")) for r in _rows(root)] == [("exhausted", None)]
    assert pool.entries()[0].base_url == "http://work-host/v1"

    _save(root, _key("a"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-own")
    own = next(e for e in load_pool(PROVIDER).entries() if e.source.startswith("env:"))
    load_pool(PROVIDER).mark_exhausted_and_rotate(status_code=429, credential_id=own.id)
    assert next(r for r in _rows(work) if r["source"].startswith("env:"))["last_status"] == "exhausted"
    assert [r.get("last_status") for r in _rows(root)] == [None]
