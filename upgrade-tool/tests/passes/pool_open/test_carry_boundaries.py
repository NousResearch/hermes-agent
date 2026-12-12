"""Close evidence and owner-boundary cases from the credential review."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest
from test_pool_open import execute
from test_review_repairs import put, view

from hermes_upgrade.detect import detect
from hermes_upgrade.detect.report import Datum
from hermes_upgrade.engine.home import discover
from hermes_upgrade.passes.machine import Machine


def test_proved_early_era_enables_last_resort_fork_match(tmp_path):
    p = tmp_path / "profiles" / "named"
    put(p / "config.yaml", {})
    provider = "xai-oauth"
    key = f"auth.json#{provider}"
    for i, home in enumerate((tmp_path, p)):
        row = {"id": f"fixture {i}", "source": "manual", "auth_type": "oauth", "expires_at": 10 + i}
        put(home / "auth.json", {"providers": {}, "credential_pool": {provider: [row]}})
    install = discover(tmp_path)
    observed = detect(install)
    dated = tuple(Datum(home.id, key, "known", "0.21.0", None, ()) for home in install.homes)
    evidence = replace(observed, data=(*observed.data, *dated))
    result, skipped = execute(tmp_path, "0.21.0", "0.21.1", evidence=evidence)
    assert not result.owed and skipped == [False]
    (row,) = view(tmp_path / "auth.json")["credential_pool"][provider]
    assert row["id"] == "fixture 0" and row["expires_at"] == 11
    assert provider not in view(p / "auth.json")["credential_pool"]


@pytest.mark.parametrize("local", [None, {}])
@pytest.mark.parametrize("provider", ["nous", "minimax-oauth", "openai-codex", "xai-oauth"])
@pytest.mark.parametrize("source,target", [("0.20.0", "0.20.1"), ("0.21.2", "0.21.3")])
def test_empty_local_block_shadows_root_without_removing_owned_row(tmp_path, provider, source, target, local):
    profile = tmp_path / "profiles" / "named"
    put(profile / "config.yaml", {})
    material = {"access_token": "fixture access", "refresh_token": "fixture refresh"}
    block = {"tokens": material} if provider in {"openai-codex", "xai-oauth"} else material
    put(tmp_path / "auth.json", {"providers": {provider: block}})
    auth = profile / "auth.json"
    row = {
        "id": "owned",
        "source": "oauth" if provider == "minimax-oauth" else "device_code",
        "priority": 4,
        "auth_type": "oauth",
    }
    put(auth, {"providers": {} if local is None else {provider: local}, "credential_pool": {provider: [row]}})
    result, _ = execute(tmp_path, source, target)
    assert not result.owed
    if local is None and provider in {"openai-codex", "xai-oauth"} and target == "0.21.3":
        # v2026.9.14:hermes_cli/auth_oauth_grants.py:270-292 matches material after the
        # typed seeder reads the effective block; a sole local row becomes root fallback.
        assert provider not in view(auth)["credential_pool"]
        return
    (actual,) = view(auth)["credential_pool"][provider]
    assert actual["id"] == "owned"
    if local is None:
        assert actual.get("refresh_token") == "fixture refresh"
    else:
        assert actual == row
    assert execute(tmp_path, source, target)[1] == [True]


def test_borrower_merges_cooldown_against_each_disk_peer(tmp_path):
    profile = tmp_path / "profiles" / "named"
    put(profile / "config.yaml", {})
    provider = "openai-codex"
    auth = profile / "auth.json"
    put(auth, {"providers": {provider: {"tokens": {"access_token": "fixture only"}}}})
    before = auth.read_bytes()
    shared = {
        "id": "same",
        "source": "device_code",
        "auth_type": "oauth",
        "base_url": "https://chatgpt.com/backend-api/codex",
        "priority": 0,
    }
    root = tmp_path / "auth.json"
    put(
        root,
        {
            "providers": {},
            "credential_pool": {
                provider: [
                    shared,
                    {**shared, "priority": 1, "last_status": "dead", "last_status_at": 90},
                ]
            },
        },
    )
    machine = replace(Machine.current(), now=lambda: datetime.fromtimestamp(100, UTC))
    result, _ = execute(tmp_path, "0.21.2", "0.21.3", machine=machine)
    assert not result.owed
    rows = view(root)["credential_pool"][provider]
    assert len(rows) == 2
    assert [row.get("last_status") for row in rows] == [None, "dead"]
    assert execute(tmp_path, "0.21.2", "0.21.3", machine=machine)[1] == [True]
    assert auth.read_bytes() == before
