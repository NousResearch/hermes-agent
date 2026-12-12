"""Separate save-time cooldown reconciliation from selection-time expiry."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest
from test_pool_open import execute
from test_review_repairs import put, view

from hermes_upgrade.passes.machine import Machine


def snapshot(path):
    info = path.stat()
    return path.read_bytes(), info.st_ino, info.st_mode, info.st_mtime_ns


@pytest.mark.parametrize("source,target", [("0.20.0", "0.20.1"), ("0.21.4", "0.21.5")])
def test_seed_save_allocates_once_and_stamps_only_when_changed(tmp_path, source, target):
    auth = tmp_path / "auth.json"
    put(auth, {"providers": {}, "credential_pool": {"openrouter": [{"id": "original", "source": "manual"}]}})
    (tmp_path / ".env").write_bytes(b"OPENROUTER_API_KEY=fixture only\n")
    generated = iter(["012345"])
    instant = datetime(2026, 1, 2, tzinfo=UTC)
    machine = replace(Machine.current(), now=lambda: instant, new_uuid_hex=generated.__next__)
    result, skipped = execute(tmp_path, source, target, machine=machine)
    assert not result.owed and skipped == [False]
    saved = view(auth)
    assert saved["updated_at"] == "2026-01-02T00:00:00+00:00"
    assert [row["id"] for row in saved["credential_pool"]["openrouter"]] == ["original", "012345"]
    assert next(generated, None) is None
    old = snapshot(auth)
    result, skipped = execute(
        tmp_path, source, target, machine=replace(machine, now=lambda: instant.replace(day=3))
    )
    assert not result.owed and skipped == [True]
    assert snapshot(auth) == old


@pytest.mark.parametrize("now", [15, 20, 30])
def test_borrowed_rotation_merges_only_future_disk_reset(tmp_path, now):
    auth = tmp_path / "auth.json"
    observation = {
        "last_status": "exhausted",
        "last_status_at": 10,
        "last_error_reset_at": 20,
        "last_error_code": 429,
    }
    # The tagged writer compares elapsed resets only on its exhausted branch, after checking
    # disk recency and inline material (v2026.9.21:hermes_cli/auth.py:927-947).
    row = {"id": "seed", "source": "env:OPENROUTER_API_KEY", "secret_fingerprint": "prior", **observation}
    put(auth, {"providers": {}, "credential_pool": {"openrouter": [row]}})
    (tmp_path / ".env").write_bytes(b"OPENROUTER_API_KEY=fixture only\n")
    machine = replace(Machine.current(), now=lambda: datetime.fromtimestamp(now, UTC))
    result, skipped = execute(tmp_path, "0.21.4", "0.21.5", machine=machine)
    assert not result.owed and skipped == [False]
    (saved,) = view(auth)["credential_pool"]["openrouter"]
    assert saved["secret_fingerprint"] != "prior"
    expected = observation if now == 15 else dict.fromkeys(observation)
    assert {key: saved[key] for key in observation} == expected
    old = snapshot(auth)
    assert execute(tmp_path, "0.21.4", "0.21.5", machine=machine)[1] == [True]
    assert snapshot(auth) == old


def test_open_does_not_clear_elapsed_status_without_a_tagged_save(tmp_path):
    auth = tmp_path / "auth.json"
    row = {"id": "manual", "last_status": "exhausted", "last_status_at": 10, "last_error_reset_at": 20}
    put(auth, {"providers": {}, "credential_pool": {"openrouter": [row]}})
    old = snapshot(auth)
    machine = replace(Machine.current(), now=lambda: datetime.fromtimestamp(30, UTC))
    assert execute(tmp_path, "0.21.4", "0.21.5", machine=machine)[1] == [True]
    assert snapshot(auth) == old
