"""Independent first-target branch fixtures; no credentials are real."""

import json
from os import utime
from pathlib import Path

import pytest
from test_pool_open import execute


def test_singleton_seed_deduplicates_before_clearing_old_status(tmp_path: Path):
    auth = tmp_path / "auth.json"
    auth.write_text(
        json.dumps(
            {
                "providers": {"openai-codex": {"tokens": {"access_token": "fixture-not-a-token-new"}}},
                "credential_pool": {
                    "openai-codex": [
                        {
                            "id": "first",
                            "source": "device_code",
                            "last_status": "dead",
                            "last_status_at": 10,
                            "access_token": "fixture-not-a-token-old",
                        },
                        {"id": "duplicate", "source": "device_code"},
                        {"id": "manual", "source": "manual", "priority": 2},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    result, skipped = execute(tmp_path)
    assert not result.owed
    assert skipped == [False]
    rows = json.loads(auth.read_bytes())["credential_pool"]["openai-codex"]
    assert [row["id"] for row in rows] == ["first", "manual"]
    assert rows[0]["last_status"] is None
    assert rows[0]["last_status_at"] is None
    assert rows[0]["access_token"] == "fixture-not-a-token-new"
    assert execute(tmp_path)[1] == [True]


def test_custom_seed_prunes_only_inactive_evidenced_config_sources(tmp_path: Path):
    auth = tmp_path / "auth.json"
    auth.write_text(
        json.dumps(
            {
                "providers": {},
                "credential_pool": {
                    "custom:alpha": [
                        {"id": "obsolete", "source": "config:old"},
                        {"id": "manual", "source": "manual", "priority": 2},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "config.yaml").write_text(
        "custom_providers:\n- name: alpha\n  base_url: https://test.invalid/v1/\n"
        "  api_key: fixture-not-a-token-one\nmodel:\n  provider: custom\n"
        "  base_url: https://test.invalid/v1\n  api: fixture-not-a-token-two\n",
        encoding="utf-8",
    )
    result, skipped = execute(tmp_path)
    assert not result.owed
    assert skipped == [False]
    rows = json.loads(auth.read_bytes())["credential_pool"]["custom:alpha"]
    assert [row["source"] for row in rows] == ["manual", "config:alpha", "model_config"]
    assert all(row["base_url"] == "https://test.invalid/v1" and "access_token" not in row for row in rows[1:])
    assert len({row["id"] for row in rows}) == 3
    assert all(len(row["id"]) == 6 and int(row["id"], 16) >= 0 for row in rows[1:])
    assert execute(tmp_path)[1] == [True]


@pytest.mark.parametrize("store", [False, True])
def test_borrowing_profile_saves_the_root_rows_with_its_seed(tmp_path: Path, store: bool):
    # P4-06 (a): a profile without rows of its own loads the root's rows (v2026.8.13
    # hermes_cli/auth.py:1574-1618), seeds its dotenv key into that list and saves the
    # changed list to the profile's own store (agent/credential_pool.py:3115-3177,
    # hermes_cli/auth.py:1688-1752). An absent profile store is only created on a proved
    # start (A31); otherwise the seed is owed by name.
    auth = tmp_path / "auth.json"
    auth.write_text(
        json.dumps(
            {
                "providers": {},
                "credential_pool": {
                    "openai-api": [
                        {"id": "root-manual", "source": "manual", "priority": 0},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    before = auth.read_bytes()
    child = tmp_path / "profiles" / "named"
    child.mkdir(parents=True)
    (child / "config.yaml").write_text("{}\n", encoding="utf-8")
    (child / ".env").write_text("OPENAI_API_KEY=fixture-not-a-token\n", encoding="utf-8")
    if store:
        empty = {"providers": {}, "credential_pool": {}}
        (child / "auth.json").write_text(json.dumps(empty), encoding="utf-8")
    result, skipped = execute(tmp_path)
    assert skipped == [False]
    assert auth.read_bytes() == before
    if not store:
        assert not (child / "auth.json").exists()
        assert [item.message for item in result.owed] == [
            "profile:named/auth.json: Hermes will seed openai-api at its next start."
        ]
        return
    assert not result.owed
    rows = json.loads((child / "auth.json").read_bytes())["credential_pool"]["openai-api"]
    assert [(row["id"], row["source"], row["priority"]) for row in rows[:1]] == [("root-manual", "manual", 0)]
    assert [(row["source"], row["priority"]) for row in rows[1:]] == [("env:OPENAI_API_KEY", 1)]


def test_corrupt_auth_never_becomes_an_empty_auth_save(tmp_path: Path):
    auth = tmp_path / "auth.json"
    original = b'{"providers":'
    auth.touch(mode=0o600)
    auth.write_bytes(original)
    utime(auth, ns=(1_000_000_000, 1_000_000_000))
    prior = tmp_path / "auth.json.corrupt"
    prior.touch(mode=0o600)
    prior.write_bytes(b"old obviously fake diagnostic")
    result, skipped = execute(tmp_path)
    assert skipped == [False]
    assert len(result.owed) == 1
    assert result.owed[0].kind == "damaged"
    assert result.owed[0].message.startswith("A03:")
    assert auth.read_bytes() == original
    diagnostic = tmp_path / "auth.json.corrupt"
    assert diagnostic.read_bytes() == original
    before = diagnostic.stat()
    # Known engine gap: the release uses copy2; the overlay does not copy source mtime yet.
    assert before.st_mtime_ns != auth.stat().st_mtime_ns
    execute(tmp_path)
    after = diagnostic.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
