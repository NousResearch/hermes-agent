"""Exercise the tagged pool through the engine, with only placeholder fixture values."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from stat import S_IMODE

import pytest
from test_pool_open import execute

from hermes_upgrade.lib.writers import POSIX
from hermes_upgrade.passes.machine import Machine

GUEST = {
    "auth_method": "anonymous",
    "account_tier": "guest",
    "anon_token": "fixture only",
    "user_id": "user fixture",
    "org_id": "org fixture",
}


def put(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def view(path: Path) -> dict:
    return json.loads(path.read_bytes())


@pytest.mark.parametrize("source,target", [("0.21.0", "0.21.1"), ("0.21.1", "0.21.2"), ("0.21.2", "0.21.3")])
def test_nous_guest_fields_follow_target_projection_and_seed(tmp_path, source, target):
    auth = tmp_path / "auth.json"
    put(
        auth,
        {
            "providers": {"nous": {"access_token": "fixture access", **GUEST}},
            "credential_pool": {"nous": [{"id": "only-copy", "source": "manual", **GUEST}]},
        },
    )
    result, skipped = execute(tmp_path, source, target)
    assert not result.owed and skipped == [False]
    rows = view(auth)["credential_pool"]["nous"]
    assert len(rows) == 2 and rows[0]["id"] == "only-copy"
    expected = {} if target == "0.21.1" else GUEST
    for row in rows:
        assert {k: row[k] for k in GUEST if k in row} == expected


@pytest.mark.parametrize("source,target", [("0.20.0", "0.20.1"), ("0.21.1", "0.21.2")])
@pytest.mark.parametrize("provider", ["nous", "minimax-oauth", "openai-codex", "xai-oauth"])
def test_owned_profile_row_uses_effective_root_block(tmp_path, provider, source, target):
    profile = tmp_path / "profiles" / "named"
    put(profile / "config.yaml", {})
    material = {"access_token": "fixture access", "refresh_token": "fixture refresh"}
    block = {"tokens": material} if provider in {"openai-codex", "xai-oauth"} else material
    put(tmp_path / "auth.json", {"providers": {provider: block}})
    auth = profile / "auth.json"
    row = {
        "id": "profile-owner",
        "source": "oauth" if provider == "minimax-oauth" else "device_code",
        "priority": 4,
        "auth_type": "oauth",
    }
    put(auth, {"providers": {}, "credential_pool": {provider: [row]}})
    result, _ = execute(tmp_path, source, target)
    assert not result.owed
    if provider in {"openai-codex", "xai-oauth"} and target == "0.21.2":
        # The root seed ran first; the typed profile seed now shares a grant with it.
        # v2026.9.11:hermes_cli/auth_oauth_grants.py:270-292 and
        # agent/credential_pool.py:2712-2784 (last local row removed, root writes by ID).
        assert provider not in view(auth)["credential_pool"]
        assert execute(tmp_path, source, target)[1] == [True]
        return
    (actual,) = view(auth)["credential_pool"][provider]
    assert actual["id"] == "profile-owner" and actual["priority"] == 4
    assert {key: actual[key] for key in material} == material
    assert execute(tmp_path, source, target)[1] == [True]


def test_rewritten_read_only_auth_records_explicit_mode(tmp_path):
    auth = tmp_path / "auth.json"
    put(auth, {"providers": {}, "credential_pool": {"anthropic": [{"id": "a", "priority": 4}]}})
    auth.chmod(0o400)
    if S_IMODE(auth.stat().st_mode) != 0o400:
        pytest.skip("filesystem does not expose POSIX permission bits")
    assert execute(tmp_path)[1] == [False]
    assert S_IMODE(auth.stat().st_mode) == 0o600


def test_same_byte_diagnostic_receives_source_mode(tmp_path):
    auth = tmp_path / "auth.json"
    copy = tmp_path / "auth.json.corrupt"
    for path, mode in [(auth, 0o600), (copy, 0o640)]:
        path.write_bytes(b"{")
        path.chmod(mode)
    if S_IMODE(copy.stat().st_mode) != 0o640:
        pytest.skip("filesystem does not expose POSIX permission bits")
    execute(tmp_path, modeled_start=True)
    assert copy.read_bytes() == auth.read_bytes()
    assert S_IMODE(copy.stat().st_mode) == 0o600


def test_typed_save_keeps_a_numeric_manual_label(tmp_path):
    auth = tmp_path / "auth.json"
    put(auth, {"providers": {}, "credential_pool": {"openai-api": [{"id": "a", "label": 17}]}})
    (tmp_path / ".env").write_bytes(b"OPENAI_API_KEY=fixture only\n")
    result, _ = execute(tmp_path)
    assert not result.owed
    assert view(auth)["credential_pool"]["openai-api"][0]["label"] == 17


def test_adopted_block_reseeds_already_settled_root_in_same_run(tmp_path):
    provider = "openai-codex"
    profile = tmp_path / "profiles" / "named"
    put(profile / "config.yaml", {})

    for home, score in [(tmp_path, 10), (profile, 20)]:
        pair = {"access_token": "same access placeholder", "refresh_token": f"refresh fixture {score}"}
        block = {"tokens": pair, "last_refresh": score}
        rows = [
            {
                "id": "copied",
                "source": "device_code",
                "auth_type": "oauth",
                "priority": 0,
                "last_refresh": score,
                "base_url": "https://chatgpt.com/backend-api/codex",
                **pair,
            }
        ]
        if home == profile:
            rows = [{"id": "peer", "source": "manual", "auth_type": "api_key", "priority": 1}]
        data = {"providers": {provider: block}, "credential_pool": {provider: rows}}
        put(home / "auth.json", data)
    result, _ = execute(tmp_path, "0.21.1", "0.21.2")
    assert not result.owed
    data = view(tmp_path / "auth.json")
    assert data["providers"][provider]["last_refresh"] == 20
    assert data["credential_pool"][provider][0]["last_refresh"] == 20
    assert execute(tmp_path, "0.21.1", "0.21.2")[1] == [True]


@pytest.mark.parametrize("priorities", [(0, 7), (7, 0)])
def test_duplicate_anthropic_priorities_publish_only_a_stable_result(tmp_path, priorities):
    auth = tmp_path / "auth.json"
    rows = [
        {"id": "duplicate", "priority": value, "label": f"fixture {index}"}
        for index, value in enumerate(priorities)
    ]
    put(auth, {"providers": {}, "credential_pool": {"anthropic": rows}})
    before = (auth.read_bytes(), auth.stat().st_ino, auth.stat().st_mtime_ns)
    result, _ = execute(tmp_path)
    if priorities == (7, 0):
        assert [(item.kind, item.message.split(":", 1)[0]) for item in result.owed] == [("damaged", "A30")]
        assert (auth.read_bytes(), auth.stat().st_ino, auth.stat().st_mtime_ns) == before
    else:
        assert not result.owed
        actual = view(auth)["credential_pool"]["anthropic"]
        assert [(row["label"], row["priority"]) for row in actual] == [("fixture 0", 0), ("fixture 1", 1)]
        assert execute(tmp_path)[1] == [True]


@pytest.mark.parametrize("label,rendered", [("é", b"\xc3\xa9"), ("é\ud800", rb"\u00e9\ud800")])
def test_0213_exact_auth_bytes_with_unicode_and_ascii_retry(tmp_path, label, rendered):
    auth = tmp_path / "auth.json"
    put(
        auth,
        {"providers": {}, "credential_pool": {"anthropic": [{"id": "a", "priority": 4, "label": label}]}},
    )
    machine = replace(Machine.current(), platform=POSIX, now=lambda: datetime(2026, 1, 1, tzinfo=UTC))
    result, skipped = execute(tmp_path, "0.21.2", "0.21.3", machine=machine)
    assert not result.owed and skipped == [False]
    assert auth.read_bytes() == (
        b'{\n  "providers": {},\n  "credential_pool": {\n    "anthropic": [\n      {\n'
        b'        "id": "a",\n        "label": "' + rendered + b'",\n'
        b'        "auth_type": "api_key",\n        "priority": 0,\n        "source": "manual",\n'
        b'        "access_token": "",\n        "last_status": null,\n        "last_status_at": null,\n'
        b'        "last_error_code": null,\n        "last_error_reason": null,\n'
        b'        "last_error_message": null,\n        "last_error_reset_at": null,\n'
        b'        "request_count": 0\n      }\n    ]\n  },\n'
        b'  "version": 1,\n  "updated_at": "2026-01-01T00:00:00+00:00"\n}'
    )
