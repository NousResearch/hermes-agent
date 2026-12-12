"""Exercise the first fork healer through the offline pass."""

import json
from pathlib import Path

import pytest
from test_pool_open import execute


def test_newer_rotation_of_same_row_is_adopted_and_profile_no_longer_owns_it(tmp_path: Path):
    root = tmp_path / "auth.json"
    profile = tmp_path / "profiles" / "named"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_bytes(b"{}")
    local = profile / "auth.json"
    common = {"id": "fixture", "source": "manual", "auth_type": "oauth", "priority": 0}
    for path, pair, expiry in [(root, "OLDER", 100), (local, "NEWER", 200)]:
        row = {
            **common,
            "refresh_token": "PLACEHOLDER-" + pair,
            "expires_at": expiry,
            "last_status": "dead",
            "last_status_at": 10,
        }
        path.write_text(
            json.dumps({"providers": {}, "credential_pool": {"openai-codex": [row]}}), encoding="utf-8"
        )
    result, skipped = execute(tmp_path, "0.21.0", "0.21.1")
    assert not result.owed and skipped == [False]
    (row,) = json.loads(root.read_bytes())["credential_pool"]["openai-codex"]
    assert row["id"] == "fixture"
    assert row["expires_at"] == 200 and row["last_status"] is None
    assert "openai-codex" not in json.loads(local.read_bytes())["credential_pool"]
    before = [(path.stat().st_ino, path.stat().st_mtime_ns) for path in (root, local)]
    assert execute(tmp_path, "0.21.0", "0.21.1")[1] == [True]
    assert [(path.stat().st_ino, path.stat().st_mtime_ns) for path in (root, local)] == before


@pytest.mark.parametrize("source,target", [("0.21.0", "0.21.1"), ("0.21.1", "0.21.2"), ("0.21.2", "0.21.3")])
def test_undated_distinct_oauth_rows_are_preserved(tmp_path: Path, source: str, target: str):
    root = tmp_path / "auth.json"
    profile = tmp_path / "profiles" / "named"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_bytes(b"{}")
    local = profile / "auth.json"
    paths = (root, local)
    for i, path in enumerate(paths):
        data = {
            "providers": {},
            "credential_pool": {
                "xai-oauth": [
                    {"id": f"fixture-{i}", "source": "manual", "auth_type": "oauth", "priority": 0},
                ]
            },
        }
        path.write_text(json.dumps(data), encoding="utf-8")
    before = [path.read_bytes() for path in paths]
    result, skipped = execute(tmp_path, source, target)
    if target == "0.21.1":
        assert [(item.kind, item.message) for item in result.owed] == [
            (
                "credentials-grant-era",
                "Two sign-ins were preserved. Verify which account each profile should use.",
            )
        ]
    else:
        assert not result.owed and skipped == [True]
    assert [path.read_bytes() for path in paths] == before


def test_newer_anthropic_singleton_is_promoted_and_profile_copy_removed(tmp_path: Path):
    profile = tmp_path / "profiles" / "named"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_bytes(b"{}")
    root, local = (home / ".anthropic_oauth.json" for home in (tmp_path, profile))
    for path, expiry in [(root, 100), (local, 200)]:
        path.touch(mode=0o600)
        path.write_text(json.dumps({"accessToken": "PLACEHOLDER", "expiresAt": expiry}), encoding="utf-8")
    result, skipped = execute(tmp_path, "0.21.0", "0.21.1")
    assert not result.owed and skipped == [False]
    assert json.loads(root.read_bytes())["expiresAt"] == 200
    assert not local.exists()
    snapshot = root.stat()
    assert execute(tmp_path, "0.21.0", "0.21.1")[1] == [True]
    assert (root.stat().st_ino, root.stat().st_mtime_ns) == (snapshot.st_ino, snapshot.st_mtime_ns)


def test_0211_owner_seed_prune_and_projection(tmp_path: Path):
    auth = tmp_path / "auth.json"
    (tmp_path / ".env").write_bytes(b"OPENROUTER_API_KEY=PLACEHOLDER\n")
    (tmp_path / "config.yaml").write_bytes(
        b"providers:\n  alpha:\n    name: Display\n    base_url: https://fixture.invalid/v1/\n"
        b"    api_key: PLACEHOLDER\nmodel:\n  provider: custom\n"
        b"  base_url: https://fixture.invalid/v1\n  api_key: PLACEHOLDER\n"
    )
    row = {
        "id": "fixture",
        "source": "env:ANTHROPIC_TOKEN",
        "priority": 4,
        "access_token": "sk-ant-" + "oat-PLACEHOLDER",
    }
    stale = {"id": "stale", "source": "config:retired"}
    auth.write_text(
        json.dumps(
            {
                "providers": {},
                "credential_pool": {
                    "anthropic": [row],
                    "custom:display": [stale],
                },
            }
        ),
        encoding="utf-8",
    )
    result, skipped = execute(tmp_path, "0.21.0", "0.21.1")
    assert not result.owed and skipped == [False]
    pools = json.loads(auth.read_bytes())["credential_pool"]
    assert [r["source"] for r in pools["custom:display"]] == ["config:Display", "model_config"]
    assert [r["source"] for r in pools["openrouter"]] == ["env:OPENROUTER_API_KEY"]
    (converted,) = pools["anthropic"]
    assert converted["auth_type"] == "oauth" and converted["priority"] == 0
    assert "access_token" not in converted and converted["secret_fingerprint"].startswith("sha256:")
    assert execute(tmp_path, "0.21.0", "0.21.1")[1] == [True]


@pytest.mark.parametrize("source,target", [("0.21.1", "0.21.2"), ("0.21.2", "0.21.3")])
def test_proven_row_lineage_also_consolidates_device_block(tmp_path: Path, source: str, target: str) -> None:
    profile = tmp_path / "profiles" / "named"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_bytes(b"{}")
    root, local = (home / "auth.json" for home in (tmp_path, profile))
    provider = "openai-codex"
    for i, path in enumerate((root, local), start=1):
        value = f"fixture-not-a-credential-{i}"
        block = {"tokens": {"access_token": value, "expires_at": i}, "last_refresh": i}
        row = {
            "id": "copied",
            "source": "device_code",
            "auth_type": "oauth",
            "priority": 0,
            "last_refresh": i,
            "access_token": value,
        }
        data = {"providers": {provider: block}, "credential_pool": {provider: [row]}}
        path.write_text(json.dumps(data), encoding="utf-8")
    result, skipped = execute(tmp_path, source, target)
    assert not result.owed and skipped == [False]
    registered = json.loads(root.read_bytes())
    assert registered["providers"][provider]["last_refresh"] == 2
    assert registered["credential_pool"][provider][0]["last_refresh"] == 2
    assert provider not in json.loads(local.read_bytes())["providers"]
    assert execute(tmp_path, source, target)[1] == [True]
