"""Mixed fork outcomes and the tagged per-block guards."""

import pytest
from test_pool_open import execute
from test_review_repairs import put, view


def test_ambiguous_row_does_not_block_independent_copied_id(tmp_path):
    p = tmp_path / "profiles" / "named"
    put(p / "config.yaml", {})
    key = "xai-oauth"
    root, local = tmp_path / "auth.json", p / "auth.json"
    old = {"id": "copied", "auth_type": "oauth", "source": "manual", "expires_at": 10}
    newer = {**old, "expires_at": 20}
    unmatched = {**old, "id": "unmatched", "expires_at": 30}
    put(root, {"providers": {}, "credential_pool": {key: [old]}})
    put(local, {"providers": {}, "credential_pool": {key: [newer, unmatched]}})
    result, skipped = execute(tmp_path, "0.21.0", "0.21.1")
    assert skipped == [False] and len(result.owed) == 1
    assert view(root)["credential_pool"][key][0]["expires_at"] == 20
    assert view(local)["credential_pool"][key] == [unmatched]
    result, skipped = execute(tmp_path, "0.21.0", "0.21.1")
    assert skipped == [True] and len(result.owed) == 1


@pytest.mark.parametrize("source,target", [("0.21.0", "0.21.1"), ("0.21.1", "0.21.2"), ("0.21.2", "0.21.3")])
def test_device_block_lineage_accepts_truthy_non_string_material(tmp_path, source, target):
    p = tmp_path / "profiles" / "named"
    put(p / "config.yaml", {})
    key = "xai-oauth"
    root, local = tmp_path / "auth.json", p / "auth.json"
    for path, score in [(root, 10), (local, 20)]:
        block = {"tokens": {"refresh_token": 7}, "last_refresh": score}
        put(path, {"providers": {key: block}})
    result, _ = execute(tmp_path, source, target)
    assert not result.owed
    assert view(root)["providers"][key]["last_refresh"] == 20
    assert key not in view(local)["providers"]


def test_unknown_source_on_known_provider_is_preserved_in_disk_safe_form(tmp_path):
    auth = tmp_path / "auth.json"
    put(
        auth,
        {
            "providers": {},
            "credential_pool": {
                "anthropic": [
                    {"id": "future", "source": "external-fixture", "access_token": "fixture only"},
                ]
            },
        },
    )
    result, _ = execute(tmp_path)
    assert not result.owed
    (row,) = view(auth)["credential_pool"]["anthropic"]
    assert row["id"] == "future" and "access_token" not in row


@pytest.mark.parametrize("oauth_lines", [b"", b"ANTHROPIC_TOKEN=\nCLAUDE_CODE_OAUTH_TOKEN=\n"])
def test_ant_api_key_selection_prunes_autodiscovered_oauth(tmp_path, oauth_lines):
    auth = tmp_path / "auth.json"
    put(
        auth,
        {
            "providers": {},
            "credential_pool": {
                "anthropic": [
                    {"id": "pkce", "source": "hermes_pkce", "auth_type": "oauth"},
                    {"id": "ext", "source": "claude_code", "auth_type": "oauth"},
                ]
            },
        },
    )
    (tmp_path / ".env").write_bytes(b"ANTHROPIC_API_KEY=fixture only\n" + oauth_lines)
    result, _ = execute(tmp_path)
    assert not result.owed
    assert [row["source"] for row in view(auth)["credential_pool"]["anthropic"]] == ["env:ANTHROPIC_API_KEY"]


@pytest.mark.parametrize("oauth", [b"", b"ANTHROPIC_TOKEN=${MISSING_FIXTURE}\n"])
def test_undeclared_scoped_oauth_does_not_prune_sign_in_references(tmp_path, oauth):
    # v2026.9.21:agent/credential_pool.py:2529-2539 consults scoped fallback for both
    # OAuth names; an absent/unresolved local binding doesn't prove the fallback empty.
    auth = tmp_path / "auth.json"
    put(auth, {"providers": {}, "credential_pool": {"anthropic": [
        {"id": "pkce", "source": "hermes_pkce", "auth_type": "oauth", "priority": 0},
        {"id": "external", "source": "claude_code", "auth_type": "oauth", "priority": 1},
    ]}})
    (tmp_path / ".env").write_bytes(b"ANTHROPIC_API_KEY=PLACEHOLDER-A\n" + oauth)
    result, _ = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed
    assert {row["id"] for row in view(auth)["credential_pool"]["anthropic"]} >= {"pkce", "external"}
