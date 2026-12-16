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


PAIRS = [("0.20.0", "0.20.1"), ("0.20.5", "0.20.6"), ("0.20.6", "0.21.0"), ("0.21.0", "0.21.1"),
         ("0.21.2", "0.21.3"), ("0.21.3", "0.21.4"), ("0.21.4", "0.21.5")]


@pytest.mark.parametrize("pair", PAIRS, ids="-".join)
@pytest.mark.parametrize(
    "oauth", [b"", b"ANTHROPIC_TOKEN=\nCLAUDE_CODE_OAUTH_TOKEN=\n", b"ANTHROPIC_TOKEN=${MISSING_FIXTURE}\n"],
    ids=["absent", "empty", "unresolved"],
)
def test_dotenv_oauth_miss_is_unknown_at_every_target(tmp_path, pair, oauth):
    # PC-4 (review 3 F3): every tag reads `_env_file.get(key) or _get_secret(key, "")`
    # (v2026.8.13 P:2527-2534, v2026.8.27 P:2607-2612, v2026.9.7 P:2318-2321,
    # v2026.9.14 P:2292-2295, v2026.9.21 P:2531-2534) and agent/secret_scope.get_secret
    # falls through to the process environment at each of them. A dotenv miss does
    # not prove the API-key-only path, so neither sign-in row may be pruned.
    auth = tmp_path / "auth.json"
    put(auth, {"providers": {}, "credential_pool": {"anthropic": [
        {"id": "pkce", "source": "hermes_pkce", "auth_type": "oauth", "priority": 0},
        {"id": "external", "source": "claude_code", "auth_type": "oauth", "priority": 1},
    ]}})
    (tmp_path / ".env").write_bytes(b"ANTHROPIC_API_KEY=PLACEHOLDER-A\n" + oauth)
    result, _ = execute(tmp_path, *pair)
    assert not result.owed
    rows = view(auth)["credential_pool"]["anthropic"]
    assert {row["id"] for row in rows} >= {"pkce", "external"}
    assert all("PLACEHOLDER" not in str(row.get(key)) for row in rows if row["id"] in ("pkce", "external")
               for key in ("access_token", "refresh_token"))
