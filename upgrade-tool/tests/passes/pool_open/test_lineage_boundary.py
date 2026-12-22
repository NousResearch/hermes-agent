"""Characterize release behavior at the historical grant-lineage boundary."""

import base64
import json

import pytest
from test_pool_open import execute
from test_review_repairs import put, view

from hermes_upgrade import RELEASES


@pytest.mark.parametrize("target", ["0.21.1", "0.21.2", "0.21.3"])
def test_same_account_does_not_prove_strict_lineage(tmp_path, target):
    profile = tmp_path / "profiles" / "named"
    put(profile / "config.yaml", {})
    for i, home in enumerate((tmp_path, profile)):
        claims = base64.urlsafe_b64encode(json.dumps({"sub": "same account", "serial": i}).encode())
        fixture = ".".join(("not a header", claims.decode().rstrip("="), "not a signature"))
        row = {
            "id": f"fixture {i}",
            "source": "manual",
            "auth_type": "oauth",
            "access_token": fixture,
            "expires_at": 10 + i,
        }
        put(home / "auth.json", {"providers": {}, "credential_pool": {"xai-oauth": [row]}})
    root, local = tmp_path / "auth.json", profile / "auth.json"
    before = (root.read_bytes(), local.read_bytes())
    result, skipped = execute(tmp_path, RELEASES[RELEASES.index(target) - 1], target)
    if target == "0.21.1":
        # A32: the committed same-account fold is named by provider only.
        (owed,) = result.owed
        assert owed.message.startswith("auth.json#xai-oauth: Two sign-ins of one account were joined")
        assert "same account" not in owed.message and "fixture" not in owed.message
        assert view(root)["credential_pool"]["xai-oauth"][0]["expires_at"] == 11
        assert "xai-oauth" not in view(local)["credential_pool"]
    else:
        assert not result.owed
        assert skipped == [True] and (root.read_bytes(), local.read_bytes()) == before


def test_0211_unrelated_anthropic_singleton_is_unlinked_when_root_has_manual_oauth(tmp_path):
    profile = tmp_path / "profiles" / "named"
    put(profile / "config.yaml", {})
    put(
        tmp_path / "auth.json",
        {
            "providers": {},
            "credential_pool": {
                "anthropic": [
                    {
                        "id": "ordinary",
                        "auth_type": "oauth",
                        "source": "manual",
                        "access_token": "root placeholder",
                    },
                ]
            },
        },
    )
    singleton = profile / ".anthropic_oauth.json"
    put(singleton, {"accessToken": "independent placeholder", "expiresAt": 400})
    result, _ = execute(tmp_path, "0.21.0", "0.21.1")
    assert not result.owed and not singleton.exists()
    assert not (tmp_path / singleton.name).exists()
