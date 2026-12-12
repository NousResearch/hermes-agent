"""Raw fork healing saves before the tagged typed pool open can fail."""

import pytest
from test_pool_open import execute
from test_review_repairs import put, view


@pytest.mark.parametrize(
    "source,target",
    [
        ("0.21.0", "0.21.1"),
        ("0.21.1", "0.21.2"),
        ("0.21.2", "0.21.3"),
        ("0.21.3", "0.21.4"),
        ("0.21.4", "0.21.5"),
    ],
)
def test_raw_adoption_commits_before_malformed_neighbor_stops_load(tmp_path, source, target):
    provider = "xai-oauth"
    profile = tmp_path / "profiles" / "named"
    put(profile / "config.yaml", {})
    root_auth, profile_auth = tmp_path / "auth.json", profile / "auth.json"
    row = {"id": "shared", "source": "manual", "auth_type": "oauth", "priority": 0}
    for auth, score, material in ((root_auth, 10, "old"), (profile_auth, 20, "new")):
        rows: list[object] = [{**row, "refresh_token": material, "expires_at": score}]
        if auth == profile_auth:
            rows.append(42)
        put(auth, {"providers": {}, "credential_pool": {provider: rows}})

    result, _ = execute(tmp_path, source, target)
    assert [item.kind for item in result.owed] == ["damaged"]
    # v2026.9.21:hermes_cli/auth_oauth_grants.py:441-466,620-635, then
    # agent/credential_pool.py:2985-2997. A non-dict is retained by the raw join.
    (adopted,) = view(root_auth)["credential_pool"][provider]
    assert (adopted["id"], adopted["refresh_token"], adopted["expires_at"]) == ("shared", "new", 20)
    assert view(profile_auth)["credential_pool"][provider] == [42]

    def snapshot(auth):
        st = auth.stat()
        return auth.read_bytes(), st.st_ino, st.st_mode, st.st_mtime_ns

    before = tuple(map(snapshot, (root_auth, profile_auth)))
    repeat, _ = execute(tmp_path, source, target)
    assert [item.kind for item in repeat.owed] == ["damaged"]
    assert tuple(map(snapshot, (root_auth, profile_auth))) == before
