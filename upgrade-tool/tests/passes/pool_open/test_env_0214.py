"""Credential seed candidates introduced in the 0.21.4 opener."""

from test_pool_open import execute
from test_review_repairs import put, view


def test_numbered_candidates_stop_at_gap_but_persisted_names_rehydrate(tmp_path):
    auth = tmp_path / "auth.json"
    put(
        auth,
        {
            "providers": {},
            "credential_pool": {
                "openrouter": [
                    {"id": "fixture", "source": "env:EXTRA_FIXTURE", "priority": 0},
                ]
            },
        },
    )
    (tmp_path / ".env").write_bytes(
        b"OPENROUTER_API_KEY_2=fixture second\nOPENROUTER_API_KEY_4=fixture fourth\n"
        b"EXTRA_FIXTURE=fixture existing\n"
    )
    result, skipped = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed and skipped == [False]
    rows = view(auth)["credential_pool"]["openrouter"]
    assert [(row["id"], row["source"]) for row in rows[:1]] == [("fixture", "env:EXTRA_FIXTURE")]
    assert [row["source"] for row in rows] == ["env:EXTRA_FIXTURE", "env:OPENROUTER_API_KEY_2"]
    assert all("secret_fingerprint" in row and "access_token" not in row for row in rows)
    before = auth.stat()
    assert execute(tmp_path, "0.21.3", "0.21.4")[1] == [True]
    assert (auth.stat().st_ino, auth.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_numbered_candidate_can_discover_pool_without_base_value(tmp_path):
    (tmp_path / ".env").write_bytes(b"OPENAI_API_KEY_2=fixture only\n")
    result, skipped = execute(tmp_path, "0.21.3", "0.21.4", modeled_start=True)
    assert not result.owed and skipped == [False]
    (row,) = view(tmp_path / "auth.json")["credential_pool"]["openai-api"]
    assert row["source"] == "env:OPENAI_API_KEY_2"


def test_explicit_external_login_opt_out_removes_only_external_row(tmp_path):
    auth = tmp_path / "auth.json"
    put(
        auth,
        {
            "providers": {},
            "credential_pool": {
                "anthropic": [
                    {"id": "manual", "source": "manual", "priority": 0},
                    {"id": "external", "source": "claude_code", "priority": 1},
                ]
            },
        },
    )
    (tmp_path / "config.yaml").write_bytes(b"auth:\n  adopt_external_logins: false\n")
    result, skipped = execute(tmp_path, "0.21.3", "0.21.4")
    assert not result.owed and skipped == [False]
    assert [row["id"] for row in view(auth)["credential_pool"]["anthropic"]] == ["manual"]
