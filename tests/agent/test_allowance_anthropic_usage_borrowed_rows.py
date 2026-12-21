"""A borrowing profile's Anthropic usage preview keeps the root's rows (hydrate_pool_rows without borrowed_ids)."""
import json

from agent.allowance.anthropic import anthropic_usage_rows


def test_borrowing_profile_usage_preview_keeps_root_rows(tmp_path, monkeypatch):
    root = tmp_path / "hermes"
    profile = root / "profiles" / "work"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    # No real ~/.claude login may join the pool as an extra claude_code row.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (root / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": [
        {"id": "rootpkce", "source": "hermes_pkce", "auth_type": "oauth", "priority": 0,
         "access_token": "sk-ant-oat01-root", "refresh_token": "refresh-root"},
    ]}}), encoding="utf-8")
    rows = anthropic_usage_rows()

    assert [r.source for r in rows] == ["hermes_pkce"]
