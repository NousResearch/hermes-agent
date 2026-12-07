"""The test suite must never borrow the developer's real Claude Code login (#165137).

``load_pool("anthropic")`` seeds a ``claude_code`` entry from
``claude_code_credentials_path()`` whenever anthropic is configured. HOME is not
redirected for tests, so on a host with a Claude Code login that path is the real
``~/.claude/.credentials.json`` (or ``$CLAUDE_CONFIG_DIR``): the extra pool entry
changes pool sizes and model discovery, and tests pass in CI but fail locally.
``tests/conftest.py`` redirects only those host paths; this guards both halves.
"""

import json
import os
from pathlib import Path

from agent.anthropic_credentials import read_claude_code_credentials


def _host_credential_files() -> set[Path]:
    """Where the host's Claude Code login lives, ignoring any test sandboxing."""
    files = {Path.home() / ".claude" / ".credentials.json"}
    override = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    if override:
        files.add(Path(override).expanduser() / ".credentials.json")
    return files


def _write_login(config_dir: Path) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "claudeAiOauth": {
            "accessToken": "sk-ant-oat01-fixture",
            "refreshToken": "sk-ant-ort01-fixture",
            "expiresAt": 4102444800000,
        }
    }
    (config_dir / ".credentials.json").write_text(json.dumps(payload), encoding="utf-8")


def test_host_claude_code_login_is_not_reachable():
    import agent.anthropic_credentials as creds

    # Callers (agent.credential_pool included) look the helper up on the module at call time.
    assert creds.claude_code_credentials_path() not in _host_credential_files()


def test_test_owned_claude_config_dir_is_still_honoured(tmp_path, monkeypatch):
    import agent.anthropic_credentials as creds

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    _write_login(tmp_path / "claude")

    assert (
        creds.claude_code_credentials_path()
        == tmp_path / "claude" / ".credentials.json"
    )
    assert read_claude_code_credentials()["accessToken"] == "sk-ant-oat01-fixture"


def test_test_owned_home_is_still_honoured(tmp_path, monkeypatch):
    import agent.anthropic_credentials as creds

    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    _write_login(tmp_path / ".claude")

    assert (
        creds.claude_code_credentials_path()
        == tmp_path / ".claude" / ".credentials.json"
    )
    assert read_claude_code_credentials()["accessToken"] == "sk-ant-oat01-fixture"
