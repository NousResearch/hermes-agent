"""The test suite must never borrow the developer's real Claude Code login (#165137).

``load_pool("anthropic")`` seeds a ``claude_code`` entry from
``claude_code_credentials_path()`` whenever anthropic is configured. HOME is not
redirected for tests, so on a host with a Claude Code login that path is the real
``~/.claude/.credentials.json`` (or ``$CLAUDE_CONFIG_DIR``): the extra pool entry
changes pool sizes and model discovery, and tests pass in CI but fail locally.
``tests/conftest.py`` keeps only the host's login out; this guards both halves.
"""

import json
from pathlib import Path

import pytest

import agent.anthropic_credentials as creds


def _write_login(config_dir: Path, token: str = "sk-ant-oat01-fixture") -> Path:
    config_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "claudeAiOauth": {
            "accessToken": token,
            "refreshToken": "sk-ant-ort01-fixture",
            "expiresAt": 4102444800000,
        }
    }
    path = config_dir / ".credentials.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def inherited_config_dir(tmp_path_factory):
    """A login behind a ``CLAUDE_CONFIG_DIR`` that was exported before pytest started.

    Module scope, so it is set before the function-scoped isolation in ``tests/conftest.py`` runs.
    """
    config_dir = tmp_path_factory.mktemp("inherited-claude-config")
    _write_login(config_dir, "sk-ant-oat01-inherited")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
        yield config_dir


def test_host_home_login_is_not_reachable():
    # Callers (agent.credential_pool included) look the helper up on the module at call time.
    assert creds.claude_code_credentials_path() != Path.home() / ".claude" / ".credentials.json"


def test_inherited_claude_config_dir_is_not_reachable(inherited_config_dir):
    assert creds.claude_code_credentials_path() != inherited_config_dir / ".credentials.json"
    assert creds.read_claude_code_credentials() is None


def test_test_owned_claude_config_dir_is_still_honoured(inherited_config_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    login = _write_login(tmp_path / "claude")

    assert creds.claude_code_credentials_path() == login
    assert creds.read_claude_code_credentials()["accessToken"] == "sk-ant-oat01-fixture"


def test_test_owned_home_is_still_honoured(inherited_config_dir, tmp_path, monkeypatch):
    """A test that only patches the home gets its own file, not the inherited directory."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    login = _write_login(tmp_path / ".claude")

    assert creds.claude_code_credentials_path() == login
    assert creds.read_claude_code_credentials()["accessToken"] == "sk-ant-oat01-fixture"
