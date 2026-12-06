"""``save_env_value`` writes each value in the form its key can hold (#55335, #40840, #159132)."""

import os
from argparse import Namespace
from unittest.mock import patch

from hermes_cli import secrets_cli
from hermes_cli.config import load_env, save_env_value


def test_save_env_value_drops_only_what_each_value_cannot_hold(tmp_path):
    """#55335: NUL/CR/LF never reach .env or the process, nor an ESC (#40840), and a credential also loses
    TAB and non-ASCII. #159132: any other value (a bare ``_KEY`` path, a name) keeps Unicode and TAB."""
    ssh_path = "C:\\Users\\张三\\.ssh\\id_ed25519"
    expected = {"OPENAI_API_KEY": "sk-livekeynext", "TERMINAL_SSH_KEY": ssh_path, "HERMES_SIGNAL_NAME": "Jörg",
                "MCP_HEADER_TEMPLATE": "name\tvalue", "SEARXNG_URL": "http://localhost:8888"}
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}, clear=False):
        for key in expected:
            os.environ.pop(key, None)
        save_env_value("OPENAI_API_KEY", "sk-\x00live\tkey\x7f\nnextʋ\r")
        save_env_value("TERMINAL_SSH_KEY", ssh_path)
        save_env_value("HERMES_SIGNAL_NAME", "Jö\x00r\u2028g\x85\u2029")
        save_env_value("MCP_HEADER_TEMPLATE", "name\tvalue")
        save_env_value("SEARXNG_URL", "\x1bhttp://localhost:8888")

        assert "\x00" not in (tmp_path / ".env").read_text(encoding="utf-8-sig")
        assert {key: load_env()[key] for key in expected} == expected
        assert {key: os.environ[key] for key in expected} == expected


def test_bitwarden_token_rotation_publishes_the_saved_value(tmp_path, monkeypatch):
    """The token command must not re-publish the raw token over what save_env_value published."""
    bw_cfg = {"enabled": True, "access_token_env": "BWS_ACCESS_TOKEN", "project_id": "", "server_url": ""}
    monkeypatch.setattr(secrets_cli, "load_config", lambda: {"secrets": {"bitwarden": bw_cfg}})
    monkeypatch.setattr(secrets_cli.bw, "clear_caches", lambda: None)
    with patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}, clear=False):
        os.environ.pop("BWS_ACCESS_TOKEN", None)
        assert secrets_cli.cmd_token(Namespace(access_token="0.ab\x7fcd", no_verify=True)) == 0
        assert os.environ["BWS_ACCESS_TOKEN"] == load_env()["BWS_ACCESS_TOKEN"] == "0.abcd"
