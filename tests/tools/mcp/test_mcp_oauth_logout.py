"""MCP logout must not report a retained login as cleared."""

import errno
import os
from argparse import Namespace
from pathlib import Path

import pytest

from hermes_cli import mcp_config
from tools.mcp.auth.storage import HermesTokenStorage


@pytest.mark.parametrize("all_servers", [False, True])
def test_logout_does_not_silently_skip_lookup_errors(tmp_path, monkeypatch, capsys, all_servers):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(mcp_config, "_get_mcp_servers", lambda: {"reports": {"url": "https://reports.example/mcp"}})
    store = HermesTokenStorage("reports")
    path = store._tokens_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    args = Namespace(name=None if all_servers else "reports", all=all_servers)
    assert mcp_config.cmd_mcp_logout(args) == 0
    assert not store._client_binding_lock_path().exists()
    capsys.readouterr()
    path.write_text("{}", encoding="utf-8")

    def fail_once(lookup):
        def checked(target, *args, **kwargs):
            if isinstance(target, (str, Path)) and Path(target) == path:
                patch.undo()
                raise OSError(errno.EIO, "lookup failed")
            return lookup(target, *args, **kwargs)

        return checked

    with monkeypatch.context() as patch:
        patch.setattr(os, "stat", fail_once(os.stat))
        patch.setattr(os, "lstat", fail_once(os.lstat))
        with pytest.raises(OSError, match="lookup failed"):
            mcp_config.cmd_mcp_logout(args)
    assert "Cleared stored OAuth tokens" not in capsys.readouterr().out
    assert path.exists()
    assert mcp_config.cmd_mcp_logout(args) == 0
    assert not path.exists()
