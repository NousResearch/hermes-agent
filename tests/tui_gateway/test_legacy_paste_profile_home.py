"""A legacy ``paste.collapse`` on the shared owner writes under the ticket's profile home."""
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

import tui_gateway.server as srv
from gateway.runtime_bootstrap import _PURPOSE_CAPABILITIES
from tui_gateway.ws_legacy_fallback import dispatch_legacy


def test_secondary_profile_paste_lands_in_its_own_home(tmp_path, monkeypatch):
    launch, secondary = tmp_path / 'launch', tmp_path / 'profiles' / 'coder'
    launch.mkdir()
    secondary.mkdir(parents=True)
    monkeypatch.setattr(srv, '_hermes_home', launch)
    actor = SimpleNamespace(profile_id=str(secondary), capabilities=_PURPOSE_CAPABILITIES['interactive'])
    reply = dispatch_legacy(srv, {'jsonrpc': '2.0', 'id': 1, 'method': 'paste.collapse',
                                  'params': {'text': 'secret\npaste'}}, None, actor)
    path = Path(reply['result']['path'])
    assert path.parent == secondary / 'pastes' and path.read_text() == 'secret\npaste'
    assert not (launch / 'pastes').exists()


@pytest.mark.platforms("posix")  # POSIX permission bits
@pytest.mark.parametrize("surface", ["tui", "cli"])
def test_collapsed_paste_is_out_of_reach_of_other_accounts(tmp_path, monkeypatch, surface):
    """The folder is closed on the next paste even when an older version left it open."""
    import cli
    from hermes_cli.cli_tui_mixin import CLITuiMixin

    for name in ("HERMES_MANAGED", "HERMES_CONTAINER", "HERMES_SKIP_CHMOD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("hermes_constants._container_or_chmod_skipped", lambda: False)
    monkeypatch.setattr(srv, "_hermes_home", tmp_path)
    monkeypatch.setattr(cli, "_hermes_home", tmp_path)
    pastes = tmp_path / "pastes"
    pastes.mkdir()
    os.chmod(pastes, 0o755)

    if surface == "tui":
        srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "paste.collapse", "params": {"text": "API_KEY=made-up"}})
    else:
        CLITuiMixin._tui_collapse_paste(SimpleNamespace(_tui_paste_counter=0), "API_KEY=made-up", 0, fallback=False)

    assert [p.read_text() for p in pastes.iterdir()] == ["API_KEY=made-up"]
    assert stat.S_IMODE(pastes.stat().st_mode) == 0o700
