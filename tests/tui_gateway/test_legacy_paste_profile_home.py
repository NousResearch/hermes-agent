"""A legacy ``paste.collapse`` on the shared owner writes under the ticket's profile home."""
import os
import time
from pathlib import Path
from types import SimpleNamespace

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


def test_collapsing_a_paste_removes_that_home_s_week_old_paste_files(tmp_path, monkeypatch):
    """The owner the TUI attaches to can end by its idle exit before its hourly sweep comes round."""
    launch, secondary = tmp_path / 'launch', tmp_path / 'profiles' / 'coder'
    stamps = {'old': time.time() - 8 * 24 * 3600, 'recent': time.time() - 6 * 24 * 3600}
    files = {}
    for home in (launch, secondary):
        (home / 'pastes').mkdir(parents=True)
        for age, stamp in stamps.items():
            files[home, age] = home / 'pastes' / f'paste_1_{age}.txt'
            files[home, age].write_text(age)
            os.utime(files[home, age], (stamp, stamp))
    monkeypatch.setattr(srv, '_hermes_home', launch)
    actor = SimpleNamespace(profile_id=str(secondary), capabilities=_PURPOSE_CAPABILITIES['interactive'])
    reply = dispatch_legacy(srv, {'jsonrpc': '2.0', 'id': 1, 'method': 'paste.collapse',
                                  'params': {'text': 'new\npaste'}}, None, actor)
    assert Path(reply['result']['path']).read_text() == 'new\npaste'
    assert not files[secondary, 'old'].exists() and files[secondary, 'recent'].exists()
    assert files[launch, 'old'].exists()  # another home's files are that home's sweep
