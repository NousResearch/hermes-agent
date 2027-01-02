"""Writing a Google Chat OAuth file narrows the directory it sits in, but never one Hermes does not own."""

import json
import stat

import pytest

import hermes_constants
from plugins.platforms.google_chat import oauth


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("misresolved, dir_mode", [(False, 0o700), (True, 0o755)])
def test_writing_an_oauth_file_narrows_only_a_real_hermes_home(tmp_path, monkeypatch, misresolved, dir_mode):
    home = tmp_path / "home"
    home.mkdir()
    home.chmod(0o755)
    monkeypatch.setenv("HERMES_HOME", str(home))
    if misresolved:  # HERMES_HOME points at the install tree, which other accounts traverse
        monkeypatch.setattr(hermes_constants, "_INSTALL_ROOT", home)

    oauth._save_pending_auth(state="state", code_verifier="verifier")

    written = home / "google_chat_user_oauth_pending.json"
    assert json.loads(written.read_text(encoding="utf-8"))["state"] == "state"
    assert stat.S_IMODE(written.stat().st_mode) == 0o600
    assert stat.S_IMODE(home.stat().st_mode) == dir_mode
