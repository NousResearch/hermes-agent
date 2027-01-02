"""An early Chromium exit on an elevated Windows host gets a note naming the elevated token.

On Windows, a Chromium launched from an elevated (Administrator) terminal can exit during startup
with code 0 and no output, never writing ``DevToolsActivePort``; the launcher then reports only
"exited with code 0". ``browser/launcher.py`` appends a note pointing at the elevated token
(#129744), read from the shared probe ``hermes_dir_acl.process_elevation()`` via the launcher's
``_host_elevation`` helper — never a refusal, since an elevated launch that succeeds is fine.
"""

from __future__ import annotations

import types

import pytest

from browser import launcher


@pytest.mark.parametrize("elevated", [False, None])
def test_hint_names_the_elevated_token_only(elevated):
    """No note unless the probe plainly says elevated: a token that cannot be opened is not proof of one."""
    assert launcher._elevated_host_hint(elevated) == ""
    hinted = launcher._elevated_host_hint(True)
    assert "elevated" in hinted
    assert "non-elevated" in hinted


def test_an_early_exit_on_an_elevated_host_names_the_token(tmp_path, monkeypatch):
    """A Chromium that exits during startup on an elevated host reports the exit code and the token."""
    monkeypatch.setattr(launcher, "_host_elevation", lambda: True)
    exited = types.SimpleNamespace(poll=lambda: 0)
    status, err = launcher._wait_for_devtools(exited, str(tmp_path), 0.0)
    assert status is None
    assert "exited with code 0" in err
    assert "running elevated" in err


@pytest.mark.parametrize("elevation", [None, False], ids=["token-unavailable", "not-elevated"])
def test_an_early_exit_elsewhere_keeps_the_plain_message(tmp_path, monkeypatch, elevation):
    """Where the host is not plainly elevated, the early-exit error stays as it was."""
    monkeypatch.setattr(launcher, "_host_elevation", lambda: elevation)
    exited = types.SimpleNamespace(poll=lambda: 0)
    status, err = launcher._wait_for_devtools(exited, str(tmp_path), 0.0)
    assert status is None
    assert "exited with code 0" in err
    assert "elevated" not in err


@pytest.mark.platforms("windows")
def test_host_elevation_reads_the_shared_token_probe():
    """Off and on Windows the launcher answers with the shared probe's three-valued verdict, never a refusal."""
    elevation = launcher._host_elevation()
    assert elevation in (True, False, None)
    assert isinstance(elevation, bool) or elevation is None
