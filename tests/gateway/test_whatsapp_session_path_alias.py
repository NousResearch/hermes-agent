"""Session-path identity across a symlinked alias.

The pairing wizard (`hermes whatsapp`) pairs under `<profile>/whatsapp/session` while the adapter's
default session dir is `<profile>/platforms/whatsapp/session`. When the two are linked by a symlink
the bridge's `/health` reports one spelling and the adapter holds the other, so a raw string compare
reads a healthy bridge as ANOTHER profile's session — `whatsapp_bridge_foreign_session` parks the
platform while the bridge is alive. Compare resolved paths instead.
"""

from pathlib import Path

from plugins.platforms.whatsapp import adapter as wa


def test_alias_of_same_session_matches(tmp_path: Path):
    real = tmp_path / "platforms" / "whatsapp" / "session"
    real.mkdir(parents=True)
    alias = tmp_path / "whatsapp" / "session"
    alias.parent.mkdir()
    alias.symlink_to(real)

    assert wa._same_session_path(str(alias), real) is True
    assert wa._same_session_path(str(real), str(alias)) is True
    assert str(alias) != str(real)  # the raw strings really do differ — that was the bug


def test_different_session_still_rejected(tmp_path: Path):
    mine = tmp_path / "platforms" / "whatsapp" / "session"
    other = tmp_path / "platforms" / "whatsapp" / "session-other"
    mine.mkdir(parents=True)
    other.mkdir(parents=True)

    assert wa._same_session_path(str(other), mine) is False
