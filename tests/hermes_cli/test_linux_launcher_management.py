"""Native Linux launcher management through real config and filesystem I/O."""
from pathlib import Path

import pytest

from hermes_cli.linux_desktop_entry import DESKTOP_ENTRY_NAME, LINK_ENTRY_NAME, install_desktop_entry


@pytest.mark.platforms("linux")
def test_launcher_optout_preserves_custom_entry_but_creates_missing(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(Path, "home", lambda: home)
    config = home / "config.yaml"
    config.write_text("desktop:\n  manage_launcher_entry: false\n", encoding="utf-8")
    root = tmp_path / "checkout"
    root.mkdir()
    entry = tmp_path / "xdg" / "applications" / DESKTOP_ENTRY_NAME
    entry.parent.mkdir(parents=True)
    custom = b"[Desktop Entry]\nType=Application\nName=Custom Hermes\nExec=/opt/custom-hermes desktop\n"
    fallback = entry.with_name(LINK_ENTRY_NAME)
    for setting in ("false", '"false"'):
        config.write_text(f"desktop:\n  manage_launcher_entry: {setting}\n", encoding="utf-8")
        entry.write_bytes(custom)
        assert install_desktop_entry(root) == entry
        assert entry.read_bytes() == custom
        lines = fallback.read_text().splitlines()
        assert "NoDisplay=true" in lines and "MimeType=x-scheme-handler/hermes;" in lines
        assert next(line for line in lines if line.startswith("Exec=")).endswith(" %u")
    # A custom launcher with working URL support needs no second handler.
    capable = custom.rstrip() + b" %U\nMimeType=text/plain;x-scheme-handler/hermes;\n"
    entry.write_bytes(capable)
    assert install_desktop_entry(root) == entry
    assert entry.read_bytes() == capable
    assert not fallback.exists()
    entry.write_bytes(custom)
    assert install_desktop_entry(root) == entry
    assert fallback.is_file()
    entry.unlink()
    assert install_desktop_entry(root) == entry
    assert b"Name=Hermes\n" in entry.read_bytes()
    assert not fallback.exists()
    config.write_text("desktop: {}\n", encoding="utf-8")
    entry.write_bytes(custom)
    assert install_desktop_entry(root) == entry
    assert entry.read_bytes() != custom


@pytest.mark.platforms("linux")
def test_fallback_handler_preserves_foreign_files_and_symlinks(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("desktop:\n  manage_launcher_entry: false\n")
    entry = tmp_path / "applications" / DESKTOP_ENTRY_NAME
    entry.parent.mkdir()
    entry.write_text("[Desktop Entry]\nName=Custom\nExec=custom\n")
    fallback = entry.with_name(LINK_ENTRY_NAME)
    fallback.write_text("custom handler")
    assert install_desktop_entry(tmp_path) == entry
    assert fallback.read_text() == "custom handler"
    target = tmp_path / "target"
    fallback.rename(target)
    fallback.symlink_to(target)
    assert install_desktop_entry(tmp_path) == entry
    assert fallback.is_symlink() and target.read_text() == "custom handler"
