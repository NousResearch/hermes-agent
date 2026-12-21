"""macOS Bot Desktop screen: the runtime branches that mirror this Mac's display via mac_screen.py."""

from __future__ import annotations

import os

from bots.desktop import runtime, thumbnail


def test_mac_host_is_supported(monkeypatch):
    monkeypatch.setattr(runtime, "_HOST_PLATFORM", "darwin")
    assert runtime.is_mac_host() is True
    assert runtime.is_supported_host() is True


def test_linux_host_simulation_keeps_the_mac_branches_off(monkeypatch):
    monkeypatch.setattr(runtime, "_HOST_PLATFORM", "linux")
    assert runtime.is_mac_host() is False
    assert runtime.is_supported_host() is True


def _mac_screen_state(monkeypatch, tmp_path, *, running):
    monkeypatch.setattr(runtime, "_HOST_PLATFORM", "darwin")
    monkeypatch.setattr(runtime, "state_dir", lambda: tmp_path)
    if running:
        pid = os.getpid()
        (tmp_path / "launcher.pid").write_text(f"{pid} {runtime._create_time(pid)}", encoding="utf-8")
        (tmp_path / "rfb.sock").write_text("", encoding="utf-8")
    else:
        (tmp_path / "launcher.pid").unlink(missing_ok=True)
        (tmp_path / "rfb.sock").unlink(missing_ok=True)


def test_mac_status_reports_the_mirror_as_running(tmp_path, monkeypatch):
    _mac_screen_state(monkeypatch, tmp_path, running=True)
    assert runtime.is_running() is True
    st = runtime.status()
    assert st.supported and st.installed and st.running
    assert st.display == "macOS"
    assert st.socket == str(tmp_path / "rfb.sock")
    assert st.pid == os.getpid()


def test_mac_status_when_the_mirror_is_stopped(tmp_path, monkeypatch):
    _mac_screen_state(monkeypatch, tmp_path, running=False)
    assert runtime.is_running() is False
    st = runtime.status()
    assert st.supported and st.installed and not st.running
    assert st.display is None and st.socket is None and st.pid is None


def test_mac_thumbnail_delegates_to_mac_screen(monkeypatch):
    from bots.desktop import mac_screen

    monkeypatch.setattr(runtime, "_HOST_PLATFORM", "darwin")
    monkeypatch.setattr(runtime, "is_running", lambda: True)
    monkeypatch.setattr(mac_screen, "thumbnail_data_url", lambda *a, **k: "data:image/jpeg;base64,AAAA")
    assert thumbnail.thumbnail_data_url() == "data:image/jpeg;base64,AAAA"


def test_mac_thumbnail_none_when_mirror_is_down(monkeypatch):
    from bots.desktop import mac_screen

    called = []
    monkeypatch.setattr(runtime, "_HOST_PLATFORM", "darwin")
    monkeypatch.setattr(runtime, "is_running", lambda: False)
    monkeypatch.setattr(mac_screen, "thumbnail_data_url", lambda *a, **k: called.append(1) or "x")
    assert thumbnail.thumbnail_data_url() is None and called == []
