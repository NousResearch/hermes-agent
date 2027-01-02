import sys
from types import SimpleNamespace

import pytest

# Android 14 x86_64, Termux 0.118.3, proot-distro 5.12.0, python:3.14-slim under env -i.
_GUEST_RELEASE = "6.17.0-PRoot-Distro"
_GUEST_VERSION = "#1 SMP PREEMPT_DYNAMIC Fri, 10 Oct 2025 00:00:00 +0000"


@pytest.mark.platforms("linux")
@pytest.mark.parametrize(
    "release,version,host_present,expected",
    [
        (_GUEST_RELEASE, _GUEST_VERSION, True, True),
        (_GUEST_RELEASE, _GUEST_VERSION, False, False),
        ("6.17.0", _GUEST_VERSION, True, False),
        ("6.17.0", "#1 PRoot", True, True),
    ],
)
def test_proot_startup_requires_termux_host(
    monkeypatch, release, version, host_present, expected
):
    from hermes_cli import _startup_fast, main
    from hermes_platform.host import runtime

    monkeypatch.delenv("PREFIX", raising=False)
    monkeypatch.delenv("TERMUX_VERSION", raising=False)
    monkeypatch.setattr(
        runtime.os, "uname", lambda: SimpleNamespace(release=release, version=version)
    )
    isdir = runtime.os.path.isdir
    monkeypatch.setattr(
        runtime.os.path,
        "isdir",
        lambda path: host_present if path == "/data/data/com.termux" else isdir(path),
    )

    assert runtime.is_termux_hosted_proot() is expected
    assert _startup_fast.is_termux_startup_environment() is expected
    assert not runtime.is_termux()
    assert not main._is_termux_env()


@pytest.mark.parametrize(
    "prefix,version,native,cli",
    [
        ("/data/data/com.termux/files/usr", "", True, True),
        ("", "0.118.3", True, True),
        ("/data/data/com.termux/files/home", "", False, True),
        ("/usr", "", False, False),
    ],
)
def test_native_and_repair_markers(monkeypatch, prefix, version, native, cli):
    from hermes_cli import _startup_fast, main
    from hermes_platform.host import runtime

    monkeypatch.setenv("PREFIX", prefix)
    monkeypatch.setenv("TERMUX_VERSION", version)
    monkeypatch.setattr(runtime, "is_termux_hosted_proot", lambda: False)
    assert runtime.is_termux() is native
    assert main._is_termux_env() is cli
    assert _startup_fast.is_termux_startup_environment() is cli


def test_guest_fast_launch_and_revision_sync(tmp_path, monkeypatch):
    from hermes_cli import main
    from hermes_platform.host import runtime
    from tools import skills_sync

    for key in ("PREFIX", "TERMUX_VERSION", "HERMES_TERMUX_DISABLE_FAST_CLI", "HERMES_TERMUX_FORCE_SKILLS_SYNC"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(runtime, "is_termux_hosted_proot", lambda: True)
    launches = []
    monkeypatch.setattr(main, "cmd_chat", launches.append)
    monkeypatch.setattr(sys, "argv", ["hermes", "--tui"])
    assert main._try_termux_fast_tui_launch()
    monkeypatch.setattr(sys, "argv", ["hermes", "--cli"])
    assert main._try_termux_fast_cli_launch()
    assert len(launches) == 2

    monkeypatch.setattr(main, "get_hermes_home", lambda: tmp_path)
    revision = ["first"]
    monkeypatch.setattr(main, "_termux_bundled_skills_fingerprint", lambda: revision[0])
    syncs = []
    monkeypatch.setattr(skills_sync, "sync_skills", lambda **kwargs: syncs.append(kwargs))

    assert main._sync_bundled_skills_for_startup() is True
    assert main._sync_bundled_skills_for_startup() is False
    revision[0] = "second"
    assert main._sync_bundled_skills_for_startup() is True
    assert syncs == [{"quiet": True}, {"quiet": True}]
