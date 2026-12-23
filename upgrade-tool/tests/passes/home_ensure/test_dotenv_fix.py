"""Startup repair: v2026.8.3 env_loader.py:355-459 and v1.0.2 :800-867.

POSIX modes and umask are the subject here; a Windows host sets no modes (Windows newlines are
covered by test_soul_and_dotenv.py::test_dotenv_windows_newlines).
"""

import os
import stat
from dataclasses import replace

import pytest
from home_common import apply, machine

from hermes_upgrade.engine.home import View

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX modes and umask")

RAW = b" A=fixture\0"


def installation(tmp_path):
    root = tmp_path / "home"
    root.mkdir()
    (root / "config.yaml").write_text("model: x\n")
    env = root / ".env"
    env.write_bytes(RAW)
    env.chmod(0o644)
    return env


@pytest.mark.parametrize("target", ["0.20.1", "0.21.5", "0.21.6", "1.0.2"])
@pytest.mark.parametrize("mask,expected", [(0o200, 0o400), (0o077, 0o600), (0o022, 0o600)])
def test_replacement_uses_temp_mode(tmp_path, target, mask, expected):
    env = installation(tmp_path)
    apply(env.parent, target, "dotenv-start", machine(umask=mask))
    assert env.read_bytes() == b"A=fixture\n"
    assert stat.S_IMODE(env.stat().st_mode) == expected


@pytest.mark.parametrize("operation", ["read_bytes", "write_bytes", "chmod"])
@pytest.mark.parametrize("error", [PermissionError, RuntimeError])
def test_failed_repair_keeps_original_and_continues(tmp_path, monkeypatch, operation, error):
    env = installation(tmp_path)
    child = env.parent / "profiles/work"
    child.mkdir(parents=True)
    (child / "config.yaml").write_text("model: x\n")
    (child / ".env").write_bytes(RAW)
    original = getattr(View, operation)
    failures = []

    def fail(view, rel, *args, **kwargs):
        if view.is_root and rel == ".env" and not view.readonly:
            failures.append(rel)
            if operation == "write_bytes":
                original(view, rel, b"partial")
            raise error(operation)
        return original(view, rel, *args, **kwargs)

    monkeypatch.setattr(View, operation, fail)
    _, owed = apply(env.parent, "1.0.2", "dotenv-start", owed_ok=True)
    assert failures and env.read_bytes() == RAW and stat.S_IMODE(env.stat().st_mode) == 0o644
    assert (child / ".env").read_bytes() == b"A=fixture\n"
    assert "Unsettled" not in str(owed)
    if operation != "read_bytes":
        assert "Left unconverted" in str(owed)


@pytest.mark.parametrize("target,expected", [("0.21.5", 0o644), ("0.21.6", 0o400)])
def test_link_across_devices(tmp_path, monkeypatch, target, expected):
    # Before mkstemp_beside, atomic_replace falls back to copyfile on EXDEV.
    env = installation(tmp_path)
    env.rename(env.parent / "real")
    env.symlink_to("real")
    info = View.info

    def other_device(view, rel="", **kwargs):
        entry = info(view, rel, **kwargs)
        return replace(entry, dev=-1) if rel == "" and view.is_root else entry

    monkeypatch.setattr(View, "info", other_device)
    apply(env.parent, target, "dotenv-start", machine(umask=0o200))
    assert env.is_symlink() and env.read_bytes() == b"A=fixture\n"
    assert stat.S_IMODE(env.stat().st_mode) == expected


def test_failed_repair_keeps_earlier_stage(tmp_path, monkeypatch):
    env = installation(tmp_path)
    original = View.write_bytes
    read = View.read_bytes
    prior = b" B=earlier\0"
    staged = []

    def with_prior_write(view, rel):
        if view.is_root and rel == ".env" and not view.readonly and not staged:
            original(view, rel, prior)
            view.chmod(rel, 0o640)
            staged.append(rel)
        return read(view, rel)

    def partial_write(view, rel, data):
        if data == b"B=earlier\n":
            original(view, rel, b"partial")
            raise PermissionError
        original(view, rel, data)

    monkeypatch.setattr(View, "read_bytes", with_prior_write)
    monkeypatch.setattr(View, "write_bytes", partial_write)
    _, owed = apply(env.parent, "1.0.2", "dotenv-start", owed_ok=True)
    assert "Left unconverted" in str(owed)
    assert env.read_bytes() == prior and stat.S_IMODE(env.stat().st_mode) == 0o640
