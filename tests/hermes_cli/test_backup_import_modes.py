"""A fresh `hermes import` keeps the archive's execute bits; read/write still follow the umask."""
import os
import stat
from argparse import Namespace
from pathlib import Path

import pytest

import hermes_cli.gateway_setup_service as service_setup


@pytest.fixture(autouse=True)
def _no_real_gateway_service(monkeypatch):
    """run_import() may start an installed gateway service; never touch the host's."""
    import hermes_cli.gateway as gateway_mod

    monkeypatch.setattr(service_setup, "ensure_gateway_service", lambda **kw: False)
    monkeypatch.setattr(gateway_mod, "_is_service_running", lambda: False)


def _round_trip(tmp_path: Path, monkeypatch, umask: int) -> Path:
    src = tmp_path / "src" / ".hermes"
    (src / "skills" / "demo" / "scripts").mkdir(parents=True)
    (src / "config.yaml").write_text("model:\n  provider: openrouter\n", encoding="utf-8")
    script = src / "skills" / "demo" / "scripts" / "run.sh"
    script.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    script.chmod(0o755)
    (src / "skills" / "demo" / "SKILL.md").write_text("---\nname: demo\ndescription: d\n---\n", encoding="utf-8")
    (src / "skills" / "demo" / "SKILL.md").chmod(0o644)

    from hermes_cli.backup import run_backup, run_import

    monkeypatch.setenv("HERMES_HOME", str(src))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "src")
    archive = tmp_path / "b.zip"
    run_backup(Namespace(output=str(archive)))

    dst = tmp_path / "dst" / ".hermes"
    dst.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(dst))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "dst")
    old = os.umask(umask)
    try:
        run_import(Namespace(zipfile=str(archive), force=True))
    finally:
        os.umask(old)
    return dst


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@pytest.mark.platforms("posix")
def test_fresh_import_keeps_scripts_executable(tmp_path, monkeypatch):
    dst = _round_trip(tmp_path, monkeypatch, 0o022)
    assert _mode(dst / "skills" / "demo" / "scripts" / "run.sh") == 0o755
    assert _mode(dst / "skills" / "demo" / "SKILL.md") == 0o644


@pytest.mark.platforms("posix")
def test_execute_bits_never_widen_past_the_umask(tmp_path, monkeypatch):
    dst = _round_trip(tmp_path, monkeypatch, 0o077)
    assert _mode(dst / "skills" / "demo" / "scripts" / "run.sh") == 0o700
    assert _mode(dst / "skills" / "demo" / "SKILL.md") == 0o600
