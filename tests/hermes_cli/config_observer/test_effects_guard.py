"""Positive controls for the observer effect trap: each forbidden effect is detected even when the
code under the trap swallows the resulting exception. Without these, an empty trap proves nothing."""
from __future__ import annotations

import logging
import os
import socket
import threading
from pathlib import Path

from tests.hermes_cli.config_observer.effects import EffectTrap, tree_fingerprint


def test_trap_detects_a_file_write(tmp_path):
    with EffectTrap() as trap:
        (tmp_path / "x.txt").write_text("data")
    assert "write" in trap.kinds()


def test_trap_detects_a_mkdir_and_an_os_open_create(tmp_path):
    with EffectTrap() as trap:
        os.mkdir(tmp_path / "d")
        fd = os.open(tmp_path / "auth.lock", os.O_CREAT | os.O_WRONLY, 0o600)
        os.close(fd)
    assert [e for e in trap.events if e[1] == "os.mkdir"]
    assert len([e for e in trap.events if e[0] == "write"]) >= 2


def test_trap_detects_a_logger_call_even_when_disabled():
    log = logging.getLogger("tests.config_observer.control")
    log.setLevel(logging.CRITICAL)
    with EffectTrap() as trap:
        try:
            log.debug("never shown")
            raise RuntimeError("swallowed")
        except RuntimeError:
            pass
    assert ("logger", "debug", "'tests.config_observer.control'") in trap.events


def test_trap_detects_a_thread_start():
    with EffectTrap() as trap:
        worker = threading.Thread(target=lambda: None)
        worker.start()
        worker.join()
    assert "thread" in trap.kinds()


def test_trap_detects_a_plane_credential_call(monkeypatch, tmp_path):
    from plugins.config_backends.remote import credentials

    def refuse(home):
        raise credentials.PlaneCredentialError("synthetic: no credential", retryable=False)

    monkeypatch.setattr(credentials, "plane_token", refuse)
    with EffectTrap() as trap:
        try:
            credentials.plane_token(Path(tmp_path))
        except credentials.PlaneCredentialError:
            pass
    assert "auth" in trap.kinds()


def test_trap_detects_a_network_attempt_without_leaving_the_host():
    with EffectTrap() as trap:
        try:
            socket.getaddrinfo("127.0.0.1", 9, proto=socket.IPPROTO_TCP)
        except OSError:
            pass
    assert "network" in trap.kinds()


def test_trap_is_inert_outside_its_window(tmp_path):
    with EffectTrap() as trap:
        pass
    (tmp_path / "after.txt").write_text("outside")
    logging.getLogger("tests.config_observer.control").warning("outside the window")
    assert trap.events == []


def test_fingerprint_changes_with_content_and_mode(tmp_path):
    target = tmp_path / "config.yaml"
    target.write_text("a: 1\n")
    first = tree_fingerprint(tmp_path)
    target.write_text("a: 2\n")
    second = tree_fingerprint(tmp_path)
    os.chmod(target, 0o600)
    assert len({first, second, tree_fingerprint(tmp_path)}) == 3
