"""A routine that needs the user's computer reports the missing device before firing.

Real pieces: the job store (``create_job``/``get_job``), the scheduler's ``run_job`` through the
production owner execution seam (``cron_owner``), and the gateway device bridge
(``client.capabilities`` -> ``declare``, ``note_connection``, ``SessionDeviceRoute.connected``). The
only stand-in is the Desktop connection itself: a transport object that declared a device and can close.
"""
import asyncio
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import cron.jobs as cron_jobs
from cron.scheduler import run_job
from cron.scheduler_device import device_gate
from gateway import session_cron, user_device_bridge as bridge
from hermes_constants import get_hermes_home

pytestmark = pytest.mark.usefixtures("cron_owner")

_DEVICE = {"device_id": "laptop-0001", "mode": "ask", "os": "macos", "os_version": "macOS 15.2", "arch": "arm64",
           "hostname": "teks-laptop", "username": "tek", "home": "/Users/tek", "shell": "zsh", "shell_available": True}


class _DesktopTransport:
    closed = False


@pytest.fixture
def gateway_with_device(monkeypatch):
    """This process's gateway owns the profile; a remote Desktop declared its computer in chat ``c1``."""
    authority = SimpleNamespace(profile_id="default", sessions={"c1": SimpleNamespace(event_stream=None)})
    loop = asyncio.new_event_loop()
    monkeypatch.setitem(session_cron._owners, get_hermes_home().resolve(), (os.getpid(), authority, loop))
    desktop = _DesktopTransport()
    bridge.declare(desktop, _DEVICE)
    bridge.note_connection(authority, "c1", desktop)
    yield desktop
    bridge.release_session_devices(authority, ["c1"])
    loop.close()


def _create(**kw):
    return cron_jobs.create_job(prompt="tidy my Downloads folder", schedule="every 1h", deliver="local",
                                origin={"platform": "local", "chat_id": "c1"}, **kw)


def test_disconnected_device_blocks_before_firing_while_server_job_stays_eligible(gateway_with_device):
    needs_laptop = _create(requires_device="user")
    server_only = _create()
    gateway_with_device.closed = True  # the laptop slept; the gateway stays online

    with patch("run_agent.AIAgent") as agent:
        ok, doc, _final, error = run_job(cron_jobs.get_job(needs_laptop["id"]))
    assert not ok and agent.call_count == 0  # never built, never retried on this host or another
    assert error.startswith("[blocked_config]") and "teks-laptop (the user's computer)" in error and "not connected" in error
    assert "cron.preflight" not in doc  # running anyway is the forbidden fallback, so no opt-out is offered
    probe = cron_jobs.get_job(needs_laptop["id"])["device_probe"]
    assert probe["connected"] is False and probe["checked_at"] and probe["last_seen_at"] is None

    stored_server = cron_jobs.get_job(server_only["id"])
    assert device_gate(stored_server, server_only["id"], "server") is None and "device_probe" not in stored_server

    gateway_with_device.closed = False  # the app reconnected: the same job is eligible again
    assert device_gate(cron_jobs.get_job(needs_laptop["id"]), needs_laptop["id"], "laptop") is None
    assert cron_jobs.get_job(needs_laptop["id"])["device_probe"]["last_seen_at"]


def test_declared_device_id_and_no_gateway_in_process(gateway_with_device, monkeypatch):
    by_id = _create(requires_device="laptop-0001")
    unknown = _create(requires_device="desk-99999")
    assert device_gate(cron_jobs.get_job(by_id["id"]), by_id["id"], "id") is None
    blocked = device_gate(cron_jobs.get_job(unknown["id"]), unknown["id"], "unknown")
    assert blocked is not None and "has not connected to this Hermes" in blocked[3]
    # An explicit id names that computer, never "the user's computer" (the chat's computer's role).
    assert "needs desk-99999, but" in blocked[3] and "user's computer" not in blocked[3]
    # A process with no gateway owning the profile (a CLI tick) cannot reach the device: refuse, never run here.
    monkeypatch.delitem(session_cron._owners, get_hermes_home().resolve())
    blocked = device_gate(cron_jobs.get_job(by_id["id"]), by_id["id"], "id")
    assert blocked is not None and "no Hermes gateway in this process" in blocked[3]
    with pytest.raises(ValueError):
        _create(requires_device="../etc")
    assert cron_jobs.update_job(by_id["id"], {"requires_device": ""}).get("requires_device") is None
