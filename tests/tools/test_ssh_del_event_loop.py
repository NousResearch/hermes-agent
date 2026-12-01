"""Regression test for #158591: SSHEnvironment.__del__ must not block the event loop."""

import asyncio
import threading
import time

import pytest

from tools.environments.ssh import SSHEnvironment


@pytest.mark.asyncio
async def test_ssh_env_del_offloads_when_event_loop_running(monkeypatch):
    threads_seen = []
    done = threading.Event()

    def fake_cleanup(self):
        threads_seen.append(threading.current_thread().name)
        done.set()

    monkeypatch.setattr(SSHEnvironment, "cleanup", fake_cleanup)

    env = SSHEnvironment.__new__(SSHEnvironment)
    env._owns_control_dir = False
    env._cleaned_up = False
    env.__del__()

    assert done.wait(timeout=2.0)
    assert threads_seen == ["ssh-env-del"]
