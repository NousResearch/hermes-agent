"""Live stop/standalone/unsupervised contracts of a real ``python -m gateway.run`` multiplexer."""
import asyncio
import json
import subprocess
import sys

import pytest

from tests.gateway import test_multiplex_hot_serve_live as _base

ROOT = _base.ROOT
pytestmark = [pytest.mark.platforms("linux"), pytest.mark.spawns_gateway_lookalike]

peer = _base.peer
mux = _base.mux


def test_stop_secondary_keeps_host_and_survives_host_restart(mux, peer):
    """A satellite's runtime PID is its serving host, never its process to kill."""
    import threading
    peer.blocked, peer.release = threading.Event(), threading.Event()
    root, boot = mux['root'], mux['boot']
    proc, desc = _base.start_daemon(mux)

    async def stop_during_primary_turn():
        assert await asyncio.to_thread(peer.blocked.wait, 10), 'primary turn never reached model'
        try:
            stopped = await asyncio.to_thread(subprocess.run,
                [sys.executable, '-m', 'hermes_cli.main', '-p', 'boot', 'gateway', 'stop'],
                cwd=ROOT, env=mux['env'], capture_output=True, text=True, timeout=45, check=False)
            assert stopped.returncode == 0, (stopped.stdout, stopped.stderr)
            assert (boot / 'gateway.parked').exists(), (stopped.stdout, stopped.stderr)
            assert proc.poll() is None, _base.tail(mux)
            after = _base.control(root, 'identify')
            assert after['instance_id'] == desc['instance_id']
            assert _base.served_homes(after) == {root.resolve()}
        finally:
            peer.release.set()

    try:
        asyncio.run(_base.chat_for(root, root, desc, during_turn=stop_during_primary_turn))
        # An explicit host restart exercises persisted stop intent, not merely cached status.
        _base.stop(proc)
        proc, desc = _base.start_daemon(mux)
        assert _base.served_homes(desc) == {root.resolve()}
        started = subprocess.run(
            [sys.executable, '-m', 'hermes_cli.main', '-p', 'boot', 'gateway', 'start'],
            cwd=ROOT, env=mux['env'], capture_output=True, text=True, timeout=45, check=False,
        )
        assert started.returncode == 0, (started.stdout, started.stderr)
        assert not (boot / 'gateway.parked').exists()
        after = _base.control(root, 'identify')
        assert after['instance_id'] == desc['instance_id']
        assert _base.served_homes(after) == {root.resolve(), boot.resolve()}
        asyncio.run(_base.chat_for(root, boot, after))
    finally:
        peer.release.set()
        _base.stop(proc, expect=None)


def test_standalone_secondary_stops_without_stopping_host(mux):
    """Positive OS ownership still permits stopping a real independent gateway."""
    root, boot = mux['root'], mux['boot']
    config = {**mux['config'], 'gateway': {'standalone': True, 'multiplex_profiles': False}}
    (boot / 'config.yaml').write_text(json.dumps(config), encoding='utf-8')
    host, desc = _base.start_daemon(mux)
    child = None
    try:
        assert _base.served_homes(desc) == {root.resolve()}
        standalone = {**mux, 'root': boot, 'env': {**mux['env'], 'HERMES_HOME': str(boot)},
                      'log': mux['log'].with_name('standalone.log')}
        child, _ = _base.start_daemon(standalone)
        stopped = subprocess.run(
            [sys.executable, '-m', 'hermes_cli.main', '-p', 'boot', 'gateway', 'stop'],
            cwd=ROOT, env=mux['env'], capture_output=True, text=True, timeout=45, check=False)
        assert stopped.returncode == 0, (stopped.stdout, stopped.stderr)
        child.wait(timeout=30)
        assert host.poll() is None
        assert _base.control(root, 'identify')['instance_id'] == desc['instance_id']
        assert not (boot / 'gateway.parked').exists()
    finally:
        if child is not None:
            _base.stop(child, expect=None)
        _base.stop(host, expect=None)


def test_unsupervised_host_without_profile_flag_can_stop(mux):
    proc, _ = _base.start_daemon(mux, extra_args=('--no-supervise',))
    try:
        result = subprocess.run(
            [sys.executable, '-m', 'hermes_cli.main', 'gateway', 'stop'],
            cwd=ROOT, env=mux['env'], capture_output=True, text=True, timeout=45, check=False)
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert 'Stopped gateway for this profile' in result.stdout, (result.stdout, result.stderr)
        proc.wait(timeout=30)
    finally:
        _base.stop(proc, expect=None)
