"""``process.list`` follows the conversation across a rotating compression, on the owner and the sidecar."""
import shlex
import sys
from types import SimpleNamespace

from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from terminal_backends.process_registry import process_registry

_ROUTE, _FOREIGN_ROUTE = 'agent:main:local:dm:root', 'agent:main:local:dm:elsewhere'


def _spawn(tmp_path, owner, key):
    command = shlex.quote(sys.executable) + ' -c ' + shlex.quote('import time; time.sleep(60)')
    return process_registry.spawn_local(command, cwd=str(tmp_path), task_id=owner, owner_task_id=owner, session_key=key)


def _rotated_store(tmp_path):
    """``root`` compressed into ``tip``; ``elsewhere`` is another conversation."""
    store = open_persistence(profile_scope(home=tmp_path))
    seed_session(store, 'root', 'cli', end_reason='compression')
    seed_session(store, 'tip', 'cli', parent_session_id='root')
    seed_session(store, 'elsewhere', 'cli')
    return store


def test_owner_process_list_keeps_processes_spawned_before_a_rotating_compression(tmp_path):
    """The classic CLI dock / status bar (and Desktop, Ink) read the owner's ``process.list``: a
    process spawned under the ended segment stays listed for the continuation; another conversation's never."""
    from gateway.session_ancillary import _process_lineage, process_snapshot

    store = _rotated_store(tmp_path)
    procs = []
    with store:
        authority = SimpleNamespace(persistence=store, profile_id=get_hermes_home(), sessions={
            'tip': SimpleNamespace(route=_ROUTE, source=None),
            'elsewhere': SimpleNamespace(route=_FOREIGN_ROUTE, source=None)})
        try:
            procs = [_spawn(tmp_path, 'root', _ROUTE), _spawn(tmp_path, 'tip', _ROUTE),
                     _spawn(tmp_path, 'elsewhere', _FOREIGN_ROUTE)]
            before, after, foreign = (p.id for p in procs)

            def listed(sid):
                ref = SimpleNamespace(session_id=sid)
                lineage = _process_lineage(authority, ref, authority.sessions[sid])
                return sorted(r['session_id'] for r in process_snapshot(authority, ref, None, [], lineage))
            assert listed('tip') == sorted([before, after])
            assert listed('elsewhere') == [foreign]
        finally:
            for proc in procs:
                process_registry.kill_process(proc.id)


def test_sidecar_process_list_keeps_processes_spawned_before_a_rotating_compression(tmp_path):
    """The sidecar re-anchors ``session_key`` on the continuation at a rotation; its ``process.list``
    (and ``process.kill``'s ownership check) still reach the processes keyed by the ended segment."""
    from tui_gateway import server

    store = _rotated_store(tmp_path)
    procs = []
    with store:
        try:
            procs = [_spawn(tmp_path, 'root', 'root'), _spawn(tmp_path, 'tip', 'tip'),
                     _spawn(tmp_path, 'elsewhere', 'elsewhere')]
            before, after, foreign = (p.id for p in procs)

            def listed(key):
                session = {'session_key': key, 'agent': SimpleNamespace(_session_db=store)}
                return sorted(row['session_id'] for row in server._session_processes(session))
            assert listed('tip') == sorted([before, after])
            assert listed('elsewhere') == [foreign]
        finally:
            for proc in procs:
                process_registry.kill_process(proc.id)
