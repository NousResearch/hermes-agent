"""A member's live progress belongs to the profile whose room runs the task.

One multiplexed gateway runs a room service per profile. Two profiles' groups with the same id, roster
and message mint the same room and task ids in their own stores, so progress kept by those ids alone let
one profile's group show the other's tool, and a Retry in one hid the other's progress.
"""
import time

from gateway import hosted_room_driver as driver
from gateway.session_authorities import owner_scope
from tests.gateway.test_hosted_group_members import _desktop, _gateway, _members


def test_identical_groups_on_two_profiles_keep_their_own_member_progress(tmp_path, monkeypatch):
    with _gateway(tmp_path, monkeypatch, served=('alpha',)) as (runner, homes, call):
        desktop = _desktop(runner, call)
        for profile in ('default', 'alpha'):
            assert 'result' in desktop(profile, 'groups.create', room_id='crew', name='Crew',
                                       members=_members('default', 'alpha'))
        owners = {name: runner.session_authorities.require(homes[name]) for name in ('default', 'alpha')}
        running = {}
        for name, authority in owners.items():
            service = authority.hosted_room_service
            assert service.stop(timeout=5)  # the member polls below stand in for the driver's
            with owner_scope(authority):
                service.send(room_id='crew', event_id='hello', payload={'text': '@alpha hi', 'thread_id': 'thread'})
                [task] = driver.list_tasks(service.store, placement=service.placement, room_id='crew')
                binding = next(b for b in service.bindings() if b.room_id == 'crew')
                driver.start_task(service.store, task['identity'], service.runtime._ensure_lease(binding),
                                  placement=service.placement, expected_cancel_generation=0,
                                  clock=service.runtime.clock)
                [running[name]] = driver.list_tasks(service.store, placement=service.placement, room_id='crew')
        assert running['default']['identity'] == running['alpha']['identity']

        def poll(name, tool):
            info = {'task_id': running[name]['identity'].task_id, 'execution_generation': 1, 'active': True,
                    'tool': tool, 'progress_at': time.time()}
            owners[name].hosted_room_service.runtime._report_pending_action(running[name], session_id='s', info=info)

        def tools(name):
            with owner_scope(owners[name]):
                return [row.get('tool') for row in owners[name].hosted_room_service.status('crew')['member_activity']]

        poll('default', 'default-tool')
        assert tools('alpha') == [None], "alpha's group shows default's tool"
        poll('alpha', 'alpha-tool')
        assert (tools('default'), tools('alpha')) == (['default-tool'], ['alpha-tool'])
        owners['default'].hosted_room_service.runtime.retire_task_progress(
            'crew', running['default']['identity'].task_id, 1)
        poll('alpha', 'alpha-tool-2')
        assert (tools('default'), tools('alpha')) == ([None], ['alpha-tool-2']), "default's Retry fenced alpha"
