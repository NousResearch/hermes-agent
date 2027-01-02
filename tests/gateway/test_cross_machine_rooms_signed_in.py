"""One group chat with a bot on a password-protected machine and one on a Hermes Cloud machine that sleeps.

The matrix (``test_cross_machine_rooms_matrix.py``) uses machines that take a session token. These two sign the
home in for real, and each once broke a chat its own way: a restart ended the password sign-in, and a message
to a sleeping Cloud machine did not wake it.
"""
import time

import pytest

from hermes_cli.cloud_agents import machines
from tests.gateway.fixtures.room_machines import BY_ADDRESS, Machine, Room
from tests.gateway.fixtures.signed_in_machines import (
    Edge, Portal, ask_for_password, run_in_the_cloud, save_signed_in, sign_in_with_password)

pytestmark = [pytest.mark.live_system_guard_bypass, pytest.mark.platforms('posix'),
              pytest.mark.skipif(BY_ADDRESS, reason='the older address path has no saved machine')]


def test_password_and_cloud_machines_share_a_chat_and_both_come_back(tmp_path):
    home, laptop = Machine(tmp_path, 'home', 'HOME', web=False), Machine(tmp_path, 'laptop', 'LAPTOP')
    cloud, portal = Machine(tmp_path, 'cloud', 'CLOUD'), Portal()
    edge = Edge(cloud)
    try:
        portal.machine_url = edge.url
        portal.sign_in(home)
        ask_for_password(laptop)
        run_in_the_cloud(cloud, portal)
        save_signed_in(home, password_url=laptop.link.url, cloud_url=edge.url)
        laptop.start()
        cloud.start()
        sign_in_with_password(home, laptop.link.url)
        home.start()
        room = Room(home, 'signed-in', rev=(laptop, 'default'), sky=(cloud, 'default')).seat()

        def answered_once(text, to, machine, timeout=60):
            assert room.answer(text, timeout=timeout) == machine.model.reply
            assert machine.model.times_asked(text) == 1

        for to, machine in (('rev', laptop), ('sky', cloud)):
            answered_once(room.say(f'HELLO-{to}', to=to), to, machine)

        # A restart signs nobody out of the password-protected machine.
        laptop.kill()
        waiting = room.say('WHILE-OFF')
        room.route('offline', timeout=60)
        laptop.start()
        answered_once(waiting, 'rev', laptop, timeout=120)

        # Nothing but a message wakes the Cloud machine: not the others' turns, not the home's upkeep.
        portal.sleeping = True
        edge.sleep()
        before = edge.connections
        answered_once(room.say('NOT-FOR-CLOUD'), 'rev', laptop)
        # The home's upkeep passes every 15 s and must stay away; its last "awake" listing lapses meanwhile.
        time.sleep(machines.STALE_AFTER_S + 5)  # health: allow HX013 -- proves that nothing connects in this time
        assert edge.connections == before
        answered_once(room.say('WAKE-UP', to='sky'), 'sky', cloud, timeout=120)
    finally:
        for thing in (home, laptop, cloud, portal):
            thing.close()
        edge.cut()
