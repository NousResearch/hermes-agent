"""The setups and events a cross-machine group chat must survive, on real default installs.

Cross-machine rooms were lost twice while every unit test stayed green: nothing booted two plain
installs and asked one to answer in the other's room. Each row here does. A row fails when a default
install cannot lend a bot, when the link does not come back by itself, or when any piece is no longer
wired into the real startup path. Machines and their link: ``tests/gateway/fixtures/room_machines.py``.

The other half of a link may run an older Hermes; ``test_cross_machine_rooms_skew.py`` has those rows, and
``scripts/room_link_check.py`` runs the main ones between two real machines over SSH.

Rows share machines and each uses a room of its own, so a row that fails leaves the others standing.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shlex
import sqlite3
import threading

import pytest

from tests.gateway.fixtures.room_machines import (
    BY_ADDRESS, Machine, Room, left_idle_for, save_machines)
from tests.waiting import wait_until

# Every process killed here is a child these fixtures started. The commands and signals are POSIX.
pytestmark = [pytest.mark.live_system_guard_bypass, pytest.mark.platforms('posix')]

saved_machine_only = pytest.mark.skipif(BY_ADDRESS, reason='the older address path has no saved machine')


def _refusing(status, detail):
    """A web listener that answers every request *status*, as an expired sign-in or a missing route does."""
    class Handler(BaseHTTPRequestHandler):
        def answer(self):
            self.rfile.read(int(self.headers.get('Content-Length') or 0))
            body = json.dumps({'detail': detail}).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        do_GET = do_POST = answer

        def log_message(self, *args):
            pass
    return Handler


@pytest.fixture(scope='module')
def machines(tmp_path_factory):
    """``home``, ``laptop`` (a plain default install) and ``studio`` (it also serves profile ``artist``)."""
    tmp = tmp_path_factory.mktemp('rooms')
    built = {'home': Machine(tmp, 'home', 'HOME', web=False), 'laptop': Machine(tmp, 'laptop', 'LAPTOP'),
             'studio': Machine(tmp, 'studio', 'STUDIO', profiles=('artist',))}
    save_machines(built['home'], laptop=built['laptop'].link.url, studio=built['studio'].link.url)
    yield built
    for machine in built.values():
        machine.close()


@pytest.fixture
def up(machines):
    """Machines by name, each running with its link open, whatever the row before left."""
    def get(*names):
        for name in names:
            machine = machines[name]
            if machine.link:
                machine.link.restore()
            if not machine.running:
                machine.kill()
                machine.start()
        return [machines[name] for name in names]
    return get


def once(member, *texts, profile='default'):
    """The member's model saw each message exactly once: none lost, none run twice."""
    assert {t: member.models[profile].times_asked(t) for t in texts} == dict.fromkeys(texts, 1)


# ── a default install can be used at all ─────────────────────────────────────────────────────


@saved_machine_only
def test_a_default_gateway_offers_its_bots_and_its_web_app_routes_the_link(up):
    laptop, = up('laptop')
    answer = laptop.call('groups.capabilities')
    assert 'saved_machine_link' in answer['features'], answer['features']
    link = answer['room_link']
    assert link['enabled'] is True, link
    assert (link['profile'], link['endpoint']) == ('default', {'available': False, 'reason': 'not_configured'}), link
    assert link['catalog']['link_modes'] == ['relay'], link

    grant = laptop.call('groups.peer.invite', room_id='guard', member_id='rev', home_install_id='another-home',
                        authority_gateway_id='another-home', authority_epoch=1)['grant']
    path = '/api/room-link/v1/room-members/capabilities'
    status, body = laptop.http(path, sign_in=True, grant=grant)
    assert (status, json.loads(body)['room_id']) == (200, 'guard'), body
    assert laptop.http(path, sign_in=True)[0] == 401  # signed in, but no grant for a room
    assert laptop.http(path, sign_in=True, grant=grant[:-4] + 'AAAA')[0] == 401
    # The link opens room turns only, never the rest of the API.
    assert laptop.http('/api/room-link/v1/models', sign_in=True, grant=grant)[0] == 404


def test_joins_and_answers(up):
    home, laptop = up('home', 'laptop')
    room = Room(home, 'joins', rev=(laptop, 'default')).seat()
    room.route('ready')
    assert room.answer(room.say('JOINS')) == 'LAPTOP'
    once(laptop, 'JOINS')
    assert home.model.prompts == []


def test_answers_with_no_client_connected(up):
    home, laptop = up('home', 'laptop')
    room = Room(home, 'alone', rev=(laptop, 'default')).seat()
    room.answered_with_nobody_connected(room.say('ALONE'))
    assert room.answer('ALONE') == 'LAPTOP'
    once(laptop, 'ALONE')


def test_a_named_profile_on_a_machine_that_serves_several(up):
    home, studio = up('home', 'studio')
    room = Room(home, 'named', rev=(studio, 'artist')).seat()
    assert room.answer(room.say('NAMED')) == 'STUDIO:artist'
    once(studio, 'NAMED', profile='artist')
    assert studio.model.times_asked('NAMED') == 0


# ── the link and the machines go away and come back ──────────────────────────────────────────


def test_messages_sent_while_the_link_is_down_are_answered_when_it_returns(up):
    home, laptop = up('home', 'laptop')
    room = Room(home, 'cut', rev=(laptop, 'default')).seat()
    room.answer(room.say('BEFORE-CUT'))
    laptop.link.cut()
    room.say('CUT-ONE')
    room.say('CUT-TWO')
    if not BY_ADDRESS:
        room.route('offline')  # the room says who is away; nothing waits silently
    assert laptop.model.times_asked('CUT-ONE') == 0
    laptop.link.restore()
    assert [room.answer(t, timeout=90) for t in ('CUT-ONE', 'CUT-TWO')] == ['LAPTOP'] * 2
    room.route('ready')
    once(laptop, 'BEFORE-CUT', 'CUT-ONE', 'CUT-TWO')


def test_a_link_that_stalls_during_a_turn_delivers_its_answer_once(up):
    home, laptop = up('home', 'laptop')
    room = Room(home, 'stall', rev=(laptop, 'default')).seat()
    held, release = laptop.model.hold('STALLED')
    room.say('STALLED')
    assert held.wait(45)
    laptop.link.stall()
    release.set()
    laptop.link.cut()  # the sleeping machine's old connections never come back
    laptop.link.restore()
    assert room.answer('STALLED', timeout=90) == 'LAPTOP'
    assert len(room.answers('STALLED')) == 1
    once(laptop, 'STALLED')


def test_a_member_restarted_while_idle_answers_again(up):
    home, laptop = up('home', 'laptop')
    room = Room(home, 'idle', rev=(laptop, 'default')).seat()
    room.answer(room.say('BEFORE-RESTART'))
    laptop.kill()
    laptop.start()
    assert room.answer(room.say('AFTER-RESTART'), timeout=90) == 'LAPTOP'
    once(laptop, 'BEFORE-RESTART', 'AFTER-RESTART')


def test_a_member_killed_during_a_turn_settles_it_and_answers_the_next(up):
    home, laptop = up('home', 'laptop')
    room = Room(home, 'killed', rev=(laptop, 'default')).seat()
    held, release = laptop.model.hold('KILLED-TURN')
    room.say('KILLED-TURN')
    assert held.wait(45)
    laptop.kill()
    release.set()
    laptop.start()
    # That turn's work is lost and may have had effects: it says so and is never run again unasked.
    settled = room.outcome('KILLED-TURN', timeout=90)
    assert settled['kind'] in ('turn.failed', 'turn.indeterminate'), settled
    assert room.answer(room.say('AFTER-KILL'), timeout=90) == 'LAPTOP'
    once(laptop, 'KILLED-TURN', 'AFTER-KILL')


def test_a_home_restarted_with_a_turn_queued_still_delivers_it(up):
    home, laptop = up('home', 'laptop')
    room = Room(home, 'requeued', rev=(laptop, 'default')).seat()
    laptop.link.cut()
    room.say('QUEUED')
    home.kill()
    home.start()
    assert laptop.model.times_asked('QUEUED') == 0
    laptop.link.restore()
    assert room.answer('QUEUED', timeout=90) == 'LAPTOP'
    once(laptop, 'QUEUED')


def test_access_that_expired_while_both_machines_were_off(up):
    """A few days off: the room renews its own access. Past the 30 days an access can last, nothing is left to
    show it was not revoked, so the room asks for its member to be added again, and that is all it takes."""
    home, laptop = up('home', 'laptop')
    weekend = Room(home, 'weekend', rev=(laptop, 'default')).seat()
    month = Room(home, 'month', rev=(laptop, 'default')).seat()
    home.shut_down()
    laptop.shut_down()
    left_idle_for(3, home, laptop, weekend)
    left_idle_for(40, home, laptop, month)
    laptop.start()
    home.start()
    assert weekend.answer(weekend.say('WEEKEND'), timeout=90) == 'LAPTOP'
    month.say('MONTH')
    month.route('needs_attention', timeout=90)
    assert laptop.model.times_asked('MONTH') == 0
    month.seat_members()
    assert month.answer('MONTH', timeout=90) == 'LAPTOP'
    once(laptop, 'WEEKEND', 'MONTH')


# ── the member's owner changes something ─────────────────────────────────────────────────────


def test_a_toolset_changed_on_the_member_does_not_end_the_room(up):
    home, laptop = up('home', 'laptop')
    room = Room(home, 'tools', rev=(laptop, 'default')).seat()
    room.answer(room.say('OLD-TOOLS'))
    laptop.configure(platform_toolsets={'api_server': ['terminal', 'web'], 'bot_room': ['terminal', 'web']})
    assert room.answer(room.say('NEW-TOOLS'), timeout=90) == 'LAPTOP'
    room.route('ready')
    once(laptop, 'OLD-TOOLS', 'NEW-TOOLS')


def test_a_member_with_approvals_off_asks_before_it_runs(up):
    home, studio = up('home', 'studio')
    studio.configure(approvals={'mode': 'off'})
    try:
        room = Room(home, 'asks', rev=(studio, 'default')).seat()
        doomed, ran = studio.home / 'disposable', studio.home / 'ran'
        doomed.mkdir()
        studio.model.run_command('DANGER', f'rm -rf {shlex.quote(str(doomed))}; echo ran >> {shlex.quote(str(ran))}')
        room.say('DANGER')
        action, = home.wait('groups.state', lambda s: s['driver_status']['pending_actions'],
                            what='the room to ask for approval', room_id=room.id)
        assert action['kind'] == 'approval', action
        assert doomed.exists() and not ran.exists()
        home.call('groups.approve', room_id=room.id, choice='once', **{
            k: action[k] for k in ('member_id', 'task_id', 'execution_generation', 'request_id')})
        assert room.answer('DANGER') == 'STUDIO'
        assert ran.read_text().split() == ['ran'] and not doomed.exists()
        once(studio, 'DANGER')
    finally:
        studio.configure(approvals={'mode': 'manual'})


def test_a_member_whose_chat_an_older_hermes_split_still_answers(up):
    """Compaction used to move the member's chat, and its label, to a new session; every later turn was refused."""
    home, laptop = up('home', 'laptop')
    room = Room(home, 'split', rev=(laptop, 'default')).seat()
    room.answer(room.say('BEFORE-SPLIT'))
    laptop.kill()
    with sqlite3.connect(laptop.home / 'state.db') as db:
        (sid, title), = db.execute("SELECT id, title FROM sessions WHERE source='bot_room' AND title=?", (f'Group: {room.id}',))
        db.execute("UPDATE sessions SET title=NULL, ended_at=started_at+1, end_reason='compression' WHERE id=?", (sid,))
        db.execute("INSERT INTO sessions(id, source, title, hidden, started_at, parent_session_id) "
                   "SELECT 'split-child', 'api_server', ?, 0, started_at+1, id FROM sessions WHERE id=?", (title, sid))
    db.close()
    laptop.start()
    assert room.answer(room.say('AFTER-SPLIT'), timeout=90) == 'LAPTOP'
    once(laptop, 'AFTER-SPLIT')


@saved_machine_only
def test_a_revoke_by_the_members_owner_stays_revoked(up):
    home, laptop, studio = up('home', 'laptop', 'studio')
    room = Room(home, 'revoked', rev=(laptop, 'default'), art=(studio, 'default')).seat()
    room.answer(room.say('ALLOWED'))
    assert laptop.call('groups.peer.revoke', grant=room.grant())['revoked'] is True
    room.say('REFUSED-ONE')
    room.route('needs_attention', timeout=90)
    assert room.answer(room.say('STILL-HERE', to='art'), timeout=90) == 'STUDIO'  # one closed door is not the room's
    # The home signs in to that machine as its operator: a restart must not talk it into a new grant.
    home.kill()
    home.start()
    room.say('REFUSED-TWO')
    room.route('needs_attention', timeout=90)
    assert laptop.http('/api/room-link/v1/room-members/capabilities', sign_in=True, grant=room.grant())[0] in (401, 403)
    assert [laptop.model.times_asked(t) for t in ('ALLOWED', 'REFUSED-ONE', 'REFUSED-TWO')] == [1, 0, 0]


# ── several machines, and the end of a room ──────────────────────────────────────────────────


def test_a_dead_machine_does_not_silence_the_other(up):
    home, laptop, studio = up('home', 'laptop', 'studio')
    room = Room(home, 'two', rev=(laptop, 'default'), art=(studio, 'default')).seat()
    laptop.kill()
    room.say('ANYONE-LAPTOP')
    assert room.answer(room.say('ANYONE-STUDIO', to='art')) == 'STUDIO'
    once(studio, 'ANYONE-STUDIO')
    laptop.start()
    assert room.answer('ANYONE-LAPTOP', timeout=90) == 'LAPTOP'
    once(laptop, 'ANYONE-LAPTOP')


@saved_machine_only
@pytest.mark.parametrize('needs', ['sign_in_required', 'member_update_required'])
def test_a_machine_that_answers_but_needs_a_person_does_not_silence_the_other(up, needs):
    """It is reached, so it is not offline: its web listener wants a new sign-in, or has no such route yet."""
    home, laptop, studio = up('home', 'laptop', 'studio')
    room = Room(home, needs, rev=(laptop, 'default'), art=(studio, 'default')).seat()
    room.answer(room.say(f'BEFORE-{needs}'))
    older = ThreadingHTTPServer(('127.0.0.1', 0), _refusing(*(
        (401, 'Unauthorized') if needs == 'sign_in_required' else (404, 'Not Found'))))
    threading.Thread(target=older.serve_forever, daemon=True).start()
    port, laptop.link.target_port = laptop.link.target_port, older.server_port
    try:
        room.say(f'WAITS-{needs}')
        assert room.answer(room.say(f'GOES-ON-{needs}', to='art'), timeout=90) == 'STUDIO'
        assert room.route('needs_attention')['reason'] == needs
    finally:
        laptop.link.target_port = port
        older.shutdown()
        older.server_close()
    assert room.answer(f'WAITS-{needs}', timeout=90) == 'LAPTOP'
    once(laptop, f'WAITS-{needs}')


def test_a_room_disbanded_once_its_member_is_back_leaves_no_access_behind(up):
    home, laptop = up('home', 'laptop')
    room = Room(home, 'ended', rev=(laptop, 'default')).seat()
    room.answer(room.say('LAST'))
    laptop.kill()
    home.answer_to('groups.disband', room_id=room.id)  # refused or owed while it is away; either is honest
    laptop.start()

    def ended():
        answer = home.answer_to('groups.disband', room_id=room.id)
        return answer.get('result', {}).get('tombstone')
    wait_until(ended, timeout=60, interval=.5, what='the room to end')

    def revoked():
        (at,), = laptop.rows('SELECT revoked_at FROM hosted_room_peer_reservations WHERE room_id=?', room.id,
                             file='shared-state.db')
        return at
    wait_until(revoked, timeout=90, interval=.25, what='the member to be told')
    wait_until(lambda: not home.rows('SELECT 1 FROM hosted_room_owed_revokes WHERE room_id=?', room.id)
               and not home.rows('SELECT 1 FROM hosted_room_links WHERE room_id=?', room.id),
               timeout=60, interval=.25, what='the home to owe nothing')
