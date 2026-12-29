"""Real machines for cross-machine group chats: gateway + ``hermes serve`` processes and a link to cut.

Each :class:`Machine` is what a default install runs: ``gateway.run`` and ``hermes serve`` in their own
home, no API server, no key, no ``room_link_url``. The home reaches a member only through a saved
machine (``gateway-connections.json``) whose address is a :class:`Link`, a TCP proxy the test can cut,
stall and restore. Only the model is a stand-in.

``ROOM_MATRIX_LINK=address`` seats members over the older ``gateway.room_link_url`` path instead (API
server + key). It exists to check this harness on a tree without saved-machine links.
"""
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import threading
import urllib.error
import urllib.request

from websockets.asyncio.client import connect

from tests.gateway.fixtures.local_recovery_probe import child_env, seed_offline_models_dev
from tests.gateway.test_normal_runtime_boot import control
from tests.loopback_ports import listen_port
from tests.waiting import async_wait_until, wait_until

ROOT = Path(__file__).resolve().parents[3]
BY_ADDRESS = os.environ.get('ROOM_MATRIX_LINK') == 'address'
SIGN_IN = 'matrix-sign-in-0123456789abcdefghijklmnopqr'
#: What Desktop asked for before the home did it: a day of dispatch, a month of renewal.
LIFETIMES = {'ttl_seconds': 86400, 'status_ttl_seconds': 30 * 86400}
SETTLED = ('message.member', 'turn.failed', 'turn.cancelled', 'turn.indeterminate', 'turn.deferred')


class _Model(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        messages = body.get('messages') or []
        asked = max((i for i, m in enumerate(messages) if m.get('role') == 'user'), default=-1)
        prompt = str(messages[asked].get('content', '')) if messages else ''
        used_tool = any(m.get('role') == 'tool' for m in messages[asked + 1:])
        if messages and not used_tool:
            self.server.prompts.append(prompt)
        for marker, (held, release) in list(self.server.gates.items()):
            if marker in prompt:
                held.set()
                release.wait(120)
        message = {'role': 'assistant', 'content': self.server.reply}
        command = next((c for marker, c in self.server.commands.items() if marker in prompt), None)
        if command and not used_tool:
            message = {'role': 'assistant', 'content': None, 'tool_calls': [{
                'index': 0, 'id': 'call-1', 'type': 'function',
                'function': {'name': 'terminal', 'arguments': json.dumps({'command': command})}}]}
        choice = {'index': 0, 'delta' if body.get('stream') else 'message': message,
                  'finish_reason': 'tool_calls' if message.get('tool_calls') else 'stop'}
        payload = json.dumps({'id': 'fixture', 'choices': [choice], 'usage': {
            'prompt_tokens': 10, 'completion_tokens': 1, 'total_tokens': 11}})
        payload = (f'data: {payload}\n\ndata: [DONE]\n\n' if body.get('stream') else payload).encode()
        try:
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream' if body.get('stream') else 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass


class Model:
    """A model endpoint that answers *reply*, holds prompts at gates and can ask for a command."""

    def __init__(self, reply):
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), _Model)
        self.server.reply, self.server.prompts, self.server.gates, self.server.commands = reply, [], {}, {}
        self.reply, self.prompts = reply, self.server.prompts
        self.url = f'http://127.0.0.1:{self.server.server_port}/v1'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def hold(self, marker):
        self.server.gates[marker] = gate = (threading.Event(), threading.Event())
        return gate

    def run_command(self, marker, command):
        self.server.commands[marker] = command

    def times_asked(self, text):
        """How often a turn was started for *text*: it is the message being answered, not history."""
        return sum(text in prompt for prompt in list(self.prompts))

    def close(self):
        for _, release in self.server.gates.values():
            release.set()
        self.server.shutdown()
        self.server.server_close()


class Link:
    """A TCP proxy in front of a member. ``cut`` refuses connections as a dead tunnel does;
    ``stall`` accepts them and moves no bytes, as a machine that fell asleep does."""

    def __init__(self, target_port):
        self.target_port, self.port = target_port, listen_port()
        self.flowing, self.listener, self.sockets = threading.Event(), None, set()
        self.restore()

    @property
    def url(self):
        return f'http://127.0.0.1:{self.port}'

    def restore(self):
        self.flowing.set()
        if self.listener is None:
            self.listener = socket.create_server(('127.0.0.1', self.port))
            threading.Thread(target=self._accept, args=(self.listener,), daemon=True).start()

    def admit(self):
        return True

    def stall(self):
        self.flowing.clear()

    def cut(self):
        listener, self.listener = self.listener, None
        if listener is not None:
            # Closing alone leaves the port accepting while another thread sits in accept().
            for call in (lambda: listener.shutdown(socket.SHUT_RDWR), listener.close):
                try:
                    call()
                except OSError:
                    pass
        for sock in list(self.sockets):
            self._drop(sock)
        self.flowing.set()  # pumps held by a stall see their closed sockets and end

    def _drop(self, sock):
        self.sockets.discard(sock)
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        sock.close()

    def _accept(self, listener):
        while True:
            try:
                client, _ = listener.accept()
            except OSError:
                return
            if not self.admit():
                client.close()
                continue
            try:
                upstream = socket.create_connection(('127.0.0.1', self.target_port), timeout=5)
            except OSError:
                client.close()
                continue
            upstream.settimeout(None)
            self.sockets |= {client, upstream}
            for pair in ((client, upstream), (upstream, client)):
                threading.Thread(target=self._pump, args=pair, daemon=True).start()

    def _pump(self, source, sink):
        try:
            while data := source.recv(65536):
                self.flowing.wait()
                sink.sendall(data)
        except OSError:
            pass
        self._drop(source)
        self._drop(sink)


async def rpc(ws, method, **params):
    """One call. The first one over SSH opens the tunnel and starts the far backend, which takes most of a minute."""
    await ws.send(json.dumps({'jsonrpc': '2.0', 'id': method, 'method': method, 'params': params}))
    async with asyncio.timeout(120):
        while (reply := json.loads(await ws.recv())).get('id') != method:
            pass
        return reply


class Machine:
    """One install: its home directory, its model, and the two processes a default machine runs."""

    def __init__(self, tmp_path, name, reply, *, profiles=(), web=True, tree=ROOT):
        self.tree = tree  # the Hermes checkout these processes run
        self.name, self.home, self.user = name, tmp_path / name, tmp_path / f'{name}-user'
        self.home.mkdir(mode=0o700)
        self.user.mkdir()
        self.web_args = ()  # ``--host 0.0.0.0`` turns on the web listener's own sign-in
        self.models = {'default': Model(reply)} | {p: Model(f'{reply}:{p}') for p in profiles}
        self.model, self.configs, self.procs, self.desc = self.models['default'], {}, [], None
        self.web_port = listen_port() if web else None
        self.env = child_env() | dict(
            HOME=str(self.user), USERPROFILE=str(self.user), HERMES_HOME=str(self.home), PYTHONPATH=str(tree),
            HERMES_DASHBOARD_SESSION_TOKEN=SIGN_IN, OPENAI_API_KEY='loopback-only', PYTHONUNBUFFERED='1')
        api_port = self._serve_by_address() if BY_ADDRESS and web else None
        self.link = Link(api_port or self.web_port) if web else None
        for profile, model in self.models.items():
            # The model is a stand-in; its title and suggestion side calls would count as prompts.
            config = {'model': {'provider': 'custom', 'default': 'room-model', 'base_url': model.url},
                      'auxiliary': {'title_generation': {'enabled': False}}, 'terminal': {'cwd': str(self.home)}}
            if api_port and profile == 'default':
                config['gateway'] = {'room_link_url': self.link.url, 'platforms': {
                    'api_server': {'enabled': True, 'port': api_port, 'host': '127.0.0.1'}}}
            self.profile_home(profile).mkdir(parents=True, exist_ok=True, mode=0o700)
            self.configs[profile] = {}
            self.configure(profile, **config)
        seed_offline_models_dev(self.home)

    def _serve_by_address(self):
        port = listen_port()
        self.env |= dict(API_SERVER_KEY='address-path-key-0123456789', API_SERVER_ENABLED='true',
                         API_SERVER_PORT=str(port))
        return port

    def profile_home(self, profile):
        return self.home if profile == 'default' else self.home / 'profiles' / profile

    def configure(self, profile='default', **changes):
        """Set top-level config keys, as the machine's owner editing the file (a running gateway reads it live)."""
        self.configs[profile] |= changes
        (self.profile_home(profile) / 'config.yaml').write_text(json.dumps(self.configs[profile]))

    # ── processes ────────────────────────────────────────────────────────────────────────────

    def _spawn(self, *args):
        with (self.home / 'processes.log').open('a') as log:
            proc = subprocess.Popen([sys.executable, *args], cwd=self.tree, env=self.env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT)
        self.procs.append(proc)
        return proc

    def start(self):
        """Boot both processes at once and wait for each: a machine coming (back) online."""
        gateway = self._spawn('-m', 'gateway.run')
        web = self._spawn('-m', 'hermes_cli.main', 'serve', '--port', str(self.web_port), *self.web_args) if self.web_port else None

        def ready():
            assert gateway.poll() is None, self._log()
            try:
                desc = control(self.home, 'identify')
            except (OSError, ValueError):
                return None
            return desc if desc.get('state') == 'ready' else None

        def serving():
            assert web.poll() is None, self._log()
            return self.http('/api/health')[0] == 200
        self.desc = wait_until(ready, timeout=120, interval=.05, what=f'{self.name} gateway ready')
        if web:
            wait_until(serving, timeout=120, interval=.05, what=f'{self.name} web listener ready')

    def _log(self):
        return (self.home / 'processes.log').read_text()[-4000:]

    def kill(self):
        """Power off: every process of this install dies at once, workers included."""
        import psutil
        for proc in self.procs:
            if proc.poll() is None:
                proc.kill()
        for other in psutil.process_iter():
            try:
                if other.environ().get('HERMES_HOME', '').startswith(str(self.home)):
                    other.kill()
            except (psutil.Error, OSError):
                continue
        for proc in self.procs:
            proc.wait(timeout=10)
        self.procs = []

    def shut_down(self):
        """Turn off in order: the gateway gets its SIGTERM and lets go of what it holds."""
        for proc in self.procs:
            proc.terminate()
        for proc in self.procs:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                break
        self.kill()

    @property
    def running(self):
        return bool(self.procs) and all(proc.poll() is None for proc in self.procs)

    def close(self):
        self.kill()
        if self.link:
            self.link.cut()
        for model in self.models.values():
            model.close()

    # ── what the test reads ──────────────────────────────────────────────────────────────────

    def _socket(self):
        """Desktop's socket: host-scoped, so ``profile`` in a call picks any profile this machine serves."""
        ticket = control(self.home, 'session-ticket', {
            'profile_id': str(self.home), 'instance_id': self.desc['instance_id'],
            'purpose': 'interactive', 'scope': 'host'})['ticket']
        return connect(self.desc['api_origin'].replace('http:', 'ws:') + '/api/ws', max_queue=None,
                       subprotocols=['hermes-gateway-v1', f'hermes-gateway-ticket.{ticket}'])

    def answer_to(self, method, **params):
        """The raw JSON-RPC answer, over a socket opened for this one call (no client stays connected)."""
        async def once():
            async with self._socket() as ws:
                return await rpc(ws, method, **params)
        return asyncio.run(once())

    def call(self, method, **params):
        answer = self.answer_to(method, **params)
        assert 'result' in answer, f'{method} on {self.name}: {answer.get("error")}'
        return answer['result']

    def wait(self, method, ready, *, what, timeout=45, **params):
        """Poll *method* on one socket until ``ready(result)`` is truthy, and return that."""
        last = {}

        async def poll():
            async with self._socket() as ws:
                async def probe():
                    last.clear()
                    last.update(await rpc(ws, method, **params))
                    return ready(last['result']) if 'result' in last else None
                return await async_wait_until(probe, timeout=timeout, interval=.1, what=what)
        try:
            return asyncio.run(poll())
        except AssertionError as exc:
            raise AssertionError(f'{exc}; last {method}: {json.dumps(last)[-3000:]}') from None

    def rows(self, sql, *args, file='state.db'):
        """Read a store of this machine: its own rooms are in ``state.db``, what it lent in ``shared-state.db``."""
        with sqlite3.connect(f'file:{self.home / file}?mode=ro', uri=True) as db:
            return db.execute(sql, args).fetchall()

    def http(self, path, *, sign_in=False, grant=None, method='GET', body=None):
        """``(status, text)`` of a request to this machine's own web listener."""
        headers = {'Content-Type': 'application/json'}
        if sign_in:
            headers['X-Hermes-Session-Token'] = SIGN_IN
        if grant:
            headers['X-Hermes-Room-Grant'] = grant
        request = urllib.request.Request(f'http://127.0.0.1:{self.web_port}{path}', headers=headers, method=method,
                                         data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode()
        except OSError:
            return 0, ''


def save_machines(home, **machines):
    """Write the home's saved-machines file, one ``remote`` entry per ``id=url``, as Desktop does."""
    entries = [{'id': 'local', 'label': 'This device', 'kind': 'local'}] + [
        {'id': name, 'label': name, 'kind': 'remote', 'url': url, 'authMode': 'token',
         'token': {'encoding': 'plain', 'value': SIGN_IN}} for name, url in machines.items()]
    path = home.home / 'gateway-connections.json'
    path.write_text(json.dumps({'version': 2, 'revision': 1, 'primary': 'local', 'connections': entries}))
    path.chmod(0o600)


class Room:
    """One group chat on *home*; ``members`` maps a member id to ``(machine, profile)``."""

    def __init__(self, home, room_id, **members):
        self.home, self.id, self.members = home, room_id, members

    def _pins(self):
        if BY_ADDRESS:
            self._links = {m: machine.wait(
                'groups.capabilities', lambda r: r['room_link'] if r['room_link']['enabled'] else None,
                what=f'{m} can be lent', **_profile(profile)) for m, (machine, profile) in self.members.items()}
            return {m: link['catalog'] for m, link in self._links.items()}
        wanted = {machine.name: [profile] for machine, profile in self.members.values()}
        reach = self.home.call('groups.peer.reachable', connection_ids=list(wanted), profiles=wanted)
        for name in wanted:
            assert reach[name]['ready'] is True, reach
        return {m: reach[machine.name]['catalogs'][profile] for m, (machine, profile) in self.members.items()}

    def create(self):
        catalogs = self._pins()
        seats = [{'member_id': 'host', 'profile': 'default', 'handle': 'host'}] + [
            {'member_id': m, 'profile': profile, 'handle': m, 'target': {
                'kind': 'peer', 'peer_id': catalogs[m]['installation_id'], 'profile': profile,
                'installation_id': catalogs[m]['installation_id'],
                'capability_digest': catalogs[m]['catalog_digest']}}
            for m, (_, profile) in self.members.items()]
        self.room = self.home.call('groups.create', room_id=self.id, name=self.id, members=seats)['room']
        return self

    def seat(self):
        """Create the room and seat every member, as Desktop does."""
        self.create().seat_members()
        return self

    def seat_members(self):
        for member_id, (machine, profile) in self.members.items():
            if BY_ADDRESS:
                self._seat_by_address(member_id, machine, profile)
            else:
                seated = self.home.call('groups.peer.seat', room_id=self.id, member_id=member_id,
                                        connection_id=machine.name)
                assert seated['registered'] is True, seated

    def _seat_by_address(self, member_id, machine, profile):
        gateway, catalog = self.room['authority_gateway_id'], self._links[member_id]['catalog']
        grant = machine.call(
            'groups.peer.invite', room_id=self.id, member_id=member_id, home_install_id=gateway,
            authority_gateway_id=gateway, authority_epoch=self.room['authority_epoch'], **LIFETIMES,
            **_profile(profile))['grant']
        self.home.call('groups.peer.register', room_id=self.id, member_id=member_id, grant=grant, catalog=catalog,
                       target_url=catalog['endpoint']['url'], target_profile=profile)

    def say(self, text, *, to='rev'):
        """Post one message in a thread of its own; its text is the thread's id."""
        sent = self.home.call('groups.send', room_id=self.id, event_id=text,
                              payload={'text': f'@{to} {text}', 'thread_id': text})
        assert sent['accepted'], sent
        return text

    def outcome(self, text, *, kinds=SETTLED, timeout=45):
        """The first event of *kinds* in *text*'s thread, over a client socket."""
        return self.home.wait(
            'groups.log', lambda page: next((e for e in page['events'] if e['kind'] in kinds
                                             and e['payload'].get('thread_id') == text), None),
            what=f'{"/".join(kinds)} for {text}', timeout=timeout, room_id=self.id)

    def answer(self, text, *, timeout=45):
        """*text*'s answer. A turn that failed for good reports itself instead of running out the clock."""
        event = self.outcome(text, kinds=('message.member', 'turn.failed', 'turn.cancelled'), timeout=timeout)
        assert event['kind'] == 'message.member', event
        return event['payload']['text']

    def answers(self, text):
        return [e for e in self.home.call('groups.log', room_id=self.id)['events']
                if e['kind'] == 'message.member' and e['payload'].get('thread_id') == text]

    def answered_with_nobody_connected(self, text, timeout=45):
        """Wait on the home's own file, so no client is connected while the turn runs."""
        wait_until(lambda: self.home.rows(
            "SELECT 1 FROM hosted_room_events WHERE room_id=? AND kind='message.member' "
            "AND json_extract(payload_json, '$.thread_id')=?", self.id, text),
            timeout=timeout, interval=.1, what=f'{text} answered with no client connected')

    def state(self):
        return self.home.call('groups.state', room_id=self.id)['driver_status']

    def route(self, status, *, member_id='rev', timeout=45):
        """Wait until the room itself says *member_id*'s route is *status*."""
        return self.home.wait(
            'groups.state', lambda s: next((r for r in s['driver_status']['peer_routes'] if r['member_id'] == member_id
                                            and r['status'] == status), None),
            what=f'route {member_id} {status}', timeout=timeout, room_id=self.id)

    def grant(self, member_id='rev'):
        (grant,), = self.home.rows('SELECT "grant" FROM hosted_room_links WHERE room_id=? AND member_id=?',
                                   self.id, member_id)
        return grant


def _profile(profile):
    return {} if profile == 'default' else {'profile': profile}


def left_idle_for(days, home, member, *rooms):
    """Age *rooms*' access by *days*, with both machines off: the files hold what they would hold after
    that long. The member's own signer re-signs the same grant with an earlier ``issued_at``."""
    from gateway.hosted_room_peer import decode_room_grant, gateway_room_grant_secret, issue_room_grant
    assert not home.running and not member.running
    secret, shift = gateway_room_grant_secret(member.home), days * 86400
    identity = ('grant_id', 'room_id', 'home_install_id', 'authority_gateway_id', 'authority_epoch', 'member_id',
                'target_install_id', 'target_profile', 'execution_policy_digest', 'permissions')
    for room in rooms:
        claims = decode_room_grant(secret, room.grant(), permission='status')
        aged = issue_room_grant(
            secret, **{k: claims[k] for k in identity}, issued_at=claims['issued_at'] - shift,
            ttl_seconds=claims['expires_at'] - claims['issued_at'],
            status_expires_at=claims['status_expires_at'] - shift)
        with sqlite3.connect(home.home / 'state.db') as db:
            assert db.execute('UPDATE hosted_room_links SET "grant"=? WHERE room_id=?', (aged, room.id)).rowcount == 1
        with sqlite3.connect(member.home / 'shared-state.db') as db:
            assert db.execute('UPDATE hosted_room_peer_reservations SET expires_at=expires_at-?, '
                              'created_at=created_at-?, updated_at=updated_at-? WHERE room_id=?',
                              (shift, shift, shift, room.id)).rowcount == 1
