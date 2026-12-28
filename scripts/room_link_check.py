#!/usr/bin/env -S bash -c 'exec "$BASH" "$(dirname "$0")/run-in-hermes-env" python3 "$0" "$@"'
"""Check cross-machine group chats between two real machines, over a real SSH saved machine.

    scripts/room_link_check.py                      # this checkout, here and on spark2
    scripts/room_link_check.py --tree ~/src/hermes  # another checkout, at the same path on both

A scratch gateway here owns the group chat; a scratch gateway on the far machine lends the bot. The home
reaches it exactly as Desktop's SSH machines are reached (``kind: ssh``), so tunnels, the far ``hermes
serve`` and sign-in are the product's own. Prints one line per check and a table; exits 1 when any failed.

Nothing real is touched. Every process runs in a scratch home, and the far side answers on an sshd of its
own (no root, one throwaway key) because the product takes the far home from the SSH login: the machine's
own sshd would lead it to the real one. The run stops before the product connects if it still would. The far side ends with this process, however this process ends.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl  # windows-footgun: ok -- runs between two POSIX machines
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
# The machines are the test matrix's own, so this runs on the test environment run-in-hermes-env prepared.
_TEST_PYTHON = os.environ.get('__HERMES_TEST_PYTHON')
if __name__ == '__main__' and _TEST_PYTHON and Path(_TEST_PYTHON) != Path(sys.executable):
    os.execv(_TEST_PYTHON, [_TEST_PYTHON, *sys.argv])

from tests.gateway.fixtures.room_machines import Machine, Room
from tests.loopback_ports import listen_port
from tests.waiting import wait_until

SCRATCH = Path.home() / '.hermes' / 'cache' / 'scratch'
NAME = 'far'  # the saved machine's id


# ── the far machine ──────────────────────────────────────────────────────────────────────────


class FarSide:
    """Runs on the far machine: a scratch gateway, and the sshd that is its only way in."""

    def __init__(self, tree: str, address: str, public_key: str):
        self.dir = Path(tempfile.mkdtemp(prefix='rl-', dir=SCRATCH))
        self.machine = Machine(self.dir, NAME, 'FAR', web=False, tree=Path(tree))
        self.sshd, self.address, self.port = None, address, listen_port()
        hermes, host_key, config = self.dir / 'hermes', self.dir / 'host_key', self.dir / 'sshd_config'
        env = ' '.join(shlex.quote(f'{k}={v}') for k, v in self.machine.env.items())
        # The login shell sshd starts has the user's own HOME; the backend must never see it.
        hermes.write_text(f'#!/bin/sh\nexec env -i HERMES_DESKTOP="$HERMES_DESKTOP" {env} '
                          f'{shlex.quote(sys.executable)} -m hermes_cli.main "$@"\n')
        hermes.chmod(0o700)
        subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-f', str(host_key)],
                       check=True, stdin=subprocess.DEVNULL, timeout=30)
        (self.dir / 'authorized_keys').write_text(public_key, encoding='utf-8')
        config.write_text('\n'.join((
            f'ListenAddress {address}', f'Port {self.port}', f'HostKey {host_key}', 'PidFile none', 'UsePAM no',
            f'AuthorizedKeysFile {self.dir}/authorized_keys', 'StrictModes no', 'PasswordAuthentication no',
            'KbdInteractiveAuthentication no', # The product keeps its SSH lock files under ~ and the rest under HERMES_HOME.
            f'SetEnv HERMES_HOME={self.machine.home} HOME={self.machine.user}', '')))

    def boot(self) -> dict:
        self.link_up()
        self.machine.start()
        import getpass
        return {'port': self.port, 'user': getpass.getuser(), 'hermes': str(self.dir / 'hermes'), 'dir': str(self.dir)}

    def link_up(self) -> None:
        if self.sshd is None:
            with (self.dir / 'sshd.log').open('a') as log:
                self.sshd = subprocess.Popen(['/usr/sbin/sshd', '-D', '-e', '-f', str(self.dir / 'sshd_config')],
                                             stdin=subprocess.DEVNULL, stdout=log, stderr=log)

    def link_down(self) -> None:
        """The far machine drops off the network: its listener and every open tunnel die at once."""
        import psutil
        if self.sshd is not None:
            for proc in (*psutil.Process(self.sshd.pid).children(recursive=True), self.sshd):
                with contextlib.suppress(psutil.Error, ProcessLookupError):
                    proc.kill()
            self.sshd.wait(10)
            self.sshd = None

    def power_off(self) -> None:
        self.link_down()
        self.machine.kill()

    def power_on(self) -> None:
        self.machine.start()
        self.link_up()

    def configure(self, **changes) -> None:
        self.machine.configure(**changes)

    def times_asked(self, text: str) -> int:
        return self.machine.model.times_asked(text)

    def log(self) -> str:
        logs = [self.dir / 'sshd.log', *self.machine.user.rglob('desktop-ssh/**/*.log')]  # the backend SSH started
        return '\n'.join([self.machine._log(), *(f'[{p.name}] {p.read_text(errors="replace")[-1500:]}' for p in logs)])

    def close(self) -> None:
        self.link_down()
        self.machine.close()
        shutil.rmtree(self.dir, ignore_errors=True)


def serve_far_side() -> int:
    """Obey one JSON call per stdin line. End of input means the other machine is done, or gone."""
    first = json.loads(sys.stdin.readline())
    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):  # windows-footgun: ok -- runs between two POSIX machines over sshd
        signal.signal(sig, _stop)
    side = FarSide(**first)
    try:
        for line in sys.stdin:
            call = json.loads(line)
            try:
                answer = {'result': getattr(side, call['do'])(**call['with'])}
            except Exception as exc:  # health: allow BLE001 -- reported to the driver, which fails the check
                answer = {'error': f'{type(exc).__name__}: {exc}'}
            print('>' + json.dumps(answer), flush=True)
    finally:
        for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):  # windows-footgun: ok -- runs between two POSIX machines over sshd
            signal.signal(sig, signal.SIG_IGN)
        side.close()
    return 0


class Far:
    """The driver's handle on :class:`FarSide`, over the user's normal SSH. ``far.verb(**args)``."""

    name = NAME

    def __init__(self, host: str, tree: Path, address: str, public_key: str):
        inner = f'cd {shlex.quote(str(REPO))} && exec scripts/room_link_check.py --far-side'
        self.proc = subprocess.Popen(
            ['ssh', '-o', 'BatchMode=yes', '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=3', host,
             f'bash -c {shlex.quote(inner)}'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self._send({'tree': str(tree), 'address': address, 'public_key': public_key})

    def _send(self, message: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(message) + '\n')
        self.proc.stdin.flush()

    def __getattr__(self, verb: str):
        def call(**args):
            self._send({'do': verb, 'with': args})
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                if line.startswith('>'):
                    answer = json.loads(line[1:])
                    if 'error' in answer:
                        raise RuntimeError(f'{verb} on the far machine: {answer["error"]}')
                    return answer['result']
            raise RuntimeError('the far machine went away')
        return call

    def end(self) -> None:
        with contextlib.suppress(OSError):
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        try:
            self.proc.wait(60)
        except subprocess.TimeoutExpired:
            self.proc.kill()


# ── the home, and the checks ─────────────────────────────────────────────────────────────────


def make_home(scratch: Path, tree: Path) -> Machine:
    home = Machine(scratch, 'h', 'HOME', web=False, tree=tree)
    # Host keys of throwaway sshds stay out of the user's known_hosts.
    wrapper = scratch / 'bin' / 'ssh'
    wrapper.parent.mkdir()
    wrapper.write_text(f'#!/bin/sh\nexec {shlex.quote(shutil.which("ssh") or "ssh")} -F /dev/null '
                       f'-o UserKnownHostsFile={shlex.quote(str(scratch / "known_hosts"))} "$@"\n')
    wrapper.chmod(0o700)
    home.env['PATH'] = f'{wrapper.parent}{os.pathsep}{home.env["PATH"]}'
    return home


def save_ssh_machine(home: Machine, address: str, key: Path, far: dict) -> None:
    path = home.home / 'gateway-connections.json'
    path.write_text(json.dumps({'version': 2, 'revision': 1, 'primary': 'local', 'connections': [
        {'id': 'local', 'label': 'This device', 'kind': 'local'},
        {'id': NAME, 'label': NAME, 'kind': 'ssh', 'host': address, 'user': far['user'], 'port': far['port'],
         'keyPath': str(key), 'remoteHermesPath': far['hermes']}]}))
    path.chmod(0o600)


def require_scratch_login(scratch: Path, address: str, key: Path, far: dict) -> None:
    """Refuse to go on when the far login still leads to the user's own home."""
    login = subprocess.run(
        [str(scratch / 'bin' / 'ssh'), '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=accept-new', '-o',
         'IdentitiesOnly=yes', '-i', str(key), '-p', str(far['port']), f'{far["user"]}@{address}',
         'printf "%s\\n%s\\n" "$HOME" "$HERMES_HOME"'],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False)
    homes = login.stdout.split()
    if len(homes) != 2 or not all(home.startswith(far['dir'] + '/') for home in homes):
        raise SystemExit(f'the far login is not a scratch one: {homes} {login.stderr.strip()}')


class Checks:
    def __init__(self, home: Machine, far: Far):
        self.home, self.far, self.rows = home, far, []
        self.room = Room(home, 'two-machines', rev=(far, 'default'))

    def run(self, name: str, check) -> bool:
        started = time.monotonic()
        try:
            detail, ok = check() or '', True
        except Exception as exc:  # health: allow BLE001 -- every failure is a row of the table, and the rest still run
            detail, ok = ' '.join(f'{type(exc).__name__}: {exc}'.split())[:600], False
        self.rows.append((name, ok, time.monotonic() - started, detail))
        print(f'{"ok  " if ok else "FAIL"} {name} ({self.rows[-1][2]:.0f}s) {detail}', flush=True)
        return ok

    def answered(self, text: str, timeout: float = 120) -> None:
        reply = self.room.answer(text, timeout=timeout)
        asked = self.far.times_asked(text=text)
        assert (reply, asked, len(self.room.answers(text))) == ('FAR', 1, 1), (reply, asked)

    def ask(self, text: str) -> None:
        self.answered(self.room.say(text))

    def join(self) -> None:
        row: dict = {}

        def usable() -> bool:  # the first look also brings up the tunnel and the far backend
            row.update(self.home.call('groups.peer.reachable', connection_ids=[NAME], profiles={})[NAME])
            return row['ready']
        try:
            wait_until(usable, timeout=120, interval=2)
        except AssertionError:
            raise AssertionError(f'the far machine is not usable: {row}') from None
        self.room.seat()

    def link_dies(self, tag: str = '') -> None:
        self.far.link_down()
        text = self.room.say(f'LINK-DOWN{tag}')
        self.room.route('offline', timeout=120)
        assert self.far.times_asked(text=text) == 0
        self.far.link_up()
        self.answered(text, timeout=240)
        self.room.route('ready')

    def far_machine_off(self, tag: str = '') -> None:
        self.far.power_off()
        text = self.room.say(f'MACHINE-OFF{tag}')
        self.room.route('offline', timeout=120)
        self.far.power_on()
        self.answered(text, timeout=240)

    def toolset_changes(self) -> None:
        tools = ['terminal', 'web']
        self.far.configure(platform_toolsets={'api_server': tools, 'bot_room': tools})
        self.ask('NEW-TOOLS')

    def soak(self, number: int) -> None:
        self.link_dies(f'-R{number}')
        self.far_machine_off(f'-R{number}')
        self.ask(f'STEADY-R{number}')

    def all(self, rounds: int) -> None:
        if not self.run('join from a saved SSH machine', self.join):
            return
        self.run('answers', lambda: self.ask('FIRST'))
        self.run('link killed, message waits, link back', self.link_dies)
        self.run('far machine off, message waits, back on', self.far_machine_off)
        self.run('one toolset changed on the far machine', self.toolset_changes)
        for number in range(1, rounds + 1):
            self.run(f'soak round {number} of {rounds}', lambda: self.soak(number))

    def table(self) -> int:
        width = max((len(name) for name, *_ in self.rows), default=5)
        print(f'\n{"check":{width}}  result  seconds')
        for name, ok, seconds, _ in self.rows:
            print(f'{name:{width}}  {"ok" if ok else "FAILED":6}  {seconds:7.1f}')
        return 0 if self.rows and all(ok for _, ok, *_ in self.rows) else 1


def _stop(signum, _frame):
    raise SystemExit(128 + signum)


def _sync(trees) -> None:
    """Put each checkout, uncommitted edits included, at the same path on the far machine."""
    for tree in trees:
        print(f'copying {tree} to the far machine', flush=True)  # the first time also builds its environment
        done = subprocess.run(['offload', '--on', 'spark2', '--', 'scripts/run-in-hermes-env true'], cwd=tree, check=False,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1800)
        if done.returncode:
            raise SystemExit(f'could not copy {tree} to the far machine:\n{done.stderr[-2000:]}')


def drive(args) -> int:
    tree = args.tree.expanduser().resolve()
    lock = (SCRATCH / 'room-link-check.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('another room_link_check is running') from None
    for sig in (signal.SIGHUP, signal.SIGTERM):  # windows-footgun: ok -- runs between two POSIX machines over sshd
        signal.signal(sig, _stop)
    watchdog = threading.Timer(args.minutes * 60, os.kill, (os.getpid(), signal.SIGTERM))
    watchdog.daemon = True
    watchdog.start()
    if not args.no_sync:
        _sync(dict.fromkeys((REPO, tree)))
    # Short: an SSH control socket under it must fit in 104 bytes, else the product falls back to /tmp.
    scratch = Path(tempfile.mkdtemp(prefix='rl-', dir=SCRATCH))
    address, home, far = args.host.rpartition('@')[2], None, None
    try:
        key = scratch / 'key'
        subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-f', str(key)], check=True,
                       stdin=subprocess.DEVNULL, timeout=30)
        home = make_home(scratch, tree)
        far = Far(args.host, tree, address, key.with_suffix('.pub').read_text(encoding='utf-8-sig'))
        booted = far.boot()
        require_scratch_login(scratch, address, key, booted)
        save_ssh_machine(home, address, key, booted)
        home.start()
        checks = Checks(home, far)
        checks.all(args.rounds)
        failed = checks.table()
        if failed:
            print(f'\n── home log ──\n{home._log()}\n── far log ──\n{far.log()}', file=sys.stderr)
        return failed
    finally:
        watchdog.cancel()
        for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):  # windows-footgun: ok -- runs between two POSIX machines over sshd
            signal.signal(sig, signal.SIG_IGN)
        if far:
            far.end()
        if home:
            _close_masters(scratch, home)
            home.close()
        shutil.rmtree(scratch, ignore_errors=True)


def _close_masters(scratch: Path, home: Machine) -> None:
    """The product's SSH masters detach from the gateway; end the ones this run's home opened."""
    for control in (home.home / 'gateway-ssh').glob('*.sock'):
        subprocess.run([str(scratch / 'bin' / 'ssh'), '-O', 'exit', '-o', f'ControlPath={control}', 'x'],
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=30, check=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tree', type=Path, default=REPO, help='the Hermes checkout to run (default: this one)')
    parser.add_argument('--host', default='teknium@100.68.219.65', help='SSH destination of the far machine')
    parser.add_argument('--rounds', type=int, default=3, help='soak rounds (default 3)')
    parser.add_argument('--minutes', type=float, default=30, help='give up, and clean up, after this long')
    parser.add_argument('--no-sync', action='store_true', help='the far machine already has these checkouts')
    parser.add_argument('--far-side', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    return serve_far_side() if args.far_side else drive(args)


if __name__ == '__main__':
    raise SystemExit(main())
