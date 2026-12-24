"""EM-08-PRIOR-CREATE: the shipped best-effort writers keep what an earlier pass staged for their file."""

import os
import stat
from contextlib import suppress
from unittest.mock import Mock

import pytest
from home_common import apply, machine
from test_setup_profile import GUIDED, sessions
from test_welcome_guest import PASS as GUEST_PASS
from test_welcome_guest import m as guest_machine

from hermes_upgrade.engine.api import Migration, Reporter, Step
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.routines.dotenv_repair_encoding import since_0_20_0 as dotenv
from hermes_upgrade.routines.dotenv_seed_profile import sweep

# caller -> (file, target, live bytes, bytes of the earlier pass, bytes only the failing write has)
CALLERS = {
    'returning-user': ('config.yaml', '0.21.6', b'model: x\n', b'model: {provider: auto}  # early\n',
                       b'setup_intro'),
    GUEST_PASS: ('config.yaml', '0.22.0', b'model: x\n', b'model: {provider: auto}  # early\n', b'run: true'),
    'dotenv': ('env-fixture', '1.0.2', b' A=original\0', b' A=earlier\0', b'A=earlier'),
}


@pytest.mark.parametrize('earlier', ['create', 'replace', 'none-live', 'none-absent'])
@pytest.mark.parametrize('cut', ['before-write', 'after-rewrite', 'after-write'])
@pytest.mark.parametrize('caller', CALLERS)
def test_failed_write_restores_the_earlier_operation(tmp_path, monkeypatch, caller, cut, earlier):
    datum, target, live, prior, marker = CALLERS[caller]
    if caller == 'dotenv' and earlier == 'none-absent':
        pytest.skip('the pre-sanitizer never creates the file')
    if earlier.startswith('none'):
        prior = live
        marker = b'A=original' if caller == 'dotenv' else marker
        if caller == GUEST_PASS:
            live = prior = b'model: {provider: auto}\n'
    root = tmp_path / 'home'
    root.mkdir()
    path = root / datum
    if earlier in ('replace', 'none-live'):
        path.write_bytes(live)
        path.chmod(0o604)
    if caller == 'returning-user':
        sessions(root, 1)
    monkeypatch.setattr(dotenv, 'PATH', datum if caller == 'dotenv' else dotenv.PATH)
    write, attempts = View.write_bytes, []

    def fault(home, rel, data):
        if rel == datum and marker in data and data != prior:
            attempts.append(data)
            if cut != 'before-write':
                write(home, rel, data[:3] if cut == 'after-rewrite' else data)
            raise PermissionError('synthetic stage failure')
        return write(home, rel, data)

    monkeypatch.setattr(View, 'write_bytes', fault)

    def stage(ctx):
        if earlier in ('create', 'replace'):
            ctx.home.write_bytes(datum, prior)
            ctx.home.chmod(datum, 0o640)

    early = Step('fixture-earlier', 'early', 'root', lambda ctx: True, stage)
    if caller == 'dotenv':
        class State:
            def __init__(self, home):
                self.home, self.machine, self.target = home, guest_machine(), target

            @staticmethod
            def suppressed(error, *, source):
                return suppress(error)

        repair = Step('fixture-repair', 'repair', 'root', lambda ctx: True,
                      lambda ctx: dotenv.run(None, State(ctx.home)))
        run(discover(root), [Migration('1.0.1', target, (early, repair))], reporter=Mock(spec=Reporter),
            evidence=None)
    else:
        facts = machine(env=GUIDED) if caller == 'returning-user' else guest_machine()
        _, owed = apply(root, target, caller, facts, owed_ok=True, before=(early,))
        assert len(owed) == 1 and owed[0].kind == 'damaged'
    assert len(attempts) == 1
    assert path.exists() == (earlier != 'none-absent')
    if path.exists():
        assert path.read_bytes() == prior
        if os.name != 'nt':
            assert stat.S_IMODE(path.stat().st_mode) == (0o604 if earlier == 'none-live' else 0o640)


def test_failed_profile_seed_keeps_an_earlier_removal(tmp_path, monkeypatch):
    # A further copy of the pattern: discarding the failed seed also dropped the earlier DELETE.
    profile = tmp_path / 'profiles/p'
    profile.mkdir(parents=True)
    for home in (tmp_path, profile):
        (home / 'config.yaml').write_bytes(b'{}\n')
    (tmp_path / '.env').write_bytes(b'A=root\n')
    (profile / '.env').write_bytes(b'A=stale\n')
    write, attempts = View.write_bytes, []

    def fault(home, rel, data):
        if home.profile == 'p' and rel == sweep.PATH:
            attempts.append(data)
            write(home, rel, data[:3])
            raise PermissionError('synthetic stage failure')
        return write(home, rel, data)

    monkeypatch.setattr(View, 'write_bytes', fault)
    early = Step('fixture-earlier', 'early', 'root', lambda ctx: True,
                 lambda ctx: next(h for h in ctx.homes if h.profile == 'p').remove('.env'))
    _, owed = apply(tmp_path, '0.21.0', 'seed-profile-env', guest_machine(), owed_ok=True, before=(early,))
    assert len(attempts) == 1 and len(owed) == 1
    assert not (profile / '.env').exists()
