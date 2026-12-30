"""The assignment fast path must be a superset, including Unicode re.I matches."""
import re

import pytest

from agent import redact, redact_headers


def test_ordinary_progress_skips_assignment_scans(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('progress lines cannot contain a matching assignment key')

    monkeypatch.setattr(redact, 'redact_cookie_assignments', unexpected)
    progress = 'line42 val=128 ' * 400
    assert redact.redact_credential_shapes(progress, force=True) == progress


def test_gate_matches_forced_slow_path(monkeypatch):
    # Every literal word of the gated key grammars must pass the gate, so a new keyword added
    # to a grammar without the gate fails here instead of silently skipping its scan.
    rules = [(re.compile(redact._SECRET_ENV_NAMES), '{}'), (redact._CFG_SECRET_WORD_RE, '{}'),
             (redact._GLUED_CREDENTIAL_ENV_RE, '{}'), (redact._ENV_ASSIGN_LOWER_RE, 'x_{}=v'),
             (redact_headers._COOKIE_ASSIGN_RE, '{}=v')]
    for rule, fmt in rules:
        words = re.findall(r'[a-zA-Z][a-zA-Z0-9_-]*', rule.pattern)
        cases = [fmt.format(w) for w in words if rule.fullmatch(fmt.format(w))]
        assert cases, rule.pattern
        assert not [case for case in cases if not redact.may_have_assignment_key(case)]
    keys = ('KEY', 'PW', 'APP_PASS', 'ACCESS_TOKEN', 'AUTH', 'api-key', 'my.credential',
            'COOKIE', 'secret', 'passWd', 'passWord', 'app_Key', 'paſſword', 'cookİe')
    samples = [f'{key}=synthetic-value-123456789' for key in keys]
    samples += ['num=5\n{"password":"synthetic-value-123456789"}', 'n=7\naccount=user:example1234']
    actual = [redact.redact_credential_shapes(s, force=True) for s in samples]
    monkeypatch.setattr(redact, 'may_have_assignment_key', lambda _: True)
    assert actual == [redact.redact_credential_shapes(s, force=True) for s in samples]
    assert actual != samples
