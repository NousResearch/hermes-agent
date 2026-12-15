"""A turn the gateway's own shutdown interrupted is left unsettled for the next boot to resume; a
user's Stop, a cron run, or a profile with ``desktop.auto_continue.enabled: false`` settles as before."""
from types import SimpleNamespace

import pytest

from gateway.run import _INTERRUPT_REASON_GATEWAY_RESTART, _INTERRUPT_REASON_GATEWAY_SHUTDOWN
from gateway.session_crash_resume import left_for_boot_resume
from persistence.authority.vocabulary import CRON_PRINCIPAL_ID


@pytest.mark.parametrize('cause, principal, config, expected', [
    (_INTERRUPT_REASON_GATEWAY_SHUTDOWN, 'uid:1', '', True),
    (_INTERRUPT_REASON_GATEWAY_RESTART, 'uid:1', '', True),
    (None, 'uid:1', '', False),  # a user's Stop records no gateway cause
    ('Stop requested', 'uid:1', '', False),
    (_INTERRUPT_REASON_GATEWAY_SHUTDOWN, CRON_PRINCIPAL_ID, '', False),
    (_INTERRUPT_REASON_GATEWAY_SHUTDOWN, 'uid:1', 'desktop:\n  auto_continue:\n    enabled: false\n', False),
])
def test_only_a_shutdown_interrupt_is_left_for_the_boot_resume(tmp_path, cause, principal, config, expected):
    (tmp_path / 'config.yaml').write_text(config)
    authority = SimpleNamespace(persistence=SimpleNamespace(scope=SimpleNamespace(profile_dir=tmp_path)))
    row = {'admission_id': 'a1', 'principal_id': principal, 'payload': {'text': 'hi'}}
    captured = {'result': {'interrupted': True, 'interrupt_message': cause}}
    assert left_for_boot_resume(authority, row, captured) is expected
