"""Tests for the receipt-recovery window wiring (issue #163789).

The behavior cases here extend tests/agent/test_worker_receipt_recovery.py with the
cases neither the upstream table nor the issue's reproduction ran:

1. A stall that ends INSIDE the advertised 180 s window can still kill the worker,
   because the window is counted from the first attempt's START (single-attempt shape).
2. RECEIPT_RECOVERY_S is read as a module attribute at call time, so a config/env hook
   is a one-line change: the same upstream scenario re-run with the constant patched to
   600 s resends further out (structural proof of configurability).
3. Full-chain demo of the issue's proposal shape: agent.deadline.resolve_timeout()
   (config ``timeouts:`` > env var > default) driving the window end to end.
"""
import ssl
from types import SimpleNamespace

import pytest

import agent.runtime_session_store as session_store
from agent.deadline import resolve_timeout
from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError

SCOPE = {'session_id': 's', 'execution_id': 'w', 'epoch': 1}


def _receipt_timeout():
    return session_store.WorkerReceiptTimeout('worker_receipt_timeout')


def _run_window_scenario(tmp_path, monkeypatch, budget_s, wait, cost, name='private'):
    """Same fake-clock harness as the upstream table: every attempt raises receipt timeout."""
    clock = SimpleNamespace(now=1000.0)

    def sleep(seconds):
        clock.now += seconds

    monkeypatch.setattr(session_store, 'time', SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    if budget_s is not None:
        monkeypatch.setattr(session_store, 'RECEIPT_RECOVERY_S', budget_s)
    calls = []

    def rpc(method, **params):
        calls.append(params['sequence'])
        clock.now += (wait if len(calls) == 1 else cost)
        raise _receipt_timeout()

    store = RuntimeSessionStore(rpc, SCOPE, tmp_path / name)
    try:
        with pytest.raises(session_store.WorkerReceiptTimeout):
            store.append_messages_batch('s', [{'role': 'user', 'content': 'hi'}])
        return len(calls), clock.now - 1000.0
    finally:
        store._outbox_owner.close()


def test_slow_first_attempt_dies_inside_the_advertised_window(tmp_path, monkeypatch):
    """One 170 s attempt: the window has 10 s left, less than the attempt, so it stands at 170 s.

    A 170-180 s single-attempt stall is INSIDE the advertised 180 s window yet still fatal:
    the window runs from the first attempt's start, not from the last owner contact.
    """
    sends, elapsed = _run_window_scenario(tmp_path, monkeypatch, None, 170.0, 170.0)
    assert (sends, elapsed) == (1, 170.0)


def test_budget_is_a_live_module_attribute_one_line_hook(tmp_path, monkeypatch):
    """Patching the constant to 600 s extends the resends with zero structural change.

    Upstream's own 75 s-attempt row ends at 150 s (2 sends) under the 180 s budget;
    the identical scenario under a 600 s budget reaches 8 sends / 600 s, so the window
    arithmetic reads RECEIPT_RECOVERY_S at call time (agent/runtime_session_store.py:452).
    """
    sends, elapsed = _run_window_scenario(tmp_path, monkeypatch, 600.0, 75.0, 75.0)
    assert (sends, elapsed) == (8, 600.0)


def test_resolve_timeout_drives_the_window_end_to_end(tmp_path, monkeypatch):
    """The issue's proposal shape already has its hook in main: agent/deadline.resolve_timeout.

    An env var resolved through the sanctioned ``timeouts:`` door extends the window;
    no env var means the 180 s default, so this stays behavior-identical when unset.
    """
    monkeypatch.setenv('HERMES_TEST_EE5D_RECEIPT_RECOVERY', '360')
    budget = resolve_timeout('kanban.worker_receipt_recovery_s', default=180.0,
                             env_var='HERMES_TEST_EE5D_RECEIPT_RECOVERY')
    assert budget == 360.0
    sends, elapsed = _run_window_scenario(tmp_path, monkeypatch, budget, 75.0, 75.0, name='chain')
    # attempts at 0/75/150/225, remaining after the 4th is 60 < 75, so it stands at 300 s
    assert (sends, elapsed) == (4, 300.0)

    monkeypatch.delenv('HERMES_TEST_EE5D_RECEIPT_RECOVERY')
    assert resolve_timeout('kanban.worker_receipt_recovery_s', default=180.0,
                           env_var='HERMES_TEST_EE5D_RECEIPT_RECOVERY') == 180.0


def test_upstream_rows_unchanged_base_anchor(tmp_path, monkeypatch):
    """Re-run two upstream table rows verbatim as the base anchor for this file's deltas."""
    assert _run_window_scenario(tmp_path, monkeypatch, None, 75.0, 75.0) == (2, 150.0)
    ssl.SSLError  # keep the import honest; upstream's TLS rows live in its own file


# --- Wiring nails (issue 163789): the module constant must be RESOLVED through
# agent.deadline at import time, not hard-coded. Each test pins
# agent.deadline._timeouts_section, then executes a FRESH module copy
# (importlib.util.spec_from_file_location under a throwaway name) so the real
# import-time chain runs without touching the shared module's namespace —
# reloading in place would swap the module dict's class identities out from
# under the other tests in this file's session. No source-shape assertions.

import importlib.util
from pathlib import Path

import agent.deadline


def _fresh_copy_probe(monkeypatch):
    """Exec agent/runtime_session_store.py as a new module and return its budget."""
    spec = importlib.util.spec_from_file_location(
        'runtime_session_store_wiring_probe',
        Path(session_store.__file__))
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    return probe.RECEIPT_RECOVERY_S


def test_wiring_default_is_180_without_config_or_env(monkeypatch):
    """Empty timeouts config and no env var: the resolved budget stays the 180 s default."""
    monkeypatch.setattr(agent.deadline, '_timeouts_section', dict)
    monkeypatch.delenv('HERMES_RECEIPT_RECOVERY_S', raising=False)
    assert _fresh_copy_probe(monkeypatch) == 180.0


def test_wiring_env_hermes_receipt_recovery_s_extends_budget(monkeypatch):
    """HERMES_RECEIPT_RECOVERY_S=600 with an empty timeouts config resolves to 600 s."""
    monkeypatch.setattr(agent.deadline, '_timeouts_section', dict)
    monkeypatch.setenv('HERMES_RECEIPT_RECOVERY_S', '600')
    assert _fresh_copy_probe(monkeypatch) == 600.0


def test_wiring_config_timeouts_entry_outranks_env(monkeypatch):
    """config timeouts.kanban.receipt_recovery_s=55 beats env HERMES_RECEIPT_RECOVERY_S=600."""
    monkeypatch.setattr(agent.deadline, '_timeouts_section',
                        lambda: {'kanban': {'receipt_recovery_s': 55}})
    monkeypatch.setenv('HERMES_RECEIPT_RECOVERY_S', '600')
    assert _fresh_copy_probe(monkeypatch) == 55.0


@pytest.mark.parametrize('value', ['0', '-5'])
def test_wiring_non_positive_window_falls_back_to_180(monkeypatch, value):
    """``resolve_timeout`` returns None for <= 0; the resend arithmetic needs a number."""
    monkeypatch.setattr(agent.deadline, '_timeouts_section', dict)
    monkeypatch.setenv('HERMES_RECEIPT_RECOVERY_S', value)
    assert _fresh_copy_probe(monkeypatch) == 180.0
