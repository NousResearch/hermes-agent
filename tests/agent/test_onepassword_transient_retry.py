"""Regression tests for the pull-level retry in the 1Password secret source.

Incident class: every ``op read`` fails with a transient transport error
("Network: (failed to request.DoUnencrypted)") while the credential is valid.
All eight references fail inside ONE SECOND — a correlated burst, not a slow
trickle — so the repair belongs at the PULL level: one retry of the whole pull
costs 8 reads, where retrying each reference independently costs 64.

Nothing here asserts the caller side. A separate change makes a pull that
resolves nothing report failure; these tests assert only that the source
retries the right failures, refuses to retry the wrong ones, and cannot
exceed its wall-clock budget.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.secret_sources import onepassword as op


# The exact transient shape from the incidents.
TRANSIENT_ERR = (
    "error initializing client: Authentication: (failed to auth.LookupAuth), "
    "Network: (failed to request.DoUnencrypted)"
)
# A genuinely rejected credential must NOT be retried.
PERMANENT_ERR = (
    "error initializing client: Validation: (failed to session.DecodeSACredentials), "
    "Server: (failed to decodeSACredentials), failed to parseToken, format is invalid"
)

REFS = {f"VAR{i}": f"op://v/i/{i}" for i in range(8)}


@pytest.fixture(autouse=True)
def _reset_caches():
    op._reset_cache_for_tests()
    yield
    op._reset_cache_for_tests()


@pytest.fixture(autouse=True)
def _fast_retry(monkeypatch):
    """Keep the retry loop instant; the sleep is not what these tests assert."""
    monkeypatch.setattr(op, "_OP_PULL_RETRY_BUDGET_SECONDS", 5.0)
    monkeypatch.setattr(op, "_OP_READ_RETRY_BACKOFF_SECONDS", 0.01)


def _ok(value: str):
    return mock.Mock(returncode=0, stdout=value, stderr="")


def _err(code: int, stderr: str):
    return mock.Mock(returncode=code, stdout="", stderr=stderr)


def _fake_op_reads(monkeypatch, *, fail_reads: int, error: str = TRANSIENT_ERR):
    """Fake ``op read``: the first ``fail_reads`` calls fail, the rest succeed."""
    calls = {"n": 0}

    def fake_run(*a, **k):
        calls["n"] += 1
        if calls["n"] <= fail_reads:
            return _err(1, error)
        return _ok("REAL_TOKEN\n")

    monkeypatch.setattr(op.subprocess, "run", fake_run)
    return calls


# ---------------------------------------------------------------------------
# Transient detection
# ---------------------------------------------------------------------------
def test_transient_transport_error_is_detected():
    assert op._is_transient_op_error(TRANSIENT_ERR) is True
    assert op._is_transient_op_error("Network: (failed to request.DoUnencrypted)") is True


def test_permanent_credential_error_is_not_transient():
    assert op._is_transient_op_error(PERMANENT_ERR) is False
    assert op._is_transient_op_error("not signed in") is False
    assert op._is_transient_op_error("unauthorized") is False


# ---------------------------------------------------------------------------
# Pull-level retry
# ---------------------------------------------------------------------------
def test_correlated_burst_is_retried_as_one_pull(monkeypatch):
    """All eight refs fail in one burst, then the service recovers.

    The retry is per-PULL, so the burst costs one extra pull (8 reads), not
    eight extra reads per reference.
    """
    calls = _fake_op_reads(monkeypatch, fail_reads=len(REFS))

    secrets, warnings = op.fetch_onepassword_secrets(
        references=REFS, binary=Path("/usr/local/bin/op"), use_cache=False
    )
    assert len(secrets) == len(REFS)
    assert warnings == []
    # One failed pull (8 reads) + one successful pull (8 reads).
    assert calls["n"] == 2 * len(REFS)


def test_permanent_rejection_is_not_retried(monkeypatch):
    """A rejected credential must cost exactly one pull, not the retry budget."""
    calls = _fake_op_reads(monkeypatch, fail_reads=10_000, error=PERMANENT_ERR)

    secrets, warnings = op.fetch_onepassword_secrets(
        references=REFS, binary=Path("/usr/local/bin/op"), use_cache=False
    )
    assert secrets == {}
    assert len(warnings) == len(REFS)
    assert calls["n"] == len(REFS)  # exactly one attempt per ref, no retry


def test_partial_failure_is_not_retried(monkeypatch):
    """Some refs resolved: the result is usable, so do not burn the retry budget."""
    calls = {"n": 0}

    def fake_run(argv, **k):
        calls["n"] += 1
        if "op://v/i/0" in argv:
            return _err(1, PERMANENT_ERR)
        return _ok("GOOD_TOKEN\n")

    monkeypatch.setattr(op.subprocess, "run", fake_run)

    secrets, warnings = op.fetch_onepassword_secrets(
        references=REFS, binary=Path("/usr/local/bin/op"), use_cache=False
    )
    assert len(secrets) == len(REFS) - 1
    assert len(warnings) == 1
    assert calls["n"] == len(REFS)  # no second pull


def test_sustained_outage_is_bounded_by_the_retry_budget(monkeypatch):
    """A permanent outage must fail within the budget, not hang."""
    _fake_op_reads(monkeypatch, fail_reads=10_000)

    secrets, warnings = op.fetch_onepassword_secrets(
        references=REFS, binary=Path("/usr/local/bin/op"), use_cache=False
    )
    assert secrets == {}
    assert len(warnings) == len(REFS)


def test_names_that_look_like_transport_words_do_not_trigger_a_retry(monkeypatch):
    """The warning echoes user-chosen vault/item names; they are not error evidence."""
    refs = {"A": "op://v/GeoFence/f", "B": "op://v/session-timeout/f"}
    calls = _fake_op_reads(
        monkeypatch, fail_reads=10_000, error=f'{PERMANENT_ERR}: "network: eof" isn\'t an item'
    )

    op.fetch_onepassword_secrets(references=refs, binary=Path("/usr/local/bin/op"), use_cache=False)
    assert calls["n"] == len(refs)


def test_exhausted_transport_outage_reports_network_not_auth(monkeypatch, tmp_path):
    """The incident string says "Authentication:" too; a new token would not help."""
    monkeypatch.setattr(op, "_OP_PULL_RETRY_BUDGET_SECONDS", 0.0)
    monkeypatch.setattr(op, "find_op", lambda *a: Path("/usr/local/bin/op"))
    _fake_op_reads(monkeypatch, fail_reads=10_000)

    result = op.OnePasswordSource().fetch({"env": {"K": "op://v/i/f"}}, tmp_path)
    assert result.error_kind is op.ErrorKind.NETWORK


def test_steady_outage_keeps_its_real_error_instead_of_budget_warnings(monkeypatch):
    """A fast outage that burns the budget must report the transport error, not the cap.

    The backoff sleep used to consume the last of the budget, so the next attempt
    aborted before its first read and only "budget exhausted" warnings were kept —
    turning a `connection refused` outage into an INTERNAL "retry budget exhausted".
    """
    clock = {"now": 1000.0}
    monkeypatch.setattr(op.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(op.time, "sleep", lambda seconds: clock.__setitem__("now", clock["now"] + seconds))
    monkeypatch.setattr(op, "_OP_PULL_RETRY_BUDGET_SECONDS", 45.0)
    monkeypatch.setattr(op, "_OP_READ_RETRY_BACKOFF_SECONDS", 2.0)
    _fake_op_reads(monkeypatch, fail_reads=10_000, error="dial tcp 10.0.0.1:443: connection refused")

    secrets, warnings = op.fetch_onepassword_secrets(
        references=REFS, binary=Path("/usr/local/bin/op"), use_cache=False
    )
    assert secrets == {}
    assert len(warnings) == len(REFS)
    assert all("connection refused" in w for w in warnings)
    assert not any("budget exhausted" in w for w in warnings)
    assert op._is_transient_pull_failure(warnings) is True
    assert clock["now"] - 1000.0 <= 45.01


def test_hanging_retry_reads_are_clamped_to_the_retry_budget(monkeypatch):
    """A fast transient burst must not let hanging retry reads exceed the budget."""
    clock = {"now": 1000.0}
    monkeypatch.setattr(op.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(op.time, "sleep", lambda seconds: clock.__setitem__("now", clock["now"] + seconds))
    monkeypatch.setattr(op, "_OP_PULL_RETRY_BUDGET_SECONDS", 45.0)
    monkeypatch.setattr(op, "_OP_READ_RETRY_BACKOFF_SECONDS", 0.01)

    calls = {"n": 0}
    retry_timeouts: list[float] = []

    def fake_run(argv, **kwargs):
        calls["n"] += 1
        if calls["n"] <= len(REFS):
            return _err(1, TRANSIENT_ERR)
        timeout = kwargs["timeout"]
        retry_timeouts.append(timeout)
        clock["now"] += timeout
        raise op.subprocess.TimeoutExpired(argv, timeout)

    monkeypatch.setattr(op.subprocess, "run", fake_run)

    secrets, warnings = op.fetch_onepassword_secrets(
        references=REFS, binary=Path("/usr/local/bin/op"), use_cache=False
    )
    assert secrets == {}
    assert len(warnings) == len(REFS)
    # The first pull is 8 fast failures. The retry must stop at the deadline
    # instead of issuing 8 more 30s reads.
    assert calls["n"] < 2 * len(REFS)
    assert max(retry_timeouts) <= op._OP_RUN_TIMEOUT
    assert sum(retry_timeouts) <= 45.01
    assert clock["now"] - 1000.0 <= 45.01
