"""P4-08: the per-test time limit of conftest.py also stops a stuck loop where SIGALRM is missing.

The fallback is cooperative (coordinator ruling): it stops Python-level loops, and a blocked
native call only when it returns. Hard hangs are bounded by the gate's out-of-process `timeout`.
"""

import runpy
import signal
import time
from pathlib import Path

import pytest

HERE = Path(__file__).parent
COPIES = [
    HERE.parents[1] / "routines" / name / "conftest.py"
    for name in (
        "oauth_consolidate_forks", "pool_normalize_auth_type", "pool_normalize_priorities",
        "pool_prune_borrowed_grants", "pool_reconcile_seeds", "pool_seed_custom",
        "pool_strip_borrowed_secrets",
    )
]


def limit_module(path: Path = HERE / "conftest.py") -> dict:
    return runpy.run_path(str(path))


@pytest.mark.parametrize("path", [HERE / "conftest.py", *COPIES], ids=lambda path: path.parent.name)
def test_stuck_loop_fails_without_sigalrm(monkeypatch, path):
    # Windows has no SIGALRM: the fixture must still terminate a loop that never ends.
    module = limit_module(path)
    monkeypatch.delattr(signal, "SIGALRM", raising=False)
    started = time.monotonic()
    with pytest.raises(module["TimeLimitExceeded"]), module["hard_limit"](0.5):
        while True:
            pass
    assert time.monotonic() - started < 10


def test_watchdog_leaves_a_finished_test_alone():
    module = limit_module()
    with module["hard_limit"](5, use_signal=False):
        total = sum(range(1000))
    time.sleep(0.1)  # Nothing pending may surface after the limit is lifted.
    assert total == 499500


def test_conftest_copies_are_identical():
    # One limit, one contract: the routine directories carry verbatim copies of the pool-open one.
    original = (HERE / "conftest.py").read_bytes()
    assert [path.parent.name for path in COPIES if path.read_bytes() != original] == []


def test_fallback_is_cooperative_inside_a_blocking_call():
    # P4-08 ruling: without SIGALRM the limit is cooperative. A blocking call that outlasts the
    # budget is not cut short; the failure surfaces when it returns (hard hangs are bounded by
    # the gate's out-of-process `timeout`, not by this fixture).
    module = limit_module()
    started = time.monotonic()
    with pytest.raises(module["TimeLimitExceeded"]), module["hard_limit"](0.05, use_signal=False):
        time.sleep(0.3)
    assert time.monotonic() - started >= 0.3
