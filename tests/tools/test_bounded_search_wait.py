"""Group teardown notices a prompt exit promptly and still gives a stubborn group its full TERM grace.

``search_files`` ends rg this way each time a page fills, so a fixed first sleep is paid per search.
"""
import signal
from types import SimpleNamespace

import pytest

from terminal_backends import local

pytestmark = pytest.mark.platforms("posix")


def _teardown(monkeypatch, *, exits_after_term=None, fast=True):
    """Run the teardown wait on a virtual clock; ``(seconds waited, [(seconds, signal)], polls)``."""
    now, sent, polls = [0.0], [], [0]

    def alive(_proc, _pgid):
        polls[0] += 1
        return not sent and (exits_after_term is None or now[0] < exits_after_term)

    monkeypatch.setattr(local, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)))
    monkeypatch.setattr(local, "_group_is_alive", alive)
    monkeypatch.setattr(local, "_leader_is_ours", lambda *_a: True)
    monkeypatch.setattr(local.os, "killpg", lambda _pgid, sig: sent.append((now[0], sig)))
    proc = SimpleNamespace(pid=4242, wait=lambda timeout=None: 0)
    local._finish_posix_group_kills([local._PendingPosixGroupKill(proc, 4242, None, [], 0.0)], fast_poll=fast)
    return now[0], sent, polls[0]


def test_a_group_that_exits_on_term_is_not_waited_on_for_a_fixed_interval(monkeypatch):
    waited, sent, _polls = _teardown(monkeypatch, exits_after_term=0.003)
    assert sent == []
    assert waited < 0.01
    normal, _, _ = _teardown(monkeypatch, exits_after_term=0.003, fast=False)
    assert normal == 0.05


def test_a_group_that_ignores_term_keeps_its_whole_grace_without_busy_polling(monkeypatch):
    _waited, sent, polls = _teardown(monkeypatch)
    assert [sig for _at, sig in sent] == [signal.SIGKILL]
    assert 1.0 <= sent[0][0] < 1.06
    assert polls < 40
