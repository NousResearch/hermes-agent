"""Regression arms for the `_is_process_home` resolve memo (the loop-lag fix).

WHY THIS FILE EXISTS. `agent/secret_scope.py::_is_process_home` called `Path.resolve()` twice per
invocation, and `resolve()` -> `ntpath.realpath` walks every component through the OS. Against an
on-access virus filter that is a ~1 s routine with an 80.7 s worst case, and on this host it was the
blocking frame in 1,751 of 2,523 loop-lag samples - reached from the hosted-room watcher's
once-a-second scope bind, through `bind_state`'s `secrets is None` arm, where `owner_secret_scope`
calls it. A stall long enough starves the client keepalive, and the client then reports
"Gateway connection failed; no local fallback" about a gateway that is healthy.

G-416 fixed the sibling half (the owner scope's secret and terminal reads moved to a worker thread).
This fixes the resolve itself: the answer depends only on the two paths, so it is memoised on their
RAW STRINGS, which is what keeps a test or plugin that mutates HERMES_HOME - or the pinned launch
home - getting a FRESH answer.

THE ARMS ARE THE POINT, and the one that must FAIL is arm 3: a memo that returned True for
everything would satisfy arm 1 and 2 and be catastrophic, so a different directory must read False.
Arm 5 covers the arm the memo must NOT swallow: a path whose resolve raises is not cached, so the
`except OSError` behaviour is unchanged.
"""
import sys
from pathlib import Path

import pytest

from agent import secret_scope
from hermes_constants import get_routing_process_hermes_home


@pytest.fixture()
def counted_resolves(monkeypatch):
    """Count every Path.resolve() the code under test performs."""
    seen = {"n": 0}
    real = Path.resolve

    def counting(self, *a, **k):
        seen["n"] += 1
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "resolve", counting)
    return seen


def test_process_home_is_recognised(counted_resolves):
    """ARM 1 (must PASS): the launch home IS this process's home."""
    assert secret_scope._is_process_home(Path(get_routing_process_hermes_home())) is True


def test_a_different_directory_is_not_the_process_home(counted_resolves):
    """ARM 3 (must FAIL): a memo that answered True for everything would pass arms 1 and 2 and be
    catastrophic. A different existing directory must read False."""
    assert secret_scope._is_process_home(Path("C:/Windows")) is False


def test_repeated_calls_do_not_resolve_again(counted_resolves):
    """ARM 2, and this is the fix: 200 further calls must add ZERO resolves.

    Before the memo each call resolved twice, so 201 calls were 402 resolves - and each resolve was a
    chance for the event loop to stall for a second or more.
    """
    home = Path(get_routing_process_hermes_home())
    secret_scope._is_process_home(home)
    first = counted_resolves["n"]
    assert first >= 1, "the first call must resolve at least once"
    for _ in range(200):
        assert secret_scope._is_process_home(home) is True
    assert counted_resolves["n"] == first, (
        "repeated calls resolved again: %d -> %d" % (first, counted_resolves["n"]))


def test_a_new_path_resolves_fresh(counted_resolves):
    """ARM 4 (freshness): the memo is keyed on the path, so a NEW path resolves again. That is what
    makes a mutated HERMES_HOME or pinned launch home take effect rather than returning a stale answer.
    """
    secret_scope._is_process_home(Path(get_routing_process_hermes_home()))
    before = counted_resolves["n"]
    secret_scope._is_process_home(Path("C:/Windows/System32"))
    assert counted_resolves["n"] > before, "a new path must resolve afresh"


def test_an_unresolvable_path_is_false_and_not_cached(counted_resolves, monkeypatch):
    """ARM 5: the `except OSError` arm is unchanged, and a raising resolve must NOT be memoised -
    otherwise the failure would be cached as a permanent answer.
    """
    boom = Path("Z:/definitely-not-here/nope")
    real = Path.resolve

    def raising(self, *a, **k):
        if str(self).startswith("Z:"):
            raise OSError("unresolvable")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "resolve", raising)
    assert secret_scope._is_process_home(boom) is False
    assert str(boom) not in secret_scope._PROCESS_HOME_MEMO, "a raising resolve was cached"
