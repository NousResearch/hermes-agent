"""PC-9: every test of the pool-open pass runs under a hard time limit, so a loop fails."""

import signal

import pytest

LIMIT = 60  # seconds; a module may lower it with TIME_LIMIT


@pytest.fixture(autouse=True)
def time_limit(request):
    seconds = getattr(request.module, "TIME_LIMIT", LIMIT)

    def expire(_signum, _frame):
        pytest.fail(f"exceeded the {seconds} s time limit (non-termination is a failure)", pytrace=False)

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
