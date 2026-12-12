"""Regression tests: edge/WAF non-JSON error responses must not abort an in-flight
device-code login.

Vercel fronts the Nous Portal and answers rate-limited clients with a text/plain
403 (``x-vercel-mitigated: deny``) or 429 — no JSON body, so the response can never
carry ``authorization_pending``/``slow_down``. Before the fix, the generic
device-token poll loop hit ``response.raise_for_status()`` on the first such
response and killed a login the user might still be approving in the browser.

The loop now treats non-JSON 408/429/5xx and an ``x-vercel-mitigated`` 403 as
transient: it backs off (honoring ``Retry-After``, capped at 60s and at the
device-code deadline) and keeps polling until the code expires, then returns to
the server's polling interval once the Portal answers with OAuth JSON again.
"""

import httpx
import pytest

from hermes_cli import auth_device_flow as adf

_REQ = httpx.Request("POST", "https://portal.example/api/oauth/token")


def _ok(payload=None):
    return httpx.Response(200, request=_REQ, json=payload or {"access_token": "tok"})


def _non_json(status, headers=None):
    return httpx.Response(status, request=_REQ, headers=headers or {}, text="edge mitigation")


def _post_returning(*responses):
    seq = iter(responses)

    def post():
        return next(seq)

    return post


def _poll(post, *, expires_in=600, poll_interval=5, strict_single_use=False):
    return adf._poll_device_token_generic(
        post, expires_in=expires_in, poll_interval=poll_interval, strict_single_use=strict_single_use,
        validate_success=lambda payload: None,
        on_non_json_error=lambda response: RuntimeError("non-JSON error response"),
        on_error=lambda response, payload: RuntimeError(f"oauth:{payload.get('error')}"),
        on_timeout=lambda: TimeoutError("device code expired"))


def _fake_clock(monkeypatch):
    clock = [1000.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(adf.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(adf.time, "sleep", sleep)
    return sleeps


def test_recovers_after_edge_blocked_responses(monkeypatch):
    sleeps = _fake_clock(monkeypatch)
    pending = httpx.Response(400, request=_REQ, json={"error": "authorization_pending"})
    post = _post_returning(
        _non_json(403, headers={"x-vercel-mitigated": "deny"}),
        _non_json(429, headers={"retry-after": "3600"}),
        _non_json(503),
        pending, pending,
        _ok({"access_token": "late-token"}))

    result = _poll(post, poll_interval=5)

    assert result == {"access_token": "late-token"}
    assert all(s <= 60 for s in sleeps)
    assert sleeps[-2:] == [5, 5]  # back to the server interval once OAuth JSON returns


def test_persistent_block_ends_at_deadline_without_oversleeping(monkeypatch):
    sleeps = _fake_clock(monkeypatch)

    with pytest.raises(TimeoutError, match="device code expired"):
        # 290 is not a multiple of the 60s backoff cap, so only the deadline clamp keeps the
        # last sleep from overshooting the device-code expiry.
        _poll(lambda: _non_json(429, headers={"retry-after": "3600"}), expires_in=290)

    assert sum(sleeps) <= 290

    # A 403 without x-vercel-mitigated is a real rejection, not edge mitigation: fail fast.
    with pytest.raises(httpx.HTTPStatusError):
        _poll(_post_returning(_non_json(403)))


def test_strict_device_poll_waits_before_first_post_and_adds_five(monkeypatch):
    sleeps = _fake_clock(monkeypatch)
    times = []
    responses = iter([
        httpx.Response(400, json={"error": error})
        for error in ("authorization_pending", "slow_down", "slow_down")
    ] + [_ok()])

    def post():
        times.append(adf.time.monotonic())
        return next(responses)

    assert _poll(post, strict_single_use=True)["access_token"] == "tok"
    assert times == [1005, 1010, 1020, 1035]
    assert sleeps == [5, 5, 10, 15]


@pytest.mark.parametrize("response", [
    _non_json(503),
    httpx.Response(503, json={"error": "authorization_pending"}),
    httpx.Response(400, json=[]),
    httpx.Response(400, json={"error": "access_denied"}),
    httpx.Response(400, json={"error": "expired_token"}),
    httpx.Response(400, json={"error": "invalid_grant"}),
    httpx.ReadTimeout("response lost"),
])
def test_strict_device_poll_never_reposts_an_ambiguous_exchange(monkeypatch, response):
    _fake_clock(monkeypatch)
    observed = []

    def post():
        observed.append(adf.time.monotonic())
        if len(observed) > 1:
            return _ok()
        if isinstance(response, Exception):
            raise response
        return response

    failure = None
    try:
        _poll(post, strict_single_use=True)
    except (RuntimeError, httpx.ReadTimeout) as exc:
        failure = exc
    assert observed == [1005]
    assert failure is not None


def test_strict_device_poll_never_posts_at_deadline(monkeypatch):
    assert _fake_clock(monkeypatch) == []
    with pytest.raises(TimeoutError):
        _poll(lambda: pytest.fail("posted after deadline"), expires_in=5, strict_single_use=True)
