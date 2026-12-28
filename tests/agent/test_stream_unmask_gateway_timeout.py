"""A gateway timeout (504, Cloudflare 524) must not trigger the non-streaming unmask probe.

The probe exists for gateways that answer a streamed request with an opaque 5xx while the
non-streaming path returns the real validation error. A 504 or 524 is not opaque: the gateway
says it gave up waiting for the origin. Re-sending the same request non-streaming cannot reveal
a masked 4xx; it sends the full request again and waits through the same timeout, delaying the
retry and fallback that follow. Other pre-delta 5xx responses keep the probe.
"""
import pytest

from agent import chat_completion_helpers as h
from tests.agent.test_stream_unmask_5xx import _make_call, _run_handle_stream_error, _StreamErr


def _record_probes(monkeypatch):
    probes = []

    def fake_probe(agent, kwargs):
        probes.append(kwargs)
        raise _StreamErr(500)

    monkeypatch.setattr(h, "interruptible_api_call", fake_probe)
    return probes


@pytest.mark.parametrize("status", [504, 524])
def test_gateway_timeout_skips_nonstreaming_probe(monkeypatch, status):
    call = _make_call({"model": "m", "stream": True, "messages": []})
    probes = _record_probes(monkeypatch)
    err = _StreamErr(status)

    handled = _run_handle_stream_error(call, err)

    assert not handled
    assert probes == []  # no second request, so no second timeout
    assert call.result["error"] is err  # the original timeout propagates to the retry loop
    assert call.result["response"] is None
    assert call.agent._stream_5xx_probe_ts is None  # the 60s probe window is not consumed


@pytest.mark.parametrize("status", [500, 502, 503])
def test_other_predelta_5xx_still_probes(monkeypatch, status):
    call = _make_call({"model": "m", "stream": True, "messages": []})
    probes = _record_probes(monkeypatch)

    _run_handle_stream_error(call, _StreamErr(status))

    assert len(probes) == 1
    assert "stream" not in probes[0]
