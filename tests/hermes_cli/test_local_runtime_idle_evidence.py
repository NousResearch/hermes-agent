"""Synthetic child telemetry regression coverage for #160485."""

import io
import urllib.error

import pytest

from hermes_cli.local_runtime.supervisor import LlamaServerSupervisor

_PROCESSING = "llamacpp:requests_processing"
_DEFERRED = "llamacpp:requests_deferred"
_IDLE_SLOT = [{"is_processing": False}]
_IDLE_METRICS = f"{_PROCESSING} 0\n{_DEFERRED} 0\n"


@pytest.mark.parametrize(
    ("slots", "metrics", "expected"),
    [
        (_IDLE_SLOT, _IDLE_METRICS, True),
        ([{"is_processing": True}], None, False),
        (_IDLE_SLOT, f"{_PROCESSING} 2\n", False),
        (_IDLE_SLOT, f"{_PROCESSING} 0\n{_DEFERRED} 1\n", False),
        (_IDLE_SLOT, f"{_PROCESSING} 0\n", None),
        (_IDLE_SLOT, f"{_PROCESSING}_total 0\n{_DEFERRED} 0\n", None),
        (_IDLE_SLOT, _IDLE_METRICS + f"{_PROCESSING} 0\n", None),
        (_IDLE_SLOT, f"{_PROCESSING} 0\n{_DEFERRED} NaN\n", None),
        (_IDLE_SLOT, f"{_PROCESSING} 0\n{_DEFERRED} -1\n", None),
        (_IDLE_SLOT, f"{_PROCESSING} 0\n{_DEFERRED} 1e-1000\n", None),
        ([], _IDLE_METRICS, None),
        ([{}], _IDLE_METRICS, None),
        ([{"is_processing": "false"}], _IDLE_METRICS, None),
        ([{}, {"is_processing": True}], None, False),
    ],
)
def test_child_idle_requires_positive_evidence(monkeypatch, slots, metrics, expected):
    supervisor = LlamaServerSupervisor.__new__(LlamaServerSupervisor)
    monkeypatch.setattr(supervisor, "_request", lambda route: slots)

    def fake_open(route, **kwargs):
        assert metrics is not None, "busy slots make an additional metrics read unnecessary"
        return io.BytesIO(metrics.encode())

    monkeypatch.setattr(supervisor, "_open", fake_open)
    assert supervisor._probe_idle("model") is expected


@pytest.mark.parametrize(("status", "expected"), [("loaded", None), ("unloaded", True), (None, None)])
def test_http_bad_request_needs_independent_unloaded_confirmation(monkeypatch, status, expected):
    supervisor = LlamaServerSupervisor.__new__(LlamaServerSupervisor)

    def fake_request(route):
        raise urllib.error.HTTPError(route, 400, "Bad Request", {}, None)

    monkeypatch.setattr(supervisor, "_request", fake_request)
    monkeypatch.setattr(supervisor, "models", lambda: {"model": status} if status else {})
    assert supervisor._probe_idle("model") is expected


def test_idle_sweep_waits_for_confirmed_telemetry(monkeypatch):
    supervisor = LlamaServerSupervisor.__new__(LlamaServerSupervisor)
    supervisor._idle_since = {"model": 1000.0}
    monkeypatch.setattr(supervisor, "models", lambda: {"model": "loaded"})
    monkeypatch.setattr(supervisor, "_request", lambda route: _IDLE_SLOT)
    unloaded = []
    monkeypatch.setattr(supervisor, "unload_model", unloaded.append)
    metrics = f"{_PROCESSING} 0\n"
    monkeypatch.setattr(supervisor, "_open", lambda route, **kwargs: io.BytesIO(metrics.encode()))

    expired = 1000.0 + supervisor.IDLE_UNLOAD_S + 1
    assert supervisor.sweep_idle(now=expired) == []
    assert unloaded == []

    metrics = _IDLE_METRICS
    assert supervisor.sweep_idle(now=expired + 1) == ["model"]
    assert unloaded == ["model"]


def test_confirmed_activity_takes_precedence_over_unknown(monkeypatch):
    supervisor = LlamaServerSupervisor.__new__(LlamaServerSupervisor)
    monkeypatch.setattr(supervisor, "models", lambda: {"unknown": "loaded", "busy": "ready"})
    monkeypatch.setattr(
        supervisor,
        "_request",
        lambda route: [] if "model=unknown" in route else [{"is_processing": True}],
    )
    monkeypatch.setattr(supervisor, "_open", lambda route, **kwargs: io.BytesIO(b""))
    assert supervisor._probe_idle() is False
