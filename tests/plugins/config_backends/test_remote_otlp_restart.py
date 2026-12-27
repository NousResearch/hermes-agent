"""A Remote Config change to the BYO OTel planes restarts the gateway when idle.

``telemetry.otlp`` (Relay trace export) and ``monitoring.export.otlp`` (Gateway Health export) are
read once, when the process starts Relay / the health exporter. A poll that installs a change to
either asks for the same graceful restart a secret-store change does
(``hermes_secret_routing.request_restart``, taken by the gateway's restart-when-idle handler);
the reason names the section, never a value. Other keys, the boot fetch and an unchanged poll do
not restart.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from plugins.config_backends import remote as remote_pkg
from plugins.config_backends.remote import backend as remote_backend

from .test_remote_backend import plane as _remote_plane


@pytest.fixture
def plane(_remote_plane):  # health: allow F811 -- pytest fixture name doubles as the test parameter, the shape tests/tools uses
    return _remote_plane

BASE = {"display": {"personality": "concise"},
        "telemetry": {"otlp": {"enabled": True, "endpoint": "https://otel-a.example.com",
                               "headers_env": {"Authorization": "OTEL_TOKEN"}}},
        "monitoring": {"export": {"otlp": {"enabled": False, "endpoint": ""}}}}


@pytest.fixture
def restarts(monkeypatch):
    calls: list[str] = []
    remote_backend.set_restart_handler(lambda: calls.append("restart"))
    reasons: list[str] = []
    real = remote_backend._request_restart_for

    def spy(profile, sections):
        reasons.append(f"Remote Config changed {', '.join(sections)} for profile {profile!r}")
        return real(profile, sections)

    monkeypatch.setattr(remote_backend, "_request_restart_for", spy)
    yield calls, reasons
    remote_backend.set_restart_handler(None)


def _boot(plane):
    import copy

    from hermes_cli.config import load_config

    plane.upper = copy.deepcopy(BASE)
    load_config()
    return remote_pkg.get_remote_backend()


def test_boot_and_unchanged_polls_do_not_restart(plane, restarts):
    calls, reasons = restarts
    backend = _boot(plane)
    backend.poll_all()
    backend.poll_all()
    assert calls == [] and reasons == []


def test_unrelated_change_does_not_restart(plane, restarts):
    calls, reasons = restarts
    backend = _boot(plane)
    plane.upper = {**BASE, "display": {"personality": "pirate"}}
    backend.poll_all()
    assert calls == [] and reasons == []


@pytest.mark.parametrize(("path", "value"), [
    (("telemetry", "otlp", "endpoint"), "https://otel-b.example.com"),
    (("telemetry", "otlp", "enabled"), False),
    (("telemetry", "otlp", "content_mode"), "full_traces"),
    (("telemetry", "otlp", "headers_env"), {"Authorization": "OTHER_TOKEN"}),
    (("monitoring", "export", "otlp", "enabled"), True),
    (("monitoring", "export", "otlp", "headers_env"), {"x-api-key": "GW_KEY"}),
    (("telemetry", "shared_metrics", "enabled"), True),  # the fence is refused while shared metrics run
])
def test_otlp_change_restarts_when_idle(plane, restarts, path, value):
    import copy

    calls, reasons = restarts
    backend = _boot(plane)
    changed = copy.deepcopy(BASE)
    node = changed
    for part in path[:-1]:
        node = node.setdefault(part, {})
    node[path[-1]] = value
    plane.upper = changed
    backend.poll_all()
    assert calls == ["restart"]
    section = ".".join(path[:2]) if path[0] == "telemetry" else ".".join(path[:3])
    assert len(reasons) == 1 and section in reasons[0]
    for secret_ish in ("OTHER_TOKEN", "GW_KEY", "otel-b.example.com"):
        assert secret_ish not in reasons[0]


def test_shared_metrics_change_without_the_trace_export_does_not_restart(plane, restarts):
    import copy

    calls, reasons = restarts
    base = copy.deepcopy(BASE)
    base["telemetry"]["otlp"]["enabled"] = False
    plane.upper = base
    from hermes_cli.config import load_config

    load_config()
    backend = remote_pkg.get_remote_backend()
    changed = copy.deepcopy(base)
    changed["telemetry"]["shared_metrics"] = {"enabled": True}
    plane.upper = changed
    backend.poll_all()
    assert calls == [] and reasons == []  # unconfigured trace export: identical to before


def test_removing_the_section_restarts(plane, restarts):
    calls, _ = restarts
    backend = _boot(plane)
    plane.upper = {"display": BASE["display"]}
    backend.poll_all()
    assert calls == ["restart"]


class _Runner:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    def request_restart(self, *, detached: bool, via_service: bool) -> bool:
        self.requests.append({"detached": detached, "via_service": via_service})
        return True


def test_the_gateway_handler_takes_it_as_a_planned_restart(plane):
    from tests.waiting import wait_until

    backend = _boot(plane)
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    runner = _Runner()
    try:
        remote_backend.set_restart_handler(
            lambda: loop.call_soon_threadsafe(lambda: runner.request_restart(detached=False, via_service=True)))
        plane.upper = {**BASE, "telemetry": {"otlp": {**BASE["telemetry"]["otlp"], "enabled": False}}}
        backend.poll_all()
        wait_until(lambda: bool(runner.requests), timeout=10)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
        loop.close()
        remote_backend.set_restart_handler(None)
    assert runner.requests == [{"detached": False, "via_service": True}]
