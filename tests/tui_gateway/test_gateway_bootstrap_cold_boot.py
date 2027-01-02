"""Ink's first launch waits out a cold gateway boot as long as every other client does.

A cold boot on a slow host (arm64 runners, small VPSes, CPU-quota containers) can take more than
30 s; ``hermes gateway ensure`` and the in-process clients wait 60 s for it. The TUI's bootstrap
must too, and must still answer ``starting: deadline`` once that budget is spent, before Ink kills
the helper (``ui-tui/src/localGatewayBootstrap.ts``, 75 s).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import time

import pytest

from hermes_cli import gateway_runtime, gateway_runtime_attach
from hermes_cli.gateway_runtime_service import remaining
import hermes_constants


_SCRIPT = Path(__file__).resolve().parents[2] / "ui-tui" / "scripts" / "gateway_bootstrap.py"
# Ink's kill of the helper (localGatewayBootstrap.ts): the verdict must arrive before it.
_INK_HELPER_KILL_S = 75.0


def _load_bootstrap():
    spec = importlib.util.spec_from_file_location("ink_gateway_bootstrap_cold_boot_test", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("ready_after", [45.0, 90.0])
def test_first_launch_waits_out_a_cold_boot_within_the_client_budget(monkeypatch, tmp_path, ready_after):
    """An owner that becomes ready after 45 s of a fake clock is attached; one that needs 90 s gets
    ``gateway starting: deadline`` before Ink would kill the helper. No real time passes."""
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda seconds: now.__setitem__(0, now[0] + max(0.0, seconds)))
    began = now[0]

    module = _load_bootstrap()
    home = (tmp_path / "home").resolve()
    home.mkdir()
    endpoint = gateway_runtime.GatewayEndpoint(
        profile_id=str(home), instance_id="cold-owner", authority_epoch=1, runtime_protocol=1,
        api_origin="http://127.0.0.1:1", supervisor="none", capabilities=frozenset(), control_home=str(home))

    def owner(_home, deadline, _replaced):
        remaining(deadline)  # like the real probe: a spent budget is the deadline verdict
        if now[0] - began >= ready_after:
            return gateway_runtime.GatewayDiscovery("ready", endpoint=endpoint)
        return gateway_runtime.GatewayDiscovery("starting")

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: home)
    monkeypatch.setattr(gateway_runtime, "_observe_replacing_stale", owner)
    monkeypatch.setattr(gateway_runtime_attach, "mint_ticket", lambda h, ep: "grant")

    if ready_after < 60.0:
        result = module.bootstrap(True)
        assert result["instance_id"] == "cold-owner"
        assert result["protocols"][-1].endswith("grant")
    else:
        with pytest.raises(RuntimeError, match=r"^gateway starting: deadline$"):
            module.bootstrap(True)
        assert now[0] - began < _INK_HELPER_KILL_S
