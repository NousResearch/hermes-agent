"""A completed historical restart is distinct from a later checkout catch-up."""

import json

import pytest

from hermes_cli import update_cmd, update_cmd_fleet, update_receipt
from hermes_constants import get_hermes_home


@pytest.mark.parametrize(
    ("receipt_overrides", "live_sha", "marker", "warns"),
    [
        pytest.param({}, "pulled", False, False, id="successful-before-checkout-moved"),
        pytest.param({"outcome": None, "exit_code": 0}, "pulled", False, False, id="legacy-exit-zero"),
        pytest.param({"gateway_restart": {"incomplete": True}}, "pulled", False, True, id="incomplete-restart"),
        pytest.param({"gateway_restart": {"incomplete": False, "phase_error": "restart refused"}}, "pulled", False, True, id="restart-phase-error"),
        pytest.param({"post_update": {}}, "pulled", False, True, id="target-unknown"),
        pytest.param({}, "pre", False, True, id="wrong-live-fleet-sha"),
        pytest.param({}, None, False, True, id="no-live-fleet-proof"),
        pytest.param({}, "pulled", True, True, id="independent-newer-host-marker"),
    ],
)
def test_successful_historical_receipt_requires_live_proof(
    monkeypatch, capsys, receipt_overrides, live_sha, marker, warns
):
    """The startup hint describes the old restart, catch-up today's live state."""
    pre, pulled, checkout = "a" * 40, "b" * 40, "c" * 40
    home = get_hermes_home()
    receipt_dir = home / "logs" / "update_receipts"
    receipt_dir.mkdir(parents=True)
    receipt = {
        "outcome": "success",
        "exit_code": 0,
        "pre_update": {"sha": pre},
        "post_update": {"sha": pulled},
        "gateway_restart": {"restarted_services": ["hermes-gateway"], "incomplete": False},
        "fleet": [{"profile": "default", "pid": 7, "code_sha": pulled, "state": "current"}],
        "plan": {"runtimes": [{"kind": "gateway", "profile": "default", "code_sha": pre, "pid": 1}]},
    }
    receipt.update(receipt_overrides)
    path = receipt_dir / "latest.json"
    original = json.dumps(receipt)
    path.write_text(original, encoding="utf-8")
    monkeypatch.setattr(update_cmd, "_current_checkout_sha", lambda: checkout)
    monkeypatch.setattr(update_cmd_fleet, "_current_checkout_sha", lambda: checkout)
    live = [] if live_sha is None else [{
        "profile": "default", "pid": 42, "code_sha": pulled if live_sha == "pulled" else pre, "state": "stale"
    }]
    monkeypatch.setattr(update_receipt, "collect_fleet_versions", lambda **kwargs: live)

    if marker:
        update_cmd._write_fleet_restart_pending_marker(
            expected_sha=checkout, runtimes=[{"kind": "gateway", "profile": "default"}]
        )

    update_cmd._warn_pending_fleet_restart_on_startup()
    assert ("did not restart running gateways" in capsys.readouterr().err) is warns
    # A subsequent update still owns getting every gateway to today's checkout.
    assert update_cmd_fleet._pending_fleet_restart_needed() is True
    assert path.read_text(encoding="utf-8") == original
    assert update_cmd_fleet._fleet_restart_obligation_armed() is marker
