"""Gateway attach failure details retain their state prefix on every line."""

from hermes_cli.gateway_runtime import GatewayDiscovery
from hermes_cli.gateway_runtime_attach import failure_message


def test_failure_message_prefixes_every_runtime_exit_detail_line():
    receipt = GatewayDiscovery(
        "inaccessible",
        reason_code="runtime_exited",
        detail="process exited\nstatus 3",
    )

    assert failure_message(receipt) == (
        "gateway inaccessible: runtime_exited\n"
        "gateway inaccessible: process exited\n"
        "gateway inaccessible: status 3"
    )
