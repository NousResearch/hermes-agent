"""What this device's gateways are running, as JSON, for the Desktop to show before a source update.

``python -m hermes_cli.source_active_work`` reads the homes of ``HERMES_HOME``'s installation over their
control sockets. The Desktop runs it from the checkout it is about to update, never through a
connection: the app may be served by another machine, and ``hermes update --force`` stops this one's work.
A gateway that runs another checkout on the same home is left out: the update neither waits for it nor
stops it.
Only asks: nothing is started or paused.
"""

from __future__ import annotations

import json


def main() -> None:
    from hermes_cli.update_fleet_scope import gateway_pid_foreign_checkout
    from hermes_cli.web_routers.update_wait import collect_update_active_work
    work = collect_update_active_work(skip_gateway=lambda pid: gateway_pid_foreign_checkout(pid) is not None)
    print(json.dumps({"active_work": work}))


if __name__ == "__main__":
    main()
