"""What this device's gateways are running, as JSON, for the Desktop to show before a source update.

``python -m hermes_cli.source_active_work`` reads the homes of ``HERMES_HOME``'s installation over their
control sockets. The Desktop runs it from the checkout it is about to update, never through a
connection: the app may be served by another machine, and ``hermes update --force`` stops this one's work.
Only gateways the update owns are listed, by its own two rules (home and checkout): it neither waits for
nor stops another one. ``can_stop`` is false when some of that work is on a gateway ``--force`` cannot
stop, so the update would wait for it either way.
Only asks: nothing is started, paused or stopped.
"""

from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout, suppress


def _answer() -> dict:
    from hermes_cli.update_cmd_posix_pause import stoppable_gateway_pids
    from hermes_cli.update_fleet_scope import gateway_pid_foreign_checkout, update_scope_homes
    from hermes_cli.web_routers.update_wait import collect_update_active_work
    homes, stoppable = update_scope_homes(), set()
    with suppress(Exception):  # gateways that cannot be listed are not stopped by the update either
        stoppable = stoppable_gateway_pids()
    kept = collect_update_active_work(only_homes=homes, skip_gateway=lambda pid: (
        pid in stoppable or gateway_pid_foreign_checkout(pid) is not None))
    stopped = collect_update_active_work(only_homes=homes, skip_gateway=lambda pid: (
        pid not in stoppable or gateway_pid_foreign_checkout(pid) is not None))
    return {"active_work": stopped + kept, "can_stop": bool(stopped) and not kept}


def main() -> None:
    with redirect_stdout(sys.stderr):  # discovery prints notices about the runtimes it skips
        answer = _answer()
    print(json.dumps(answer))


if __name__ == "__main__":
    main()
