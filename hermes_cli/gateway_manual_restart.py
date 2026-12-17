"""``hermes gateway restart`` on an unsupervised gateway: drain it before any SIGTERM.

Every service branch of the restart command hands the work to the gateway over SIGUSR1
(``request_restart`` → restart-when-idle), which drains in-flight turns, background delegations and
tool subprocesses and exits 75 with the resume_pending handoff. Nothing supervises a
manual/nohup/detached gateway, so the leftover branch SIGTERMed it instead and ``stop()``
interrupted whatever was live. Drain over the same in-band path first; fall back to the bounded
SIGTERM only when the gateway cannot take the signal (Windows, a wedged loop, or the wait budget
elapsing).
"""
from __future__ import annotations

import signal


def restart_unsupervised_gateway(pid: int | None, args, force: bool) -> None:
    """Drain ``pid`` (when it can take SIGUSR1) then start the replacement for ``args``.

    Reaches the CLI's own helpers through :mod:`hermes_cli.gateway` at call time, so the tests that
    patch them on that module see this path too.
    """
    from hermes_cli import gateway as gw

    drained = False
    if pid and hasattr(signal, "SIGUSR1") and not gw.is_windows():
        from hermes_cli.update_cmd_drain_report import drain_progress_reporter

        budget = gw._get_restart_exit_wait_budget()
        print(f"→ Stopping gateway (PID {pid}) — draining in-flight runs (up to {budget:.0f}s)...")
        drained = gw._graceful_restart_via_sigusr1(
            pid, budget, on_progress=drain_progress_reporter(budget_s=budget))
        print("✓ Gateway drained and stopped for this profile" if drained
              else f"⚠ Gateway did not drain within {budget:.0f}s — forcing a stop")
    if not drained and gw.stop_profile_gateway():
        print("✓ Stopped gateway for this profile")
    gw._wait_for_gateway_exit(timeout=10.0, force_after=5.0)
    gw._wait_for_api_server_port_free()
    gw._forget_host_gateway_probe()
    print("Starting gateway...")
    from hermes_cli.gateway_supervised_restart import start_restart_replacement

    start_restart_replacement(args, force=force)
