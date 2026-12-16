"""Tool-subprocess sweep steps for the gateway shutdown path.

Kept out of gateway/run_shutdown.py (it is over its line budget) so the sweep's policy —
which kill source a phase uses, and what else a shutdown tears down — reads as one unit.
``gateway.run_shutdown.GatewayShutdownMixin._stop_kill_tool_subprocesses`` is the entry
point; failures are routed through the ``quiet_step`` dispatcher it passes in.
"""

import logging
from typing import Any, Callable

logger = logging.getLogger("gateway.run_shutdown")


def sweep_tool_subprocesses(phase: str, restart: bool, quiet_step) -> list:
    """Kill tool subprocesses + terminal envs + browsers; returns cron job IDs marked interrupted.

    Called twice: after a drain timeout (reclaim children before systemd SIGKILLs) and as a final
    catch-all. Best-effort; one failing subsystem cannot block the rest.
    ``restart`` marks a self-restart (the gateway comes right back): persist_on_release
    jobs are kept alive for re-adoption instead of host-shutdown orphans.
    """

    def _step(label: str, fn: Callable[[], Any]) -> Any:
        return quiet_step(f"{label} ({phase}) error", fn)

    def _count_step(fmt: str, fn: Callable[[], int]) -> None:
        n = fn()
        if n:
            logger.info(fmt, phase, n)

    def _kill_processes() -> None:
        from terminal_backends.process_registry import process_registry
        if restart:
            # Gateway RESTART: the gateway comes right back, so keep persist_on_release
            # jobs alive — recover_from_checkpoint re-adopts them at boot (watchers
            # re-armed), and one that dies in the gap is announced through the
            # interruption-notice replay instead of vanishing. Non-persist processes are
            # still swept (source=gateway_restart) and owe their owner a death notice.
            _count_step(
                "Shutdown (%s): killed %d tool subprocess(es) (persist_on_release kept for restart)",
                lambda: process_registry.kill_all(source="gateway_restart"))
            return
        # Host shutdown: kill even persist_on_release jobs or they become
        # PPID=1 orphans (#41225/#46778); an explicit source reaches them.
        _count_step(
            "Shutdown (%s): killed %d tool subprocess(es)",
            lambda: process_registry.kill_all(source="gateway_shutdown"))

    def _mark_cron_interrupted() -> list:
        # kill_all() is global: a cron job mid-dispatch lost its tool subprocess and its agent thread may
        # still emit a plausible response from truncated output — mark it interrupted, never success.
        # Any cron job still dispatched at this instant just had its tool subprocess killed above
        # (kill_all() has no per-job-ID targeting — it's a global sweep). No-op when no cron job is in
        # flight. See #60432.
        from cron.scheduler import mark_running_jobs_interrupted
        _interrupted = mark_running_jobs_interrupted(
            f"Gateway shutdown ({phase}) killed the job's tool subprocess before the run finished."
        )
        if _interrupted:
            logger.warning(
                "Shutdown (%s): marked %d in-flight cron job(s) interrupted: %s",
                phase, len(_interrupted), ", ".join(_interrupted),
            )
        return _interrupted

    def _interrupt_delegations() -> None:
        from agent.subagents.background import interrupt_all as _interrupt_async
        _count_step(
            "Shutdown (%s): interrupted %d background delegation(s)",
            lambda: _interrupt_async(reason=f"gateway shutdown ({phase})", resumable=True),
        )

    _step("process_registry.kill_all", _kill_processes)
    _marked_cron_jobs = _step("mark_running_jobs_interrupted", _mark_cron_interrupted) or []
    _step("async interrupt_all", _interrupt_delegations)

    def _cleanup_environments() -> None:
        from terminal_backends.lifecycle import cleanup_all_environments
        cleanup_all_environments()

    def _cleanup_browsers() -> None:
        from browser.session_lifecycle import cleanup_all_browsers
        cleanup_all_browsers()

    _step("cleanup_all_environments", _cleanup_environments)
    _step("cleanup_all_browsers", _cleanup_browsers)
    return _marked_cron_jobs
