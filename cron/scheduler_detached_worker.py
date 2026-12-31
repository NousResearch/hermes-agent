"""Cron: teardown of a worker that outlived its ``run_job``.

``ThreadPoolExecutor.shutdown(wait=False)`` after an inactivity timeout does not stop a
worker already inside ``run_conversation``. Finalizing its store handle from ``run_job``'s
``finally`` would close a handle the worker is still writing to — the checkpoint/WAL-unlink
overlap behind #102827. The worker's Future owns the teardown instead.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import subprocess
import threading
from typing import Optional


def _close_late_session_db_result(future: concurrent.futures.Future) -> None:
    """Done-callback: close a store handle whose open finished after run_job's init timeout
    (worker abandoned via ``shutdown(wait=False)``), else its .db/WAL/SHM handles leak to EMFILE.

    If the open later completes inside that abandoned worker, the Future's result (a handle on an
    open store holding .db / WAL / SHM file handles) would be orphaned and never closed, leaking
    descriptors until EMFILE (#72782). This callback retrieves and closes that eventual late result.
    """
    with contextlib.suppress(Exception):
        handle = future.result()
        if handle is not None:
            handle.close()


def defer_teardown_to_running_worker(
    future: Optional[concurrent.futures.Future], session_db, agent, job_id: str, job_name: str,
    cron_session_id: str, workdir: Optional[str] = None, execution_id: Optional[str] = None,
) -> bool:
    """Return True when the worker is still running and its Future will finalize the session
    and tear the agent down on completion; False when the caller must do it now.

    ``execution_id``: the attempt's durable execution id, used as the drain
    record's identity when provided (#125513); falls back to the per-attempt
    ``cron_session_id``.
    """
    if future is None or future.done():
        return False
    from cron.scheduler import _finalize_cron_session, _teardown_cron_agent, _get_hermes_home

    # The Future callback does not inherit this context: capture the owning profile
    # home NOW (registration time, scheduler thread) so the drain record lands in
    # the owner's log even when the callback runs elsewhere (#125513).
    drain_home = _get_hermes_home()

    def _finish(_future) -> None:
        try:
            if session_db:
                _finalize_cron_session(session_db, agent, job_id, job_name, cron_session_id,
                                       workdir=workdir)
        finally:
            # Deferred teardown just completed for the attempt that owned this
            # Future — including the timeout/interruption case where run_job
            # already terminalized the ledger row while run_conversation was
            # still live. Record AFTER teardown, and only when the teardown
            # confirmed: an abandoned cleanup leaves completion unproven, so the
            # attempt must keep reading "unknown" (#125513).
            import cron.worker_drain as _worker_drain
            _worker_drain.record_drain_after_teardown(
                execution_id or cron_session_id, job_id, _teardown_cron_agent(agent, job_id),
                home=drain_home)

    # Runs inline if the worker finished between done() and here — still exactly once.
    future.add_done_callback(_finish)
    return True


def reap_terminal_worker_in_background(process: subprocess.Popen) -> None:
    """Keep the reap contract when the waiter returns before the worker exits.

    The ledger turning terminal lets ``_wait_for_external_cron_worker_body``
    return while the worker is still in final teardown. The gateway remains the
    worker's parent, so if nobody calls ``wait()`` afterwards the worker lingers
    as a zombie (STAT=Z) under the gateway until it is restarted (#114509). A
    short-lived daemon thread holds that single responsibility and ends with
    the process exit it waits for.
    """
    threading.Thread(
        target=process.wait,
        name=f"cron-worker-reap-{getattr(process, 'pid', '?')}",
        daemon=True,
    ).start()
