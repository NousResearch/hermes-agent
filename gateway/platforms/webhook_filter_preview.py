"""Deadline-bounded filter previews for the dashboard's dry-run endpoint.

A caller-supplied ``regex`` check can backtrack for seconds, and Python's ``re`` cannot be
interrupted from another thread, so a preview containing one runs in a throwaway interpreter
that is tree-killed at :data:`PREVIEW_DEADLINE_SECONDS`. Previews without a regex stay in
process: every other operator is linear in the sample. Delivery-time matching is unchanged.

The worker gets the request on stdin (never argv), a minimal environment (no credentials), and
returns field paths and reason codes only; its stderr is discarded, so a sample never reaches logs.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from typing import Any, Optional

PREVIEW_DEADLINE_SECONDS = 3.0
_MAX_CONCURRENT_WORKERS = 2
_workers = threading.BoundedSemaphore(_MAX_CONCURRENT_WORKERS)


class PreviewTimedOut(Exception):
    """The isolated preview missed its deadline (or could not run) and was killed."""


class PreviewBusy(Exception):
    """Every isolated preview slot stayed taken for a whole deadline."""


def _has_regex(spec: Any) -> bool:
    if isinstance(spec, list):
        return any(_has_regex(item) for item in spec)
    return isinstance(spec, dict) and ("regex" in spec or any(_has_regex(spec.get(key)) for key in ("all", "any", "not")))


def _explain(filters: Any, sample: dict, event_type: str) -> dict[str, Any]:
    from gateway.platforms.webhook_filters import WebhookRouteProcessor

    return WebhookRouteProcessor().explain_route_filters(filters, sample, event_type, {})


def _worker_env() -> dict[str, str]:
    # Windows needs SYSTEMROOT to start an interpreter; nothing else is passed through.
    return {key: os.environ[key] for key in ("SYSTEMROOT",) if key in os.environ}


def _worker_argv() -> list[str]:
    return [sys.executable, "-I", os.path.abspath(__file__)]


def explain_preview(filters: Any, sample: dict, event_type: str, *, deadline: Optional[float] = None) -> dict[str, Any]:
    """``explain_route_filters`` verdicts; regex-bearing filters are evaluated in a killable worker.

    Blocking (run it off the event loop). Raises :class:`PreviewTimedOut` when the worker is
    killed at the deadline and :class:`PreviewBusy` when no worker slot frees up in time.
    """
    if not _has_regex(filters):
        return _explain(filters, sample, event_type)
    from hermes_cli._subprocess_compat import bounded_probe_run

    timeout = PREVIEW_DEADLINE_SECONDS if deadline is None else deadline
    if not _workers.acquire(timeout=timeout):
        raise PreviewBusy()
    try:
        done = bounded_probe_run(
            _worker_argv(), timeout=timeout, env=_worker_env(),
            input=json.dumps({"filters": filters, "sample": sample, "event_type": event_type}), owned=True,
        )
    finally:
        _workers.release()
    if done is None or done.returncode != 0:
        raise PreviewTimedOut()
    try:
        result = json.loads(done.stdout)
    except ValueError:
        raise PreviewTimedOut() from None
    if not isinstance(result, dict):
        raise PreviewTimedOut()
    return result


def _worker_main() -> None:
    # Isolated mode (-I) keeps cwd/PYTHONPATH/user site off sys.path, so load the sibling matcher
    # by file path; importing the ``gateway.platforms`` package would pull in every adapter base.
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "webhook_filters.py")
    spec = importlib.util.spec_from_file_location("_hermes_webhook_filters", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    result = module.WebhookRouteProcessor().explain_route_filters(
        request["filters"], request["sample"], request["event_type"], {},
    )
    sys.stdout.write(json.dumps(result))


if __name__ == "__main__":
    _worker_main()
