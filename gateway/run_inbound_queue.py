"""Queue /queue|/steer payloads behind an in-flight manual compression
(moved out of ``gateway/run_inbound.py``)."""

from __future__ import annotations

import logging
from contextlib import suppress
from typing import Any

from agent.i18n import t

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")


def queue_payload_behind_compression(
    runner: Any, event: Any, usage_key: str, _quick_key: str
):
    """Queue a /queue|/steer payload behind an in-flight compression -> handled tuple for
    the idle dispatcher, or None when no delivery adapter can hold the pending event.

    Manual /compress holds no running-turn claim, so the session reads idle
    while it rotates the transcript — stripping here would start a turn on
    the pre-rotation history. Mirrors the busy-path demotion (#174994); with
    no delivery adapter there is nowhere to queue, so the payload-as-turn
    fallthrough in the caller stands.
    """
    payload = event.get_command_args().strip()
    if not payload and not event.media_urls:  # bare media caption queues as in the turn path
        return True, t(usage_key)
    try:
        adapter = runner._delivery_adapter_for(event.source)
    except AttributeError:
        adapter = None
    if adapter is None:
        return None
    with suppress(Exception):
        event.text = payload
    runner._queue_or_replace_pending_event(_quick_key, event)
    return True, t("gateway.queue.queued")
