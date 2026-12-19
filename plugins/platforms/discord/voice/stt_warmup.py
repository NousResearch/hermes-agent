"""Warm the local speech-to-text model when the bot joins a Discord voice channel.

Without this, the first utterance after a join pays the local model's cold load (and, on a fresh
install, its first download) while the user waits for a reply. ``warm_stt_provider`` is the same
warm-up the desktop mic runs when it opens: it fills the model slot transcription reads, is a no-op
for cloud and command providers, and never raises.
"""
from __future__ import annotations

import asyncio

from speech.transcription.lease import warm_stt_provider

# Hold a reference until each warm-up finishes, or the event loop may drop the task mid-load.
_pending: set[asyncio.Task] = set()


def start_stt_warmup() -> asyncio.Task:
    """Load the configured STT model in a worker thread, off the event loop. Returns the task."""
    task = asyncio.ensure_future(asyncio.to_thread(warm_stt_provider))
    _pending.add(task)
    task.add_done_callback(_pending.discard)
    return task
