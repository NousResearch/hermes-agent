"""When the garbage collector may walk everything: in a pause, not in the middle of a reply.

An automatic full collection stops every thread for about 0.3 us per object loaded since boot: 50-200 ms, and mostly
while replies are being written, because that is when objects are made. In a gateway it waits until no reply has shown
a word for ``STREAM_PAUSE_SECONDS`` (a tool runs, a model is being asked, the turn ended). While replies never pause,
the bound is allocations, not time: more than ``DEFERRED_FULL_AFTER`` collections of the middle generation, each due
after about 20,000 net new objects. Eight chats streaming beside two running tools reached it every 35-69 s; a
process that allocates little can take far longer, but then little garbage has piled up. Kept apart from
``mem_trim``: ``agent.stream_delivery`` can load late, beside an older ``mem_trim`` in a process still running from
before an update.
"""

from __future__ import annotations

import gc
import time

STREAM_PAUSE_SECONDS = 0.5
DEFERRED_FULL_AFTER = 100
_last_streamed = float("-inf")


def note_streaming() -> None:
    """A piece of a reply is being shown right now. Called per token: one clock read, no lock. The first one after a
    pause raises the bar itself: the next young collection may already be the one that asks for a full one."""
    global _last_streamed
    now = time.monotonic()
    paused, _last_streamed = now - _last_streamed >= STREAM_PAUSE_SECONDS, now
    if paused and _pace.streaming[0]:
        gc.set_threshold(*_pace.streaming)


class _FullCollectionPace:
    normal = streaming = (0, 0, 0)

    def __call__(self, phase: str, info: dict) -> None:
        if phase == "stop":
            quiet = time.monotonic() - _last_streamed >= STREAM_PAUSE_SECONDS
            gc.set_threshold(*(self.normal if quiet else self.streaming))


_pace = _FullCollectionPace()


def defer_full_collections_while_streaming() -> bool:
    """Let the collector's own rules decide on a full collection only while no reply is streaming. The collector
    reads its thresholds before each run, so the last run sets the one the next is judged by: no thread, no
    collection the collector would not have made, and explicit ``gc.collect()`` calls are untouched. The callback
    runs inside whichever thread allocated, so it takes no lock and keeps nothing.
    Off with ``context.memory_trim.enabled: false``."""
    from hermes_cli.mem_trim import _config_settings
    young, middle, full = gc.get_threshold()
    if not _config_settings()[0] or not young or _pace in gc.callbacks:
        return False
    _pace.normal, _pace.streaming = (young, middle, full), (young, middle, max(full, DEFERRED_FULL_AFTER))
    gc.callbacks.append(_pace)
    return True
