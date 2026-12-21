"""Admissions commit as foreground state.db writes.

Every admission (a person's message, a cron or automation input) queues on the authority's one
ordered-write lock, so a background-class admission stuck behind other sessions' queued writes
would hold every person's message behind it. ``tracked_write(ordered=True)`` therefore runs its
write as a foreground write (``persistence.core.context.foreground_write``); unordered writes keep
their background class.
"""

import asyncio
from types import SimpleNamespace

from gateway.session_runtime_workers import tracked_write
from persistence.core.context import foreground_write


def test_ordered_admission_writes_are_foreground_and_others_are_not():
    async def run():
        authority = SimpleNamespace()
        ordered = await tracked_write(authority, foreground_write, ordered=True)
        unordered = await tracked_write(authority, foreground_write)
        return ordered, unordered, foreground_write()

    ordered, unordered, caller = asyncio.run(run())
    assert ordered is True, "an admission write waited in the background queue"
    assert unordered is False, "an unordered write was promoted to the foreground queue"
    assert caller is False, "the foreground marker leaked into the caller's context"
