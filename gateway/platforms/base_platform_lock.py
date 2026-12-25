"""Scoped platform-lock helpers for :class:`gateway.platforms.base.BasePlatformAdapter`: the off-loop acquire
and the unusable-lock-dir report."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from hermes_dir_acl import unusable_dir_remedy

if TYPE_CHECKING:
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.status_lock_dir import ScopedLockDirUnusable


async def acquire_lock_off_loop(adapter: BasePlatformAdapter, scope: str, identity: str, resource_desc: str) -> bool:
    """Run ``adapter._acquire_platform_lock`` on a worker thread; every ``async def connect()`` goes through here.

    The sync acquire is file I/O, and on the explicit ``--replace`` takeover path it writes a marker and
    then polls for the old owner's exit with ``time.sleep`` (20 x 0.5 s graceful + 20 x 0.25 s forced, ~15 s
    in ``gateway.status._terminate_verified_owner``). Inline on the loop that stalls every other adapter,
    every in-flight turn and every heartbeat.

    Cancellation: ``connect()`` can be cancelled (connect timeout, shutdown) while the worker is still
    acquiring. The worker is shielded and runs to completion; if it ends up holding the lock nobody is
    left to use, it is released, unless this adapter has started a NEWER acquire since (a retry
    connect reuses the adapter object), in which case the lock belongs to that acquire and is left alone.
    """
    adapter._platform_lock_acquire_gen += 1
    gen = adapter._platform_lock_acquire_gen
    worker = asyncio.ensure_future(
        asyncio.to_thread(adapter._acquire_platform_lock, scope, identity, resource_desc))

    def release_orphaned_acquire(done: asyncio.Future[bool]) -> None:
        if done.cancelled() or done.exception() is not None or not done.result():
            return
        if adapter._platform_lock_acquire_gen == gen:  # else a newer acquire owns the pair now
            adapter._release_platform_lock()

    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        worker.add_done_callback(release_orphaned_acquire)
        raise


def park_lock_dir_unusable(adapter: BasePlatformAdapter, resource_desc: str, exc: ScopedLockDirUnusable) -> bool:
    """An ACL an elevated install left on the lock dir (#134889 W2): name the repair. Always False.

    Stay RETRYABLE: the dir is shared by every token-locked adapter, so a non-retryable park on a gateway
    that runs only those exits 78 and takes cron and the Desktop attach endpoint down with it. The status
    module logs the WARNING once per dir (DEBUG after), so the watcher's backoff retries quietly and picks
    the repair up without a restart."""
    adapter._platform_lock_identity = None
    adapter._set_fatal_error(
        "lock_dir_unusable",
        f"{resource_desc} lock cannot be taken: the gateway lock directory {exc.filename} is not "
        f"usable by this user (likely created by an elevated Hermes). To repair, "
        f"{unusable_dir_remedy(exc.filename)}; the gateway retries on its own.",
        retryable=True)
    return False
