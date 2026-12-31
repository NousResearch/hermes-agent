"""Hand verified webhook notifications to the one plugin that consumes their source in this profile."""

import asyncio
import inspect
import threading
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent.daemon_pool import DaemonThreadPoolExecutor
from gateway.platform_adapter import IngressNotification

if TYPE_CHECKING:
    from hermes_cli.plugins import PluginManager
    from hermes_cli.plugins_manifest import PluginManifest

# Microsoft Graph gives a listener about this long before it counts the delivery as failed.
DELIVERY_TIMEOUT_SECONDS = 10.0
# A forced plugin reload empties the registry before it fills it again: wait for it, then let the sender retry.
_SWEEP_WAIT_SECONDS = 5.0
# Calls of one source that may run at once in a profile. A synchronous one that hangs keeps its thread.
_MAX_RUNNING = 4
_SLOT_POLL_SECONDS = 0.05


class _Calls:
    """The running calls of one profile's source, on workers of their own so that hung ones take none of the
    gateway's. Kept across plugin reloads: a call the old plugin never finished still counts."""

    def __init__(self) -> None:
        self.free = threading.BoundedSemaphore(_MAX_RUNNING)
        self.workers = DaemonThreadPoolExecutor(_MAX_RUNNING, thread_name_prefix="ingress-consumer")

    def end(self, call: "Future[Any]") -> None:
        self.free.release()
        if not call.cancelled() and call.exception() is None and inspect.iscoroutine(reply := call.result()):
            reply.close()  # nobody awaited it: the delivery had timed out


_calls: dict[tuple[Path, str], _Calls] = {}  # (profile home, source)


class IngressConsumer:
    """One plugin's claim on a source. ``deliver`` returns once the plugin accepted the notification."""

    def __init__(self, source: str, plugin: str,
                 take: Callable[[IngressNotification], None | Awaitable[None]], home: Path) -> None:
        self.source, self.plugin, self._take = source, plugin, take
        self._calls = _calls.setdefault((home, source), _Calls())

    async def deliver(self, notification: IngressNotification) -> None:
        """Raises what the plugin raised, or ``TimeoutError``."""
        async with asyncio.timeout(DELIVERY_TIMEOUT_SECONDS):
            while not self._calls.free.acquire(blocking=False):  # its holder may be a thread or another loop
                await asyncio.sleep(_SLOT_POLL_SECONDS)
            call = self._calls.workers.submit(self._take, notification)
            try:
                reply = await asyncio.wrap_future(call)
                if inspect.isawaitable(reply):
                    await reply
            finally:
                call.add_done_callback(self._calls.end)  # at once, or when a thread that timed out ends


@dataclass(frozen=True, slots=True)
class IngressOwner:
    """Who takes a source: a loaded ``consumer``, or the enabled plugin that declares it but is not serving it."""

    consumer: IngressConsumer | None = None
    missing: str = ""


def consumer_refusal(manifest: "PluginManifest") -> str:
    """Why *manifest*'s plugin may not consume a webhook source, or "". Judged in the bound profile."""
    from hermes_cli.plugins_cmd_catalog import login_backend_provenance_error

    return login_backend_provenance_error(manifest, rule=(
        "webhook notifications are handed only to plugins bundled with Hermes or installed from the Hermes "
        "plugin catalog at tier verified or official"))


def _registered(manager: "PluginManager", source: str) -> IngressOwner:
    if (consumer := manager._ingress_consumers.get(source)) is not None:
        return IngressOwner(consumer)
    # A declaration counts only from a plugin that may consume: any other must not silence the source.
    return IngressOwner(missing=next((
        manifest.name for manifest in manager._ingress_manifests
        if source in manifest.provides_ingress and not consumer_refusal(manifest)), ""))


def _owner(home: Path, source: str) -> IngressOwner:
    from hermes_cli.plugins import get_plugin_manager
    from hermes_cli.plugins_loader import _plugin_home_scope

    with _plugin_home_scope(home):
        manager = get_plugin_manager()
        if not manager._discovery_lock.acquire(timeout=_SWEEP_WAIT_SECONDS):
            raise TimeoutError("Plugins are still loading")
        try:
            if manager._discovered:
                return _registered(manager, source)
        finally:
            manager._discovery_lock.release()
        manager.discover_and_load()  # without the lock: its listeners may read the registry from another thread
        with manager._discovery_lock:
            return _registered(manager, source)


async def ingress_owner(home: Path, source: str) -> IngressOwner:
    """Who takes *source* in the profile at *home*, read off the event loop."""
    return await asyncio.to_thread(_owner, home, source)


async def deliver(home: Path, consumer: IngressConsumer, notification: IngressNotification) -> None:
    """Run *consumer* with the owning profile's home, settings and secrets bound."""
    from gateway.run import _async_profile_runtime_scope

    async with _async_profile_runtime_scope(home):
        await consumer.deliver(notification)
