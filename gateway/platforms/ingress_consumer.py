"""Hand verified webhook notifications to the one plugin that consumes their source in this profile."""

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gateway.platform_adapter import IngressNotification

if TYPE_CHECKING:
    from hermes_cli.plugins import PluginManager
    from hermes_cli.plugins_manifest import PluginManifest

# Microsoft Graph gives a listener about this long before it counts the delivery as failed.
DELIVERY_TIMEOUT_SECONDS = 10.0
# A forced plugin reload empties the registry before it fills it again: wait for it, then let the sender retry.
_SWEEP_WAIT_SECONDS = 5.0
# A synchronous consumer that hangs keeps its thread. Redeliveries must not take the gateway's other workers too.
_MAX_RUNNING = 4


class IngressConsumer:
    """One plugin's claim on a source. ``deliver`` returns once the plugin accepted the notification."""

    def __init__(self, source: str, plugin: str,
                 take: Callable[[IngressNotification], None | Awaitable[None]]) -> None:
        self.source, self.plugin, self._take = source, plugin, take
        self._slots = asyncio.Semaphore(_MAX_RUNNING)

    async def deliver(self, notification: IngressNotification) -> None:
        """Raises what the plugin raised, or ``TimeoutError``."""
        async with asyncio.timeout(DELIVERY_TIMEOUT_SECONDS):
            await self._slots.acquire()
            call = asyncio.ensure_future(asyncio.to_thread(self._take, notification))
            call.add_done_callback(lambda _call: self._slots.release())  # when the thread ends, not at the timeout
            try:
                reply = await asyncio.shield(call)
            except asyncio.CancelledError:
                call.add_done_callback(_discard)
                raise
            if inspect.isawaitable(reply):
                await reply


def _discard(call: "asyncio.Future[Any]") -> None:
    """The answer of a call nobody waits for any more."""
    if not call.cancelled() and call.exception() is None and inspect.iscoroutine(reply := call.result()):
        reply.close()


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
