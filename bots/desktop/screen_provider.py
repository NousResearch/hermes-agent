"""Bot Screen provider ABC: a plugin-supplied desktop behind the existing Screen pane.

Hermes serves one Bot Screen per profile: a headless Xfce desktop on a Linux gateway host, or one
inside the profile's terminal sandbox. A **screen provider** lets a plugin serve something else — a
different host, a different operating system, a remote machine — through the same RPCs
(``display.status`` / ``display.start`` / ``display.stop`` / ``display.observe`` /
``display.thumbnail``), the same ``/api/display/ws`` bridge, and the same lease (Take Over / Hand
Back / agent pause). Core keeps ownership of everything that is not the screen itself:

* **Opt-in is per profile and asked every call.** ``serves(profile_key)`` decides whether this
  provider answers for that profile *now*; a profile it does not claim gets byte-identical core
  behaviour, even in one gateway multiplexing several profiles.
* **Auth and tickets stay in core.** The bridge runs the Host/Origin policy, the single-use 30 s
  ``display.observe`` ticket and the browser sign-out check *before* a provider is reached, so a
  provider never sees an unauthenticated viewer.
* **The lease stays in core.** Frames travel through the core bridge, which gates keyboard, pointer
  and clipboard client messages on the profile's lease with
  :class:`bots.desktop.rfb_filter.RfbClientFilter`. A provider that speaks RFB over the returned
  stream inherits Take Over / Hand Back without implementing any of it.
* **No provider registered = nothing changes.** Every hook is a registry lookup that returns
  ``None``; core then runs its own Linux path.

A provider registered for a profile is consulted first. Once it serves a profile, a failure of any
of its methods is an error for that profile and never falls back to the core path, so nobody is
shown (or sent to) a screen other than the one named (``start`` / ``stop`` pass a ``RuntimeError``
through, as core's own failures do, because those messages explain a refusal to the user).

The frames contract is plain RFB (RFC 6143) 3.8 with ``SecurityTypes None``-equivalent semantics:
core has already authenticated the viewer, so the provider offers no security type. A password-protected
target must be signed in to by the plugin, which hands core an already-open stream. Providers that
cannot expose a Unix socket (a screen inside another
process, a remote host) override :meth:`BotScreenProvider.open_rfb` instead of
:meth:`BotScreenProvider.socket_path`.
"""

from __future__ import annotations

import abc
import asyncio
from pathlib import Path
from typing import Any, Mapping, Optional

from agent.provider_base import ProviderBase

#: Status keys a provider may set (:class:`bots.desktop.runtime.DesktopStatus` fields).
STATUS_FIELDS = frozenset({
    "profile", "supported", "installed", "missing", "running", "pid", "display", "socket", "geometry",
    "browser", "install_command", "blocker", "memory_available_mb", "memory_limit_mb", "placement",
    "image_switch",
})


class BotScreenProvider(ProviderBase):
    """ABC for a plugin that serves a profile's Bot Screen.

    Every method is called with the served profile's ``HERMES_HOME`` bound, so an implementation may
    read that profile's config and state directly. Nothing here may raise for a profile it does not
    serve: :meth:`serves` is the one place that decides, and it must not raise either (a raising
    ``serves`` is treated as ``False`` and logged, unless this provider already serves the profile).

    ``screen_id(profile_key)`` identifies the physical/logical screen, not the profile: ``None`` keeps
    it private, ``"host"`` names the machine Hermes runs on, and any other id is namespaced as
    ``"<provider name>:<id>"``. Profiles returning the same screen share one control lease.
    """

    @abc.abstractmethod
    def serves(self, profile_key: str) -> bool:
        """Whether this provider serves Bot Screen for the profile at ``profile_key`` right now.

        Called on every ``display.*`` request and before every bridge, for whichever profile is
        asking. Keep it cheap and local (a config read plus a file or socket probe): no network
        calls, no process spawns, and no raising.
        """

    def screen_id(self, profile_key: str) -> Optional[str]:
        """Which screen this profile is on, so profiles on the same one share a single takeover.

        ``None`` (the default) is a private screen of this profile. Core names the screen
        ``"<provider name>:<id>"``, except ``"host"``, which is the machine Hermes runs on. An empty or
        non-string id is an error, never a private screen.
        """
        return None

    @abc.abstractmethod
    def status(self, profile_key: str) -> Mapping[str, Any]:
        """The screen's state for this profile: at least ``{"running": bool}``, plus any of
        :data:`STATUS_FIELDS` it knows (``display``, ``geometry``, ``blocker``, ``pid``…).

        Missing keys keep core's defaults: ``supported`` and ``installed`` are ``True`` (the
        provider decides what "installed" means), ``socket`` is :meth:`socket_path` while running,
        and ``geometry`` is ``bot_desktop.geometry``. ``placement`` stays ``"gateway"``; the Screen
        pane only special-cases ``"terminal:<backend>"``.
        """

    @abc.abstractmethod
    def start(self, *, wait_seconds: float) -> None:
        """Bring the screen up; return or raise once it is up, and raise ``RuntimeError`` with a
        user-facing reason when it cannot (the pane shows the message). Idempotent.

        For a target the provider does not own (an external browser, a phone mirror, an IP KVM), "up"
        means reachable: attach to it, never launch or reset the target itself."""

    @abc.abstractmethod
    def stop(self) -> bool:
        """Take the screen down. ``True`` when something was running and is now stopped.

        For a target the provider does not own, detach only: leave the target running as it was, so
        the agent can keep working in it after a human signs in."""

    @abc.abstractmethod
    def socket_path(self) -> Optional[Path]:
        """Host path of the RFB Unix socket while the screen is up, else ``None``.

        This is the whole frames contract for most providers: core dials it for ``display.observe``
        and for ``/api/display/ws``. Return ``None`` (and override :meth:`open_rfb`) when the screen
        has no socket on this filesystem.
        """

    def thumbnail(self, max_size: tuple[int, int], quality: int) -> Optional[str]:
        """``data:image/jpeg;base64,…`` preview for the Screen pane hero, or ``None``.

        Called only while :meth:`status` reports running, and never while a human holds the lease
        (core suppresses it: the frame may show what they are typing). The default is ``None``,
        which leaves the pane without a preview.
        """
        return None

    async def open_rfb(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """Open an RFB byte stream to this profile's screen.

        Default: a Unix connection to :meth:`socket_path`. Override when the frames are not on this
        filesystem (another process, a remote host, a piped relay) and still serve RFB. Raises
        ``OSError`` when nothing is listening, which the bridge reports to the viewer as "screen is
        gone" (close code 4001).
        """
        sock = self.socket_path()
        if sock is None:
            raise OSError("this profile's Bot Screen is not running")
        return await asyncio.open_unix_connection(str(sock))
