"""Pairing for an adapter that shows the code itself: ask for one, and hear when it is approved."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Awaitable, Callable, Optional

if TYPE_CHECKING:
    from gateway.session import SessionSource


@dataclass(frozen=True)
class PairingOffer:
    """A pairing code issued through ``BasePlatformAdapter.request_pairing``: the owner approves it on
    the host by running ``command``; the code expires after ``expires_in`` seconds."""
    code: str
    command: str
    expires_in: int


class PairingRequests:
    """The pairing half of ``BasePlatformAdapter``; the runner's side is ``gateway/run_pairing.py``."""

    # Registered by GatewayRunner (see set_pairing_requester / request_pairing).
    _pairing_requester: Optional[Callable[[SessionSource], Awaitable[Optional[PairingOffer]]]] = None

    def set_pairing_requester(
        self, callback: Optional[Callable[[SessionSource], Awaitable[Optional[PairingOffer]]]]) -> None:
        """Registered by GatewayRunner: issues the codes :meth:`request_pairing` returns."""
        self._pairing_requester = callback

    async def request_pairing(self, source: SessionSource) -> Optional[PairingOffer]:
        """The pairing code an unknown DM sender would be sent, returned instead of sent: for
        screen-first platforms (a device that shows the code) where nobody reads a chat reply. Same
        gates and limits as an inbound DM; ``None`` when the sender is already authorized, the platform
        does not pair unknown senders (``unauthorized_dm_behavior``), the sender is rate limited, the
        platform is at its pending-code cap or locked out, or no gateway is attached. A second request
        inside the rate-limit window returns ``None``, so keep the offer until ``expires_in``."""
        requester = self._pairing_requester
        return await requester(source) if requester is not None else None

    async def on_pairing_changed(self, user_id: str, approved: bool) -> None:
        """Called by the gateway when a sender on this platform is approved or revoked in this
        profile's pairing store (``hermes pairing approve`` / ``revoke``, the dashboard), so a
        screen-first adapter can update the device without waiting for its next message. ``user_id``
        is the id as stored. Only adapters that override this are watched; the default does nothing."""
