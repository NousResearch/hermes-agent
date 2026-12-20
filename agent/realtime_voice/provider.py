"""Plugin contract for bidirectional voice conversations on the gateway."""

from abc import abstractmethod
from contextlib import AbstractAsyncContextManager
from typing import Protocol

from agent.provider_base import ProviderBase


class RealtimeVoiceSession(Protocol):
    """One full-duplex call. Messages are Realtime JSON text frames, PCM16 mono at 24 kHz."""

    async def send(self, message: str) -> None:
        """Receive one client event, starting with the Hermes-built session.update."""
        ...

    async def recv(self) -> str:
        """Return one server event. Raise EOFError at normal end of stream."""
        ...


class RealtimeVoiceProvider(ProviderBase):
    """An opt-in live engine. Use the plugin ID as name. Keep authentication on the gateway."""

    def is_available(self) -> bool:
        """Check local configuration only. Never open a call or do network I/O on a poll."""
        return True

    @abstractmethod
    def open_session(self) -> AbstractAsyncContextManager[RealtimeVoiceSession]:
        """Open one call and release it on context exit, including cancellation.

        The session may adapt another protocol. Only the three Hermes handoff tools in
        session.update are offered. The provider never executes them.
        """
