"""How an adapter shows the sender what speech-to-text heard (``stt.echo_transcripts``)."""

from typing import TYPE_CHECKING, Any, Optional

from agent.i18n import t

if TYPE_CHECKING:
    from gateway.platforms.base import SendResult


class TranscriptEcho:
    """The hook core calls for each transcript of a voice message."""

    async def send_transcript_echo(
        self, chat_id: str, transcript: str, metadata: Optional[dict[str, Any]] = None) -> "SendResult":
        """Show the sender what speech-to-text heard (``stt.echo_transcripts``). The default sends the
        localized ``🎙️ "…"`` line as a normal message; an adapter that renders transcripts natively
        overrides this and receives the raw transcript instead of a translated string to parse."""
        return await self.send(  # ty: ignore[missing-attribute]  # BasePlatformAdapter mixin
            chat_id, t("gateway.voice.transcript_echo_short", text=transcript), metadata=metadata)
