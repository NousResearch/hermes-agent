"""``@file:`` audio attachments -> transcript, when ``stt.transcribe_audio_files`` is on.

An audio file attached as an ``@file:`` reference otherwise reaches the model as a binary "use your
tools" stub, so a profile without a transcription tool gets no words. Media uploads honour the same
flag in ``gateway/run_inbound.py``. Inspired by ChatGPT's "upload audio, get a transcript"
(Oct 6 2026 release notes).
"""

from __future__ import annotations

import logging
import mimetypes
from pathlib import Path

from agent.model_metadata import estimate_tokens_rough

logger = logging.getLogger(__name__)


def is_audio_reference(ref) -> bool:
    """A whole-file ``@file:`` ref to an audio file. STT also reads ``.mp4`` / ``.webm``, but the opt-in is for audio."""
    if ref.kind != "file" or ref.line_start is not None:
        return False
    from speech.transcription.settings import SUPPORTED_FORMATS
    return (Path(ref.target).suffix.lower() in SUPPORTED_FORMATS
            and not (mimetypes.guess_type(ref.target)[0] or "").startswith("video/"))


def transcript_block(ref, path: Path, max_inline_tokens: int | None) -> str | None:
    """The transcript of the audio file *path* (already resolved and allow-checked by the caller), or
    ``None`` for the ordinary binary stub: flag off, or transcription failed. A block over the inline
    budget is saved as a text file and named instead, like an oversized text attachment; the recording
    stays named either way. Blocks for the STT call."""
    from speech.transcription.transcriber import _load_stt_config, is_stt_enabled, transcribe_audio
    from utils import is_truthy_value
    cfg = _load_stt_config()
    if not is_stt_enabled(cfg) or not is_truthy_value(cfg.get("transcribe_audio_files"), default=False):
        return None
    try:
        result = transcribe_audio(str(path), source="context_reference")
    except Exception:  # the attachment still reaches the agent as its path note
        logger.warning("Transcribing an attached audio file failed", exc_info=True)
        return None
    transcript = (result.get("transcript") or "").strip() if result.get("success") else ""
    if not transcript:
        return None
    from agent.context_references import _agent_visible_path, _chip_label, _on_disk_reference_block
    tokens = estimate_tokens_rough(transcript)
    visible = _agent_visible_path(path)
    where = f"`{visible}`" if visible else "(file unavailable in this sandbox)"
    block = f"🎙️ {_chip_label(ref)} ({tokens} tokens)\nTranscript of audio file {where}:\n\"{transcript}\""
    if max_inline_tokens is None or estimate_tokens_rough(block) <= max_inline_tokens:
        return block
    from gateway.platforms.base import cache_document_from_bytes
    try:
        saved = Path(cache_document_from_bytes(transcript.encode("utf-8"), f"{path.stem}-transcript.txt"))
    except OSError:
        logger.warning("Saving a long audio transcript failed", exc_info=True)
        return None
    return _on_disk_reference_block(
        ref, saved, descriptor=f"audio transcript, approximately {tokens} tokens",
        reason="too large to inline safely; the transcript was saved as a text file.",
        guidance="Use read_file with a narrow line range, search_files, or terminal/code tools to inspect only "
                 f"the relevant parts; do not load the entire file into context. The recording itself: {where}.")
