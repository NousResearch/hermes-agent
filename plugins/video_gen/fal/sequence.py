"""Opt-in sequence edit: one local clip, cut at its own cuts, each segment edited by a normal ``generate()`` call, then
rebuilt on the source timeline with the source audio.

``edit_sequence=0`` plans for free. A positive value is the number of paid renders the user approved; it must equal the
plan's count exactly or nothing is submitted. Segments run in order and the first failure stops the rest: nothing here
retries, and finished renders stay on disk and in ``segments``.
"""
from __future__ import annotations

import base64
import logging
import subprocess
import tempfile
from itertools import pairwise
from pathlib import Path
from typing import Any, Optional

from agent.video_gen_provider import error_response, prepare_media_batch, save_bytes_video, save_url_video, success_response

from tools.context import is_interrupted

from . import timeline

logger = logging.getLogger(__name__)

OPERATION = "edit_sequence"
_LOCAL_ERRORS = (ValueError, RuntimeError, OSError, subprocess.SubprocessError)


class _SourceCopied(ValueError):
    """Raised from the staging check to end the batch before anything is published."""


def _copy_source(refs: dict[str, list[str]], path: Path, task_id: Optional[str]) -> None:
    """Write the source clip to ``path``. The guarded resolver reads and validates every original, images included, but
    the batch is refused before its delivery step, so planning uploads nothing."""
    images, videos = refs.get("image") or [], refs.get("video") or []
    if len(videos) != 1:
        raise ValueError("edit_sequence takes exactly one source video.")
    if any(value.strip().lower().startswith(("http://", "https://")) for value in [*videos, *images]):
        raise ValueError("edit_sequence takes local files, not URLs.")

    def copy(staged: list[Any]) -> None:
        path.write_bytes(staged[0].read())
        raise _SourceCopied

    try:
        prepare_media_batch([(videos[0], "video"), *((image, "image") for image in images)], managed=False,
                            task_id=task_id, check=copy)
    except _SourceCopied:
        return


def _clip_url(path: Path) -> str:
    """A segment as a ``data:`` URL: a host temp path is not readable by the resolver under a sandboxed backend."""
    return f"data:video/mp4;base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _render(provider: Any, segment: dict[str, Any], clip: Path, request: dict[str, Any]) -> Optional[str]:
    """Submit one segment and download it, recording the outcome on ``segment``. Returns the error, or None."""
    if is_interrupted():
        return "Edit interrupted before submission"
    segment["status"] = "submitted"
    try:
        result = provider.generate(reference_video_urls=[_clip_url(clip)], **request)
        segment.update({key: result[key] for key in ("request_id", "endpoint", "error_type") if result.get(key)})
        if not result.get("success"):
            segment["status"] = "failed"
            return str(result.get("error") or "the render failed")
        segment.update(status="rendered", url=result["video"])
        segment["video"] = str(save_url_video(result["video"], prefix=f"{OPERATION}_segment"))
        segment["status"] = "downloaded"
    except Exception as exc:  # health: allow BLE001 -- earlier segments are paid for; their receipts must survive any failure
        logger.warning("Sequence edit segment %d failed: %s", segment["index"], exc, exc_info=True)
        return str(exc) or type(exc).__name__
    return None


def run(provider: Any, family_id: str, prompt: str, refs: dict[str, list[str]], resolution: Optional[str],
        options: dict[str, Any], task_id: Optional[str]) -> dict[str, Any]:
    """Plan (``options["edit_sequence"] == 0``) or run a sequence edit. The caller has already checked the family and
    the other settings. Every result past planning carries ``render_count`` and ``segments``."""
    details: dict[str, Any] = {"operation": OPERATION}

    def fail(error: str, error_type: str) -> dict[str, Any]:
        return {**error_response(error=error, error_type=error_type, provider="fal", model=family_id, prompt=prompt), **details}

    approved = options.get("edit_sequence")
    if type(approved) is not int or approved < 0:
        return fail("edit_sequence must be 0 to plan, or the approved number of renders.", "invalid_model_options")
    with tempfile.TemporaryDirectory(prefix="hermes-edit-sequence-") as temp:
        work = Path(temp)
        source, clip_dir = work / "source", work / "clips"
        try:
            _copy_source(refs, source, task_id)
            bounds = timeline.plan(source)
            segments: list[dict[str, Any]] = [{"index": i, "start": start, "end": end,
                                               "render_seconds": min(30, max(4, end - start)), "status": "not_submitted"}
                                              for i, (start, end) in enumerate(pairwise(bounds), 1)]
            details.update(render_count=len(segments), segments=segments, duration_seconds=bounds[-1],
                           resolution=resolution or "720p")
            if approved == 0:
                return {"success": True, "video": None, "model": family_id, "prompt": prompt, "provider": "fal", **details,
                        "message": f"Plan only: nothing was submitted or billed. This edit needs {len(segments)} paid render(s), "
                                   f"billed for input and output video. After the user approves, repeat the call with "
                                   f"edit_sequence={len(segments)}."}
            if approved != len(segments):
                return fail(f"This edit needs {len(segments)} render(s), but {approved} were approved. Nothing was submitted. "
                            "Ask the user to approve the new count.", "approval_mismatch")
            clips = timeline.prepare(source, bounds, clip_dir)
            if len(clips) != len(segments):
                raise RuntimeError(f"Expected {len(segments)} segments, but {len(clips)} were cut.")
        except _LOCAL_ERRORS as exc:
            logger.warning("Sequence edit preparation failed: %s", exc)
            return fail(f"Could not prepare the clip; nothing was submitted: {exc}", "invalid_input_media")

        request = {"prompt": prompt, "model": family_id, "reference_image_urls": refs.get("image") or None,
                   "resolution": resolution, "audio": False, "task_id": task_id,
                   "model_options": {"task": "editing"}}
        for segment, clip in zip(segments, clips):
            if error := _render(provider, segment, clip, request):
                return fail(f"Segment {segment['index']} of {len(segments)} failed: {error}. Later segments were not submitted. "
                            "Submitted segments may have been billed; finished renders are listed in segments.", "sequence_incomplete")
        output = work / "final.mp4"
        try:
            timeline.finish(source, bounds, [Path(segment["video"]) for segment in segments], output)
            final = save_bytes_video(output.read_bytes(), prefix=OPERATION)
        except _LOCAL_ERRORS as exc:
            logger.warning("Sequence edit assembly failed: %s", exc, exc_info=True)
            return fail(f"All {len(segments)} renders finished, but joining them failed: {exc}. The renders are saved in segments; "
                        "join them locally instead of rendering again.", "sequence_assembly_failed")
    return success_response(video=str(final), model=family_id, prompt=prompt, modality="reference", provider="fal",
                            duration=round(bounds[-1]), extra=details)
