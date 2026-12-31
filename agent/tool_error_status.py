"""Status-suffix formatting for truncated tool-error log lines (#125238, #125248 review).

Terminal tool results serialize ``output`` first, so a real failure's stdout pushes
the ``exit_code`` / ``error`` fields past the ~200-char preview cut and the log line
can no longer be classified. These helpers rebuild that visibility — but ONLY when
the preview is actually a truncation of the full serialized result: a complete
preview must stay byte-identical to the pre-suffix log line so short JSON payloads
remain parseable JSON and verbose logging never duplicates fields.

Lives outside ``agent/tool_executor.py`` on purpose: that file sits against the
2000-line FILE_LINES ratchet (scripts/check health).
"""
import json
from typing import Any


_STATUS_PREVIEW_FIELDS = ("exit_code", "error")

# The whole point of the suffix is classification (#125238): ``exit_code`` must land intact,
# but ``error`` re-appended verbatim can dwarf the 200-char preview it annotates (a 200 KiB
# stderr dump produced a ~200 KB line — worse than base, which caps at 200). Cap it.
_ERROR_VALUE_MAX_CHARS = 200

# Every caller slices its preview at this many chars; the fallback below treats a
# preview at/over the cutoff as *possibly* truncated.
_PREVIEW_CUTOFF_CHARS = 200


def _error_status_suffix(result: Any) -> str:
    """Small status fields (``exit_code``, ``error``) extracted from a JSON-object
    tool result, for appending to the truncated error-preview log line.

    The preview keeps only the first ~200 chars of the serialized result; terminal
    results serialize ``output`` first, so any real failure output pushes the status
    fields past the cut and the log line can no longer be classified (#125238).
    Non-JSON-object results contribute nothing. ``exit_code`` is short by nature and
    is appended untruncated; the ``error`` value is bounded to
    ``_ERROR_VALUE_MAX_CHARS`` with an elision marker so the suffix cannot
    re-inflate the line the preview exists to bound.
    """
    if not isinstance(result, (str, dict)):
        return ""
    try:
        payload = json.loads(result) if isinstance(result, str) else result
    except ValueError:
        return ""
    if not isinstance(payload, dict):
        return ""
    fields = []
    for key in _STATUS_PREVIEW_FIELDS:
        if key not in payload:
            continue
        value = payload[key]
        if key == "error":
            value_repr = repr(value)
            if len(value_repr) > _ERROR_VALUE_MAX_CHARS:
                value_repr = value_repr[:_ERROR_VALUE_MAX_CHARS] + \
                    f"... (+{len(value_repr) - _ERROR_VALUE_MAX_CHARS} chars elided)"
                if value_repr[0] in "\"'":  # keep the repr's quote balanced after slicing
                    value_repr += value_repr[0]
        else:
            value_repr = repr(value)
        fields.append(f"{key}={value_repr}")
    return (" " + " ".join(fields)) if fields else ""


def error_status_suffix(result: Any, preview: Any, full_text: Any = None) -> str:
    """``_error_status_suffix`` gated on preview truncation (#125248 review).

    Returns the bounded status suffix ONLY when ``preview`` is a truncation of
    ``full_text`` — the condition under which the preview cut hid the JSON status
    fields. A complete preview returns ``""`` so the logged line stays byte-identical
    to the pre-suffix behaviour: short JSON payloads remain valid JSON and verbose
    logging never duplicates fields.

    ``full_text`` is the untruncated text the preview was sliced from. Every current
    caller can establish it exactly:
    - sequential commit: the raw str result (``preview = result[:200]`` when not
      verbose; the full result itself when verbose, which is never "truncated");
    - multimodal commit: ``_multimodal_text_summary(result)``;
    - concurrent worker INFO line: ``str(result)``.

    Truncation is ``preview == full_text[:len(preview)]`` with room left over; a
    preview that is not a prefix of ``full_text`` (or a non-str preview, e.g. a
    verbose-mode dict logged whole) is never treated as truncated.

    When a caller cannot establish ``full_text`` at all (``full_text=None``), the
    fallback decides: append only when the preview sits at/over the 200-char cutoff
    AND none of the status key names appear in it — a preview already showing
    ``exit_code``/``error`` needs no suffix, and anything shorter than the cutoff
    cannot be a truncation. The fallback exists for future callers; the call sites
    above all pass the exact full text.

    ``result`` is the raw tool result (JSON-object string or dict); shapes without
    status fields still contribute nothing (see ``_error_status_suffix``).
    """
    if not isinstance(preview, str):
        return ""
    if full_text is None:
        truncated = len(preview) >= _PREVIEW_CUTOFF_CHARS and all(
            name not in preview for name in _STATUS_PREVIEW_FIELDS
        )
    else:
        truncated = (
            isinstance(full_text, str)
            and len(full_text) > len(preview)
            and full_text.startswith(preview)
        )
    if not truncated:
        return ""
    return _error_status_suffix(result)
