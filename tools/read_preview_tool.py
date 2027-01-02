#!/usr/bin/env python3
"""Read the in-app browser / preview pane in the Hermes desktop GUI.

The preview's content lives in the renderer (a sandboxed ``<webview>``), so this
round-trips through the gateway's blocking-prompt bridge like ``read_terminal``
(``preview.read.request`` -> ``preview.read.respond``). Registered as action=read of
`desktop_preview`; the agent dispatches here with the injected callback.
"""

import json
from typing import Callable, Optional

from tools.read_terminal_tool import read_pane
from tools.browser_vault_preview import redact_preview_result


def _only_page_text(raw: str) -> str:
    """Drop what the user sees or selected unless it is part of the redacted page text beside it: a part of a
    vault password is not masked by itself, since redaction looks for the whole value."""
    answer = json.loads(raw)
    if isinstance(answer, dict):
        for field in ("visible_text", "selected_text"):
            if field in answer and str(answer[field]).removesuffix("…") not in str(answer.get("text") or ""):
                del answer[field]
    return json.dumps(answer, ensure_ascii=False)


def read_preview_tool(
    start: Optional[int] = None, count: Optional[int] = None, callback: Optional[Callable] = None
) -> str:
    """Return the active preview tab's contents (+ metadata) as a JSON string."""
    return _only_page_text(redact_preview_result(read_pane(callback, (("start", start, 0), ("count", count, 1)), (
        "read_preview is only available in the Hermes desktop app.",
        "start and count must be integers.",
        "Failed to read the preview pane: ",
        "No preview tab answered: no page is loaded (open one with desktop_preview, action=open), "
        "or the bridge timed out. If the pane IS open, the desktop app may be older "
        "than this backend — update it and retry."))))
