"""protected-results plugin: screen every tool result on the device before it joins the conversation.

``transform_tool_result`` runs after the tool and before the result is appended to the model's
context, so only new results are screened; earlier turns are never rewritten. Rules live in
``plugins.entries.protected-results.settings`` (``names``, ``restricted_fields``, ``mask_emails``,
``hold_images``) and are deterministic: no local model, no network. Log lines carry the tool name,
the decision and rule labels only, never the matched values. ``hermes protected-results preview
<file>`` shows a decision and the exact text that would be released, locally.
"""

from __future__ import annotations

import logging
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

from .screen import AliasBook, Decision, Rules, screen

logger = logging.getLogger(__name__)

_MAX_SESSIONS = 256
_books: OrderedDict[str, AliasBook] = OrderedDict()
_books_lock = threading.Lock()
_ctx: Any = None


def _rules() -> Rules:
    get = _ctx.get_config if _ctx is not None else (lambda _key, default=None: default)
    return Rules.from_settings(get)


def _book(session_id: str) -> AliasBook:
    with _books_lock:  # parallel tool batches screen concurrently
        book = _books.pop(session_id, None) or AliasBook()
        _books[session_id] = book
        while len(_books) > _MAX_SESSIONS:
            _books.popitem(last=False)
        return book


def _on_transform_tool_result(tool_name: str = "", result: Any = None, session_id: str = "", **_: Any) -> Optional[str]:
    screening = screen(result, _rules(), _book(session_id or ""))
    if screening.decision is not Decision.RELEASE:
        logger.info("protected-results: %s -> %s (%s)", tool_name, screening.decision.value, ", ".join(screening.reasons))
    return screening.text


def _setup_cli(parser: Any) -> None:
    sub = parser.add_subparsers(dest="protected_results_action")
    preview = sub.add_parser("preview", help="Show the release decision for a local file without sending it anywhere")
    preview.add_argument("path")


def _cli(args: Any) -> int:
    if getattr(args, "protected_results_action", None) != "preview":
        print("usage: hermes protected-results preview <file>", file=sys.stderr)
        return 2
    try:
        raw: Any = Path(args.path).read_bytes()
    except OSError as exc:
        print(f"cannot read {args.path}: {exc.strerror}", file=sys.stderr)
        return 1
    screening = screen(raw, _rules(), AliasBook())
    released = screening.text if screening.text is not None else raw.decode("utf-8")
    print(f"decision: {screening.decision.value}")
    print(f"reasons:  {', '.join(screening.reasons) or 'none'}")
    print("released to the model:")
    print(released)
    return 0


def register(ctx) -> None:
    global _ctx
    _ctx = ctx
    ctx.register_hook("transform_tool_result", _on_transform_tool_result)
    ctx.register_cli_command("protected-results", "Preview on-device screening of tool results", _setup_cli, _cli)
