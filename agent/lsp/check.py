"""The file tools' entry into LSP: :func:`check_edit` after a write, :func:`resolve_server` to decide
whether a language server will check a path (else the shell linter runs), :func:`handles_extension`
to decide whether pre-write content is worth capturing.  LSP never breaks a write: every failure here
degrades to "no LSP for this write".
"""
from __future__ import annotations

import concurrent.futures
import logging
import os
from typing import Optional

import agent.lsp
from agent.lsp import deferred
from agent.lsp.edit_check import inline_wait
from agent.lsp.manager import ResolveResult
from agent.lsp.servers import SERVERS

logger = logging.getLogger("agent.lsp.check")


def _service():
    """The active profile's service; None when LSP is off or the service cannot be reached."""
    try:
        return agent.lsp.get_service()
    except Exception:
        logger.debug("LSP service lookup failed", exc_info=True)
        return None


def _resolve(svc, path: str) -> ResolveResult:
    try:
        return svc.resolve_server(path)
    except Exception:
        logger.debug("LSP resolve failed for %s", path, exc_info=True)
        return ResolveResult(reason="error")


def resolve_server(path: str) -> ResolveResult:
    """:meth:`LSPService.resolve_server` on the active profile's service."""
    svc = _service()
    return _resolve(svc, path) if svc is not None else ResolveResult(reason="disabled")


def handles_extension(ext: str, *, local: bool = True) -> bool:
    """True iff a server (config-declared ones included, when ``local`` and the service runs) claims
    ``ext``; the built-in registry answers when the service cannot."""
    if not ext:
        return False
    svc = _service() if local else None
    if svc is not None:
        try:
            return svc.handles_extension(ext)
        except Exception:
            logger.debug("LSP extension lookup failed for %s", ext, exc_info=True)
    return any(ext.lower() in srv.extensions for srv in SERVERS)


def check_edit(path: str, *, pre_content: Optional[str] = None, post_content: Optional[str] = None,
               started: Optional[float] = None, resolved: Optional[ResolveResult] = None) -> str:
    """Formatted LSP diagnostics this edit introduced, or "" when no server checks the file, it is clean,
    or the verdict is not ready yet.  The check (``agent.lsp.edit_check``) diagnoses ``post_content``
    (the bytes this write produced) against ``pre_content`` (None = new file): those snapshots, not a
    later read of the file, which another session may already have rewritten.  The write waits only
    until ``inline_wait(started)`` (``started`` = ``time.monotonic()`` at write entry); a slower verdict
    reaches the same session with a later tool result (``agent.lsp.deferred``).  ``resolved`` = the
    answer the caller already has for this write (None: ask now)."""
    svc = _service()
    if svc is None:
        return ""
    resolved = resolved or _resolve(svc, path)
    if not resolved.runnable:
        return ""
    try:
        abs_path = os.path.abspath(path)
        owner = deferred.current_owner()
        # This session's undelivered verdict for the file: the new check takes it over (diffs against
        # its baseline) and hands it back in ``result.carry`` only if it gets no verdict.
        older = deferred.take(owner, abs_path)
    except Exception:
        logger.debug("LSP edit check could not be prepared for %s", path, exc_info=True)
        return ""
    carry = (older,) if older is not None else ()
    try:
        future = svc.start_edit_check(path, pre_text=pre_content, post_text=post_content, owner=owner,
                                      carry=carry, resolved=resolved)
    except Exception:
        logger.debug("LSP edit check could not start for %s", path, exc_info=True)
        future = None
    if future is None:
        deferred.restore(owner, abs_path, carry)
        return ""
    try:
        result = future.result(timeout=inline_wait(started))
    except concurrent.futures.TimeoutError:
        if owner:
            token = deferred.track_pending(owner)
            future.add_done_callback(lambda f: _post_deferred(owner, abs_path, f, carry, token))
        return ""
    except Exception:
        logger.debug("LSP edit check failed for %s", path, exc_info=True)
        deferred.restore(owner, abs_path, carry)
        return ""
    if result.superseded:
        return ""
    if result.diagnostics is None:
        deferred.restore(owner, abs_path, result.carry)
        return ""
    return _format_lsp_block(path, result.diagnostics, "LSP diagnostics introduced by this edit:\n")


def _format_lsp_block(path: str, diagnostics, header: str) -> str:
    if not diagnostics:
        return ""
    try:
        from agent.lsp.reporter import report_for_file, truncate
        block = report_for_file(path, diagnostics)
        return truncate(header + block) if block else ""
    except Exception:
        logger.debug("formatting LSP diagnostics for %s failed", path, exc_info=True)
        return ""


def _post_deferred(owner: str, abs_path: str, future, carry, token) -> None:
    """Done-callback (LSP loop thread): queue a late verdict for the session that made the edit, then
    release a turn end waiting on it (``agent.lsp.deferred.settle_for_agent``)."""
    try:
        _queue_late_verdict(owner, abs_path, future, carry)
    finally:
        deferred.settled(owner, token)


def _queue_late_verdict(owner: str, abs_path: str, future, carry) -> None:
    """A superseded check posts nothing: the newer check owns its verdict AND the notes it carried.
    No verdict hands back only what the check still holds (``result.carry``), never the caller's copy."""
    try:
        result = None if future.cancelled() else future.result()
    except Exception:
        logger.debug("deferred LSP edit check failed for %s", abs_path, exc_info=True)
        deferred.restore(owner, abs_path, carry)
        return
    if result is None:
        deferred.restore(owner, abs_path, carry)
        return
    if result.superseded:
        return
    if result.diagnostics is None:
        deferred.restore(owner, abs_path, result.carry)
        return
    text = _format_lsp_block(abs_path, result.diagnostics, (
        f"LSP diagnostics introduced by your earlier edit of {abs_path} "
        "(the language server answered after that tool result returned):\n"))
    if text:
        deferred.post(owner, abs_path, text, result.baseline_text)


__all__ = ["check_edit", "handles_extension", "resolve_server"]
