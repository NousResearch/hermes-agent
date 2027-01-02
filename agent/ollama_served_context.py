"""Say so when a local Ollama server loaded a model with a smaller context window than Hermes asked for.

Ollama's OpenAI-compatible ``/v1`` route drops the ``num_ctx`` Hermes sends, so the model loads at the
server's own default and longer prompts are cut without an error (#43900, #132607). ``/api/ps`` reports the
window really allocated. Checked once per model and endpoint, on its own thread, from the reply's first chunk
(the model is loaded by then) and shown once that reply is complete: nothing waits for it, and nothing but the
warning changes.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional

from agent.memory_provider import spawn_context_thread

logger = logging.getLogger(__name__)
_LOCK = threading.Lock()

_WARNING = (
    "⚠️ Ollama loaded {model} with a {served:,}-token context window, but Hermes asked for {wanted:,}. Ollama's /v1 "
    "route ignores that request, so it silently cuts longer prompts, which can include your instructions. To fix it, "
    "start Ollama with OLLAMA_CONTEXT_LENGTH={wanted}, or put `PARAMETER num_ctx {wanted}` in a Modelfile."
)
_SMALLER_WINDOW = " To keep the smaller window, set model.context_length: {served} in config.yaml, and lower model.ollama_num_ctx if you set it."


def query_ollama_served_context(model: str, base_url: str, api_key: Any = "") -> Optional[int]:
    """``context_length`` of ``model`` from Ollama ``/api/ps``; None when not loaded, not Ollama, or unreachable."""
    import httpx

    from agent import model_metadata_http
    from agent.model_metadata import _auth_headers, _server_root, _strip_provider_prefix

    bare = _strip_provider_prefix(model)
    server_url = _server_root(base_url)
    try:
        with httpx.Client(timeout=3.0, headers=_auth_headers(api_key, base_url), verify=model_metadata_http.resolve_verify(server_url)) as client:
            resp = model_metadata_http.LocalhostProbe(client).get(f"{server_url}/api/ps")
            if resp.status_code != 200:
                return None
            models = resp.json().get("models") or []
    except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError, AttributeError) as exc:
        logger.debug("Ollama /api/ps probe failed: %s", exc)
        return None
    # Ollama canonicalises an untagged name to ``:latest``; the row carries both ``name`` and ``model``.
    accepted = {bare, f"{bare}:latest"}
    for row in models:
        if not isinstance(row, dict):
            continue
        if accepted & {row.get("name"), row.get("model")}:
            ctx = row.get("context_length")
            return ctx if isinstance(ctx, int) and ctx > 0 else None
    return None


class _Check:
    text = ""  # the warning, until it is shown
    replied = False


def check_served_context(agent: Any, *, replied: bool = False) -> None:
    """Start the check for the agent's current model unless it already ran for it. ``replied``: its reply is
    complete, so a warning may be shown now."""
    wanted, base_url = getattr(agent, "_ollama_num_ctx", None), getattr(agent, "base_url", None) or ""
    if not wanted:
        return
    from agent.model_metadata import is_local_endpoint

    checks = vars(agent).setdefault("_ollama_served_window_checks", {})
    key = (agent.model, base_url)
    check = checks.get(key)
    if check is None:
        check = checks[key] = _Check()
        if is_local_endpoint(base_url):
            api_key = agent.api_key if isinstance(getattr(agent, "api_key", None), str) else ""
            spawn_context_thread(_warn_if_smaller, args=(agent, check, *key, api_key, wanted), name="ollama-served-context").start()
    if replied:
        _show(agent, check, replied=True)


def _show(agent: Any, check: _Check, *, text: str = "", replied: bool = False) -> None:
    """Whichever comes last, the finding or the complete reply, shows the warning: never inside a streamed answer."""
    with _LOCK:
        check.text, check.replied = check.text or text, check.replied or replied
        if not (check.text and check.replied):
            return
        text, check.text = check.text, ""
    # The one warning channel every surface draws: Desktop ignores a plain warn status.
    agent._emit_startup_warning(text)


def _warn_if_smaller(agent: Any, check: _Check, model: str, base_url: str, api_key: str, wanted: int) -> None:
    from agent.model_metadata import MINIMUM_CONTEXT_LENGTH, query_ollama_num_ctx

    served = query_ollama_served_context(model, base_url, api_key)
    # ``wanted`` was detected for the session's first model; one picked later may simply be smaller.
    wanted = min(wanted, query_ollama_num_ctx(model, base_url, api_key=api_key) or wanted)
    if served is None or served >= wanted:
        return
    logger.warning("Ollama loaded %s with a %d-token window; Hermes asked for %d", model, served, wanted)
    text = _WARNING + (_SMALLER_WINDOW if served >= MINIMUM_CONTEXT_LENGTH else "")
    _show(agent, check, text=text.format(model=model, served=served, wanted=wanted))
