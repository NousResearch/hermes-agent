"""Ask Ollama to drop localdive models immediately after a task.

Ollama keeps a model resident for its keep-alive window (about 30 minutes by
default). ``keep_alive: 0`` unloads it now so VRAM returns to the rest of the
machine.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Callable, Iterable
from urllib.parse import urlparse

Post = Callable[[str, dict, float], None]


class OllamaUnloadError(RuntimeError):
    """The unload request could not be delivered. Callers treat this as non-fatal."""


def _default_post(url: str, payload: dict, timeout_s: float) -> None:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise OllamaUnloadError(str(exc)) from exc


def unload_ollama_models(
    base_url: str,
    models: Iterable[str],
    *,
    post: Post | None = None,
    timeout_s: float = 10.0,
) -> list[str]:
    """POST ``keep_alive: 0`` for each model. Returns the names that were requested."""
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise OllamaUnloadError(f"ollama_base_url must be an http(s) URL, got {base_url!r}")
    root = base_url.rstrip("/")
    sender = post or _default_post
    unloaded: list[str] = []
    for model in models:
        name = str(model or "").strip()
        if not name:
            continue
        sender(f"{root}/api/generate", {"model": name, "prompt": "", "keep_alive": 0, "stream": False}, timeout_s)
        unloaded.append(name)
    return unloaded
