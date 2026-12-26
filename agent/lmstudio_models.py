"""Reading LM Studio's native ``/api/v1/models`` listing: is this payload one, and what is loaded."""

from __future__ import annotations

from typing import Any, Optional


def is_lmstudio_models_payload(response: Any) -> bool:
    """Return True only when an ``/api/v1/models`` 200 is genuinely LM Studio.

    A 200 on this path is not by itself evidence of LM Studio: any
    OpenAI-compatible local server is free to serve it, and several do (a
    loopback proxy that exposes ``/api/v1/models`` so a harness can validate
    model names, for one). Those return the standard OpenAI listing envelope,
    ``{"object": "list", "data": [{"id": ..., "object": "model"}]}``.

    LM Studio's native listing is structurally different: it keys entries under
    ``models``, does not stamp ``object="list"``, and each entry carries fields
    the OpenAI envelope never has (``loaded_instances``, ``max_context_length``,
    ``arch``, ``publisher``, a publisher-qualified ``key``, or a ``type`` such as
    "llm" paired with a ``state``). Discriminating on that shape — rather than on
    a bare 200 — is what keeps a generic OpenAI server out of the LM Studio
    branch.

    Fails closed: any parse error or unrecognised shape returns False, so the
    caller simply continues its detection waterfall and ends up on the
    OpenAI-compatible path, which is the correct handling for such a server.
    """
    # Any ONE of these is decisive — the OpenAI listing envelope has none of them.
    strong_markers = (
        "loaded_instances",
        "max_context_length",
        "arch",
        "publisher",
        "key",  # publisher-qualified id, e.g. "qwen/qwen3-4b"
    )
    try:
        data = response.json()
    except ValueError:  # not JSON
        return False
    if not isinstance(data, dict):
        return False
    # An explicit OpenAI list envelope is a decisive NEGATIVE signal: LM Studio's
    # native payload does not stamp object="list". This rejects every standard
    # OpenAI-compatible server up front, whatever its entries happen to carry.
    if data.get("object") == "list":
        return False
    # LM Studio keys entries under `models`, and both LM Studio consumers in
    # this module read only `payload["models"]`. A `data`-keyed payload would
    # classify as LM Studio and then yield no metadata at all, which is the
    # bug this predicate exists to prevent, so the native key is required.
    entries = data.get("models")
    if not isinstance(entries, list):
        return False
    if not entries:
        # An idle LM Studio (running, no model loaded) returns an empty list.
        return True
    first = entries[0]
    if not isinstance(first, dict):
        return False
    if any(marker in first for marker in strong_markers):
        return True
    # `type` and `state` are individually too generic to be evidence, so they
    # only count together.
    return "type" in first and "state" in first


def lmstudio_loaded_context(model: dict[str, Any]) -> Optional[int]:
    """Context of the first loaded LM Studio instance (the runtime value), else None."""
    for inst in model.get("loaded_instances", []) or []:
        cfg = inst.get("config", {}) if isinstance(inst, dict) else None
        ctx = cfg.get("context_length") if isinstance(cfg, dict) else None
        if isinstance(ctx, int) and ctx > 0:
            return ctx
    return None
