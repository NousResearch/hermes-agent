"""llama.cpp context-window probes (sibling of ``model_metadata``)."""

from __future__ import annotations

from itertools import pairwise
from typing import Any, Optional
from urllib.parse import quote

from agent import model_metadata_http


def _json_object(resp) -> dict:
    """The response body when it is a JSON object, else an empty dict."""
    try:
        body = resp.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def llamacpp_context(client, server_url: str, model: str) -> Optional[int]:
    """llama.cpp's RUNTIME n_ctx: /props for a loaded model, else the ``--ctx-size`` the router will
    launch it with (its /models entry), so a lazily-loaded model doesn't fall to a family catch-all.
    The /props read passes autoload=false: the router loads any model a request names, and a context
    probe must not undo an Eject or an idle unload."""
    import httpx

    from agent.model_metadata import _positive_int

    for props_path in (f"/props?model={quote(model)}&autoload=false", "/props"):
        try:
            resp = client.get(f"{server_url}{props_path}")
        except httpx.HTTPError:
            return None
        if resp.status_code != 200:
            continue
        settings = _json_object(resp).get("default_generation_settings")
        n_ctx = _positive_int(settings.get("n_ctx")) if isinstance(settings, dict) else None
        if n_ctx is not None:
            return n_ctx
    return router_launch_ctx(client, server_url, model)


def router_launch_ctx(client, server_url: str, model: str) -> Optional[int]:
    """``--ctx-size`` from the router's launch args for *model* (GET /models), or None."""
    import httpx

    from agent.model_metadata import _model_id_matches

    try:
        resp = client.get(f"{server_url}/models")
    except httpx.HTTPError:
        return None
    if resp.status_code != 200:
        return None
    entries = _json_object(resp).get("data")
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or not _model_id_matches(str(entry.get("id", "")), model):
            continue
        return _router_entry_ctx(entry)
    return None


def _router_entry_ctx(entry: dict[str, Any]) -> Optional[int]:
    status = entry.get("status")
    raw_args = status.get("args") if isinstance(status, dict) else None
    args = [str(a) for a in raw_args] if isinstance(raw_args, list) else []
    for flag, value in pairwise(args):
        if flag in ("--ctx-size", "-c") and value.isdigit() and int(value) > 0:
            return int(value)
    return None


def apply_llamacpp_props(
    cache: dict[str, dict[str, Any]], request_candidate: str, headers: dict[str, str], verify,
) -> None:
    """Prefer loaded /props context, then router launch args, over the training maximum.

    Unloaded children are read through /models only: metadata discovery must never load a model.
    """
    base = request_candidate.rstrip("/").replace("/v1", "")

    def props(params=None):
        resp = model_metadata_http.get(base + "/v1/props", params=params, headers=headers, timeout=5, verify=verify)
        if resp.is_error:
            resp = model_metadata_http.get(base + "/props", params=params, headers=headers, timeout=5, verify=verify)
        return resp

    def n_ctx(payload: dict[str, Any]) -> Any:
        return (payload.get("default_generation_settings") or {}).get("n_ctx")

    response = props()
    if not response.is_error:
        payload = response.json()
        context, alias = n_ctx(payload), payload.get("model_alias", "")
        if context and alias and alias in cache:
            cache[alias]["context_length"] = context
            return
    native = model_metadata_http.get(base + "/models", headers=headers, timeout=5, verify=verify)
    if native.is_error:
        return
    for child in (native.json() or {}).get("data", [])[:16]:
        child_id = child.get("id") if isinstance(child, dict) else None
        if not child_id or child_id not in cache:
            continue
        context = None
        if (child.get("status") or {}).get("value") in ("loaded", "ready"):
            response = props({"model": child_id, "autoload": "false"})
            context = n_ctx(response.json()) if not response.is_error else None
        context = context or _router_entry_ctx(child)
        if context:
            cache[child_id]["context_length"] = context
