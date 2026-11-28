"""llama.cpp context-window and vision probes (sibling of ``model_metadata``)."""

from __future__ import annotations

from itertools import pairwise
from typing import Optional
from urllib.parse import quote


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
        status = entry.get("status")
        raw_args = status.get("args") if isinstance(status, dict) else None
        args = [str(a) for a in raw_args] if isinstance(raw_args, list) else []
        for flag, value in pairwise(args):
            if flag in ("--ctx-size", "-c") and value.isdigit() and int(value) > 0:
                return int(value)
    return None


def _vision_from_models(client, server_url: str, model: str) -> Optional[bool]:
    """Read the router's model-scoped metadata without loading a worker."""
    resp = client.get(f"{server_url}/v1/models")
    if resp.status_code != 200:
        return None
    entries = _json_object(resp).get("data")
    if not isinstance(entries, list):
        return None
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("owned_by") != "llamacpp":
            continue
        aliases = entry.get("aliases")
        if entry.get("id") != model and not (isinstance(aliases, list) and model in aliases):
            continue
        architecture = entry.get("architecture")
        inputs = architecture.get("input_modalities") if isinstance(architecture, dict) else None
        if not (isinstance(inputs, list) and inputs and all(isinstance(value, str) for value in inputs)):
            return None
        if "image" in inputs:
            return True
        # Offline metadata may default to ["text"] if model files are unavailable.
        # Only a loaded model's negative verdict is authoritative.
        status = entry.get("status")
        return False if isinstance(status, dict) and status.get("value") == "loaded" else None
    return None


def _vision_from_props(client, server_url: str, model: str) -> Optional[bool]:
    """Older servers may only expose modalities through /props."""
    for path in ("/props", "/v1/props"):
        resp = client.get(
            f"{server_url}{path}",
            params={"model": model, "autoload": "false"},
        )
        if resp.status_code != 200:
            continue
        modalities = _json_object(resp).get("modalities")
        if isinstance(modalities, dict):
            vision = modalities.get("vision")
            if isinstance(vision, bool):
                return vision
        if isinstance(modalities, list) and modalities and all(isinstance(value, str) for value in modalities):
            return "vision" in modalities
    return None


def query_llamacpp_supports_vision(
    model: str, base_url: str, api_key: str = ""
) -> Optional[bool]:
    """Resolve vision per model; unknown metadata never implies text-only.

    Router catalogs describe unloaded models too. Fall back to scoped runtime
    properties without waking a worker. Use the existing short positive-only
    memo, scoped to model, endpoint and credential, for repeated screenshots.
    """
    from agent.model_metadata import (
        _endpoint_memo_key,
        _memo_local_probe,
        _server_root,
        is_local_endpoint,
    )

    if not model or not is_local_endpoint(base_url):
        return None
    server_url = _server_root(base_url.strip())
    key = ("llamacpp_vision", model, *_endpoint_memo_key(server_url, api_key))
    return _memo_local_probe(key, lambda: _query_vision(model, server_url, api_key))


def _query_vision(model: str, server_url: str, api_key: str) -> Optional[bool]:
    import httpx

    from agent import model_metadata_http
    from agent.model_metadata import (
        _auth_headers,
        _endpoint_blackholed,
        _note_if_connect_timeout,
        detect_local_server_type,
    )

    if _endpoint_blackholed(server_url):
        return None
    try:
        with httpx.Client(
            timeout=2.0, headers=_auth_headers(api_key),
            verify=model_metadata_http.resolve_verify(server_url),
        ) as client:
            verdict = _vision_from_models(client, server_url, model)
            if verdict is not None:
                return verdict
            if detect_local_server_type(server_url, api_key=api_key) == "llamacpp":
                return _vision_from_props(client, server_url, model)
    except (httpx.HTTPError, OSError) as exc:
        _note_if_connect_timeout(exc, server_url)
    return None
