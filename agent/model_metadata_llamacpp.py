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


def _ctx_size_from_args(args: list[str]) -> Optional[int]:
    """The ``--ctx-size`` (or ``-c``) value in a llama.cpp launch-args list, or None."""
    for flag, value in pairwise(args):
        if flag in ("--ctx-size", "-c") and value.isdigit() and int(value) > 0:
            return int(value)
    return None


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
        if not isinstance(raw_args, list):
            continue
        ctx = _ctx_size_from_args([str(a) for a in raw_args])
        if ctx is not None:
            return ctx
    return None


def _llamacpp_launch_ctx(model: dict[str, Any]) -> Optional[int]:
    """Allocated ``--ctx-size`` from a llama.cpp ``/models`` ``status.args`` list.

    The same object lists the GGUF training max as ``context_length`` (262144 for
    Qwen3.8). The router slot is the preset's ``--ctx-size`` (often 65536). Using
    the training max as the compression window fills that slot; the model then
    repetition-loops in the thinking channel (a wall of ``/``) until decode fails.
    """
    status = model.get("status") if isinstance(model, dict) else None
    raw = status.get("args") if isinstance(status, dict) else None
    if not isinstance(raw, list):
        return None
    return _ctx_size_from_args([str(item) for item in raw])


def _listed_model_context_length(model: dict[str, Any]) -> Optional[int]:
    """Runtime allocation when the server published one, else the listed window."""
    from agent.model_metadata import _CONTEXT_LENGTH_KEYS, _extract_first_int

    launch = _llamacpp_launch_ctx(model)
    if launch is not None:
        return launch
    return _extract_first_int(model, _CONTEXT_LENGTH_KEYS)


def _apply_llamacpp_props(cache: dict[str, dict[str, Any]], request_candidate: str, headers: dict[str, str], verify) -> None:
    """Overwrite ``context_length`` with llama.cpp's allocated ``n_ctx``.

    A single-model server's bare ``/props`` carries that ``n_ctx``. A router (b12969)
    answers the same URL with HTTP 200, ``role=router`` and ``n_ctx=0`` instead of
    400, so that body must not short-circuit the per-model read. Loaded children
    are read via ``/props?model=&autoload=false``; every child also falls back to
    the ``--ctx-size`` in its launch args, which is the slot the preset allocates
    even before the model is loaded. The GGUF training max listed as
    ``context_length`` is never the compression window.
    """
    base = request_candidate.rstrip("/").replace("/v1", "")
    def _props(params=None):
        resp = model_metadata_http.get(base + "/v1/props", params=params, headers=headers, timeout=5, verify=verify)
        if resp.is_error:
            resp = model_metadata_http.get(base + "/props", params=params, headers=headers, timeout=5, verify=verify)
        return resp
    def _n_ctx(props: dict[str, Any]) -> Any:
        return (props.get("default_generation_settings") or {}).get("n_ctx")
    props_resp = _props()
    if not props_resp.is_error:
        props = _json_object(props_resp)
        n_ctx, model_alias = _n_ctx(props), props.get("model_alias", "")
        # Router discovery is not a loaded model's allocation.
        router = props.get("role") == "router" or not n_ctx
        if n_ctx and model_alias and model_alias in cache and not router:
            cache[model_alias]["context_length"] = n_ctx
            return
        if not router:
            return
    native = model_metadata_http.get(base + "/models", headers=headers, timeout=5, verify=verify)
    if native.is_error:
        return
    for child in (_json_object(native).get("data") or [])[:16]:
        if not isinstance(child, dict):
            continue
        child_id = child.get("id")
        if not child_id or child_id not in cache:
            continue
        loaded = (child.get("status") or {}).get("value") in ("loaded", "ready")
        child_ctx = None
        if loaded:
            pr = _props({"model": child_id, "autoload": "false"})
            child_ctx = _n_ctx(_json_object(pr)) if not pr.is_error else None
        runtime = child_ctx or _llamacpp_launch_ctx(child)
        if runtime:
            cache[child_id]["context_length"] = runtime
