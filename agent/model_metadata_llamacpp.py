"""llama.cpp context-window probes (sibling of ``model_metadata``)."""

from __future__ import annotations

import contextlib
from itertools import pairwise
from typing import Any, Optional
from urllib.parse import quote

from agent import model_metadata_http


def _json_object(resp) -> dict:
    """The response body when it is a JSON object, else an empty dict."""
    if getattr(resp, "is_error", False):  # the transport leaves a rejection's body unread
        return {}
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


def launch_ctx_from_args(raw_args, trained: Optional[int] = None) -> Optional[int]:
    """``--ctx-size`` from a router child's launch args (a /models ``status.args`` list), capped by the model's
    *trained* window because llama-server caps each slot there, or None."""
    args = [part for a in raw_args for part in str(a).split("=", 1)] if isinstance(raw_args, list) else []  # --ctx-size=N
    cap = trained if type(trained) is int and trained > 0 else None  # a router's "unknown" (-1, true) is no cap
    for flag, value in pairwise(args):
        if flag in ("--ctx-size", "-c") and value.isdigit() and int(value) > 0:
            return min(int(value), cap) if cap else int(value)
    return None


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
        ctx = launch_ctx_from_args(status.get("args") if isinstance(status, dict) else None, entry.get("context_length"))
        if ctx:
            return ctx
    return None


def _apply_llamacpp_props(cache: dict[str, dict[str, Any]], request_candidate: str, headers: dict[str, str], verify) -> None:
    """Overwrite ``context_length`` (a router lists each model's trained window) with llama.cpp's allocated
    ``n_ctx`` from /props (``/v1/props``, then ``/props`` for older builds). A reply without a window is a
    router answering for itself (n_ctx 0; older builds 400), so each child is read instead: a LOADED one via
    ``/props?model=`` (never autoloading it), an unloaded one from its ``--ctx-size``."""
    import httpx

    from agent.deadline import DeadlineExpired

    base = request_candidate.rstrip("/").removesuffix("/v1")
    def _props(params=None):
        resp = model_metadata_http.get(base + "/v1/props", params=params, headers=headers, timeout=5, verify=verify)
        if resp.is_error or "default_generation_settings" not in _json_object(resp):  # a proxy's 200 is not /props
            resp = model_metadata_http.get(base + "/props", params=params, headers=headers, timeout=5, verify=verify)
        return resp
    def _n_ctx(props: dict) -> Optional[int]:
        settings = props.get("default_generation_settings")
        n_ctx = settings.get("n_ctx") if isinstance(settings, dict) else None
        return n_ctx if type(n_ctx) is int and n_ctx > 0 else None
    props = _json_object(_props())
    n_ctx, model_alias = _n_ctx(props), props.get("model_alias")
    if n_ctx:
        if isinstance(model_alias, str) and model_alias in cache:
            cache[model_alias]["context_length"] = n_ctx
        return
    children = _json_object(model_metadata_http.get(base + "/models", headers=headers, timeout=5, verify=verify)).get("data")
    probes = 0  # only the /props reads cost a request; launch args come with /models
    for child in children if isinstance(children, list) else []:
        child_id = child.get("id") if isinstance(child, dict) else None
        if not isinstance(child_id, str) or child_id not in cache:
            continue
        status = child.get("status") if isinstance(child.get("status"), dict) else {}
        child_ctx = None
        if status.get("value") in ("loaded", "ready") and probes < 16:
            probes += 1
            with contextlib.suppress(httpx.HTTPError, DeadlineExpired):  # it may have unloaded or hung since /models
                child_ctx = _n_ctx(_json_object(_props({"model": child_id, "autoload": "false"})))
        child_ctx = child_ctx or launch_ctx_from_args(status.get("args"), cache[child_id].get("context_length"))
        if child_ctx:
            cache[child_id]["context_length"] = child_ctx


def _openai_models_list_context(client, server_url: str, model: str) -> Optional[int]:
    """/v1/models list: match by id, else the sole model on single-model servers (llama.cpp reports a GGUF path as id)."""
    from agent.model_metadata import _context_length_from_model_payload, _model_id_matches, _positive_int

    resp = client.get(f"{server_url}/v1/models")
    if resp.status_code != 200:
        return None
    models_list = resp.json().get("data", [])
    matched = next((m for m in models_list if isinstance(m, dict) and _model_id_matches(m.get("id", ""), model)), None)
    if matched is None and len(models_list) == 1:
        matched = models_list[0]
    if matched is None:
        return None
    # Runtime n_ctx (llama.cpp nests it under meta) beats n_ctx_train, which can exceed what the server allocates.
    sources = [s for s in (matched, matched.get("meta") or {}) if isinstance(s, dict)]
    for reader in (lambda src: _positive_int(src.get("n_ctx")), _context_length_from_model_payload):
        for source in sources:
            ctx = reader(source)
            if ctx is not None:
                return ctx
    return None


def _props_reported_n_ctx(payload: Any) -> Optional[int]:
    """The runtime ``n_ctx`` from a llama.cpp ``/props`` payload: ``default_generation_settings.n_ctx`` is the
    context the server actually allocated, authoritative over ``n_ctx_train`` and over /v1/models metadata."""
    from agent.model_metadata import _coerce_reasonable_int

    if not isinstance(payload, dict):
        return None
    gen_settings = payload.get("default_generation_settings")
    if not isinstance(gen_settings, dict):
        return None
    return _coerce_reasonable_int(gen_settings.get("n_ctx"))


def _llamaswap_context(client, server_url: str, model: str) -> Optional[int]:
    """llama-swap /props per model, resident-gated. Any model-scoped route STARTS a non-resident model, and a
    metadata probe must never load a model: consult /running first and query /props only for resident ids.
    A non-resident model yields None; callers keep the cached or default value until a real request starts it."""
    resp = client.get(f"{server_url}/running")
    if resp.status_code != 200:
        return None
    try:
        entries = resp.json().get("running") or []
    except (ValueError, AttributeError):  # not JSON, or not an object
        entries = []
    resident = {str(entry.get("model")) for entry in entries if isinstance(entry, dict) and entry.get("model")}
    if model not in resident:
        return None
    resp = client.get(f"{server_url}/props?model={quote(model, safe='')}")
    if resp.status_code != 200:
        return None
    try:
        payload = resp.json()
    except ValueError:
        return None
    return _props_reported_n_ctx(payload)
