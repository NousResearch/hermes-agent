"""llama.cpp context-window and vision probes (sibling of ``model_metadata``)."""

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


def _vision_from_models(get, server_url: str, model: str) -> Optional[bool]:
    """Read the router's model-scoped metadata without loading a worker."""
    resp = get(f"{server_url}/v1/models")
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


def _vision_from_props(get, server_url: str, model: str) -> Optional[bool]:
    """Older servers may only expose modalities through /props."""
    for path in ("/props", "/v1/props"):
        resp = get(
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


@model_metadata_http.offline_skip()
def query_llamacpp_supports_vision(
    model: str, base_url: str, api_key: str = ""
) -> Optional[bool]:
    """Resolve vision per model without loading a worker; cache only positive verdicts."""
    from agent.model_metadata import _memo_local_probe, _server_root, is_local_endpoint
    from agent.model_metadata_auth import probe_api_key, probe_memo_key

    if not model or not is_local_endpoint(base_url):
        return None
    server_url = _server_root(base_url.strip())
    credential = probe_api_key(api_key, base_url)
    key = ("llamacpp_vision", model, *probe_memo_key(base_url.rstrip("/"), credential))
    verdict = _memo_local_probe(key, lambda: _query_vision(model, server_url, base_url, credential))
    return None if verdict is None else bool(verdict)


def _query_vision(model: str, server_url: str, base_url: str, api_key: object) -> Optional[bool]:
    import httpx

    from agent.deadline import DeadlineExpired
    from agent.model_metadata import (
        _auth_headers,
        _endpoint_blackholed,
        _note_if_connect_timeout,
        detect_local_server_type,
    )

    if _endpoint_blackholed(server_url):
        return None
    try:
        headers = _auth_headers(api_key, base_url)
        verify = model_metadata_http.resolve_verify(base_url)

        def get(url, **kwargs):
            return model_metadata_http.get(url, headers=headers, verify=verify, timeout=2.0, **kwargs)

        verdict = _vision_from_models(get, server_url, model)
        if verdict is not None:
            return verdict
        if detect_local_server_type(base_url, api_key=api_key) == "llamacpp":
            return _vision_from_props(get, server_url, model)
    except (httpx.HTTPError, OSError, DeadlineExpired) as exc:
        _note_if_connect_timeout(exc, server_url)
    return None
