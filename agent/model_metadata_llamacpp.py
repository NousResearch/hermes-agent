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


def llama_swap_context(client, server_url: str, model: str) -> Optional[int]:
    """Runtime n_ctx of *model* behind llama-swap: the typed probe for a server detection left
    unidentified, because llama-swap 404s the bare /props detection probes and serves only
    ``/props?model=<id>`` (#165607). ``GET /running`` identifies it and never
    loads a model; /props is read only when the model (or the model an alias or an active-profile pin
    names) is ``ready``, so the
    probe cannot start one even on llama-swap releases that ignore ``autoload=false``."""
    import httpx

    from agent.model_metadata import _positive_int

    try:
        resp = client.get(f"{server_url}/running")
        if resp.status_code != 200:
            return None
        running = _json_object(resp).get("running")
        states = {str(e.get("model")): e.get("state") for e in running if isinstance(e, dict) and e.get("model")} \
            if isinstance(running, list) else {}
        if "ready" not in states.values():
            return None  # no pin or alias can name a ready model, so skip the profile and catalog reads
        # The pin comes first: llama-swap rewrites a pinned name even when a model of that id is loaded.
        known, pin_target = _llama_swap_pin_target(client, server_url, model)
        if not known:
            return None  # routing is unknown, and asking for /props?model= could load the pin's target
        name = pin_target or model
        model_id = name if name in states else _llama_swap_alias_target(client, server_url, name)
        if not model_id or states.get(model_id) != "ready":
            return None
        resp = client.get(f"{server_url}/props?model={quote(model)}&autoload=false")
    except httpx.HTTPError:
        return None
    if resp.status_code != 200:
        return None
    settings = _json_object(resp).get("default_generation_settings")
    return _positive_int(settings.get("n_ctx")) if isinstance(settings, dict) else None


def _llama_swap_alias_target(client, server_url: str, alias: str) -> Optional[str]:
    """The model id whose ``meta.llamaswap.aliases`` (GET /v1/models) lists *alias*, or None."""
    entries = _json_object(client.get(f"{server_url}/v1/models")).get("data")
    for entry in entries if isinstance(entries, list) else []:
        meta = entry.get("meta") if isinstance(entry, dict) else None
        swap = meta.get("llamaswap") if isinstance(meta, dict) else None
        aliases = swap.get("aliases") if isinstance(swap, dict) else None
        if isinstance(aliases, list) and alias in aliases and entry.get("id"):
            return str(entry["id"])
    return None


def _llama_swap_pin_target(client, server_url: str, pin: str) -> tuple[bool, Optional[str]]:
    """``(known, target)``: the model the active profile pins *pin* to (GET /api/profiles). A pin such as
    ``main`` is listed in /v1/models as its own entry with no target, and llama-swap rewrites it per request.
    ``known`` is False when the mapping can't be read (an error status or a malformed body): that is not
    proof of no pin. A 404 is: a release without the profiles endpoint has no pins."""
    resp = client.get(f"{server_url}/api/profiles")
    if resp.status_code == 404:
        return True, None
    body = _json_object(resp) if resp.status_code == 200 else {}
    profiles = body.get("profiles")
    if not isinstance(profiles, list):
        return False, None
    if not body.get("active"):
        return True, None
    for profile in profiles:
        if isinstance(profile, dict) and profile.get("id") == body["active"]:
            pins = profile.get("pins")
            if pins is not None and not isinstance(pins, dict):
                return False, None
            target = (pins or {}).get(pin)
            return True, target if isinstance(target, str) and target else None
    return False, None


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
