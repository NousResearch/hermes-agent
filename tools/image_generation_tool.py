#!/usr/bin/env python3
"""Image generation via FAL.ai (model picked in ``hermes tools``, persisted to ``image_gen.model``).

``_build_fal_payload()`` / ``_build_fal_edit_payload()`` translate unified inputs into the
``FAL_MODELS`` payload filtered to its ``supports`` whitelist so models never receive rejected
keys. Clarity upscaling is strictly per-call opt-in: default-on degraded text/CJK/faces.
"""

import json
from functools import cache
import logging
import os
import datetime
import threading
import uuid
from typing import Any, Dict, NamedTuple, Optional

# Imported lazily by _load_fal_client() (~64 ms on every CLI cold start); a test-monkeypatched
# value short-circuits the loader.
fal_client: Any = None


def _load_fal_client() -> Any:
    """Lazily import fal_client into the module global (idempotent; keeps a test-installed mock)."""
    global fal_client
    if fal_client is None:
        from tools.fal_common import import_fal_client
        fal_client = import_fal_client()
    return fal_client


from agent import image_brief
from tools.context import run_async
from tools.debug_helpers import DebugSession
from tools.fal_common import (
    _ManagedFalSyncClient, _extract_http_status, _managed_fal_billing_error, direct_fal_client,
    _normalize_fal_queue_url_format, submit_managed_fal_with_rate_limit_retry, wait_fal_queue_result,
)
from tools.image_generation_catalog import (
    DEFAULT_ASPECT_RATIO, DEFAULT_MODEL, FAL_MODELS, UPSCALER_CREATIVITY, UPSCALER_DEFAULT_PROMPT,
    UPSCALER_FACTOR, UPSCALER_GUIDANCE_SCALE, UPSCALER_MODEL, UPSCALER_NEGATIVE_PROMPT,
    UPSCALER_NUM_INFERENCE_STEPS, UPSCALER_RESEMBLANCE, UPSCALER_SAFETY_CHECKER, VALID_ASPECT_RATIOS,
)
from tools.fal_media_inputs import prepare_media_inputs
from tools.managed_tool_gateway import resolve_managed_tool_gateway
from tools.tool_backend_helpers import (
    NOUS_MANAGED_PROVIDER, fal_key_is_configured, managed_nous_tools_enabled,
    nous_tool_gateway_unavailable_message, read_selection, selection_error)

logger = logging.getLogger(__name__)

_debug = DebugSession("image_tools", env_var="IMAGE_TOOLS_DEBUG")
_managed_fal_client = None
_managed_fal_client_config = None
_managed_fal_client_lock = threading.Lock()


# --- Managed FAL gateway (Nous Subscription) ---
def _resolve_managed_fal_gateway():
    """Managed gateway config for the stored `hermes tools` selection, or ``None`` for direct FAL.

    ``"nous"`` (or legacy ``use_gateway: true``) → managed ONLY (unreachable = selection-naming
    error, never a silent FAL_KEY fallback). Other stored provider → direct ONLY (missing FAL_KEY
    = error naming the selection). Never configured → autodetect: direct if FAL_KEY, else managed.
    """
    selected = read_selection("image_gen")
    if selected == NOUS_MANAGED_PROVIDER:
        gateway = resolve_managed_tool_gateway("fal-queue")
        if gateway is None:
            raise ValueError(selection_error(
                "image_gen", NOUS_MANAGED_PROVIDER,
                "the Nous Tool Gateway is not available (not entitled or unreachable)"))
        return gateway
    if selected is not None:
        if fal_key_is_configured():
            return None
        raise ValueError(selection_error("image_gen", selected, "FAL_KEY is not set"))
    # Never-configured category: legacy credential autodetect (do NOT persist).
    return None if fal_key_is_configured() else resolve_managed_tool_gateway("fal-queue")


def _get_managed_fal_client(managed_gateway):
    """Reuse the managed FAL client so its internal httpx.Client is not leaked per call."""
    global _managed_fal_client, _managed_fal_client_config
    client_config = (managed_gateway.gateway_origin.rstrip("/"), managed_gateway.nous_user_token)
    with _managed_fal_client_lock:
        if _managed_fal_client is None or _managed_fal_client_config != client_config:
            # Resolved on this module so monkeypatching ``image_generation_tool.fal_client`` still applies.
            _managed_fal_client = _ManagedFalSyncClient(
                _load_fal_client(), key=managed_gateway.nous_user_token,
                queue_run_origin=managed_gateway.gateway_origin)
            _managed_fal_client_config = client_config
        return _managed_fal_client


class ImageGenerationInterrupted(Exception):
    """Raised when the user interrupts while a FAL job is in flight."""


def _wait_fal_result(handler, *, poll_seconds: float = 0.5):
    """Interrupt-aware ``wait_fal_queue_result``: the wait blocks 30-60s, hiding user interrupts.

    The get runs on a daemon worker; the interrupt bit is polled between join slices and on
    interrupt the worker is abandoned (remote job keeps running).
    """
    from tools.context import is_interrupted
    result_box: list = []
    error_box: list = []
    def _get():
        try:
            result_box.append(wait_fal_queue_result(handler))
        except BaseException as exc:
            error_box.append(exc)
    worker = threading.Thread(target=_get, daemon=True, name="fal-result-wait")
    worker.start()
    while worker.is_alive():
        if is_interrupted():
            raise ImageGenerationInterrupted(
                "Image generation interrupted by user — abandoned the in-flight FAL job.")
        worker.join(timeout=poll_seconds)
    if error_box:
        raise error_box[0]
    return result_box[0] if result_box else None


def _submit_fal_request(model: str, arguments: dict[str, Any]):
    """Submit a FAL request using direct credentials or the managed queue gateway."""
    _load_fal_client()
    request_headers = {"x-idempotency-key": str(uuid.uuid4())}
    managed_gateway = _resolve_managed_fal_gateway()
    if managed_gateway is None:
        return direct_fal_client(fal_client).submit(model, arguments=arguments, headers=request_headers)
    try:
        return submit_managed_fal_with_rate_limit_retry(
            lambda headers: _get_managed_fal_client(managed_gateway).submit(
                model, arguments=arguments, headers=headers),
            what="image model", name=model)
    except Exception as exc:
        # A managed-gateway 4xx usually means the portal doesn't proxy this model
        # (allowlist miss, billing gate): give remediation instead of a raw httpx error.
        status = _extract_http_status(exc)
        if status is not None and 400 <= status < 500:
            billing = _managed_fal_billing_error(exc, "model")
            if billing is not None:
                raise ValueError(
                    f"Nous Subscription gateway rejected model '{model}' (HTTP {status}): {billing}") from exc
            gateway_message = ""
            if status in {401, 402, 403}:
                gateway_message = "\n\n" + nous_tool_gateway_unavailable_message(
                    "managed FAL image generation", force_fresh=True)
            raise ValueError(
                f"Nous Subscription gateway rejected model '{model}' (HTTP {status}). This model "
                f"may not yet be enabled on the Nous Portal's FAL proxy. Either:\n"
                f"  • Set FAL_KEY in your environment to use FAL.ai directly, or\n"
                f"  • Pick a different model via `hermes tools` → Image Generation."
                f"{gateway_message}") from exc
        raise


# --- Config readers, model resolution + payload construction ---
def _read_image_gen_key(key: str) -> Optional[str]:
    """Return the stripped ``image_gen.<key>`` string from config.yaml, or None."""
    try:
        from hermes_cli.config import load_config
        cfg = load_config()
        section = cfg.get("image_gen") if isinstance(cfg, dict) else None
        value = section.get(key) if isinstance(section, dict) else None
        if isinstance(value, str) and value.strip():
            return value.strip()
    except Exception as exc:
        logger.debug("Could not read image_gen.%s: %s", key, exc)
    return None


def _read_configured_image_model():
    """``image_gen.model`` from config.yaml, or None."""
    return _read_image_gen_key("model")


def _read_configured_image_provider():
    """``image_gen.provider`` from config.yaml, or None (unset keeps the in-tree FAL fallback even
    when other providers are registered; ``"fal"`` routes via ``plugins/image_gen/fal/``).

    We only consult the plugin registry when this is explicitly set — an unset value keeps users on the
    in-tree FAL fallback even when other providers happen to be registered (e.g. a user has OPENAI_API_KEY
    set for other features but never asked for OpenAI image gen). ``"fal"`` explicitly routes through
    ``plugins/image_gen/fal/`` (which delegates back into this module's pipeline via call-time indirection —
    see issue #26241).
    """
    return _read_image_gen_key("provider")


def _plugin_provider_name() -> Optional[str]:
    """Configured provider that must go through the plugin registry; None for unset/fal/nous."""
    configured = _read_configured_image_provider()
    if not configured or configured in ("fal", NOUS_MANAGED_PROVIDER):
        return None
    return configured


def _resolve_fal_model() -> tuple:
    """Return ``(model_id, meta)`` for the configured FAL model, falling back to DEFAULT_MODEL (warned) when unknown."""
    # FAL_IMAGE_MODEL is an undocumented escape hatch (backward-compat for tests/scripts).
    model_id = _read_image_gen_key("model") or os.getenv("FAL_IMAGE_MODEL", "").strip()
    if model_id and model_id not in FAL_MODELS:
        logger.warning("Unknown FAL model '%s' in config; falling back to %s", model_id, DEFAULT_MODEL)
        model_id = None
    model_id = model_id or DEFAULT_MODEL
    return model_id, FAL_MODELS[model_id]


_SIZE_KEY_BY_STYLE = {"image_size_preset": "image_size", "gpt_literal": "image_size",
                      "aspect_ratio": "aspect_ratio"}


def _build_payload(model_id, prompt, aspect_ratio, seed, overrides, image_urls=None) -> dict[str, Any]:
    """Text-to-image / edit payload (``image_urls`` selects edit mode): defaults + native size
    spec + overrides + ``pinned`` keys (last, so overrides cannot change them), filtered to the
    model whitelist.

    Edit endpoints mostly auto-infer size, so the size key is sent only when ``edit_supports``
    lists it. ``prompt`` (and the source-image key on edits) survive a whitelist gap: every FAL
    endpoint requires them, so a catalog mistake can't send a broken request.
    """
    meta = FAL_MODELS[model_id]
    edit = image_urls is not None
    supports = (meta.get("edit_supports") or set()) if edit else meta["supports"]
    sizes = meta["sizes"]
    aspect = (aspect_ratio or DEFAULT_ASPECT_RATIO).lower().strip()
    if aspect not in sizes:
        aspect = DEFAULT_ASPECT_RATIO
    payload: dict[str, Any] = dict(meta.get("defaults", {}))
    payload["prompt"] = (prompt or "").strip()
    required = {"prompt"}
    if edit:  # a few edit endpoints (Kling Image v3) take a singular `image_url` string instead of the list
        image_param = meta.get("edit_image_param") or "image_urls"
        payload[image_param] = next(iter(image_urls)) if image_param != "image_urls" else list(image_urls)
        required.add(image_param)
    size_key = _SIZE_KEY_BY_STYLE.get(meta["size_style"])
    if size_key is None and not edit:
        raise ValueError(f"Unknown size_style: {meta['size_style']!r}")
    if size_key is not None and (not edit or size_key in supports):
        payload[size_key] = sizes[aspect]
    if isinstance(seed, int):
        payload["seed"] = seed
    payload.update({k: v for k, v in (overrides or {}).items() if v is not None})
    payload.update(meta.get("pinned") or {})
    return {k: v for k, v in payload.items() if k in supports or k in required}


def _build_fal_payload(model_id, prompt, aspect_ratio=DEFAULT_ASPECT_RATIO, seed=None, overrides=None):
    """FAL text-to-image payload for ``model_id`` from unified inputs."""
    return _build_payload(model_id, prompt, aspect_ratio, seed, overrides)


def _build_fal_edit_payload(model_id, prompt, image_urls, aspect_ratio=DEFAULT_ASPECT_RATIO,
                            seed=None, overrides=None):
    """FAL *edit* (image-to-image) payload: ``image_urls`` + prompt, filtered to ``edit_supports``."""
    return _build_payload(model_id, prompt, aspect_ratio, seed, overrides, image_urls=image_urls)


# --- Upscaler ---
def _upscale_image(image_url: str, original_prompt: str) -> Optional[dict[str, Any]]:
    """Upscale via FAL's Clarity Upscaler; None on failure (caller keeps the original)."""
    try:
        logger.info("Upscaling image with Clarity Upscaler...")
        handler = _submit_fal_request(UPSCALER_MODEL, arguments={
            "image_url": image_url, "prompt": f"{UPSCALER_DEFAULT_PROMPT}, {original_prompt}",
            "upscale_factor": UPSCALER_FACTOR, "negative_prompt": UPSCALER_NEGATIVE_PROMPT,
            "creativity": UPSCALER_CREATIVITY, "resemblance": UPSCALER_RESEMBLANCE,
            "guidance_scale": UPSCALER_GUIDANCE_SCALE,
            "num_inference_steps": UPSCALER_NUM_INFERENCE_STEPS,
            "enable_safety_checker": UPSCALER_SAFETY_CHECKER})
        result = _wait_fal_result(handler)
        if result and "image" in result:
            up = result["image"]
            logger.info("Image upscaled successfully to %sx%s",
                        up.get("width", "unknown"), up.get("height", "unknown"))
            return {
                "url": up["url"], "width": up.get("width", 0), "height": up.get("height", 0),
                "upscaled": True, "upscale_factor": UPSCALER_FACTOR}
        logger.error("Upscaler returned invalid response")
        return None
    except ImageGenerationInterrupted:
        # A user interrupt must not degrade into a silent "use original" fallback.
        raise
    except Exception as e:
        logger.error("Error upscaling image: %s", e, exc_info=True)
        return None


# --- Artifact path hinting for non-local terminal backends ---
_CONTAINER_HOME_ENVS = {"DockerEnvironment", "ModalEnvironment"}
# No env yet: only deterministic cache roots translate side-effect free (SSH: tilde path; its
# first sync uploads the cache file).
_CACHE_BASE_BY_BACKEND = {"docker": "/root/.hermes", "modal": "/root/.hermes", "ssh": "~/.hermes"}


def _looks_like_absolute_file_path(value: str) -> bool:
    if not value or not isinstance(value, str) or value.lower().startswith(("http://", "https://", "data:")):
        return False
    return os.path.isabs(value) or (len(value) >= 3 and value[1] == ":" and value[2] in {"/", "\\"})


def _active_terminal_env(task_id: str | None):
    try:
        from terminal_backends.lifecycle import get_active_env
        return get_active_env(task_id or "default")
    except Exception as exc:
        logger.debug("Could not inspect active terminal environment: %s", exc)
        return None


def _agent_cache_base_for_env(env: Any) -> str | None:
    if env is not None:
        remote_home = getattr(env, "_remote_home", None)
        if remote_home:
            return f"{str(remote_home).rstrip('/')}/.hermes"
        if env.__class__.__name__ in _CONTAINER_HOME_ENVS:
            return "/root/.hermes"
    from terminal_backends.terminal_scope import terminal_env
    backend = (terminal_env("TERMINAL_ENV") or "local").strip().lower()
    return _CACHE_BASE_BY_BACKEND.get(backend)


def _postprocess_image_generate_result(raw: str, task_id: str | None = None) -> str:
    """Annotate successful local results: ``image`` stays the host/gateway-deliverable path;
    ``agent_visible_image`` is the same file as seen by a non-local terminal backend."""
    try:
        payload = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return raw
    if not isinstance(payload, dict) or not payload.get("success"):
        return raw
    image = payload.get("image")
    if not isinstance(image, str) or not _looks_like_absolute_file_path(image):
        return raw
    env = _active_terminal_env(task_id)
    cache_base = _agent_cache_base_for_env(env)
    if not cache_base:
        return raw
    try:
        from terminal_backends.credential_files import map_cache_path_to_container
        agent_path = map_cache_path_to_container(image, container_base=cache_base)
    except Exception as exc:
        logger.debug("Could not translate image cache path for backend: %s", exc)
        return raw
    if not agent_path or agent_path == image:
        return raw
    sync_manager = getattr(env, "_sync_manager", None)
    if sync_manager is not None:
        try:
            sync_manager.sync(force=True)
        except Exception as exc:
            logger.warning("Could not force-sync generated image artifact: %s", exc)
    payload.setdefault("host_image", image)
    payload.setdefault("agent_visible_image", agent_path)
    return json.dumps(payload, ensure_ascii=False)


# --- Tool entry point ---
def _format_images(images: list, should_upscale: bool, prompt: str) -> list:
    """Normalize FAL result images, optionally chaining the upscaler (falls back to the original on failure)."""
    formatted = []
    for img in images:
        if not (isinstance(img, dict) and "url" in img):
            continue
        if should_upscale:
            upscaled = _upscale_image(img["url"], prompt.strip())
            if upscaled:
                formatted.append(upscaled)
                continue
            logger.warning("Using original image as fallback (upscale failed)")
        formatted.append({
            "url": img["url"], "width": img.get("width", 0), "height": img.get("height", 0),
            "upscaled": False})
    return formatted


def _inline_fal_sources(sources: list) -> list:
    """FAL only fetches URLs: make edit sources fetchable for the active route. On the Nous gateway
    local files go to fal's CDN at full size (no 4.5 MB body cap); direct FAL inlines them, fitted
    to the body budget (:func:`tools.fal_media_inputs.prepare_media_inputs`)."""
    return prepare_media_inputs(sources, kind="image", managed=_resolve_managed_fal_gateway() is not None)


def _prepare_fal_request(model_id, meta, prompt, aspect_ratio, seed, overrides, source_images):
    """Validate inputs and return ``(endpoint, arguments)``; raises ValueError with the user-facing message."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt is required and must be a non-empty string")
    # A stored-but-broken selection raises the selection-naming error from
    # _resolve_managed_fal_gateway(); only never-configured reports "no backend at all".
    if not (fal_key_is_configured() or _resolve_managed_fal_gateway()):
        raise ValueError(_build_no_backend_setup_message())
    edit_endpoint, display = meta.get("edit_endpoint"), meta.get("display", model_id)
    # Fail clearly rather than silently dropping sources and producing an unrelated picture.
    if source_images and not edit_endpoint:
        raise ValueError(
            f"Model '{display}' ({model_id}) is not capable of image-to-image / editing. "
            f"Provide a text-only prompt (omit image_url), or switch to an edit-capable model "
            f"via `hermes tools` → Image Generation.")
    aspect_lc = (aspect_ratio or DEFAULT_ASPECT_RATIO).lower().strip()
    if aspect_lc not in VALID_ASPECT_RATIOS:
        logger.warning("Invalid aspect_ratio '%s', defaulting to '%s'", aspect_ratio, DEFAULT_ASPECT_RATIO)
        aspect_lc = DEFAULT_ASPECT_RATIO
    if source_images:
        # The cap counts image_url and the references together; refuse before any inlining/upload
        # rather than silently dropping the overflow.
        max_refs = int(meta.get("max_reference_images") or 1)
        if max_refs > 0 and len(source_images) > max_refs:
            raise ValueError(
                f"Model '{display}' accepts at most {max_refs} images per edit (image_url plus "
                f"reference_image_urls), but {len(source_images)} were given. Send at most {max_refs} in total.")
        inlined_sources = _inline_fal_sources(source_images)
        arguments = _build_fal_edit_payload(
            model_id, prompt, inlined_sources, aspect_lc, seed=seed, overrides=overrides)
        logger.info("Editing image with %s (%s) — %d source image(s), prompt: %s",
                    display, edit_endpoint, len(inlined_sources), prompt[:80])
        return edit_endpoint, arguments
    arguments = _build_fal_payload(model_id, prompt, aspect_lc, seed=seed, overrides=overrides)
    logger.info("Generating image with %s (%s) — prompt: %s", display, model_id, prompt[:80])
    return model_id, arguments


def image_generate_tool(
    prompt: str, aspect_ratio: str = DEFAULT_ASPECT_RATIO,
    num_inference_steps: Optional[int] = None, guidance_scale: Optional[float] = None,
    num_images: Optional[int] = None, output_format: Optional[str] = None,
    seed: Optional[int] = None, image_url: Optional[str] = None,
    reference_image_urls: Optional[list] = None, upscale: Optional[bool] = None,
    fal_model: Optional[str] = None) -> str:
    """Generate (or, with source images + an ``edit_endpoint`` model, edit) an image via FAL.

    Extra kwargs are overrides filtered per-model via ``supports`` / ``edit_supports`` (dropped
    silently so callers survive model switches). Returns JSON ``{"success", "image", "modality",
    "error", "error_type"}``.
    """
    if fal_model in FAL_MODELS:
        model_id, meta = fal_model, FAL_MODELS[fal_model]
    else:
        model_id, meta = _resolve_fal_model()
    refs = reference_image_urls if isinstance(reference_image_urls, (list, tuple)) else []
    source_images = [c.strip() for c in (image_url, *refs) if isinstance(c, str) and c.strip()]
    use_edit = bool(source_images) and bool(meta.get("edit_endpoint"))
    modality = "image" if use_edit else "text"
    overrides: dict[str, Any] = {
        "num_inference_steps": num_inference_steps, "guidance_scale": guidance_scale,
        "num_images": num_images, "output_format": output_format}
    debug_call_data = {
        "model": model_id,
        "parameters": {"prompt": prompt, "aspect_ratio": aspect_ratio, **overrides, "seed": seed,
                       "modality": modality, "source_images": len(source_images)},
        "error": None, "success": False, "images_generated": 0, "generation_time": 0}
    start_time = datetime.datetime.now()

    def finish(generation_time: float, response: dict[str, Any]) -> str:
        debug_call_data["generation_time"] = generation_time
        _debug.log_call("image_generate_tool", debug_call_data)
        _debug.save()
        return json.dumps(response, indent=2, ensure_ascii=False)
    try:
        endpoint, arguments = _prepare_fal_request(
            model_id, meta, prompt, aspect_ratio, seed,
            {k: v for k, v in overrides.items() if v is not None}, source_images)
        result = _wait_fal_result(_submit_fal_request(endpoint, arguments=arguments))
        generation_time = (datetime.datetime.now() - start_time).total_seconds()
        if not result or "images" not in result:
            raise ValueError("Invalid response from FAL.ai API — no images returned")
        images = result.get("images", [])
        if not images:
            raise ValueError("No images were generated")
        # Explicit ``upscale`` wins, including for edits; the catalog default never upscales
        # edits (Clarity is a text-to-image pass and must not silently alter compositions).
        if upscale is not None:
            should_upscale = bool(upscale)
        else:
            should_upscale = bool(meta.get("upscale", False)) and not use_edit
        formatted_images = _format_images(images, should_upscale, prompt)
        if not formatted_images:
            raise ValueError("No valid image URLs returned from API")
        upscaled_count = sum(1 for img in formatted_images if img.get("upscaled"))
        logger.info("Generated %s image(s) in %.1fs (%s upscaled) via %s [%s]",
                    len(formatted_images), generation_time, upscaled_count, endpoint, modality)
        debug_call_data["success"] = True
        debug_call_data["images_generated"] = len(formatted_images)
        return finish(generation_time, {
            "success": True,
            "image": formatted_images[0]["url"],
            "modality": modality,
            "upscaled": bool(formatted_images[0].get("upscaled"))})
    except Exception as e:
        error_msg = f"Error generating image: {e!s}"
        logger.error("%s", error_msg, exc_info=True)
        debug_call_data["error"] = error_msg
        generation_time = (datetime.datetime.now() - start_time).total_seconds()
        return finish(generation_time,
                      {"success": False, "image": None, "error": str(e), "error_type": type(e).__name__})


def check_fal_api_key() -> bool:
    """True if the selected FAL backend (never configured: any FAL backend) is available.

    A stored-but-broken selection reports False here (registry gating); the naming error
    surfaces at call time from ``_resolve_managed_fal_gateway``.
    """
    try:
        gateway = _resolve_managed_fal_gateway()
    except ValueError:
        return False
    return bool(gateway) or fal_key_is_configured()


def _build_no_backend_setup_message() -> str:
    """Actionable no-backend error: FAL_KEY signup, managed-gateway status, plugin alternative."""
    managed = managed_nous_tools_enabled()
    lines = ["Image generation is unavailable in this environment.", "", "Missing requirements:"]
    if managed:
        lines.append("  - FAL_KEY is not set and the managed FAL gateway is unreachable")
    else:
        lines.append("  - FAL_KEY environment variable is not set")
        if gateway_message := nous_tool_gateway_unavailable_message("managed FAL image generation"):
            lines.append(f"  - {gateway_message}")
    lines += ["", "To enable image generation, do one of:",
              "  1. Get a free API key at https://fal.ai and set FAL_KEY=<your-key> "
              "(then restart the session)"]
    if managed:
        lines.append("  2. Sign in to a Nous account that has the managed FAL gateway enabled "
                     "(`hermes setup`)")
    lines.append("  3. Configure a different image_gen provider via `hermes tools` → Image Generation "
                 "(run `hermes plugins list` to see installed backends)")
    return "\n".join(lines)


def _get_plugin_provider(name: str, *, force: bool = False):
    """Discover plugins (local import: importing this module must not trigger discovery) and return the named provider."""
    from agent.image_gen_registry import get_provider  # ty: ignore[missing-module-member]  # dynamically exported by ProviderRegistry.export(globals())
    from hermes_cli.plugins import _ensure_plugins_discovered
    if force:
        _ensure_plugins_discovered(force=True)
    else:
        _ensure_plugins_discovered()
    return get_provider(name)


def check_image_generation_requirements() -> bool:
    """True if FAL or the explicitly configured image backend is available."""
    try:
        if check_fal_api_key():
            # Lazy import doubles as the SDK presence check: ImportError falls through to plugins.
            _load_fal_client()
            return True
    except ImportError:
        pass
    configured = _plugin_provider_name()
    if configured is None:
        return False
    # Probe only the selected plugin: a cloud key alone must not opt a user into a paid backend.
    provider = _get_plugin_provider(configured)
    return bool(provider and provider.is_available())


# --- Registry ---
from tools.registry import registry, tool_error

IMAGE_GENERATE_SCHEMA: dict[str, Any] = {
    "name": "image_generate",
    # Placeholder: description AND params are rebuilt at get_tool_definitions() time by
    # _build_dynamic_image_schema() from the active backend's capabilities. Edit-only args
    # and upscale are advertised ONLY when supported; the handler accepts them regardless
    # (replay compat + teaching errors).
    "description": (
        "Generate or edit images with the configured model. Edit/reference "
        "capabilities are rendered at serving time."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": (
                    "The text prompt describing the desired image (text-to-"
                    "image) or the edit to apply (image-to-image). Be detailed "
                    "and descriptive."
                ),
            },
            "aspect_ratio": {
                "type": "string",
                "enum": list(VALID_ASPECT_RATIOS),
                "description": "The aspect ratio of the generated image. 'landscape' is 16:9 wide, 'portrait' is 16:9 tall, 'square' is 1:1.",
                "default": DEFAULT_ASPECT_RATIO,
            },
            # image_url / reference_image_urls / upscale are added per-capability; never statically.
        },
        # See #95681.
        "required": ["prompt"],
    },
}


# --- Plugin provider dispatch + managed-mode Krea routing ---
def _provider_error(error: str, error_type: str) -> str:
    """JSON error envelope shared by every provider-dispatch failure path."""
    return json.dumps({"success": False, "image": None, "error": error, "error_type": error_type})


def _provider_result(result, contract_error: str) -> str:
    """JSON-encode a provider's dict result; anything else is a contract violation."""
    if not isinstance(result, dict):
        return _provider_error(contract_error, "provider_contract")
    return json.dumps(result)


def _add_provider_kwargs(kwargs, image_url, reference_image_urls, upscale, model=None, controls=None) -> dict[str, Any]:
    """Add the optional ``provider.generate(**kwargs)`` args in place (edit args only when supplied)."""
    if model:
        kwargs["model"] = model
    if controls:
        kwargs.update(controls)
    if isinstance(image_url, str) and image_url.strip():
        kwargs["image_url"] = image_url.strip()
    if reference_image_urls is not None:
        from agent.image_gen_provider import normalize_reference_images
        norm_refs = normalize_reference_images(reference_image_urls)
        if norm_refs:
            kwargs["reference_image_urls"] = norm_refs
    if upscale is not None:
        kwargs["upscale"] = bool(upscale)
    return kwargs


def _declared_controls(provider, controls: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The subset of ``controls`` that ``provider`` declares in ``creative_controls``.

    A model can still send a control the current schema no longer offers (it copies earlier turns
    after the backend changed), and a third-party ``generate()`` without ``**kwargs`` would raise."""
    if not controls:
        return None
    try:
        declared = (provider.capabilities() or {}).get("creative_controls") or ()
    except Exception:
        return None
    return {name: value for name, value in controls.items() if name in declared} or None


def _dispatch_to_plugin_provider(
    prompt: str, aspect_ratio: str, image_url: Optional[str] = None,
    reference_image_urls: Optional[list] = None, upscale: Optional[bool] = None,
    controls: Optional[dict[str, Any]] = None, route: Optional["_ImageRoute"] = None,
    model: Optional[str] = None, mask_url: Optional[str] = None, confirmed_send: bool = False):
    """JSON result from the selected plugin provider, or ``None`` to fall through to in-tree FAL
    (provider unset / ``"fal"`` / ``"nous"``). Providers without ``upscale`` ignore it via ``**kwargs``.

    ``route`` is the caller's routing snapshot (resolved here when omitted); ``model`` pins the exact
    model, which also disables a plugin's own default fallback chain. ``mask_url`` is passed only
    by :func:`run_confirmed_edit`, after the route declared ``removal_mask`` for that model;
    ``confirmed_send`` (also only from there) asks the provider to send the request once, unretried
    and unredirected (``_confirmed_send``)."""
    route = route or _resolve_image_route()
    if route.kind != "plugin":
        return None
    if route.error:
        return _provider_error(route.error, "provider_not_registered")
    provider = route.provider
    pname = getattr(provider, "name", "?")
    kwargs: dict[str, Any] = {"prompt": prompt, "aspect_ratio": aspect_ratio}
    try:
        _add_provider_kwargs(kwargs, image_url, reference_image_urls, upscale,
                             model=model or _read_configured_image_model(),
                             controls=_declared_controls(provider, controls))
        # Only these bundled providers re-resolve model preferences or substitute an edit model.
        # Carry the checked snapshot; a later brief edit must not unpin an in-flight request.
        if model and pname in ("openai", "openai-codex", "deepinfra", "xai"):
            kwargs["_brief_model"] = model
        if mask_url:
            kwargs["mask_url"] = mask_url
        if confirmed_send:
            kwargs["_confirmed_send"] = True
        if route.recipient is not None and route.recipient is not _UNBOUND:
            kwargs["_recipient"] = route.recipient  # the endpoint the route bound; never re-read
        result = provider.generate(**kwargs)
    except Exception as exc:
        # A TypeError from generate() predating image_url support (third-party plugin not yet
        # updated): text-to-image keeps working; surface a clear note when an edit was requested.
        is_type_error = isinstance(exc, TypeError)
        if is_type_error and ("image_url" in kwargs or "reference_image_urls" in kwargs):
            logger.warning("image_gen provider '%s' rejected image-to-image kwargs "
                           "(signature too narrow): %s", pname, exc)
            return _provider_error(
                f"Provider '{pname}' does not support image-to-image / editing (its generate() "
                f"signature is out of date with the image_generate schema). Omit image_url for "
                f"text-to-image, or pick a backend that supports editing via `hermes tools` → "
                f"Image Generation.", "modality_unsupported")
        logger.warning("Image gen provider '%s' raised%s: %s", pname,
                       " TypeError" if is_type_error else "", exc)
        return _provider_error(f"Provider '{pname}' error: {exc}", "provider_exception")
    return _provider_result(result, "Provider returned a non-dict result")


def _normalize_krea_model(model_id: Optional[str]) -> Optional[str]:
    """Return ``model_id`` when it is one of the Krea plugin's model ids, else ``None``."""
    from plugins.image_gen.krea import KREA_MODEL_IDS

    candidate = model_id.strip() if isinstance(model_id, str) else None
    return candidate if candidate in KREA_MODEL_IDS else None


def _managed_model_plugin() -> Optional[tuple]:
    """``(plugin_name, model_id)`` when the stored selection routes to the Krea or Portal gateway
    (rule: :func:`tools.image_generation_managed.managed_route`), else ``None`` for the FAL path."""
    from tools.image_generation_managed import KREA, PORTAL, managed_route

    model_id = _read_configured_image_model()
    return {KREA: ("krea", model_id), PORTAL: ("nous", model_id)}.get(
        managed_route(_read_configured_image_provider(), model_id))


def _maybe_route_managed_model(
    prompt: str, aspect_ratio: str, image_url: Optional[str] = None,
    reference_image_urls: Optional[list] = None, upscale: Optional[bool] = None,
    controls: Optional[dict[str, Any]] = None, route: Optional["_ImageRoute"] = None) -> Optional[str]:
    """JSON result from the Krea or Portal gateway the stored model belongs to, or ``None`` to fall
    through to FAL.

    A Krea model with no reachable Krea gateway falls through (direct/BYO users keep their
    pipeline); a Portal model never does — falling through would silently bill a FAL default.
    """
    route = route or _resolve_image_route()
    if route.kind != "managed":
        return None
    if route.error:
        return _provider_error(route.error, "provider_not_registered")
    provider = route.provider
    kwargs: dict[str, Any] = {"prompt": prompt, "aspect_ratio": aspect_ratio, "model": route.model}
    try:
        _add_provider_kwargs(kwargs, image_url, reference_image_urls, upscale,
                             controls=_declared_controls(provider, controls))
        result = provider.generate(**kwargs)
    except Exception as exc:
        logger.warning("Managed %s routing failed: %s", route.plugin, exc)
        return _provider_error(f"Managed {provider.display_name} generation error: {exc}", "provider_exception")
    return _provider_result(result, f"{provider.display_name} provider returned a non-dict result")


class _ImageRoute(NamedTuple):
    """The backend the next ``image_generate`` call runs on. Dispatch, the dynamic schema and the
    image brief all read this one decision, so what a brief confirms is what generation bills.

    ``kind``: ``plugin`` (explicit ``image_gen.provider``), ``managed`` (Krea / Portal model under
    the managed selection) or ``fal`` (in-tree FAL, direct key or the managed FAL gateway).
    ``model`` is the exact id the call runs; ``error`` is set when the selected plugin is missing.
    ``recipient`` is the endpoint a plugin bound via ``bound_recipient()`` (``None`` when it has no
    such hook, :data:`_UNBOUND` when the hook failed); dispatch hands that same binding to the call."""
    kind: str
    plugin: Optional[str]
    provider: Any
    model: str
    error: Optional[str] = None
    recipient: Any = None

    @property
    def provider_id(self) -> str:
        return FAL_PROVIDER_ID if self.kind == "fal" else str(getattr(self.provider, "name", "") or self.plugin)


def _plugin_effective_model(provider, explicit: Optional[str]) -> str:
    """Model ``provider.generate(model=explicit)`` would run: the plugin's own ``effective_model``
    (env / nested-config / default-chain aware) when it has one, else ``explicit`` or its default."""
    hook = getattr(provider, "effective_model", None)
    if callable(hook):
        try:
            resolved = hook(explicit)
            if isinstance(resolved, str) and resolved.strip():
                return resolved.strip()
        except Exception:  # third-party plugin code
            logger.debug("image_gen plugin effective_model() failed", exc_info=True)
    if explicit:
        return explicit
    try:
        return provider.default_model() or ""
    except Exception:  # third-party plugin code
        logger.debug("image_gen plugin default_model() failed", exc_info=True)
        return ""


_UNBOUND = object()  # a plugin declared a recipient hook but could not bind one: never confirmable


def _bound_recipient(provider) -> Any:
    """The provider's ``bound_recipient()`` (endpoint resolved once), ``None`` without the hook."""
    hook = getattr(provider, "bound_recipient", None)
    if not callable(hook):
        return None
    try:
        bound = hook()
    except Exception:  # plugin code reading config/secrets
        logger.debug("image_gen plugin bound_recipient() failed", exc_info=True)
        return _UNBOUND
    ok = isinstance(getattr(bound, "binding", None), str) and bound.binding
    return bound if ok else _UNBOUND


def _recipient_wire(recipient: Any) -> Optional[dict[str, str]]:
    """``{origin, binding}`` shown to the user: the safe origin and an opaque route binding only."""
    if recipient is None or recipient is _UNBOUND or not getattr(recipient, "origin", None):
        return None
    return {"origin": recipient.origin, "binding": recipient.binding}


def _resolve_image_route() -> _ImageRoute:
    """Decide the backend once, mirroring dispatch order: explicit plugin provider, then the managed
    Krea / Portal gateway the stored model belongs to, then in-tree FAL. Never raises."""
    configured = _plugin_provider_name()
    if configured is not None:
        provider = None
        for force in (False, True):  # long-lived sessions: retry once with a forced discovery refresh
            try:
                provider = _get_plugin_provider(configured, force=force)
            except Exception:  # discovery runs third-party plugin code
                logger.debug("image_gen plugin lookup failed", exc_info=True)
            if provider is not None:
                break
        if provider is None:
            return _ImageRoute("plugin", configured, None, "", error=(
                f"image_gen.provider='{configured}' is set but no plugin registered that name. "
                f"Run `hermes plugins list` to see available image gen backends."))
        return _ImageRoute("plugin", configured, provider,
                           _plugin_effective_model(provider, _read_configured_image_model()),
                           recipient=_bound_recipient(provider))
    managed = _managed_model_plugin()
    if managed is not None:
        plugin_name, model_id = managed
        provider = None
        try:
            if plugin_name == "krea":
                from plugins.image_gen.krea import _resolve_managed_krea_gateway  # health: allow PLC0415 -- the krea plugin imports this module
                if _resolve_managed_krea_gateway() is None:
                    raise LookupError("no managed Krea gateway")
            provider = _get_plugin_provider(plugin_name)
        except Exception:  # discovery and gateway resolution run plugin code
            logger.debug("Managed %s routing unavailable", plugin_name, exc_info=True)
        if provider is not None:
            return _ImageRoute("managed", plugin_name, provider, _plugin_effective_model(provider, model_id))
        if plugin_name != "krea":  # a Portal model never falls through to a FAL default
            return _ImageRoute("managed", plugin_name, None, model_id or "", error=(
                f"image_gen.model='{model_id}' is a Nous Portal model but the Portal image backend is not "
                f"available. Pick another model via `hermes tools` → Image Generation."))
    model_id, _meta = _resolve_fal_model()
    return _ImageRoute("fal", None, None, model_id)


def _confine_source_images(image_url, reference_image_urls, task_id, *, permitted: tuple = ("image",)):
    """Resolve path-like sources to ``data:`` URLs under a non-local terminal backend.

    Routes through ``tools.image_source`` (in-sandbox exec-read, media-cache host reads,
    credential guard) so generation obeys the same confinement as vision. URLs/data: pass
    through; on the local backend only a path that misses by an invisible character is rewritten to
    its on-disk spelling. Returns ``(image_url, reference_image_urls, error_json_or_None)``.
    """
    from tools.image_source import _is_local_terminal_backend, local_source_spelling
    if _is_local_terminal_backend():  # never in a hosted scope, whose sources are its sandbox's
        # Providers open local paths themselves: hand them the on-disk spelling of a name the
        # model retyped with a plain space (macOS screenshot names carry U+202F before AM/PM).
        if isinstance(reference_image_urls, (list, tuple)):
            reference_image_urls = [local_source_spelling(r) for r in reference_image_urls]
        return local_source_spelling(image_url), reference_image_urls, None
    from tools.image_source import ImageResolutionError, resolve_local_source_to_data_url

    def resolve(ref):
        return run_async(resolve_local_source_to_data_url(ref, task_id, permitted=permitted))
    try:
        if isinstance(image_url, str) and image_url.strip():
            image_url = resolve(image_url)
        if isinstance(reference_image_urls, (list, tuple)):
            reference_image_urls = [resolve(r) if isinstance(r, str) else r for r in reference_image_urls]
    except ImageResolutionError as exc:
        return image_url, reference_image_urls, _provider_error(
            f"Could not read source image: {exc}", type(exc).__name__)
    return image_url, reference_image_urls, None


def _handle_image_generate(args, **kw):
    prompt = args.get("prompt", "")
    if not prompt:
        return tool_error("prompt is required for image generation")
    aspect_ratio = args.get("aspect_ratio", DEFAULT_ASPECT_RATIO)
    upscale = args.get("upscale")
    task_id = kw.get("task_id")
    # Confinement chokepoint BEFORE any dispatch: every route receives sandbox-confined bytes.
    image_url, reference_image_urls, confine_error = _confine_source_images(
        args.get("image_url"), args.get("reference_image_urls"), task_id)
    if confine_error is not None:
        return confine_error
    # One routing decision and one brief snapshot: the guard checks exactly the route that runs.
    # Resolving some routes consults an authenticated catalog. Do it lazily, after
    # reading the brief, and reuse that same route for the dispatch below.
    resolve = cache(_resolve_image_route)
    pinned, brief_block = image_brief.generation_decision(lambda: _route_shapes(resolve()))
    if brief_block is not None:
        return tool_error(brief_block)
    route = resolve()
    aspect_ratio = (pinned or {}).get("shape") or aspect_ratio
    if pinned and route.kind == "fal" and not _fal_matches_pin(route, pinned, edit=bool(image_url or reference_image_urls)):
        return tool_error("This image request cannot use the confirmed size. Nothing was generated. "
                          "Review the model and input with the user before trying again.")
    # Order matters: explicit plugin provider, then the model-driven managed gateways (Krea /
    # Portal — only under the "nous"/unset selection, so BYO/direct FAL stays untouched), then FAL.
    sources = dict(image_url=image_url, reference_image_urls=reference_image_urls,
                   upscale=upscale if isinstance(upscale, bool) else None)
    controls = {name: args[name] for name in _CREATIVE_CONTROL_PARAMS if name in args}
    # A confirmed brief pins the backend AND model the guard just checked: the exact model is passed
    # (no plugin default-chain fallback) and no automatic fallback may render elsewhere.
    raw = _dispatch_to_plugin_provider(prompt, aspect_ratio, controls=controls or None, route=route,
                                       model=route.model if pinned is not None else None, confirmed_send=False, **sources)
    if raw is None:
        raw = _maybe_route_managed_model(prompt, aspect_ratio, controls=controls or None, route=route, **sources)
        if raw is not None and pinned is None:
            raw = _fall_back_to_fal(raw, prompt, aspect_ratio, sources)
    if raw is None:
        if pinned is not None and route.kind != "fal":
            return tool_error(
                f"The user's confirmed image brief targets {pinned.get('provider')} {pinned.get('model')}, "
                "which cannot run this request, and it will not fall back to FAL automatically. Nothing "
                "was generated. Ask the user to review it with `/image brief` and confirm (or clear) it.")
        raw = image_generate_tool(prompt, aspect_ratio, fal_model=route.model, **sources)
    return _postprocess_image_generate_result(raw, task_id=task_id)


def _fal_matches_pin(route: "_ImageRoute", pinned: dict, *, edit: bool) -> bool:
    """Check the actual edit or generation payload against the confirmed native size."""
    meta = FAL_MODELS[route.model]
    size_key = _SIZE_KEY_BY_STYLE.get(meta["size_style"])
    if not size_key or (edit and not meta.get("edit_endpoint")):
        return False
    payload = _build_payload(route.model, "", pinned["shape"], None, None, image_urls=[""] if edit else None)
    return str(payload.get(size_key)) == pinned["size"]


def _fall_back_to_fal(raw: str, prompt: str, aspect_ratio: str, sources: dict[str, Any]) -> str:
    """Rerun a managed Krea request on FAL's default model when Krea refused it before creating a job.

    Only the Krea plugin marks a failure ``fallback_eligible``, and only when the submit provably never
    created a job: a job that exists has already been authorized for billing and may still complete.
    Source images never fall back; FAL would route them to an edit endpoint with different semantics."""
    try:
        result = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(result, dict) or result.get("success") or not result.get("fallback_eligible"):
        return raw
    if sources.get("image_url") or sources.get("reference_image_urls"):
        return raw
    from plugins.image_gen.krea import fallback_to_fal_enabled
    if not fallback_to_fal_enabled():
        return raw
    logger.warning("Managed Krea refused the request before starting a job; falling back to FAL: %s", result.get("error"))
    fal_result = json.loads(image_generate_tool(prompt, aspect_ratio, upscale=sources.get("upscale"), fal_model=DEFAULT_MODEL))
    note = (f"Krea was unavailable, so this image was generated on FAL ({DEFAULT_MODEL}) instead."
            if fal_result.get("success") else
            f"Krea was unavailable and the fallback to FAL ({DEFAULT_MODEL}) also failed.")
    if fal_result.get("upscaled"):
        note += f" The upscale ran on FAL's {UPSCALER_MODEL}, not Krea Enhance."
    fal_result.update(
        provider="fal", model=DEFAULT_MODEL, fallback_from="krea", fallback_reason=result.get("error"), note=note)
    return json.dumps(fal_result)


# --- Dynamic schema — reflect the active backend's image-to-image capability ---
# Advertising edit capability up front saves a wasted turn. Memoized by config.yaml mtime in
# tools.schemas.get_tool_definitions(), so it rebuilds on switch.
FAL_PROVIDER_LABEL = "FAL.ai"  # the in-tree FAL path's provider name in capabilities and brief pins
FAL_PROVIDER_ID = "fal"  # stable id of the in-tree FAL path (direct key or managed FAL gateway)
_NO_CAPABILITIES = {"modalities": ["text"], "max_reference_images": 0, "supports_upscale": False}


def _plugin_capabilities(provider) -> dict[str, Any]:
    try:
        caps = provider.capabilities() or {}
    except Exception:  # third-party plugin code
        logger.debug("image_gen plugin capabilities() failed", exc_info=True)
        return {}
    return caps if isinstance(caps, dict) else {}


def _route_shapes(route: "_ImageRoute") -> dict[str, Any]:
    """``provider``, ``provider_id``, ``model`` and ``shapes`` (semantic shape -> native size) of ``route``."""
    info = _route_capabilities(route)
    if route.kind == "fal":
        meta = FAL_MODELS.get(route.model) or _resolve_fal_model()[1]
        shapes = {k: str(v) for k, v in meta["sizes"].items() if k in VALID_ASPECT_RATIOS}
    else:
        declared = _plugin_capabilities(route.provider).get("aspect_ratios") if route.provider else None
        if isinstance(declared, dict):
            shapes = {k: str(v) for k, v in declared.items() if k in VALID_ASPECT_RATIOS}
        elif isinstance(declared, (list, tuple)):
            shapes = {k: "" for k in declared if k in VALID_ASPECT_RATIOS}
        else:  # undeclared: the brief falls back to "every shape" at the provider's own size
            shapes = {k: "" for k in VALID_ASPECT_RATIOS}
    return {"provider": info.get("provider", ""), "provider_id": info.get("provider_id", ""),
            "model": info.get("model", ""), "shapes": shapes}


def active_image_shapes() -> dict[str, Any]:
    """``provider``, ``provider_id`` (stable backend id), ``model`` (the exact model the next call runs)
    and ``shapes`` (semantic shape -> native size) of the active backend.

    FAL reads the model's catalog size table. A plugin declares ``aspect_ratios`` in
    ``capabilities()`` (a list of shapes, or a shape -> native size mapping); undeclared means
    every shape is accepted at the provider's own size (shown as ``""``). Never raises.
    """
    return _route_shapes(_resolve_image_route())


def _route_capabilities(route: "_ImageRoute") -> dict[str, Any]:
    """Capabilities of ``route``'s backend/model. Fail-closed: an undeclared capability is absent."""
    info: dict[str, Any] = dict(_NO_CAPABILITIES)
    info["provider_id"] = route.provider_id
    if route.kind != "fal":
        provider = route.provider
        info["model"] = route.model
        if provider is None:  # selected plugin missing: dispatch refuses, never renders elsewhere
            info["provider"] = route.plugin or ""
            return info
        caps = _plugin_capabilities(provider)
        info["provider"] = provider.display_name
        if caps.get("modalities"):
            info["modalities"] = list(caps["modalities"])
        if caps.get("max_reference_images"):
            info["max_reference_images"] = int(caps["max_reference_images"])
        if caps.get("max_source_images"):
            info["max_source_images"] = int(caps["max_source_images"])
        # Plugins opt in explicitly; absent = no upscale param.
        info["supports_upscale"] = bool(caps.get("supports_upscale"))
        if caps.get("creative_controls"):
            info["creative_controls"] = list(caps["creative_controls"])
        if caps.get("source_image_role") == "style":
            info["source_image_role"] = "style"
        return info
    meta = FAL_MODELS.get(route.model) or _resolve_fal_model()[1]
    can_edit = bool(meta.get("edit_endpoint"))
    info["provider"] = FAL_PROVIDER_LABEL
    info["model"] = meta.get("display", route.model)
    info["modalities"] = ["text", "image"] if can_edit else ["text"]
    info["max_reference_images"] = int(meta.get("max_reference_images") or 1) if can_edit else 0
    # The FAL catalog cap counts image_url too (same meaning as a plugin's ``max_source_images``).
    info["max_source_images"] = info["max_reference_images"]
    # Clarity is available on request for ANY catalog model (``upscale`` is only the default).
    info["supports_upscale"] = True
    return info


def _active_image_capabilities() -> dict[str, Any]:
    """Best-effort capabilities of the active backend/model (the route dispatch takes); never raises."""
    try:
        return _route_capabilities(_resolve_image_route())
    except Exception:
        logger.debug("image_gen capability resolution failed", exc_info=True)
        return dict(_NO_CAPABILITIES)



def _pinned_edit_state(route: "_ImageRoute") -> dict[str, Any]:
    """``pinned_edit_target`` for an already-resolved ``route`` (one decision for check and dispatch)."""
    caps = _route_capabilities(route)
    reason = None
    if route.error or (route.kind != "fal" and route.provider is None):
        reason = "provider_not_registered"
    elif "image" not in caps.get("modalities", ()) or caps.get("source_image_role") == "style":
        reason = "edit_unsupported"
    elif route.kind == "fal" and (_read_image_gen_key("model") or "") not in ("", *FAL_MODELS):
        # An unknown configured FAL model silently falls back to the default: never edit on a stand-in.
        reason = "edit_unsupported"
    elif route.recipient is not None and _recipient_wire(route.recipient) is None:
        # A bound endpoint that cannot be shown safely (or failed to bind) is never confirmable.
        reason = "recipient_unsupported"
    return {"target": {"provider_id": route.provider_id, "provider": caps.get("provider", ""),
                       "model": caps.get("model", ""), "recipient": _recipient_wire(route.recipient)},
            "supports_edit": reason is None, "reason": reason,
            "removal_mask": _removal_mask(route) if reason is None else None}


REMOVAL_MASK_FORMAT = "alpha-transparent"  # PNG whose fully transparent pixels mark the area to remove
MAX_MASK_PIXELS = 16_000_000


def _removal_mask(route: "_ImageRoute") -> Optional[dict[str, Any]]:
    """``{format, max_pixels}`` when ``route`` explicitly declares a mask edit for ITS model, else ``None``.

    Only an explicit plugin provider qualifies (FAL and the managed gateways never take a mask): its
    ``capabilities()["removal_mask"]`` must name this format and list ``route.model`` in ``models``.
    Fail-closed: anything undeclared or malformed is ``None``."""
    if route.kind != "plugin" or route.provider is None or route.error:
        return None
    declared = _plugin_capabilities(route.provider).get("removal_mask")
    if not isinstance(declared, dict) or declared.get("format") != REMOVAL_MASK_FORMAT:
        return None
    models = declared.get("models")
    if not isinstance(models, (list, tuple)) or route.model not in models:
        return None
    return {"format": REMOVAL_MASK_FORMAT, "max_pixels": MAX_MASK_PIXELS}


def pinned_edit_target() -> dict[str, Any]:
    """The one backend a pinned-correction edit would run on, and whether it can edit images.

    Reads the same :func:`_resolve_image_route` decision dispatch uses (effective model included).
    ``target`` is what the user confirms; :func:`run_confirmed_edit` runs only on an equal target.
    A configured plugin that is not registered reports ``provider_not_registered``. Never raises."""
    try:
        return _pinned_edit_state(_resolve_image_route())
    except Exception:  # third-party plugin code behind route/capability resolution
        logger.warning("Pinned edit target resolution failed", exc_info=True)
        return {"target": {"provider_id": "", "provider": "", "model": "", "recipient": None},
                "supports_edit": False, "reason": "provider_not_registered", "removal_mask": None}


def _edit_refusal(error: str, error_type: str) -> dict[str, Any]:
    return {"success": False, "image": None, "error": error, "error_type": error_type}


def run_confirmed_edit(target: dict[str, Any], prompt: str, image_path: str, aspect_ratio: str,
                       mask_path: Optional[str] = None) -> dict[str, Any]:
    """Edit ``image_path`` on exactly ``target``, in the caller's profile scope.

    Resolves the route ONCE, re-checks it against ``target`` and dispatches on that same route with
    its effective model passed explicitly (``_brief_model`` too, for providers that re-read config),
    so a profile/backend/model change refuses as ``stale_target`` and nothing can substitute another
    model or backend: no managed Krea->FAL fallback, no xAI edit-model swap, no provider default.
    A confirmed image brief that blocks generation, or pins another backend/model, refuses as
    ``brief_blocked`` (a confirmed brief that still matches passes: it pins this same route).
    Every refusal happens before any provider call.

    ``mask_path`` (an alpha-transparent PNG the size of ``image_path``) runs a masked edit, only on
    a route whose ``removal_mask`` is declared for its model; otherwise ``mask_unsupported`` before
    any call. The provider gets it as ``mask_url`` and must report ``mask_applied`` back: a result
    without it was not a masked edit and is returned as ``not_a_masked_edit`` (no retry, no fallback)."""
    route = _resolve_image_route()
    current = _pinned_edit_state(route)
    if current["target"] != target or not current["supports_edit"]:
        return _edit_refusal("The image backend changed before the edit ran.", "stale_target")
    if mask_path is not None and current["removal_mask"] is None:
        return _edit_refusal("This image backend cannot edit with a mask.", "mask_unsupported")
    _pinned, brief_block = image_brief.generation_decision(lambda: _route_shapes(route))
    if brief_block is not None:
        return _edit_refusal(brief_block, "brief_blocked")
    if mask_path is not None:  # _removal_mask admits explicit plugin routes only
        raw = _dispatch_to_plugin_provider(prompt, aspect_ratio, image_url=image_path, route=route,
                                           model=route.model, mask_url=mask_path, confirmed_send=True)
        result = json.loads(_postprocess_image_generate_result(raw)) if raw else {}
        if result.get("success") and result.get("mask_applied") is not True:
            return _edit_refusal("The backend did not apply the mask.", "not_a_masked_edit")
        return result or _edit_refusal("The image backend changed before the edit ran.", "stale_target")
    if route.kind == "fal":
        raw = image_generate_tool(prompt, aspect_ratio, image_url=image_path, fal_model=route.model)
    elif route.kind == "plugin":
        raw = _dispatch_to_plugin_provider(prompt, aspect_ratio, image_url=image_path, route=route,
                                           model=route.model, confirmed_send=True)
    else:
        raw = _maybe_route_managed_model(prompt, aspect_ratio, image_url=image_path, route=route)
    if raw is None:  # unreachable for a resolved route; fail closed rather than fall through
        return _edit_refusal("The image backend changed before the edit ran.", "stale_target")
    return json.loads(_postprocess_image_generate_result(raw))


# Param snippets assembled per-capability by _build_dynamic_image_schema.
_IMAGE_URL_PARAM = {
    "type": "string",
    "description": (
        "Source image to edit/transform (image-to-image). A public URL or "
        "an absolute local file path from the conversation. Omit for "
        "text-to-image."
    ),
}

# Creative-control vocabulary (Krea 2 and Krea 3 today); a provider advertises the names it honors
# via ``capabilities()["creative_controls"]`` and only those reach the schema and its ``generate()``.
_CREATIVE_CONTROL_PARAMS = {
    "creativity": {
        "type": "string", "enum": ["raw", "low", "medium", "high"],
        "description": "Prompt expansion: raw (none), low, medium or high.",
    },
    "thinking": {
        "type": "string", "enum": ["fast", "high"],
        "description": "How much the model plans before generating: fast (default) or high for complex multi-step edits.",
    },
    "resolution": {
        "type": "string", "enum": ["1K", "2K"],
        "description": "Output size: 1K (default) or 2K when small text or fine detail matters.",
    },
    "intensity": {
        "type": "integer", "minimum": -100, "maximum": 100,
        "description": "Style intensity, -100 muted to 100 highly stylized. 0 neutral.",
    },
    "complexity": {
        "type": "integer", "minimum": -100, "maximum": 100,
        "description": "Composition density, -100 minimal to 100 dense. 0 neutral.",
    },
    "movement": {
        "type": "integer", "minimum": -100, "maximum": 100,
        "description": "Motion in the scene, -100 static to 100 dynamic. 0 neutral.",
    },
}

_STYLE_PROMPT_PARAM = {
    "type": "string",
    "description": (
        "The subject and scene to generate. Be detailed and descriptive; "
        "reference images supply only the look."
    ),
}

_STYLE_IMAGE_URL_PARAM = {
    "type": "string",
    "description": (
        "Style reference: its look is copied, the image itself is not edited. "
        "A public URL or an absolute local file path. Describe the subject in "
        "the prompt. Omit for text-to-image."
    ),
}

_UPSCALE_PARAM = {
    "type": "boolean",
    "description": (
        "Post-generation high-resolution pass (~2x, extra cost/latency), "
        "off by default. A creative enhancer that can alter fine detail "
        "(rendered text, faces) — use only when resolution matters more "
        "than fidelity."
    ),
}


def _build_dynamic_image_schema() -> dict[str, Any]:
    """Render description AND params from the active model's capabilities; args it cannot
    honor are NOT advertised (the handler still accepts them for replay compat)."""
    base_desc = (
        "{lead} {edit_clause}Use this rather than calling image APIs or scripts directly. "
        "Returns the result in the `image` field — a URL or an absolute "
        "file path; reference it in your response using the current "
        "platform's file-delivery convention."
    )
    info = _active_image_capabilities()
    max_refs = int(info.get("max_reference_images") or 0)
    # ``max_source_images`` is a combined cap (image_url + references). The array keeps the full
    # reference cap because references alone may fill it; the handler enforces the combined total.
    max_total = int(info.get("max_source_images") or 0)
    can_edit = "image" in set(info.get("modalities") or ["text"])
    static_props = IMAGE_GENERATE_SCHEMA["parameters"]["properties"]
    properties: dict[str, Any] = {
        "prompt": static_props["prompt"], "aspect_ratio": static_props["aspect_ratio"]}
    style_refs = info.get("source_image_role") == "style"
    if can_edit:
        if style_refs:
            lead = "Generate images, optionally styled on reference images, via configured model."
            edit_clause = "Pass style references in image_url. "
            properties["prompt"] = _STYLE_PROMPT_PARAM
            properties["image_url"] = _STYLE_IMAGE_URL_PARAM
            refs_desc = "More style references. URLs or absolute local paths."
        else:
            lead = ("Generate or edit images (with reference images) using the configured model."
                    if max_refs > 1 else "Generate or edit images using the configured image model.")
            edit_clause = "Pass image_url to edit / transform an existing image. "
            properties["image_url"] = _IMAGE_URL_PARAM
            refs_desc = (
                "Additional reference images (style, "
                "character, or composition) guiding an edit. URLs or "
                "absolute local paths."
            )
        if max_refs > 1:
            if max_total:
                refs_desc += (f" At most {max_total} images in total, counting image_url "
                              f"(without image_url, up to {min(max_refs, max_total)} references).")
            properties["reference_image_urls"] = {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": max_refs,
                "description": refs_desc,
            }
    else:
        lead = "Generate images from text with the configured model (it cannot edit images)."
        edit_clause = ""
    if info.get("supports_upscale"):
        properties["upscale"] = _UPSCALE_PARAM
    for name in info.get("creative_controls") or []:
        if name in _CREATIVE_CONTROL_PARAMS:
            properties[name] = _CREATIVE_CONTROL_PARAMS[name]
    return {"description": base_desc.format(lead=lead, edit_clause=edit_clause),
            "parameters": {"type": "object", "properties": properties, "required": ["prompt"]}}


registry.register(
    name="image_generate", toolset="image_gen", schema=IMAGE_GENERATE_SCHEMA,
    handler=_handle_image_generate, check_fn=check_image_generation_requirements, requires_env=[],
    is_async=False,   # sync fal_client API to avoid "Event loop is closed" in gateway
    emoji="🎨", dynamic_schema_overrides=_build_dynamic_image_schema,
    # Advertised only for providers that support them, but always read by the handler.
    compat_args=("image_url", "reference_image_urls", "upscale", *_CREATIVE_CONTROL_PARAMS),
)
