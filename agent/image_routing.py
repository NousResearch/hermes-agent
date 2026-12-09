"""Routing helpers for inbound user-attached images.

``native`` attaches images as OpenAI-style ``image_url`` parts; ``text`` runs
``vision_analyze`` up-front and prepends the lossy description (right for
non-vision models). :func:`decide_image_input_mode` picks once per turn from
``agent.image_input_mode`` (``auto`` | ``native`` | ``text``): in ``auto`` an
explicit ``auxiliary.vision`` backend forces ``text`` even for vision-capable
main models (``native`` is the absolute override); else ``supports_vision``
(config override or catalog) decides. ``vision_analyze`` stays a tool regardless.
"""

from __future__ import annotations

import base64
import logging
import mimetypes
import os
import re
from contextlib import suppress
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Tuple

if TYPE_CHECKING:
    from agent.model_metadata_auth import ProbeAuth

logger = logging.getLogger(__name__)


_VALID_MODES = frozenset({"auto", "native", "text"})
_VALID_VIDEO_MODES = frozenset({"auto", "native", "auxiliary"})
_VIDEO_MODE_ALIASES = {"text": "auxiliary"}
_GEMINI_NATIVE_VIDEO_PROVIDERS = frozenset({"google", "gemini", "google-gemini", "google-ai-studio", "google-vertex-gemini", "solstice"})
_ANTHROPIC_PDF_PROVIDERS = frozenset({"anthropic", "claude", "claude-oauth", "claude-code"})


# Extensions extract_image_refs() auto-attaches. Documents/archives are excluded:
# the gateway routes them via send_document and a PDF must never become a vision part.
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff", ".tif", ".heic")
_IMAGE_EXT_PATTERN = "|".join(e.lstrip(".") for e in _IMAGE_EXTS)

# Absolute / home-relative local image path. Matches the same shape gateway's
# extract_local_files() uses: anchors to ``~/``, ``/``, or a Windows drive
# (``C:\``), ignores matches inside URLs (the ``(?<![/:\w.])`` lookbehind), and
# case-insensitive on the extension.
_LOCAL_IMAGE_PATH_RE = re.compile(
    r"(?<![/:\w.])(?:~/|/|[A-Za-z]:[\\/])(?:[\w.\-]+[\\/])*[\w.\-]+\.(?:"
    + _IMAGE_EXT_PATTERN
    + r")\b",
    re.IGNORECASE,
)
_IMAGE_URL_RE = re.compile(
    r"https?://[^\s<>\"']+?\.(?:" + _IMAGE_EXT_PATTERN + r")(?:\?[^\s<>\"']*)?", re.IGNORECASE,
)
_CODE_SPAN_RES = (re.compile(r"```[^\n]*\n.*?```", re.DOTALL), re.compile(r"`[^`\n]+`"))


def _matches_outside_code(pattern: re.Pattern, text: str) -> Iterable[str]:
    """Yield ``pattern`` matches whose start is not inside a fenced block or inline backticks."""
    spans = [(m.start(), m.end()) for p in _CODE_SPAN_RES for m in p.finditer(text)]
    return (m.group(0) for m in pattern.finditer(text) if not any(s <= m.start() < e for s, e in spans))


def _existing_file(candidate: str) -> Optional[str]:
    """Normalized path when it is a regular file; None otherwise (incl. OSError on pathological input).
    The return value is the OS-canonical spelling of the real file (same norm class as
    ``str(Path(...))``), so callers can compare it against actual paths — ``~`` expansion
    alone would leave the textual ``/`` separators of the source text in place on Windows."""
    expanded = os.path.expanduser(candidate)
    try:
        return os.path.normpath(expanded) if os.path.isfile(expanded) else None
    except OSError:
        return None


def extract_image_refs(text: str) -> tuple[list[str], list[str]]:
    """Scan free-form text for image references → ``(local_paths, urls)``, each
    ordered and deduplicated. Local paths must exist as files; URLs are not
    validated (the provider fetches them). Code spans are skipped so pasted
    snippets aren't live attachments (mirrors ``BaseAdapter.extract_local_files``)."""
    if not isinstance(text, str) or not text:
        return [], []
    local_paths = dict.fromkeys(
        p for p in map(_existing_file, _matches_outside_code(_LOCAL_IMAGE_PATH_RE, text)) if p
    )
    # Trailing punctuation is almost certainly prose ("see https://x/a.png.").
    urls = dict.fromkeys(u.rstrip(".,;:!?)]>") for u in _matches_outside_code(_IMAGE_URL_RE, text))
    return list(local_paths), list(urls)


_BOOL_TOKENS = {
    **dict.fromkeys(("true", "yes", "on", "1"), True),
    **dict.fromkeys(("false", "no", "off", "0"), False),
}


def _coerce_capability_bool(raw: Any) -> Optional[bool]:
    """Strict boolean coercion for capability overrides: real bools, 0/1 and YAML
    boolean tokens only; anything else is None so the caller falls through to
    models.dev. ``bool("false")`` is True, so a quoted ``supports_vision: "false"``
    would otherwise silently enable native routing on a model that can't handle it."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return bool(raw) if raw in (0, 1) else None
    return _BOOL_TOKENS.get(raw.strip().lower()) if isinstance(raw, str) else None


def _dict_or_empty(raw: Any) -> dict[str, Any]:
    return raw if isinstance(raw, dict) else {}


def _clean_str(raw: Any) -> str:
    return str(raw or "").strip()


def _runtime_main(key: str) -> Any:
    """Context-local credential source or stripped runtime text; "" when unavailable."""
    try:
        from agent.auxiliary_client import _runtime_main_value

        value = _runtime_main_value(key)
        return value if key == "api_key" else _clean_str(value)
    except Exception:
        return ""


_VISION_KEYS = ("supports_vision", "vision")


def _model_supports_vision_override(models_cfg: Any, model: str, keys: tuple[str, str] = _VISION_KEYS) -> Optional[bool]:
    """Per-model ``supports_vision`` (or ``vision`` alias; *keys* names another capability) from a ``models`` mapping."""
    per_model = _dict_or_empty(_dict_or_empty(models_cfg).get(model))
    return _coerce_capability_bool(per_model.get(keys[0], per_model.get(keys[1])))


def _custom_provider_entries(cfg: dict[str, Any], names: Iterable[str]) -> Iterable[dict[str, Any]]:
    """Yield legacy ``custom_providers`` entries matching ``names`` (case-insensitive);
    ``names`` is the outer loop so list order cannot let a persisted default shadow the live route."""
    entries = _custom_provider_list(cfg)
    for wanted in (n.strip().lower() for n in names):
        yield from (e for e in entries if _clean_str(e.get("name")).lower() == wanted)


def _custom_provider_list(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Dict entries of the legacy ``custom_providers`` list (empty when absent/malformed)."""
    raw = cfg.get("custom_providers")
    return [e for e in raw if isinstance(e, dict)] if isinstance(raw, list) else []


def _capability_override(
    cfg: Optional[dict[str, Any]],
    provider: str,
    model: str,
    *,
    key: str,
    alias: str,
    requested_provider: str = "",
) -> Optional[bool]:
    """Resolve a user-declared boolean capability override (``model.<key>`` → ``providers.<p>.models.<m>``
    → legacy ``custom_providers[].models.<m>``); None when unset."""
    if not isinstance(cfg, dict):
        return None
    model_cfg = _dict_or_empty(cfg.get("model"))
    top = _coerce_capability_bool(model_cfg.get(key))
    if top is not None:
        return top

    candidates: list[str] = []
    for raw_candidate in (requested_provider, provider, model_cfg.get("provider")):
        candidate = _clean_str(raw_candidate)
        if not candidate:
            continue
        candidates.append(candidate)
        if candidate.startswith("custom:") and candidate[len("custom:"):]:
            candidates.append(candidate[len("custom:"):])
    candidates = list(dict.fromkeys(candidates))

    providers_cfg = _dict_or_empty(cfg.get("providers"))
    model_maps = [_dict_or_empty(providers_cfg.get(p)).get("models") for p in candidates]
    model_maps += [entry.get("models") for entry in _custom_provider_entries(cfg, candidates)]
    keys = (key, alias)
    return next((v for v in (_model_supports_vision_override(m, model, keys) for m in model_maps) if v is not None), None)


def _supports_vision_override(
    cfg: Optional[dict[str, Any]],
    provider: str,
    model: str,
    *,
    requested_provider: str = "",
    keys: tuple[str, str] = _VISION_KEYS,
) -> Optional[bool]:
    """Resolve user-declared vision capability (or the one *keys* names) from config.yaml; None when unset."""
    return _capability_override(
        cfg, provider, model, key=keys[0], alias=keys[1], requested_provider=requested_provider,
    )


def _resolve_inference_value(
    cfg: Optional[dict[str, Any]],
    provider: str,
    key: str,
    *,
    runtime_ok: Callable[[str], bool],
) -> str:
    """``base_url`` / ``api_key`` of the active inference provider. Order: runtime
    value (when ``runtime_ok`` accepts it) → ``model.<key>`` → ``providers.<name>.<key>``
    → ``custom_providers[].<key>``, ``<name>`` covering the provider and
    ``model.provider`` in both bare and ``custom:``-prefixed forms."""
    runtime = _runtime_main(key)
    # A declared source owns authentication even when its mint fails.
    if key == "api_key":
        from agent.command_token_source import materialize_probe_api_key
        if callable(runtime):
            return materialize_probe_api_key(runtime)
        runtime = materialize_probe_api_key(runtime)
    if runtime and runtime_ok(runtime):
        return runtime
    return _config_inference_value(cfg, provider, key)


def _config_inference_value(cfg: Optional[dict[str, Any]], provider: str, key: str) -> str:
    """The config half of :func:`_resolve_inference_value`: ``model.<key>``, then the entries."""
    if not isinstance(cfg, dict):
        return ""
    value = _clean_str(_dict_or_empty(cfg.get("model")).get(key))
    if value:
        return value
    return next((v for v in (_clean_str(e.get(key)) for e in _inference_entries(cfg, provider)) if v), "")


def _inference_entries(cfg: dict[str, Any], provider: str) -> list[dict[str, Any]]:
    """Enabled ``providers:`` then legacy ``custom_providers:`` entries named by the provider or
    ``model.provider`` (bare or ``custom:``-prefixed, any case, as the runtime matches them), in a
    fixed order so one config always resolves the same entry."""
    from hermes_cli.config import is_provider_enabled

    names: list[str] = []
    for p in filter(None, (provider, _clean_str(_dict_or_empty(cfg.get("model")).get("provider")))):
        p = p.lower()
        names += [p, p.split(":", 1)[1] if p.startswith("custom:") else f"custom:{p}"]
    names = list(dict.fromkeys(names))
    providers_cfg = _dict_or_empty(cfg.get("providers"))
    entries = [e for n in names for k, e in providers_cfg.items() if isinstance(k, str) and k.strip().lower() == n]
    entries += _custom_provider_entries(cfg, names)
    unique = {id(e): e for e in entries if isinstance(e, dict) and is_provider_enabled(e)}
    return list(unique.values())


def _resolve_inference_base_url(cfg: Optional[dict[str, Any]], provider: str) -> str:
    """Best-effort base URL for the active inference provider; the runtime value is
    only trusted when it belongs to the requested provider (or none was requested)."""
    return _resolve_inference_value(cfg, provider, "base_url", runtime_ok=lambda _: _runtime_serves(provider))


def _runtime_serves(provider: str) -> bool:
    """True when the bound runtime belongs to *provider* (or none was requested)."""
    requested = _canonical_provider(provider)
    return not requested or requested == _canonical_provider(_runtime_main("provider"))


def _resolve_inference_api_key(cfg: Optional[dict[str, Any]], provider: str) -> str | ProbeAuth:
    """Best-effort API key, resolved like :func:`_resolve_inference_base_url` so it
    matches the base URL actually probed; otherwise the local server-type probe hits
    a keyed remote endpoint without Authorization and sprays 401s on every image turn.

    The live runtime's key comes first when the runtime belongs to *provider* (its URL is the one
    probed then); a credential source there owns authentication, so its failed mint sends no saved
    key either. For the configured ``model.base_url`` the key is the one the
    runtime resolver picks for it (:func:`main_endpoint_key_for`: a pool or ``providers:`` entry
    owning the route before ``model.key_env``, "" where the runtime sends none). For a URL taken from a
    providers entry its key and headers are final. Otherwise ``model.api_key``, then the providers blocks. See #89863.
    """
    if _runtime_serves(provider):
        runtime_key = _resolve_inference_value(None, provider, "api_key", runtime_ok=lambda _: True)
        if runtime_key or callable(_runtime_main("api_key")):
            return runtime_key
    if not isinstance(cfg, dict):
        return ""
    from hermes_cli.runtime_provider_custom import _is_model_base_url, main_endpoint_key_for
    base_url, model_cfg = _resolve_inference_base_url(cfg, provider), _dict_or_empty(cfg.get("model"))
    if _is_model_base_url(model_cfg, base_url):
        return main_endpoint_key_for(model_cfg, base_url)
    # A key declared on one entry is only for that entry's endpoint, never another entry's URL.
    owner = next((e for e in _inference_entries(cfg, provider) if _clean_str(e.get("base_url"))), None)
    if owner is not None and _clean_str(owner.get("base_url")) == base_url:
        from agent.model_metadata_auth import ProbeAuth
        from hermes_cli.config_providers import normalize_extra_headers

        return ProbeAuth(_entry_probe_key(cfg, owner, base_url), normalize_extra_headers(owner.get("extra_headers")))
    return _config_inference_value(cfg, provider, "api_key")


def _entry_probe_key(cfg: dict[str, Any], owner: dict[str, Any], base_url: str) -> str:
    """Keep the named route's pool and host-paired defaults without borrowing a sibling's key."""
    from hermes_cli.runtime_provider_custom import _named_entry_key, _named_entry_probe_key, _owning_entry, _rp

    rp = _rp()
    slug = next((k for k, row in _dict_or_empty(cfg.get("providers")).items() if row is owner), None)
    name = _clean_str(slug or owner.get("name"))
    from hermes_cli.config import is_provider_enabled
    from hermes_cli.config_providers import _normalize_custom_provider_entry

    owner = _normalize_custom_provider_entry(owner, provider_key=slug or "") or owner
    legacy = [row for row in _custom_provider_list(cfg) if is_provider_enabled(row)]
    with rp.frozen_runtime_config({**cfg, "custom_providers": legacy}):
        # The pool resolver checks the URL but can find a same-named legacy row
        # first. Only use a pool when both endpoint and entry identity match.
        route = _owning_entry(rp, base_url, name)
        if route and route == owner:
            return _named_entry_probe_key(rp, route, base_url) or ""
    # Ambiguous pool ownership doesn't invalidate a default paired with this URL.
    key = _named_entry_key(rp, owner, base_url, name)
    return key if isinstance(key, str) else ""


def _should_probe_ollama_vision(provider: str, base_url: str, api_key: str | ProbeAuth = "") -> bool:
    """True when the active provider likely fronts a local Ollama server. Fingerprint
    probing is only valid for LOCAL endpoints: remote OpenAI-compatible APIs (sglang,
    vLLM) expose Ollama-compat routes that can misidentify, and probing them without
    an api_key returns 401 on every leg."""
    if _clean_str(provider).lower() == "ollama":
        return True
    if not base_url:
        return False
    try:
        from agent.model_metadata import detect_local_server_type
        from agent.process_transport import is_local_server

        # Forward the key: an unauthorized probe can never produce a positive verdict.
        return is_local_server(base_url, provider) and detect_local_server_type(base_url, api_key=api_key) == "ollama"
    except Exception:
        return False


def _coerce_mode(raw: Any) -> str:
    """Normalize a config value into one of the valid modes (default ``auto``)."""
    mode = raw.strip().lower() if isinstance(raw, str) else ""
    return mode if mode in _VALID_MODES else "auto"


def _explicit_aux_vision_override(cfg: Optional[dict[str, Any]]) -> bool:
    """True when the user configured a specific ``auxiliary.vision`` backend — the
    de-facto image route in ``auto`` mode even when the main model has native vision.
    ``auto``/empty provider with no model and no base_url is not explicit."""
    vision = _dict_or_empty(_dict_or_empty(_dict_or_empty(cfg).get("auxiliary")).get("vision"))
    return bool(vision) and not (
        _clean_str(vision.get("provider")).lower() in {"", "auto"}
        and _clean_str(vision.get("model")).lower() in {"", "auto"}
        and not _clean_str(vision.get("base_url"))
    )


def _probe_managed_runtime(provider: str, model: str, cfg: Optional[dict[str, Any]]) -> Optional[bool]:
    """Managed local runtime verdict: the server receiving the image is the authority
    on whether it can see (its /props reports modalities). Cloud catalogs have never
    heard of a local GGUF, so without this every local model reads as text-only and
    screenshots detour to a cloud auxiliary."""
    from hermes_cli.local_runtime.capabilities import is_managed_provider, managed_model_supports_vision

    managed = is_managed_provider(provider, _resolve_inference_base_url(cfg, provider) or "")
    return managed_model_supports_vision(model) if managed else None


def _probe_models_dev(provider: str, model: str, cfg: Optional[dict[str, Any]]) -> Optional[bool]:
    """models.dev catalog verdict. ``allow_network=True`` on purpose: this runs only
    when an image needs routing, and the text-only-main guard depends on catalog
    data — a cold cache returning "unknown" would reintroduce attempting the call.
    The fetch is cached (4h TTL) and backoff-limited."""
    from agent.models_dev import get_model_capabilities

    # allow_network=True on purpose: vision-capability lookup runs when an image actually needs routing (not
    # per turn), and the #31179 text-only-main guard depends on catalog data — a cold cache returning
    # "unknown" would fall back to attempting the call and reintroduce the bug. This preserves the
    # historical network-on-cold-cache behavior for this one path; the fetch is cached (4h TTL) and
    # backoff-limited after failures.
    raw = _clean_str(provider)
    canonical = _canonical_provider(provider)
    if canonical == "openai-codex":
        # A Codex ``-900k`` id is a Hermes-side alias of its base slug; the catalog only knows the
        # base, so look that up. The runtime model id stays untouched (the transport owns wire
        # normalization); only the context budget needs evidence that the base extends (#102189).
        from agent.model_metadata import strip_codex_context_variant_suffix

        model = strip_codex_context_variant_suffix(model)
    # Keep the 3-argument call when no alias rewrite or inline model_overrides is present;
    # forward ``override_provider`` / ``config`` when needed so overrides resolve against the exact match.
    extra: dict[str, Any] = {}
    if raw and raw != canonical:
        extra["override_provider"] = raw
    if isinstance(cfg, dict) and "model_overrides" in cfg:
        extra["config"] = cfg
    caps = get_model_capabilities(canonical, model, allow_network=True, **extra)
    return None if caps is None else caps.supports_vision


def _probe_nous_catalog(provider: str, model: str, cfg: Optional[dict[str, Any]]) -> Optional[bool]:
    """Nous Portal ``/v1/models`` verdict (``architecture.input_modalities``). models.dev has no
    Nous catalog, so without this every Portal model reads as unknown and ``auto`` describes its
    images through the auxiliary vision model. Network on a cold cache for the same reason as
    :func:`_probe_models_dev`; the catalog is cached in memory and mirrored to disk."""
    if _canonical_provider(provider) != "nous":
        return None
    from hermes_cli.models_reasoning_caps import nous_catalog_url, nous_model_supports_vision

    # The catalog describes the Portal the saved credentials name; a run pointed at another
    # endpoint (``--base-url`` to staging or a proxy) gets no verdict from it, so it stays unknown.
    # Pass the un-canonicalized ``provider`` so alias-keyed ``providers.<alias>.base_url`` and
    # runtime entries still resolve to the live endpoint.
    base = _resolve_inference_base_url(cfg, provider).rstrip("/").removesuffix("/v1")
    if base and f"{base}/v1/models" != nous_catalog_url():
        return None
    return nous_model_supports_vision(model, allow_fetch=True)


def _probe_ollama(provider: str, model: str, cfg: Optional[dict[str, Any]]) -> Optional[bool]:
    """Ollama ``/api/show`` verdict for local endpoints (see :func:`_should_probe_ollama_vision`)."""
    base_url = _resolve_inference_base_url(cfg, provider)
    if not base_url and _clean_str(provider).lower() == "ollama":
        base_url = "http://localhost:11434/v1"
    api_key = _resolve_inference_api_key(cfg, provider)
    if not _should_probe_ollama_vision(provider, base_url, api_key=api_key):
        return None
    from agent.model_metadata import query_ollama_supports_vision

    return query_ollama_supports_vision(model, base_url, api_key=api_key)


# Capability probes after the config override, in priority order; each returns
# True/False or None (unknown → next probe). Exceptions are logged and treated as None.
_VISION_PROBES: tuple[tuple[str, Callable[..., Optional[bool]]], ...] = (
    ("managed-runtime caps lookup", _probe_managed_runtime),
    ("caps lookup", _probe_models_dev),
    ("nous catalog lookup", _probe_nous_catalog),
    ("ollama vision probe", _probe_ollama),
)


_NOUS_PROVIDER_ALIASES = frozenset({"nous", "nous-portal", "nousresearch"})


def _canonical_provider(provider: str) -> str:
    """Resolve config/CLI provider aliases (``claude-oauth``, ``aws-bedrock``, ``google-vertex``,
    ``commandcode-claude``, ``nous-portal``, mixed case) to the canonical Hermes provider id so
    downstream capability probes do not silently return unknown."""
    clean = _clean_str(provider)
    if not clean:
        return ""
    low = clean.lower()
    if low in _NOUS_PROVIDER_ALIASES:
        return "nous"
    # Providers already mapped directly in models.dev (e.g. "openai", "google", "kimi") must stay
    # exact rather than being redirected through aggregator aliases ("openai" -> "openrouter").
    with suppress(Exception):
        from agent.models_dev import PROVIDER_TO_MODELS_DEV

        if low in PROVIDER_TO_MODELS_DEV:
            return low
    with suppress(Exception):
        from providers import get_provider_profile

        profile = get_provider_profile(clean)
        # Never collapse local/runtime aliases (ollama, llamacpp, vllm) onto "custom":
        # downstream probes (_probe_managed_runtime, _probe_ollama) dispatch on those names.
        if profile is not None and profile.name and profile.name.lower() != "custom":
            return profile.name.lower()
    return low


def _lookup_supports_vision(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    requested_provider: str = "",
) -> Optional[bool]:
    """Return True/False if vision capability can be resolved, None if unknown.

    Order: config ``supports_vision`` override → :data:`_VISION_PROBES`
    (managed local runtime → models.dev catalog → Nous Portal catalog → Ollama probe). A plugin's
    per-model ``ProviderProfile.model_capabilities`` reaches this through the
    catalog probe. The provider-wide ``ProviderProfile.supports_vision`` flag is
    deliberately NOT consulted: it declares that tool-result messages may carry
    images (``tools.vision_tools``), not that every model on the provider can see
    user attachments — relays such as ``router`` set it for mixed catalogs.
    """
    # Named custom providers are canonicalized to ``provider="custom"``; the
    # original name lives in the context-local main runtime. Borrow it only on an
    # exact provider+model match so background/auxiliary lookups never take
    # another turn's identity.
    if (
        not requested_provider
        and _runtime_main("provider").lower() == _clean_str(provider).lower()
        and _runtime_main("model") == _clean_str(model)
    ):
        requested_provider = _runtime_main("requested_provider")

    override = _supports_vision_override(cfg, provider, model, requested_provider=requested_provider)
    if override is not None:
        return override
    canonical = _canonical_provider(provider)
    if canonical and canonical != _clean_str(provider):
        override = _supports_vision_override(cfg, canonical, model, requested_provider=requested_provider)
        if override is not None:
            return override
    if not canonical or not model:
        return None

    for label, probe in _VISION_PROBES:
        try:
            verdict = probe(provider, model, cfg)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("image_routing: %s failed for %s:%s — %s", label, provider, model, exc)
            continue
        if verdict is not None:
            return verdict
    return None


def decide_image_input_mode(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]],
    *,
    requested_provider: str = "",
) -> str:
    """Return ``"native"`` or ``"text"`` for the given turn (``cfg`` None behaves as
    auto; ``requested_provider`` is the identity before runtime canonicalization)."""
    mode_cfg = _coerce_mode(_dict_or_empty(_dict_or_empty(cfg).get("agent")).get("image_input_mode"))
    if mode_cfg != "auto":
        return mode_cfg
    if _explicit_aux_vision_override(cfg):  # auto: an explicit auxiliary.vision backend wins
        return "text"
    # Keep the three-argument call contract for callers/tests that replace the lookup hook.
    extra = {"requested_provider": requested_provider} if requested_provider else {}
    return "native" if _lookup_supports_vision(provider, model, cfg, **extra) is True else "text"


def _coerce_video_mode(raw: Any) -> str:
    """Normalize ``agent.video_input_mode`` into ``auto`` | ``native`` | ``auxiliary`` (``text`` aliases ``auxiliary``)."""
    mode = raw.strip().lower() if isinstance(raw, str) else ""
    mode = _VIDEO_MODE_ALIASES.get(mode, mode)
    return mode if mode in _VALID_VIDEO_MODES else "auto"


def _scoped_env_value(name: str) -> str:
    """Profile-scoped env lookup (prevents launch-profile env leakage in multiplexed gateways)."""
    from agent.secret_scope import UnscopedSecretError, get_secret
    try:
        return _clean_str(get_secret(name))
    except UnscopedSecretError:
        return _clean_str(os.getenv(name))


def _explicit_aux_video_override(cfg: Optional[dict[str, Any]]) -> bool:
    """True when the user explicitly configured ``auxiliary.vision`` (which backs ``video_analyze``)
    or set profile-scoped ``AUXILIARY_VIDEO_MODEL``."""
    if _scoped_env_value("AUXILIARY_VIDEO_MODEL"):
        return True
    return _explicit_aux_vision_override(cfg)


def _coerce_audio_mode(raw: Any) -> str:
    """Normalize ``agent.audio_input_mode`` into ``auto`` | ``native`` | ``auxiliary`` (``text`` aliases ``auxiliary``)."""
    mode = raw.strip().lower() if isinstance(raw, str) else ""
    mode = _VIDEO_MODE_ALIASES.get(mode, mode)
    return mode if mode in _VALID_VIDEO_MODES else "auto"


def _coerce_pdf_mode(raw: Any) -> str:
    """Normalize ``agent.pdf_input_mode`` into ``auto`` | ``native`` | ``text`` (``auxiliary`` aliases ``text``)."""
    mode = raw.strip().lower() if isinstance(raw, str) else ""
    if mode == "auxiliary":
        mode = "text"
    return mode if mode in ("auto", "native", "text") else "auto"


def _lookup_modality_capability(
    modality: str,
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    override_key: str,
    override_alias: str,
    requested_provider: str = "",
    allow_network: bool = True,
) -> Optional[bool]:
    """Return True/False when *modality* input capability is known, None if unknown."""
    provider_clean = _clean_str(provider)
    model_clean = _clean_str(model)
    requested_clean = _clean_str(requested_provider)
    if (
        not requested_clean
        and _runtime_main("provider").lower() == provider_clean.lower()
        and _runtime_main("model") == model_clean
    ):
        requested_clean = _runtime_main("requested_provider")

    override = _capability_override(
        cfg, provider_clean, model_clean, key=override_key, alias=override_alias, requested_provider=requested_clean,
    )
    if override is not None:
        return override
    canonical = _canonical_provider(provider_clean)
    if canonical and canonical != provider_clean:
        override = _capability_override(
            cfg, canonical, model_clean, key=override_key, alias=override_alias, requested_provider=requested_clean,
        )
        if override is not None:
            return override
    if not canonical or not model_clean:
        return None

    from agent.models_dev import get_model_capabilities
    extra: dict[str, Any] = {}
    if provider_clean and provider_clean != canonical:
        extra["override_provider"] = provider_clean
    try:
        caps = get_model_capabilities(canonical, model_clean, allow_network=allow_network, config=cfg, **extra)
    except (ImportError, OSError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        logger.debug("image_routing: %s caps lookup failed for %s:%s — %s", modality, provider_clean, model_clean, exc)
        return None
    return None if caps is None else caps.supports_modality(modality)


def _supports_video_override(
    cfg: Optional[dict[str, Any]],
    provider: str,
    model: str,
    *,
    requested_provider: str = "",
) -> Optional[bool]:
    """Resolve user-declared video capability from config.yaml; None when unset."""
    return _capability_override(
        cfg, provider, model, key="supports_video", alias="video", requested_provider=requested_provider,
    )


def _lookup_supports_video(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    requested_provider: str = "",
    allow_network: bool = True,
    base_url: str = "",
) -> Optional[bool]:
    """Return True/False when video input capability is known, None if unknown."""
    verdict = _lookup_modality_capability(
        "video", provider, model, cfg,
        override_key="supports_video", override_alias="video",
        requested_provider=requested_provider, allow_network=allow_network,
    )
    if verdict is None and _is_native_gemini_user_media_route(provider, model, cfg, base_url=base_url):
        return True
    return verdict


def _lookup_supports_audio(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    requested_provider: str = "",
    allow_network: bool = True,
    base_url: str = "",
) -> Optional[bool]:
    """Return True/False when audio input capability is known, None if unknown."""
    verdict = _lookup_modality_capability(
        "audio", provider, model, cfg,
        override_key="supports_audio", override_alias="audio",
        requested_provider=requested_provider, allow_network=allow_network,
    )
    if verdict is None and _is_native_gemini_user_media_route(provider, model, cfg, base_url=base_url):
        return True
    return verdict


def _lookup_supports_pdf(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    requested_provider: str = "",
    allow_network: bool = True,
    base_url: str = "",
) -> Optional[bool]:
    """Return True/False when native PDF input capability is known, None if unknown."""
    verdict = _lookup_modality_capability(
        "pdf", provider, model, cfg,
        override_key="supports_pdf", override_alias="pdf",
        requested_provider=requested_provider, allow_network=allow_network,
    )
    if verdict is None and (
        _is_native_gemini_user_media_route(provider, model, cfg, base_url=base_url)
        or _canonical_provider(provider) == "anthropic"
    ):
        return True
    return verdict


def _entry_base_url(entry: dict[str, Any]) -> str:
    for key in ("base_url", "url", "api"):
        if val := _clean_str(entry.get(key)):
            return val
    return ""


def _provider_base_url_for_video_route(cfg: Optional[dict[str, Any]], provider: str, base_url: str = "") -> str:
    """Resolve base URL for *provider* without leaking ``cfg['model']['base_url']`` from a different provider."""
    if explicit := _clean_str(base_url):
        return explicit
    p_low = _clean_str(provider).lower()
    if _runtime_main("provider").lower() == p_low and (rt_url := _runtime_main("base_url")):
        return rt_url
    if not isinstance(cfg, dict):
        return ""
    model_cfg = _dict_or_empty(cfg.get("model"))
    cfg_provider = _clean_str(model_cfg.get("provider")).lower()
    if (not cfg_provider or cfg_provider == p_low) and (m_url := _entry_base_url(model_cfg)):
        return m_url
    providers_cfg = _dict_or_empty(cfg.get("providers"))
    names = [provider, p_low]
    if p_low in _GEMINI_NATIVE_VIDEO_PROVIDERS:
        names.extend(("gemini", "google"))
    for name in dict.fromkeys(filter(None, names)):
        if p_url := _entry_base_url(_dict_or_empty(providers_cfg.get(name))):
            return p_url
    for entry in _custom_provider_entries(cfg, (provider, p_low)):
        if c_url := _entry_base_url(entry):
            return c_url
    return ""


def is_native_gemini_video_route(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
) -> bool:
    """True when the active route speaks native Gemini REST/Interactions and the model supports multimodal tool parts."""
    p = _clean_str(provider).lower()
    m = _clean_str(model)
    if not p or not m:
        return False
    from providers import routed_model_rejects_vision_tool_messages
    if routed_model_rejects_vision_tool_messages(p, m):
        return False
    from agent.gemini_model_family import gemini_supports_multimodal_tool_responses
    from agent.gemini_urls import is_native_gemini_base_url
    if not gemini_supports_multimodal_tool_responses(m):
        return False
    if p == "solstice":
        return True
    resolved_url = _provider_base_url_for_video_route(cfg, p, base_url=base_url)
    if resolved_url:
        return is_native_gemini_base_url(resolved_url)
    return p in _GEMINI_NATIVE_VIDEO_PROVIDERS


def supports_video_in_tool_results(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
    api_mode: str = "",
) -> bool:
    """Whether provider+model accepts video media inside tool-result messages."""
    if api_mode in ("anthropic_messages", "bedrock_converse", "codex_responses"):
        return False
    return is_native_gemini_video_route(provider, model, cfg, base_url=base_url)


def _is_native_gemini_user_media_route(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
) -> bool:
    """True when the route speaks native Gemini REST/Interactions for user-turn media (including Gemini 2.5+)."""
    p = _clean_str(provider).lower()
    m = _clean_str(model)
    if not p or not m:
        return False
    if p == "solstice":
        return True
    from agent.gemini_urls import is_native_gemini_base_url
    resolved_url = _provider_base_url_for_video_route(cfg, p, base_url=base_url)
    if resolved_url:
        return is_native_gemini_base_url(resolved_url)
    return p in _GEMINI_NATIVE_VIDEO_PROVIDERS


def _is_native_anthropic_pdf_route(
    provider: str,
    model: str,
    *,
    base_url: str = "",
    api_mode: str = "",
) -> bool:
    """True only for genuine Anthropic / AnthropicBedrock Messages routes (never MiniMax or arbitrary proxies)."""
    if not _clean_str(model):
        return False
    p = _clean_str(provider).lower()
    clean_url = _clean_str(base_url)
    if p in _ANTHROPIC_PDF_PROVIDERS:
        if api_mode and api_mode != "anthropic_messages":
            return False
        if clean_url:
            from utils import base_url_host_matches
            return base_url_host_matches(clean_url, "api.anthropic.com")
        return True
    if p == "bedrock" and api_mode == "anthropic_messages":
        return True
    if api_mode == "anthropic_messages" and clean_url:
        from utils import base_url_host_matches
        return base_url_host_matches(clean_url, "api.anthropic.com")
    return False


def supports_video_in_user_turns(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
    api_mode: str = "",
) -> bool:
    """Whether provider+model accepts native video inside user-turn messages."""
    if api_mode in ("anthropic_messages", "bedrock_converse", "codex_responses"):
        return False
    return _is_native_gemini_user_media_route(provider, model, cfg, base_url=base_url)


def supports_audio_in_user_turns(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
    api_mode: str = "",
) -> bool:
    """Whether provider+model accepts native audio inside user-turn messages."""
    if api_mode in ("anthropic_messages", "bedrock_converse", "codex_responses"):
        return False
    return _is_native_gemini_user_media_route(provider, model, cfg, base_url=base_url)


def supports_pdf_in_user_turns(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
    api_mode: str = "",
) -> bool:
    """Whether provider+model accepts native PDF documents inside user-turn messages."""
    if api_mode in ("bedrock_converse", "codex_responses"):
        return False
    if _is_native_anthropic_pdf_route(provider, model, base_url=base_url, api_mode=api_mode):
        return True
    if api_mode == "anthropic_messages":
        return False
    return _is_native_gemini_user_media_route(provider, model, cfg, base_url=base_url)


def supports_audio_in_tool_results(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
    api_mode: str = "",
) -> bool:
    """Whether provider+model accepts native audio inside tool-result messages."""
    if api_mode in ("anthropic_messages", "bedrock_converse", "codex_responses"):
        return False
    return is_native_gemini_video_route(provider, model, cfg, base_url=base_url)


def supports_pdf_in_tool_results(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
    api_mode: str = "",
) -> bool:
    """Whether provider+model accepts native PDF documents inside tool-result messages."""
    if api_mode in ("anthropic_messages", "bedrock_converse", "codex_responses"):
        return False
    return is_native_gemini_video_route(provider, model, cfg, base_url=base_url)


def decide_video_input_mode(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]],
    *,
    requested_provider: str = "",
    allow_network: bool = True,
    base_url: str = "",
) -> str:
    """Return ``"native"`` or ``"auxiliary"`` for video input routing."""
    mode_cfg = _coerce_video_mode(_dict_or_empty(_dict_or_empty(cfg).get("agent")).get("video_input_mode"))
    if mode_cfg != "auto":
        return mode_cfg
    if _explicit_aux_video_override(cfg):
        return "auxiliary"
    extra = {"requested_provider": requested_provider} if requested_provider else {}
    return (
        "native"
        if _lookup_supports_video(provider, model, cfg, allow_network=allow_network, base_url=base_url, **extra) is True
        else "auxiliary"
    )


def decide_audio_input_mode(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]],
    *,
    requested_provider: str = "",
    allow_network: bool = True,
    base_url: str = "",
) -> str:
    """Return ``"native"`` or ``"auxiliary"`` for audio input routing."""
    mode_cfg = _coerce_audio_mode(_dict_or_empty(_dict_or_empty(cfg).get("agent")).get("audio_input_mode"))
    if mode_cfg != "auto":
        return mode_cfg
    extra = {"requested_provider": requested_provider} if requested_provider else {}
    return (
        "native"
        if _lookup_supports_audio(provider, model, cfg, allow_network=allow_network, base_url=base_url, **extra) is True
        else "auxiliary"
    )


def decide_pdf_input_mode(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]],
    *,
    requested_provider: str = "",
    allow_network: bool = True,
    base_url: str = "",
) -> str:
    """Return ``"native"`` or ``"text"`` for PDF document routing."""
    mode_cfg = _coerce_pdf_mode(_dict_or_empty(_dict_or_empty(cfg).get("agent")).get("pdf_input_mode"))
    if mode_cfg != "auto":
        return mode_cfg
    extra = {"requested_provider": requested_provider} if requested_provider else {}
    return (
        "native"
        if _lookup_supports_pdf(provider, model, cfg, allow_network=allow_network, base_url=base_url, **extra) is True
        else "text"
    )


# Image size handling is REACTIVE: attach at full size and let
# ``run_agent._try_shrink_image_parts_in_messages`` shrink + retry on rejection
# (e.g. Anthropic's 5 MB ceiling as HTTP 400). Provider ceilings are partial and
# evolving; a proactive table would go stale and silently degrade quality.

# Magic-byte signatures as ((offset, bytes), ...) conjunctions, checked in order.
# Platforms lie about content-type (Discord serves PNG as ``image/webp`` for
# proxied stickers) and Anthropic rejects a mismatched media_type with HTTP 400.
# ISO-BMFF family (HEIC/HEIF/AVIF): 'ftyp' at 4..8, major brand at 8..12.
_FTYP_BRANDS = {
    **dict.fromkeys((b"avif", b"avis"), "image/avif"),
    **dict.fromkeys((b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1", b"heim", b"heis"), "image/heic"),
}
_MAGIC: tuple[tuple[tuple[tuple[int, bytes], ...], str], ...] = (
    (((0, b"\x89PNG\r\n\x1a\n"),), "image/png"),
    (((0, b"\xff\xd8\xff"),), "image/jpeg"),
    (((0, b"GIF87a"),), "image/gif"), (((0, b"GIF89a"),), "image/gif"),
    (((0, b"RIFF"), (8, b"WEBP")), "image/webp"),
    (((0, b"BM"),), "image/bmp"),
    *((((4, b"ftyp"), (8, brand)), mime) for brand, mime in _FTYP_BRANDS.items()),
    (((0, b"II*\x00"),), "image/tiff"), (((0, b"MM\x00*"),), "image/tiff"),
    (((0, b"\x00\x00\x01\x00"),), "image/x-icon"),
)


def _sniff_mime_from_bytes(raw: bytes) -> Optional[str]:
    """Detect image MIME from magic bytes; None if unrecognised."""
    if not raw:
        return None
    for conditions, mime in _MAGIC:
        if all(raw[off:off + len(sig)] == sig for off, sig in conditions):
            return mime
    # SVG is text: look for an <svg tag near the start (skip BOM/whitespace).
    head = raw[:512].lstrip().lower()
    return "image/svg+xml" if head.startswith((b"<?xml", b"<svg")) and b"<svg" in head else None


# Formats every major vision provider accepts natively. Anything else is transcoded
# to PNG before declaring media_type or the provider returns HTTP 400 and the turn
# fails; chat platforms freely accept AVIF (Chromium screenshots), HEIC (iPhone),
# TIFF, BMP and ICO. SVG is vector — Pillow cannot rasterize it — so it is skipped.
_UNIVERSALLY_SUPPORTED_MIMES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})


def _transcode_to_png(raw: bytes) -> Optional[bytes]:
    """Decode with Pillow and re-encode as PNG; None when impossible. HEIC/HEIF and
    AVIF need optional Pillow plugins, registered on demand; a missing plugin just
    looks like "can't decode" so the caller skips the image and the turn proceeds."""
    try:
        from PIL import Image
    except ImportError:
        logger.info(
            "image_routing: Pillow not installed; cannot transcode "
            "non-standard image format to PNG. Run `hermes pm repair` to restore Pillow, "
            "or convert the image to PNG before sending it."
        )
        return None
    with suppress(Exception):
        import pillow_heif  # type: ignore

        pillow_heif.register_heif_opener()
    with suppress(Exception):
        import pillow_avif  # type: ignore
    try:
        with Image.open(BytesIO(raw)) as im:
            # Normalise exotic modes to RGBA so PNG can serialise and transparency survives.
            if im.mode not in {"RGB", "RGBA", "L", "LA", "P"}:
                im = im.convert("RGBA")
            buf = BytesIO()
            im.save(buf, format="PNG", optimize=False)
            return buf.getvalue()
    except Exception as exc:
        logger.info("image_routing: Pillow could not transcode image to PNG -- %s", exc)
        return None


_SUFFIX_MIMES = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
    ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
}


def _guess_mime(path: Path, raw: Optional[bytes] = None) -> str:
    """Image MIME for *path*: magic bytes (authoritative) → ``mimetypes`` → suffix → jpeg."""
    sniffed = _sniff_mime_from_bytes(raw) if raw is not None else None
    mime = sniffed or mimetypes.guess_type(str(path))[0]
    if mime and mime.startswith("image/"):
        return mime
    # mimetypes on some Linux distros mis-maps .jpg; default to jpeg.
    return _SUFFIX_MIMES.get(path.suffix.lower(), "image/jpeg")


def _accepted_mimes() -> frozenset:
    """Provider-accepted MIME set for the current main runtime. The managed local
    server decodes fewer formats (no WebP — and a WebP part fails SILENTLY: the model
    confabulates a description), so its narrower set transcodes those here."""
    try:
        from agent.auxiliary_client import _runtime_main_value
        from hermes_cli.local_runtime.capabilities import ACCEPTED_IMAGE_MIMES, is_managed_provider

        if is_managed_provider(str(_runtime_main_value("provider") or ""), str(_runtime_main_value("base_url") or "")):
            return ACCEPTED_IMAGE_MIMES
    except Exception:
        pass
    return _UNIVERSALLY_SUPPORTED_MIMES


def _file_to_data_url(path: Path) -> Optional[str]:
    """Encode a local image as a base64 data URL at native size (the agent retry
    loop shrinks on rejection, so lenient providers pay no silent quality tax);
    MIMEs outside the accepted set are transcoded to PNG. None when unreadable,
    blocked by the read guard, or untranscodable — the caller reports ``skipped``."""
    try:
        from agent.file_safety import raise_if_read_blocked

        raise_if_read_blocked(str(path))
    except ValueError as exc:
        logger.warning("image_routing: blocked local image attachment %s -- %s", path, exc)
        return None
    except Exception:
        pass  # Keep attachment routing best-effort if the guard itself is unavailable.
    try:
        raw = path.read_bytes()
    except Exception as exc:
        logger.warning("image_routing: failed to read %s — %s", path, exc)
        return None
    mime = _guess_mime(path, raw=raw)
    if mime not in _accepted_mimes():
        if (transcoded := _transcode_to_png(raw)) is None:
            logger.warning(
                "image_routing: %s is %s which is not accepted by the active provider "
                "and could not be transcoded to PNG; skipping this attachment.", path, mime,
            )
            return None
        logger.info("image_routing: transcoded %s (%s) -> image/png for provider compatibility", path.name, mime)
        raw, mime = transcoded, "image/png"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def build_native_content_parts(
    user_text: str,
    image_paths: list[str],
    image_urls: Optional[list[str]] = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build an OpenAI-style ``content`` list for a user turn.

    Local paths become base64 ``data:`` URLs; remote URLs pass through verbatim.
    When any image attaches, one text part combines the caption (or a neutral
    default) with a ``[Image attached at: <path>]`` / ``[Image attached: <url>]``
    hint per image — a string handle for tools taking an image path/URL, mirroring
    ``Runner._enrich_message_with_vision``. Returns ``(content_parts, skipped)``;
    ``skipped`` holds unreadable local paths (URLs are never skipped).
    """
    skipped: list[str] = []
    attached: list[tuple[str, str]] = []  # (url, hint)
    for raw_path in image_paths:
        p = Path(raw_path)
        data_url = _file_to_data_url(p) if p.exists() and p.is_file() else None
        if data_url:
            attached.append((data_url, f"[Image attached at: {raw_path}]"))
        else:
            skipped.append(str(raw_path))
    attached += [(u, f"[Image attached: {u}]") for u in ((u or "").strip() for u in image_urls or []) if u]

    text = (user_text or "").strip()
    if not attached:
        return ([{"type": "text", "text": text}] if text else []), skipped
    combined_text = f"{text or 'What do you see in this image?'}\n\n" + "\n".join(h for _, h in attached)
    image_parts = [{"type": "image_url", "image_url": {"url": u}} for u, _ in attached]
    return [{"type": "text", "text": combined_text}, *image_parts], skipped


# A text-mode image note some surface prepended to the typed prompt (gateway ``Runner._enrich_message_with_vision``,
# the CLI's ``_preprocess_images_with_vision``, the TUI sidecar's ``_build_image_ref_message``): it opens with
# ``[The user sent|attached an image`` and its last line names the image as ``image_url: <path>]``.
_IMAGE_NOTE_RE = re.compile(r"\[The user (?:sent|attached) an image[\s\S]*?image_url: ([^\n]+?)(?: ~)?\](?:\n\n|$)")
# ``build_native_content_parts``'s trailing hints, one line per image, after the caption; audio and video
# clips (``agent.media_input``) add ``[Audio|Video attached at: <path> | <details>]`` lines to the same block.
_NATIVE_HINTS_RE = re.compile(r"\n\n((?:\[(?:Image|Audio|Video) attached(?: at)?: [^\n]+\]\n?)+)$")
_NATIVE_HINT_RE = re.compile(r"\[Image attached(?: at)?: ([^\n]+)\]")
_DEFAULT_CAPTIONS = ("What do you see in this image?", "What's in this attachment?")


def split_image_notes(text: str) -> tuple[str, list[str]]:
    """``(typed text, image paths)`` for a stored user prompt: the image notes a surface added for the model
    (leading vision descriptions or trailing ``[Image attached at: …]`` hints) removed, the images they name
    returned. Text without such notes comes back unchanged with no paths."""
    paths: list[str] = []
    rest = text or ""
    while match := _IMAGE_NOTE_RE.match(rest):
        paths.append(match[1].strip())
        rest = rest[match.end():]
    if not paths and (hints := _NATIVE_HINTS_RE.search(rest)):
        paths = [m[1].strip() for m in _NATIVE_HINT_RE.finditer(hints[1])]
        rest = rest[:hints.start()]
        if rest.strip() in _DEFAULT_CAPTIONS:
            rest = ""
        return rest, paths
    return (rest, paths) if paths else (text, [])


__all__ = [
    "build_native_content_parts",
    "decide_audio_input_mode",
    "decide_image_input_mode",
    "decide_pdf_input_mode",
    "decide_video_input_mode",
    "extract_image_refs",
    "is_native_gemini_video_route",
    "split_image_notes",
    "supports_audio_in_user_turns",
    "supports_pdf_in_user_turns",
    "supports_video_in_tool_results",
    "supports_video_in_user_turns",
]
