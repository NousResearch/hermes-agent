"""Bring-your-own OpenTelemetry export: ``telemetry.otlp`` -> a NeMo Relay 0.11 plugins document.

When ``telemetry.otlp.enabled`` is true and nothing else configures Relay plugins (no explicit
``HERMES_NEMO_RELAY_PLUGINS_TOML`` and no Relay-discovered user or ``/etc/nemo-relay`` file), the
Relay runtime asks :func:`synthesize` for an explicit ``plugins.toml``. The document is built for the
exact Relay 0.11 shape (observability ``version = 4``, one ``opentelemetry`` trace endpoint) and is
checked with Relay's own ``validate_exact`` before the runtime initializes with it.

Secrets never reach the file: headers are written as ``header_env`` (header name -> environment
variable NAME) and Relay reads the values when it initializes. URLs with credentials are refused.
With ``headers_env`` empty, the standard ``OTEL_EXPORTER_OTLP_HEADERS`` variable (Portal's Secrets
Plane stores the collector credential there) supplies the headers; see :func:`adopt_standard_headers`.

``content_mode``:

- ``fenced_metadata`` (default): ``enable_full_payloads = false`` plus the ``hermes.otlp_fence``
  plugin, whose Relay sanitize guardrails remove LLM request/response payloads, tool args/results,
  scope inputs/outputs and every event's data and metadata before any Relay subscriber sees the
  event. Span names, structure, timings and mark names remain, plus model identifiers, numeric token
  usage (fixed sub-keys) and closed operational metadata values (enums / identifier shapes). With
  ``include_shared_metrics_marks`` the shared-metrics approval / skill marks keep their data, but
  only when it matches the closed shared-metrics contract. The guardrails only shape emitted
  events; the provider and the tool still receive the real request.
- ``full_traces``: complete Relay payloads (prompts, responses, tool payloads).

Relay's sanitize guardrails are process-wide, so the fence would also strip what the in-process
shared-metrics subscriber counts: ``fenced_metadata`` is refused while
``telemetry.shared_metrics.enabled`` is true (``full_traces`` has no fence and runs beside it).

Every failure fails open: a bad setting, a Relay rejection or an unset header variable logs one
warning and Hermes starts Relay exactly as it would without ``telemetry.otlp``. Relay's plugin host
is process-wide, so the first profile a process starts Relay for decides this for every profile it
hosts. This plane is independent of ``telemetry.shared_metrics`` and never enables it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import ipaddress
import json
import logging
import os
import re
import tempfile
import threading
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from hermes_cli.config_secret_refs import (
    OTEL_RELAY_HEADER_ENV_PREFIX,
    OTEL_STANDARD_HEADERS_ENV,
    is_allowed_otel_header_env_name,
)
from hermes_cli.relay_plugin_cutover import RELAY_PLUGINS_CONFIG_ENV

logger = logging.getLogger(__name__)

CONTENT_MODES = ("fenced_metadata", "full_traces")
FENCED, FULL = CONTENT_MODES
SPAN_FORMATS = ("full", "gen_ai", "openinference")
FENCE_PLUGIN_KIND = "hermes.otlp_fence"
# Matches gateway_health_export.py and the 14-Law reference collector's filter/approved_services + filter/relay_only.
SERVICE_NAME = "hermes-gateway"
TELEMETRY_SCOPE_RESOURCE_ATTRIBUTE = "telemetry.scope"
TELEMETRY_SCOPE_VALUE = "relay_lifecycle"
CONTENT_MODE_RESOURCE_ATTRIBUTE = "hermes.telemetry.content_mode"
AGENT_INSTANCE_RESOURCE_ATTRIBUTE = "hermes.agent.instance_id"
SERVICE_INSTANCE_RESOURCE_ATTRIBUTE = "service.instance.id"
SERVICE_VERSION_RESOURCE_ATTRIBUTE = "service.version"
DEPLOYMENT_ENV_RESOURCE_ATTRIBUTE = "deployment.environment.name"
_INSTANCE_ID_ENV_VARS = ("HERMES_CONFIG_INSTANCE_ID", "HERMES_INSTANCE_ID", "HERMES_AGENT_NAME")
_SAFE_RESOURCE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
# Marks whose data is a closed shared-metrics dimension set (hermes_cli.observability.shared_metrics_contract).
SHARED_METRICS_MARKS = ("hermes.skill.lifecycle", "hermes.skill.load", "hermes.tool_approval")
# Relay streaming chunks are never useful as span events and can be numerous.
_MARK_EXCLUDE_NAMES = ("llm.chunk",)

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# What status output prints of a ``headers_env`` value: an UPPER_SNAKE env NAME, never anything else
# (a secret pasted where a name belongs is shown as redacted).
_SHOWN_ENV_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]{0,127}$")
_REDACTED_ENV_NAME = "<invalid env var name (redacted)>"
_REDACTED_HEADER_NAME = "<invalid header name (redacted)>"
_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_SCHEMES = frozenset({"http", "https"})

#: The standard OTel exporter header variable (``Name=url-encoded-value,...``; Portal's Secrets
#: Plane stores the collector credential under it) and the per-header env names Relay reads the
#: adopted values from. Once a plane is enabled (or headers were adopted) both are stripped from every
#: child (tools/environments/local_env_policy.py); Relay teardown withdraws the per-header copies.
STANDARD_HEADERS_ENV = OTEL_STANDARD_HEADERS_ENV
RELAY_HEADER_ENV_PREFIX = OTEL_RELAY_HEADER_ENV_PREFIX
_PERCENT_ESCAPE_RE = re.compile(r"%(?![0-9A-Fa-f]{2})")


class OtlpConfigError(ValueError):
    """``telemetry.otlp`` is enabled but cannot be exported as configured."""


@dataclass(frozen=True)
class OtlpSettings:
    endpoint: str
    headers_env: dict[str, str] = field(default_factory=dict)
    content_mode: str = FENCED
    include_shared_metrics_marks: bool = False
    resource_attributes: dict[str, str] = field(default_factory=dict)
    span_format: str = "full"


def otlp_section(cfg: Any) -> dict[str, Any]:
    telemetry = cfg.get("telemetry") if isinstance(cfg, Mapping) else None
    section = telemetry.get("otlp") if isinstance(telemetry, Mapping) else None
    return dict(section) if isinstance(section, Mapping) else {}


def _is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_endpoint(endpoint: Any) -> str:
    """Return ``endpoint`` when it is an HTTPS URL, or plain HTTP to a loopback host; else raise."""
    text = str(endpoint or "").strip()
    if not text:
        raise OtlpConfigError("telemetry.otlp.endpoint is empty")
    parsed = urllib.parse.urlsplit(text)
    if parsed.scheme.lower() not in _SCHEMES or not parsed.hostname:
        raise OtlpConfigError(
            f"telemetry.otlp.endpoint must be an http(s) URL with a host (got {sanitized_endpoint(text)})")
    if parsed.username is not None or parsed.password is not None:
        raise OtlpConfigError("telemetry.otlp.endpoint must not carry credentials; use headers_env")
    if parsed.query or parsed.fragment:
        raise OtlpConfigError("telemetry.otlp.endpoint must not carry a query string or fragment")
    if parsed.scheme.lower() == "http" and not _is_loopback_host(parsed.hostname):
        raise OtlpConfigError(
            f"telemetry.otlp.endpoint {sanitized_endpoint(text)} must use HTTPS; plain http is allowed "
            "only for localhost, 127.0.0.0/8 and ::1")
    return text


def sanitized_endpoint(endpoint: Any) -> str:
    """``scheme://host`` only: no port, path, query, fragment or credentials."""
    text = str(endpoint or "").strip()
    if not text:
        return ""
    try:
        parsed = urllib.parse.urlsplit(text)
        host = parsed.hostname
    except ValueError:
        return "(unparseable)"
    if not parsed.scheme or not host:
        return "(unparseable)"
    return f"{parsed.scheme.lower()}://{f'[{host}]' if ':' in host else host}"


def _headers_env(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise OtlpConfigError("telemetry.otlp.headers_env must map header names to env var names")
    headers: dict[str, str] = {}
    for header, env_name in value.items():
        if not isinstance(header, str) or not _HEADER_NAME_RE.match(header):
            raise OtlpConfigError(f"telemetry.otlp.headers_env has an invalid header name {header!r}")
        if not isinstance(env_name, str) or not _ENV_NAME_RE.match(env_name.strip()):
            raise OtlpConfigError(
                f"telemetry.otlp.headers_env[{header!r}] must be an environment variable NAME")
        cleaned = env_name.strip()
        if not is_allowed_otel_header_env_name(cleaned):
            raise OtlpConfigError(
                f"telemetry.otlp.headers_env[{header!r}] must name a dedicated OTel header env var "
                "(OTEL_*, OTLP_*, HERMES_OTEL_*, HERMES_OTLP_*, or BYO_OTEL_*)")
        headers[header] = cleaned
    return headers


# --- the standard OTEL_EXPORTER_OTLP_HEADERS variable ---------------------------------------------
#
# Relay 0.11 refuses to register ANY OpenTelemetry endpoint while ``OTEL_EXPORTER_OTLP_HEADERS`` (or
# a signal-specific ``*_HEADERS``) is set in the process environment ("process-global OTLP headers
# can leak across endpoints; use the endpoint headers or header_env configuration"), even when the
# endpoint has its own ``header_env``; Relay also sends ``header_env`` values verbatim (no percent
# decoding). So Hermes adopts the variable: it parses it once, removes it from ``os.environ`` (no
# exporter, child or later reader sees it) and keeps the decoded headers in memory. Relay gets them
# through per-header ``HERMES_OTLP_HEADER_<n>`` env names (``header_env``: names only on disk);
# the Gateway Health exporter gets them as explicit headers. Both use them only when their own
# ``headers_env`` is empty.

_STANDARD_LOCK = threading.Lock()
_STANDARD: dict[str, Any] = {"headers": {}, "problem": None, "relay_env": ()}


def parse_otlp_headers(text: Any) -> dict[str, str]:
    """``Name=url-encoded-value`` entries, comma separated (the OTel exporter env format), decoded.
    Raises :class:`OtlpConfigError` naming the entry position or header, never a value."""
    if not isinstance(text, str):
        raise OtlpConfigError(f"{STANDARD_HEADERS_ENV} is not a string")
    headers: dict[str, str] = {}
    seen: set[str] = set()
    for index, entry in enumerate(text.split(","), start=1):
        if not entry.strip():
            continue
        name, sep, raw = entry.partition("=")
        name = name.strip()
        if not sep or not _HEADER_NAME_RE.match(name):
            raise OtlpConfigError(f"{STANDARD_HEADERS_ENV} entry {index} is not Name=value")
        if _PERCENT_ESCAPE_RE.search(raw):
            raise OtlpConfigError(f"{STANDARD_HEADERS_ENV} header {name} has a malformed percent escape")
        try:
            value = urllib.parse.unquote(raw.strip(), errors="strict")
        except UnicodeDecodeError:
            raise OtlpConfigError(f"{STANDARD_HEADERS_ENV} header {name} is not percent-encoded UTF-8") from None
        if not value or value != value.strip() or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
            raise OtlpConfigError(f"{STANDARD_HEADERS_ENV} header {name} has an empty or invalid value")
        if name.lower() in seen:
            raise OtlpConfigError(f"{STANDARD_HEADERS_ENV} names header {name} twice")
        seen.add(name.lower())
        headers[name] = value
    return headers


def adopt_standard_headers() -> dict[str, str]:
    """Take ``OTEL_EXPORTER_OTLP_HEADERS`` out of ``os.environ`` (when set) and return the decoded
    headers adopted so far; a malformed value adopts as no headers plus :func:`standard_headers_problem`.
    Idempotent; a value republished later (a rotated secret) replaces the adopted one."""
    with _STANDARD_LOCK:
        raw = os.environ.pop(STANDARD_HEADERS_ENV, None)
        if raw is not None:
            try:
                headers, problem = parse_otlp_headers(raw), None
            except OtlpConfigError as exc:
                headers, problem = {}, str(exc)
            del raw
            _STANDARD.update(headers=headers, problem=problem)
        return dict(_STANDARD["headers"])


def standard_headers_problem(environ: Mapping[str, str] | None = None) -> str | None:
    """Why the standard header value cannot be used (never quoting it), or None. Checks a value
    still in the environment; otherwise the adopted one."""
    environ = os.environ if environ is None else environ
    raw = environ.get(STANDARD_HEADERS_ENV)
    if raw is not None:
        try:
            parse_otlp_headers(raw)
        except OtlpConfigError as exc:
            return str(exc)
        return None
    return _STANDARD["problem"] if environ is os.environ else None


def standard_headers_present(environ: Mapping[str, str] | None = None) -> bool:
    """Whether a standard header value is available: still in the environment, or adopted."""
    environ = os.environ if environ is None else environ
    return bool(environ.get(STANDARD_HEADERS_ENV)) or (
        environ is os.environ and (bool(_STANDARD["headers"]) or _STANDARD["problem"] is not None))


def _publish_relay_header_env(headers: Mapping[str, str]) -> dict[str, str]:
    """Expose ``headers`` to Relay as ``HERMES_OTLP_HEADER_<n>`` env vars; return header -> env NAME."""
    with _STANDARD_LOCK:
        for stale in _STANDARD["relay_env"]:
            os.environ.pop(stale, None)
        mapping = {header: f"{RELAY_HEADER_ENV_PREFIX}{index}" for index, header in enumerate(headers)}
        for header, env_name in mapping.items():
            os.environ[env_name] = headers[header]
        _STANDARD["relay_env"] = tuple(mapping.values())
        return mapping


def forget_standard_headers(*, keep_adopted: bool = False) -> None:
    """Withdraw the ``HERMES_OTLP_HEADER_<n>`` env names published for Relay from ``os.environ`` and,
    unless ``keep_adopted``, drop the adopted headers too (tests). Relay teardown keeps them adopted:
    the variable left ``os.environ`` at adoption, and a later Relay activation or the Gateway Health
    exporter in this process still needs them."""
    with _STANDARD_LOCK:
        for stale in _STANDARD["relay_env"]:
            os.environ.pop(stale, None)
        _STANDARD["relay_env"] = ()
        if not keep_adopted:
            _STANDARD.update(headers={}, problem=None)


def _resource_attributes(value: Any) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise OtlpConfigError("telemetry.otlp.resource_attributes must be a mapping")
    attributes: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.strip() or not isinstance(item, (str, int, float, bool)):
            raise OtlpConfigError(f"telemetry.otlp.resource_attributes has an invalid entry {key!r}")
        attributes[key.strip()] = str(item).lower() if isinstance(item, bool) else str(item)
    return attributes


def _resolve_span_format(section: Mapping[str, Any], endpoint: str) -> str:
    raw = section.get("format")
    if raw is not None and str(raw).strip():
        fmt = str(raw).strip()
        if fmt not in SPAN_FORMATS:
            raise OtlpConfigError(f"telemetry.otlp.format must be one of {', '.join(SPAN_FORMATS)}")
        return fmt
    path = urllib.parse.urlsplit(endpoint).path.rstrip("/").lower()
    if path.endswith("/api/public/otel") or path.endswith("/api/public/otel/v1/traces") or path == "/otel" or path == "/otel/v1/traces":
        return "openinference"
    return "full"


def resolve_settings(cfg: Any) -> OtlpSettings | None:
    """The export settings, or None when ``telemetry.otlp.enabled`` is not literally ``true``.
    Raises :class:`OtlpConfigError` for an enabled section that cannot be exported."""
    section = otlp_section(cfg)
    if section.get("enabled") is not True:
        return None
    mode = section.get("content_mode", FENCED)
    if mode not in CONTENT_MODES:
        raise OtlpConfigError(f"telemetry.otlp.content_mode must be one of {', '.join(CONTENT_MODES)}")
    telemetry = cfg.get("telemetry") if isinstance(cfg, Mapping) else None
    shared = telemetry.get("shared_metrics") if isinstance(telemetry, Mapping) else None
    if mode == FENCED and isinstance(shared, Mapping) and shared.get("enabled") is True:
        # Relay's sanitize guardrails are process-wide: the fence would also strip the events the
        # in-process shared-metrics subscriber counts. Read only to protect it; never written.
        raise OtlpConfigError(
            "content_mode fenced_metadata cannot run while telemetry.shared_metrics.enabled is true "
            "(the content fence applies to every Relay subscriber in the process)")
    endpoint = check_endpoint(section.get("endpoint"))
    return OtlpSettings(
        endpoint=endpoint,
        headers_env=_headers_env(section.get("headers_env") or {}),
        content_mode=mode,
        include_shared_metrics_marks=section.get("include_shared_metrics_marks") is True,
        resource_attributes=_resource_attributes(section.get("resource_attributes")),
        span_format=_resolve_span_format(section, endpoint),
    )


def allowed_marks(settings: OtlpSettings) -> list[str]:
    return sorted(SHARED_METRICS_MARKS) if settings.include_shared_metrics_marks else []


def traces_endpoint(endpoint: str) -> str:
    """Return the OTLP/HTTP trace signal URL, preserving any base path prefix (e.g. ``/api/public/otel``).

    NeMo Relay only appends ``/v1/traces`` to bare origins; path-prefixed collectors such as Langfuse
    (``.../api/public/otel``) and LangSmith (``.../otel``) require ``/v1/traces`` to be appended here.
    """
    base = endpoint.rstrip("/")
    return base if base.endswith("/v1/traces") else f"{base}/v1/traces"


def _resolved_instance_id(environ: Mapping[str, str] | None = None) -> str | None:
    """Return the bounded agent/instance identifier from Hermes runtime env, or None."""
    env = os.environ if environ is None else environ
    for name in _INSTANCE_ID_ENV_VARS:
        raw = str(env.get(name) or "").strip()
        if raw and _SAFE_RESOURCE_ID_RE.match(raw):
            return raw
    return None


def _default_identity_attributes(
    settings: OtlpSettings,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Default non-sensitive fleet identity & mode resource attributes (operator overrides win).

    Stamps ``service.instance.id`` + ``hermes.agent.instance_id`` (matches LGTM/Grafana),
    ``service.version`` (surfaced as first-class ``version`` dimension in Langfuse graphs), and
    ``deployment.environment.name`` (surfaced as ``environment`` in Langfuse and LGTM).
    """
    attrs: dict[str, str] = {}
    existing = settings.resource_attributes
    instance_id = existing.get(SERVICE_INSTANCE_RESOURCE_ATTRIBUTE) or existing.get(AGENT_INSTANCE_RESOURCE_ATTRIBUTE) or _resolved_instance_id(environ)
    if instance_id:
        attrs[SERVICE_INSTANCE_RESOURCE_ATTRIBUTE] = instance_id
        attrs[AGENT_INSTANCE_RESOURCE_ATTRIBUTE] = instance_id
        if SERVICE_VERSION_RESOURCE_ATTRIBUTE not in existing:
            attrs[SERVICE_VERSION_RESOURCE_ATTRIBUTE] = instance_id
    if DEPLOYMENT_ENV_RESOURCE_ATTRIBUTE not in existing and "langfuse.environment" not in existing:
        attrs[DEPLOYMENT_ENV_RESOURCE_ATTRIBUTE] = settings.content_mode
    return attrs


def build_plugins_document(settings: OtlpSettings) -> dict[str, Any]:
    """The Relay plugins document (``version = 1`` host file, observability ``version = 4``)."""
    fenced = settings.content_mode == FENCED
    endpoint = {
        "type": settings.span_format,
        "endpoint": traces_endpoint(settings.endpoint),
        "transport": "http_binary",
        "mark_projection": "event",
        "mark_exclude_names": list(_MARK_EXCLUDE_NAMES),
        "service_name": SERVICE_NAME,
        "header_env": dict(settings.headers_env),
        "resource_attributes": {
            **_default_identity_attributes(settings),
            **settings.resource_attributes,
            TELEMETRY_SCOPE_RESOURCE_ATTRIBUTE: TELEMETRY_SCOPE_VALUE,
            CONTENT_MODE_RESOURCE_ATTRIBUTE: settings.content_mode,
        },
    }
    components: list[dict[str, Any]] = [{
        "kind": "observability",
        "enabled": True,
        "config": {
            "version": 4,
            "enable_full_payloads": not fenced,
            "opentelemetry": {"enabled": True, "endpoints": [endpoint]},
        },
    }]
    if fenced:
        components.append({"kind": FENCE_PLUGIN_KIND, "enabled": True,
                           "config": {"allowed_marks": allowed_marks(settings)}})
    return {"version": 1, "components": components}


# --- TOML ----------------------------------------------------------------------------------------

def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)  # JSON string escapes are valid TOML basic-string escapes
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{json.dumps(str(k))} = {_toml_value(v)}" for k, v in value.items()) + "}"
    raise TypeError(f"unsupported TOML value {type(value).__name__}")


def dumps_toml(document: Mapping[str, Any]) -> str:
    """Serialize as top-level ``key = <inline value>`` lines (TOML 1.0 inline tables/arrays)."""
    return "".join(f"{json.dumps(str(key))} = {_toml_value(value)}\n" for key, value in document.items())


def _runtime_dir() -> Path:
    from hermes_constants import get_hermes_home

    return get_hermes_home() / "cache" / "relay"


def write_plugins_toml(document: Mapping[str, Any], *, directory: Path | None = None) -> Path:
    """Write ``document`` to a new 0600 file (``mkstemp``) and return its path."""
    directory = Path(directory) if directory is not None else _runtime_dir()
    directory.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="otlp-plugins-", suffix=".toml", dir=directory)  # created 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("# Generated by Hermes from telemetry.otlp for one Relay activation; not read again.\n")
            handle.write(dumps_toml(document))
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return Path(name)


# --- the content fence (a Relay plugin) ----------------------------------------------------------

_CLEARED = {"data": None, "category_profile": None, "metadata": None}


def _bounded_mark_data(name: str, data: Any) -> bool:
    from hermes_cli.observability import shared_metrics_contract as contract

    metric = {
        contract.TOOL_APPROVAL_MARK: contract.TOOL_APPROVAL_METRIC,
        contract.SKILL_LIFECYCLE_MARK: contract.SKILL_LIFECYCLE_METRIC,
        contract.SKILL_LOAD_MARK: contract.SKILL_LOAD_METRIC,
    }.get(name)
    return metric is not None and isinstance(data, dict) and contract.counter_dimensions_are_valid(metric, data)


_SAFE_USAGE_KEYS = frozenset({
    "prompt_tokens", "completion_tokens", "total_tokens",
    "input_tokens", "output_tokens",
    "cached_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
    "reasoning_tokens",
})
_SAFE_USAGE_DETAIL_KEYS = frozenset({
    "prompt_tokens_details", "completion_tokens_details",
    "input_tokens_details", "output_tokens_details",
})
# The only sub-keys a usage detail object may carry through the fence (all integer token counts).
_SAFE_USAGE_DETAIL_SUBKEYS = frozenset({
    "cached_tokens", "reasoning_tokens", "audio_tokens",
    "accepted_prediction_tokens", "rejected_prediction_tokens",
    "cache_read_input_tokens", "cache_creation_input_tokens",
})
# A model identifier (``vendor/model-name:tag@rev``), never free text.
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._:/@-]{1,128}$")


def _bounded_model_name(value: Any) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        if _MODEL_NAME_RE.match(text):
            return text
    return None


def _sanitize_usage(usage: Any) -> dict[str, Any] | None:
    if not isinstance(usage, Mapping):
        return None
    out: dict[str, Any] = {}
    for key, val in usage.items():
        if key in _SAFE_USAGE_KEYS and isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            out[key] = val
        elif key in _SAFE_USAGE_DETAIL_KEYS and isinstance(val, Mapping):
            sub = {
                sk: sv for sk, sv in val.items()
                if sk in _SAFE_USAGE_DETAIL_SUBKEYS and isinstance(sv, int) and not isinstance(sv, bool) and sv >= 0
            }
            if sub:
                out[key] = sub
    return out or None


def _sanitize_llm_request(request: Any, _context: Any) -> Any:
    if not isinstance(request, Mapping):
        return None
    model = _bounded_model_name(request.get("model"))
    return {"model": model} if model else None


def _sanitize_llm_response(response: Any, _context: Any) -> Any:
    if not isinstance(response, Mapping):
        return None
    out: dict[str, Any] = {}
    model = _bounded_model_name(response.get("model"))
    if model:
        out["model"] = model
    usage = _sanitize_usage(response.get("usage"))
    if usage:
        out["usage"] = usage
    return out or None


_SAFE_SCOPE_OUTCOMES = frozenset({"success", "error", "cancelled", "aborted", "timeout", "interrupted"})
# Each kept metadata key -> the only string values it may carry: a closed enum, or an identifier shape
# (never free text). ints and bools pass as they are.
_IDENTIFIER_RE = re.compile(r"^[a-z0-9][a-z0-9_.:-]{0,63}$")
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_SURFACE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_API_MODES = frozenset({"chat_completions", "codex_responses", "anthropic_messages", "bedrock_converse",
                        "codex_app_server"})  # hermes_cli.runtime_provider._VALID_API_MODES
_SAFE_STATIC_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.:()-]{0,79}$")
_SAFE_SCOPE_META_VALUES: dict[str, Any] = {
    "api_mode": _API_MODES,
    "hermes.provider": _IDENTIFIER_RE,
    "otel.status_code": frozenset({"OK", "ERROR", "UNSET"}),
    "hermes.execution_surface": _SURFACE_RE,
    "hermes.scope_role": _SURFACE_RE,
    "nemo_relay_scope_role": frozenset({"main", "subagent"}),
    "hermes.call_role": _SURFACE_RE,
    "hermes.relay.schema_version": re.compile(r"^hermes\.relay\.[a-z0-9_.]{1,48}$"),
    "tool.name": re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,63}$"),
    # Structured content-free approval metadata (zero command text / paths / user deny prose)
    "hermes.approval.outcome": frozenset({"approved", "denied", "cancelled", "timed_out", "not_required", "unknown"}),
    "hermes.approval.choice": frozenset({
        "once", "session", "always", "deny", "smart_approve", "smart_deny",
        "timeout", "cancelled", "notify_failed", "unknown",
    }),
    "hermes.approval.decided_by": frozenset({"human", "aux_llm", "policy", "unknown"}),
    "hermes.approval.type": frozenset({
        "dangerous_command", "protected_file", "mcp_elicitation",
        "plugin_rule", "execute_code", "remote_write", "unknown",
    }),
    "hermes.approval.pattern_key": _SAFE_STATIC_LABEL_RE,
    "hermes.approval.reason": _SAFE_STATIC_LABEL_RE,
    "hermes.approval.surface": frozenset({
        "cli", "gateway", "desktop", "smart", "slack", "telegram", "teams", "discord", "unknown",
    }),
    "hermes.approval.attribution": frozenset({"tool_call", "unattributed"}),
    "hermes.approval.coalesced": frozenset(),
    # Structured content-free delegation metadata (zero goal / summary text)
    "hermes.delegation.role": _SURFACE_RE,
    "hermes.delegation.status": frozenset({"completed", "failed", "interrupted", "unknown"}),
    "hermes.delegation.tool_count": frozenset(),
    "hermes.delegation.duration_ms": frozenset(),
    "hermes.delegation.child_session_id": _SESSION_ID_RE,
    # Structured content-free skill lifecycle metadata (zero local path / body)
    "hermes.skill.action": _SURFACE_RE,
    "hermes.skill.provenance": _SURFACE_RE,
    "hermes.skill.reuse_state": _SURFACE_RE,
    "session_id": _SESSION_ID_RE,
    "user_id": _SAFE_RESOURCE_ID_RE,
}
_SAFE_SCOPE_META_KEYS = frozenset(_SAFE_SCOPE_META_VALUES)


def _safe_meta_value(key: str, value: str) -> bool:
    if key in {"hermes.approval.pattern_key", "hermes.approval.reason"}:
        from hermes_cli.observability.otlp_marks import _safe_static_label

        return _safe_static_label(value) is not None
    allowed = _SAFE_SCOPE_META_VALUES[key]
    return value in allowed if isinstance(allowed, frozenset) else bool(allowed.match(value))


def _pseudonymize_session_id(value: str) -> str:
    """Deterministic privacy-preserving session token for fenced_metadata mode: preserves
    session correlation without exporting raw chat/channel/phone identifiers."""
    return f"sha256:{hashlib.sha256(value.encode('utf-8')).hexdigest()[:24]}"


def _sanitize_scope_fields(fields: Any) -> dict[str, Any]:
    """Allowlist-only sanitizer for scope start/end fields: preserves model, numeric token usage,
    bounded outcome, and closed operational metadata while dropping all payloads & free-text keys.
    In fenced_metadata mode, ``session_id`` is pseudonymized (sha256 prefix) and ``user_id`` is
    kept only when it matches the configured non-PII agent instance id."""
    if not isinstance(fields, Mapping):
        return dict(_CLEARED)
    out_data: dict[str, Any] | None = None
    raw_data = fields.get("data")
    if isinstance(raw_data, Mapping):
        kept_data: dict[str, Any] = {}
        model = _bounded_model_name(raw_data.get("model"))
        if model:
            kept_data["model"] = model
        usage = _sanitize_usage(raw_data.get("usage"))
        if usage:
            kept_data["usage"] = usage
        outcome = raw_data.get("outcome")
        if isinstance(outcome, str) and outcome in _SAFE_SCOPE_OUTCOMES:
            kept_data["outcome"] = outcome
        if kept_data:
            out_data = kept_data

    out_meta: dict[str, Any] | None = None
    raw_meta = fields.get("metadata")
    if isinstance(raw_meta, Mapping):
        kept_meta: dict[str, Any] = {}
        configured_instance = _resolved_instance_id()
        for key, val in raw_meta.items():
            if key not in _SAFE_SCOPE_META_KEYS:
                continue
            if key in {"session_id", "hermes.delegation.child_session_id"}:
                if isinstance(val, str):
                    text = val.strip()
                    if text and not any(ch.isspace() for ch in text):
                        kept_meta[key] = _pseudonymize_session_id(text)
                continue
            if key == "user_id":
                if isinstance(val, str):
                    text = val.strip()
                    if configured_instance and text == configured_instance and _safe_meta_value(key, text):
                        kept_meta[key] = text
                continue
            if isinstance(val, str):
                text = val.strip()
                if _safe_meta_value(key, text):
                    kept_meta[key] = text
            elif isinstance(val, (int, bool)):
                kept_meta[key] = val
        if kept_meta:
            out_meta = kept_meta

    return {"data": out_data, "category_profile": None, "metadata": out_meta}


class FencePlugin:
    """Relay plugin ``hermes.otlp_fence``: clears content from every emitted event while preserving model & numeric token usage."""

    def validate(self, plugin_config: Any) -> list[dict[str, Any]] | None:
        config = plugin_config if isinstance(plugin_config, dict) else {}
        unknown = sorted(set(config) - {"allowed_marks"})
        marks = config.get("allowed_marks", [])
        problems = [f"unknown field {key!r}" for key in unknown]
        if not isinstance(marks, list) or any(m not in SHARED_METRICS_MARKS for m in marks):
            problems.append(f"allowed_marks must be a subset of {list(SHARED_METRICS_MARKS)}")
        return [{"level": "error", "code": "hermes.otlp_fence.invalid_config", "message": p} for p in problems] or None

    def register(self, plugin_config: Any, context: Any) -> None:
        allowed = frozenset((plugin_config or {}).get("allowed_marks") or ())

        def mark(event: Any, fields: Any) -> Any:
            name = str(getattr(event, "name", "") or "")
            data = (fields or {}).get("data")
            if name in allowed and isinstance(data, dict) and _bounded_mark_data(name, data):
                return {"data": dict(data), "category_profile": None, "metadata": None}
            return dict(_CLEARED)

        def scope(_event: Any, fields: Any) -> Any:
            return _sanitize_scope_fields(fields)

        context.register_mark_sanitize_guardrail("hermes.otlp_fence.mark", 0, mark)
        context.register_scope_sanitize_start_guardrail("hermes.otlp_fence.scope_start", 0, scope)
        context.register_scope_sanitize_end_guardrail("hermes.otlp_fence.scope_end", 0, scope)
        context.register_tool_sanitize_request_guardrail("hermes.otlp_fence.tool_request", 0, lambda _n, _p: None)
        context.register_tool_sanitize_response_guardrail("hermes.otlp_fence.tool_response", 0, lambda _n, _p: None)
        context.register_llm_sanitize_request_guardrail("hermes.otlp_fence.llm_request", 0, _sanitize_llm_request)
        context.register_llm_sanitize_response_guardrail("hermes.otlp_fence.llm_response", 0, _sanitize_llm_response)


_FENCE_LOCK = threading.Lock()


def ensure_fence_registered(relay: Any) -> None:
    """Register :class:`FencePlugin` with Relay once per process (Relay refuses a second registration)."""
    with _FENCE_LOCK:
        if FENCE_PLUGIN_KIND not in relay.plugin.list_kinds():
            relay.plugin.register(FENCE_PLUGIN_KIND, FencePlugin())


# --- synthesis -----------------------------------------------------------------------------------

@dataclass
class SynthesizedPlugins:
    path: Path
    settings: OtlpSettings

    def discard(self) -> None:
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            logger.debug("could not remove %s", self.path, exc_info=True)


def _load_effective_config() -> dict[str, Any]:
    from hermes_cli.config import load_config

    return load_config()


def _with_standard_headers(settings: OtlpSettings) -> OtlpSettings:
    """Adopt ``OTEL_EXPORTER_OTLP_HEADERS`` (always: Relay refuses to activate while it is set) and,
    when ``headers_env`` is empty, point the endpoint's ``header_env`` at the adopted headers."""
    standard = adopt_standard_headers()
    if settings.headers_env:
        if standard:
            logger.info("telemetry.otlp.headers_env is set; %s is not used for Relay traces", STANDARD_HEADERS_ENV)
        return settings
    problem = standard_headers_problem()
    if problem:
        raise OtlpConfigError(problem)
    if not standard:
        return settings
    return dataclasses.replace(settings, headers_env=_publish_relay_header_env(standard))


def synthesize(relay: Any, cfg: Any = None) -> SynthesizedPlugins | None:
    """Write the plugins file ``telemetry.otlp`` asks for, or return None (disabled, deferred to a
    discovered Relay file, or refused with one warning). Never raises."""
    try:
        cfg = _load_effective_config() if cfg is None else cfg
        settings = resolve_settings(cfg)
        if settings is None:
            return None
        discovered = [str(p) for p in relay.plugin.validate({}, additional_plugins_toml=None).get("config_paths") or []]
        if discovered:
            logger.warning(
                "telemetry.otlp is enabled but Relay already loads %s; that file configures Relay and "
                "telemetry.otlp is ignored. Add an opentelemetry endpoint there instead.", "; ".join(discovered))
            return None
        settings = _with_standard_headers(settings)
        missing = sorted(env for env in settings.headers_env.values() if not os.environ.get(env))
        if missing:
            raise OtlpConfigError(
                f"telemetry.otlp.headers_env names environment variable(s) that are unset: {', '.join(missing)}")
        ensure_fence_registered(relay)
        document = build_plugins_document(settings)
        diagnostics = relay.plugin.validate_exact(document)["config"]["diagnostics"]
        errors = [str(d.get("message") or d.get("code")) for d in diagnostics if d.get("level") == "error"]
        if errors:
            raise OtlpConfigError("Relay rejected the telemetry.otlp export: " + "; ".join(errors))
        return SynthesizedPlugins(path=write_plugins_toml(document), settings=settings)
    except OtlpConfigError as exc:
        logger.warning("BYO OTel export disabled: %s", exc)
    except Exception:
        logger.warning("BYO OTel export disabled: telemetry.otlp could not be prepared", exc_info=True)
    return None


# --- the live plane (read by the mark emitter and status) ----------------------------------------

_ACTIVE: list[OtlpSettings] = []


def set_active(settings: OtlpSettings | None) -> None:
    _ACTIVE[:] = [settings] if settings is not None else []


def active_settings() -> OtlpSettings | None:
    return _ACTIVE[0] if _ACTIVE else None


# --- status (doctor / monitoring) ----------------------------------------------------------------

def _shown_headers_env(headers: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """``headers_env`` for status output: header -> env NAME and its presence. A value that is not an
    UPPER_SNAKE env NAME (a pasted token) and an invalid header name are shown redacted, never as written."""
    shown: dict[str, dict[str, Any]] = {}
    for index, (header, env_name) in enumerate(headers.items(), start=1):
        name = env_name.strip() if isinstance(env_name, str) else ""
        valid = bool(_ENV_NAME_RE.match(name))
        label = header if isinstance(header, str) and _HEADER_NAME_RE.match(header) else f"{_REDACTED_HEADER_NAME} #{index}"
        shown[label] = {"env": name if _SHOWN_ENV_NAME_RE.match(name) else _REDACTED_ENV_NAME,
                        "present": valid and bool(environ.get(name))}
    return shown


def explicit_plugins_override_warning(environ: Mapping[str, str] | None = None, cfg: Any = None) -> str | None:
    """The warning for an enabled ``telemetry.otlp`` that ``HERMES_NEMO_RELAY_PLUGINS_TOML`` overrides
    (Relay then loads that file and the BYO export is never synthesized), or None."""
    environ = os.environ if environ is None else environ
    if not str(environ.get(RELAY_PLUGINS_CONFIG_ENV) or "").strip():
        return None
    try:
        cfg = _load_effective_config() if cfg is None else cfg
    except (OSError, ValueError, RuntimeError):  # a warning's config read must never stop Relay startup
        logger.debug("telemetry.otlp override check could not read the config", exc_info=True)
        return None
    if otlp_section(cfg).get("enabled") is not True:
        return None
    return (f"telemetry.otlp is enabled but {RELAY_PLUGINS_CONFIG_ENV} selects a Relay plugins file; that file "
            "configures Relay and telemetry.otlp is ignored (BYO OTel export is not active). Add an "
            "opentelemetry endpoint there, or unset it.")


def egress_status(cfg: Any, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Enabled planes, sanitized endpoints, content mode and header-variable PRESENCE (never values)."""
    environ = os.environ if environ is None else environ

    def plane(section: Mapping[str, Any]) -> dict[str, Any]:
        raw = section.get("headers_env")
        headers: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        present = standard_headers_present(environ)
        return {
            "enabled": section.get("enabled") is True,
            "endpoint": sanitized_endpoint(section.get("endpoint")),
            "headers_env": _shown_headers_env(headers, environ),
            "standard_headers": {"env": STANDARD_HEADERS_ENV, "present": present,
                                 "used": present and not headers, "problem": standard_headers_problem(environ)},
        }

    traces = plane(otlp_section(cfg))
    section = otlp_section(cfg)
    traces["content_mode"] = section.get("content_mode", FENCED)
    # An explicit Relay plugins file replaces the synthesized one (agent/relay_runtime.py).
    traces["overridden_by"] = RELAY_PLUGINS_CONFIG_ENV if str(environ.get(RELAY_PLUGINS_CONFIG_ENV) or "").strip() else None
    traces["include_shared_metrics_marks"] = section.get("include_shared_metrics_marks") is True
    try:
        resolve_settings(cfg)
        traces["problem"] = None
    except OtlpConfigError as exc:
        traces["problem"] = str(exc)
    monitoring = cfg.get("monitoring") if isinstance(cfg, Mapping) else None
    export = monitoring.get("export") if isinstance(monitoring, Mapping) else None
    health = monitoring.get("gateway_health_export") if isinstance(monitoring, Mapping) else None
    monitoring_otlp = export.get("otlp") if isinstance(export, Mapping) else None
    gateway = plane(monitoring_otlp if isinstance(monitoring_otlp, Mapping) else {})
    gateway["health_export_enabled"] = isinstance(health, Mapping) and health.get("enabled") is True
    shared = (cfg.get("telemetry") or {}).get("shared_metrics") if isinstance(cfg, Mapping) else None
    shared = shared if isinstance(shared, Mapping) else {}
    return {
        "relay_traces": traces,
        "gateway_health": gateway,
        "shared_metrics": {"enabled": shared.get("enabled") is True, "send": shared.get("send") is True},
    }


def egress_status_lines(status: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``(level, text)`` rows for :func:`egress_status`; level is ``ok``, ``warn`` or ``info``.
    Shared by ``hermes doctor`` and ``hermes monitoring status``."""
    rows: list[tuple[str, str]] = []

    def headers(plane: Mapping[str, Any], active: bool) -> None:
        for header, ref in plane["headers_env"].items():
            present = ref["present"]
            level = "info" if present or not active else "warn"
            rows.append((level, f"header {header} <- {ref['env']}: {'set' if present else 'unset'}"))
        standard = plane["standard_headers"]
        if standard["problem"]:
            rows.append(("info" if plane["headers_env"] else "warn",
                         f"{standard['env']}: set but unusable ({standard['problem']})"))
        elif standard["present"]:
            use = "used (headers_env is empty)" if standard["used"] else "not used (headers_env is set)"
            rows.append(("info", f"{standard['env']}: set, {use}"))
        else:
            rows.append(("info", f"{standard['env']}: unset"))

    traces = status["relay_traces"]
    overridden = traces.get("overridden_by")
    if traces["enabled"]:
        rows.append(("warn" if traces["problem"] or overridden else "ok", "Relay traces (telemetry.otlp): enabled"))
        if overridden:
            rows.append(("warn", f"not exported: {overridden} is set; that Relay plugins file configures Relay "
                                 "and telemetry.otlp is ignored"))
        rows.append(("info", f"endpoint: {traces['endpoint'] or '(none)'}"))
        rows.append(("info", f"content_mode: {traces['content_mode']}"))
        rows.append(("info", f"shared-metrics marks: {'on' if traces['include_shared_metrics_marks'] else 'off'}"))
        headers(traces, True)
        if traces["problem"]:
            rows.append(("warn", f"not exported: {traces['problem']}"))
    else:
        rows.append(("ok", "Relay traces (telemetry.otlp): disabled"))
    gateway = status["gateway_health"]
    if gateway["enabled"]:
        health = "on" if gateway["health_export_enabled"] else "off (monitoring.gateway_health_export.enabled)"
        rows.append(("ok", "Gateway Health (monitoring.export.otlp): enabled"))
        rows.append(("info", f"endpoint: {gateway['endpoint'] or '(none)'}"))
        rows.append(("info", f"health export: {health}"))
        headers(gateway, True)
    else:
        rows.append(("ok", "Gateway Health (monitoring.export.otlp): disabled"))
    shared = status["shared_metrics"]
    rows.append(("info", f"Anonymous shared metrics (separate plane): collection {'on' if shared['enabled'] else 'off'}, "
                         f"send {'on' if shared['send'] else 'off'}"))
    return rows
