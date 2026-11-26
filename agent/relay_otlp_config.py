"""Bring-your-own OpenTelemetry export: ``telemetry.otlp`` -> a NeMo Relay 0.11 plugins document.

When ``telemetry.otlp.enabled`` is true and nothing else configures Relay plugins (no explicit
``HERMES_NEMO_RELAY_PLUGINS_TOML`` and no Relay-discovered user or ``/etc/nemo-relay`` file), the
Relay runtime asks :func:`synthesize` for an explicit ``plugins.toml``. The document is built for the
exact Relay 0.11 shape (observability ``version = 4``, one ``opentelemetry`` trace endpoint) and is
checked with Relay's own ``validate_exact`` before the runtime initializes with it.

Secrets never reach the file: headers are written as ``header_env`` (header name -> environment
variable NAME) and Relay reads the values when it initializes. URLs with credentials are refused.

``content_mode``:

- ``fenced_metadata`` (default): ``enable_full_payloads = false`` plus the ``hermes.otlp_fence``
  plugin, whose Relay sanitize guardrails remove LLM request/response payloads, tool args/results,
  scope inputs/outputs and every event's data and metadata before any Relay subscriber sees the
  event. Span names, structure, timings and mark names remain. With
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

logger = logging.getLogger(__name__)

CONTENT_MODES = ("fenced_metadata", "full_traces")
FENCED, FULL = CONTENT_MODES
FENCE_PLUGIN_KIND = "hermes.otlp_fence"
SERVICE_NAME = "hermes-agent"
CONTENT_MODE_RESOURCE_ATTRIBUTE = "hermes.telemetry.content_mode"
# Marks whose data is a closed shared-metrics dimension set (hermes_cli.observability.shared_metrics_contract).
SHARED_METRICS_MARKS = ("hermes.skill.lifecycle", "hermes.skill.load", "hermes.tool_approval")
# Relay streaming chunks are never useful as span events and can be numerous.
_MARK_EXCLUDE_NAMES = ("llm.chunk",)

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")
_SCHEMES = frozenset({"http", "https"})


class OtlpConfigError(ValueError):
    """``telemetry.otlp`` is enabled but cannot be exported as configured."""


@dataclass(frozen=True)
class OtlpSettings:
    endpoint: str
    headers_env: dict[str, str] = field(default_factory=dict)
    content_mode: str = FENCED
    include_shared_metrics_marks: bool = False
    resource_attributes: dict[str, str] = field(default_factory=dict)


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
        headers[header] = env_name.strip()
    return headers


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
    return OtlpSettings(
        endpoint=check_endpoint(section.get("endpoint")),
        headers_env=_headers_env(section.get("headers_env") or {}),
        content_mode=mode,
        include_shared_metrics_marks=section.get("include_shared_metrics_marks") is True,
        resource_attributes=_resource_attributes(section.get("resource_attributes")),
    )


def allowed_marks(settings: OtlpSettings) -> list[str]:
    return sorted(SHARED_METRICS_MARKS) if settings.include_shared_metrics_marks else []


def build_plugins_document(settings: OtlpSettings) -> dict[str, Any]:
    """The Relay plugins document (``version = 1`` host file, observability ``version = 4``)."""
    fenced = settings.content_mode == FENCED
    endpoint = {
        "type": "full",
        "endpoint": settings.endpoint,
        "transport": "http_binary",
        "mark_projection": "event",
        "mark_exclude_names": list(_MARK_EXCLUDE_NAMES),
        "service_name": SERVICE_NAME,
        "header_env": dict(settings.headers_env),
        "resource_attributes": {**settings.resource_attributes, CONTENT_MODE_RESOURCE_ATTRIBUTE: settings.content_mode},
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


class FencePlugin:
    """Relay plugin ``hermes.otlp_fence``: clears content from every emitted event."""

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
            if name in allowed and _bounded_mark_data(name, data):
                return {"data": dict(data), "category_profile": None, "metadata": None}
            return dict(_CLEARED)

        def scope(_event: Any, _fields: Any) -> Any:
            return dict(_CLEARED)

        context.register_mark_sanitize_guardrail("hermes.otlp_fence.mark", 0, mark)
        context.register_scope_sanitize_start_guardrail("hermes.otlp_fence.scope_start", 0, scope)
        context.register_scope_sanitize_end_guardrail("hermes.otlp_fence.scope_end", 0, scope)
        context.register_tool_sanitize_request_guardrail("hermes.otlp_fence.tool_request", 0, lambda _n, _p: None)
        context.register_tool_sanitize_response_guardrail("hermes.otlp_fence.tool_response", 0, lambda _n, _p: None)
        context.register_llm_sanitize_request_guardrail("hermes.otlp_fence.llm_request", 0, lambda _r, _c: None)
        context.register_llm_sanitize_response_guardrail("hermes.otlp_fence.llm_response", 0, lambda _r, _c: None)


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

def egress_status(cfg: Any, environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Enabled planes, sanitized endpoints, content mode and header-variable PRESENCE (never values)."""
    environ = os.environ if environ is None else environ

    def plane(section: Mapping[str, Any]) -> dict[str, Any]:
        raw = section.get("headers_env")
        headers: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        return {
            "enabled": section.get("enabled") is True,
            "endpoint": sanitized_endpoint(section.get("endpoint")),
            "headers_env": {str(h): {"env": str(v), "present": bool(environ.get(str(v)))} for h, v in headers.items()},
        }

    traces = plane(otlp_section(cfg))
    section = otlp_section(cfg)
    traces["content_mode"] = section.get("content_mode", FENCED)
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

    traces = status["relay_traces"]
    if traces["enabled"]:
        rows.append(("warn" if traces["problem"] else "ok", "Relay traces (telemetry.otlp): enabled"))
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
