"""Memory-provider setup dashboard routes (schema, existing values, external dependency install).

Extracted from ``hermes_cli.web_server``; helpers/state that tests monkeypatch on
``web_server`` stay there and are late-bound (cycle-safe).
"""

import contextlib
import json
import logging
import math
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException

from hermes_cli.web_deps import late
from hermes_cli.web_server_dashboard import _invalidate_plugins_hub_cache
from hermes_cli.web_server_memory import (
    _coerce_bool, _field_default, _field_is_set, _field_value, _field_visible, _load_memory_provider, _memory_provider_manifest, _memory_provider_setup_info, _memory_provider_setup_manifest, _normalize_memory_provider_schema, _read_memory_provider_existing_values, _require_memory_provider_ready, _run_setup_command,
)
from hermes_cli.web_models import MemoryProviderConfigUpdate, MemoryProviderSetupRequest
from hermes_cli.config_backend import CONFIG_MUTATION_LOCK
from hermes_cli.web_routers._common import (
    config_write_allowed_or_409, env_write_allowed_or_409, scoped_to_thread,
)
from hermes_cli.web_routers.save_gate import SAVE_GATE
from plugins.memory.config_schema import (
    STORAGE_FLAT_JSON, STORAGE_PROVIDER, ProviderConfigSchema, ProviderField, ProviderTurnedOffError, get_provider_config_schema,
)

_log = logging.getLogger("hermes_cli.web_server")
router = APIRouter()

# Late-bound so a test's monkeypatch on the owning module wins at call time.
_named_memory_provider_status = late("_named_memory_provider_status", "hermes_cli.web_server_memory")
get_hermes_home = late("get_hermes_home", "hermes_cli.config")
load_config = late("load_config", "hermes_cli.config")
save_config = late("save_config", "hermes_cli.config")
save_env_value = late("save_env_value", "hermes_cli.config")
load_env = late("load_env", "hermes_cli.config")
# Sentinel: remove this key so it falls back to the built-in default.
_UNSET: Any = object()

_MEMORY_PROVIDER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _unknown_provider(name: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"Unknown memory provider: {name}")


@contextlib.contextmanager
def _value_errors_as_http(log_msg: str, name: str, *, passthrough_http: bool = True):
    """``ValueError`` -> 400 with its text; any other error -> logged 500 (an
    ``HTTPException`` passes through unless ``passthrough_http`` is False). A 409 is a write-lock
    refusal (managed install or administrator-pinned config/env) and always reaches the client:
    answering 500 would read as a bug in the write, not as "this value is not yours to change"."""
    try:
        yield
    except HTTPException as exc:
        if passthrough_http or exc.status_code == 409:
            raise
        _log.exception(log_msg, name)
        raise HTTPException(status_code=500, detail="Internal server error")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        _log.exception(log_msg, name)
        raise HTTPException(status_code=500, detail="Internal server error")


# ── Declared-schema surface (plugins.memory.config_schema) ────────────────────

def _coerce_field_value(field: ProviderField, raw: str) -> Any:
    """Coerce a submitted non-secret string to its native JSON type.

    A bool is stored as JSON ``false`` rather than ``"false"`` (truthy). Blank
    number/json/text clears the key (``_UNSET``); raises ``ValueError`` on malformed input.
    """
    value = (raw or "").strip()
    kind = field.kind
    if kind == "select":
        value = value or field.default
        if value not in field.allowed_values():
            raise ValueError(f"Invalid value for '{field.key}'")
        return value
    if kind == "bool":
        from utils import is_truthy_value
        return is_truthy_value(value)
    if not value:
        return _UNSET
    if kind == "number":
        try:
            number = float(value)
        except ValueError as exc:
            raise ValueError(f"Invalid number for '{field.key}'") from exc
        return int(number) if number.is_integer() else number
    if kind == "json":
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid JSON for '{field.key}'") from exc
        if isinstance(parsed, (dict, list)):
            return parsed
        raise ValueError(f"'{field.key}' must be a JSON object or array")
    return value


def _read_json_dict(path: Path, what: str) -> dict[str, Any]:
    """Read a JSON object from ``path``; missing/unreadable/non-dict -> ``{}``."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        _log.warning("Failed to read %s from %s", what, path, exc_info=True)
        return {}
    return data if isinstance(data, dict) else {}


def _flat_json_path(provider: ProviderConfigSchema) -> Path:
    return get_hermes_home() / provider.name / "config.json"


def _read_flat_json(provider: ProviderConfigSchema) -> dict[str, Any]:
    return _read_json_dict(_flat_json_path(provider), "memory provider config")


def _provider_instance(provider: ProviderConfigSchema):
    """The loaded provider behind a ``STORAGE_PROVIDER`` schema (it owns its config layout)."""
    instance = _load_memory_provider(provider.name, register_skills=False)  # the panel never registers skills
    if instance is None:  # it declares a panel, so it is known: it is parked or failed to load
        from plugins.memory import parked_provider_notice
        detail = parked_provider_notice(provider.name) or f"Memory provider {provider.name} could not be loaded; see the logs"
        raise HTTPException(status_code=503, detail=detail)
    return instance


def _declared_schema(name: str) -> Optional[ProviderConfigSchema]:
    """The provider's ``CONFIG_SCHEMA``, None when it declares no panel; 503 with the way back on when the
    provider is turned off."""
    try:
        return get_provider_config_schema(name)
    except ProviderTurnedOffError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _submitted_secrets(provider: ProviderConfigSchema, values: dict[str, str]) -> list:
    """The ``(field, submitted)`` pairs of each non-blank secret submission."""
    pairs = ((field, (values.get(field.key) or "").strip()) for field in provider.fields if field.is_secret)
    return [(field, submitted) for field, submitted in pairs if submitted]


def _require_secret_envs_writable(secrets: list) -> None:
    """409 before ANY write when a submitted secret's ``.env`` key is locked (managed install or
    administrator pin): ``save_env_value`` only prints its refusal and returns."""
    for field, _submitted in secrets:
        if field.env_key:
            env_write_allowed_or_409(field.env_key, "set")


def _save_submitted_secrets(provider: ProviderConfigSchema, values: dict[str, str]) -> list:
    """Persist each non-blank secret submission to the env store (when the field has an
    ``env_key``); return the ``(field, submitted)`` pairs for backend-specific handling."""
    saved = _submitted_secrets(provider, values)
    for field, submitted in saved:
        if field.env_key:
            save_env_value(field.env_key, submitted)
    return saved


def _apply_field_values(provider: ProviderConfigSchema, values: dict[str, str], target: dict[str, Any]) -> None:
    """Apply :func:`_submitted_natives` to ``target`` in place; ``_UNSET`` clears the key and its aliases."""
    natives = _submitted_natives(provider, values)
    for field in provider.fields:
        if field.key not in natives:
            continue
        coerced = natives[field.key]
        if coerced is _UNSET:
            for key in (field.key, *field.aliases):
                target.pop(key, None)
        else:
            target[field.key] = coerced


def _write_json_0600(path: Path, data: dict[str, Any]) -> None:
    from utils import atomic_json_write
    from hermes_constants import mkdir_under_hermes_home
    mkdir_under_hermes_home(path.parent)
    atomic_json_write(path, data, mode=0o600)


def _write_provider_flat(provider: ProviderConfigSchema, values: dict[str, str]) -> None:
    existing = _read_flat_json(provider)
    _save_submitted_secrets(provider, values)
    _apply_field_values(provider, values, existing)
    _write_json_0600(_flat_json_path(provider), existing)


def _submitted_natives(provider: ProviderConfigSchema, values: dict[str, str]) -> dict[str, Any]:
    """The submitted non-secret fields as natives, ``_UNSET`` for a cleared one (only keys present in
    ``values``, so a partial save never clobbers fields owned by another surface)."""
    return {field.key: _coerce_field_value(field, values[field.key])
            for field in provider.fields if not field.is_secret and field.key in values}


def _write_provider_own(provider: ProviderConfigSchema, values: dict[str, str]) -> None:
    """Hand the submitted fields to the provider's ``write_config_fields`` (natives, ``None`` = clear,
    non-blank secrets included); secrets reach ``.env`` only once the provider accepted the write."""
    fields: dict[str, Any] = {field.key: submitted for field, submitted in _submitted_secrets(provider, values)}
    fields.update({k: None if v is _UNSET else v for k, v in _submitted_natives(provider, values).items()})
    try:
        _provider_instance(provider).write_config_fields(fields, str(get_hermes_home()))
    except NotImplementedError as exc:  # declares storage=provider without the writer: a plugin bug
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    _save_submitted_secrets(provider, values)


def _serialize_field_value(field: ProviderField, value: Any) -> str:
    """Render a stored native value as the string the generic UI edits (``None`` = key
    absent -> declared default; bools -> "true"/"false"; JSON containers re-encoded)."""
    if value is None:
        return field.default
    if field.kind == "bool":
        from utils import is_truthy_value
        return "true" if is_truthy_value(value) else "false"
    if field.kind == "json" and isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def _read_field(field: ProviderField, sources: tuple, env: dict[str, str]) -> Any:
    """Stored native value from the first source holding it, else ``None``.

    Presence (``key in source``) decides, not truthiness, so a stored ``False``
    or ``0`` survives instead of being mistaken for "unset".
    """
    for source in sources:
        for source_key in (field.key, *field.aliases):
            if source_key in source and source[source_key] is not None:
                return source[source_key]
    for env_key in field.env_fallbacks:
        if env.get(env_key):
            return env[env_key]
    return None


def _declared_field_is_set(field: ProviderField, sources: tuple, env: dict[str, str]) -> bool:
    if any(env_key and env.get(env_key) for env_key in (field.env_key, *field.env_fallbacks)):
        return True
    return any(source.get(k) for source in sources for k in (field.key, *field.aliases))


_WARNED_STORAGE: set[tuple[str, str]] = set()


def _declared_provider_payload(provider: ProviderConfigSchema) -> dict[str, Any]:
    if provider.storage not in _STORAGE_WRITERS:
        if (provider.name, provider.storage) not in _WARNED_STORAGE:
            _WARNED_STORAGE.add((provider.name, provider.storage))
            _log.warning("memory provider %s declares unsupported config storage %r; no panel", provider.name, provider.storage)
        return {"name": provider.name, "label": provider.label, "docs_url": provider.docs_url, "fields": []}
    env = load_env()
    # A provider-owned layout reports presence (a stored False/0 is set); a flat file, truthiness.
    own = provider.storage == STORAGE_PROVIDER
    if own:
        stored = _provider_instance(provider).read_config_fields(str(get_hermes_home())) or {}
        data, placeholders = dict(stored.get("values") or {}), dict(stored.get("placeholders") or {})
    else:
        data, placeholders = _read_flat_json(provider), {}
    sources = (data,)

    fields: list[dict[str, Any]] = []
    for field in provider.fields:
        entry = {k: getattr(field, k) for k in ("key", "label", "kind", "description", "info", "placeholder", "inline", "group")}
        entry["options"] = [{"value": o.value, "label": o.label, "description": o.description} for o in field.options]
        if not field.placeholder and placeholders.get(field.key):
            entry["placeholder"] = str(placeholders[field.key])
        if field.is_secret:
            entry["value"] = ""  # secrets are write-only over the API
            entry["is_set"] = _declared_field_is_set(field, sources, env)
            fields.append(entry)
            continue
        native = _read_field(field, sources, env)
        value = _serialize_field_value(field, native)
        if field.kind == "select" and value not in field.allowed_values():
            value = field.default
        entry["value"] = value
        # Presence, not truthiness — a stored False/0 is still "set".
        entry["is_set"] = native is not None if own else bool(value)
        fields.append(entry)
    return {"name": provider.name, "label": provider.label, "docs_url": provider.docs_url, "fields": fields}


def _stringify_submitted(value: Any) -> str:
    """The declared-schema path edits strings; the dashboard may send natives."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def _memory_section(config: dict[str, Any]) -> dict[str, Any]:
    """Return ``config["memory"]`` as a dict, creating/replacing a non-dict value."""
    memory_config = config.get("memory")
    if not isinstance(memory_config, dict):
        memory_config = config["memory"] = {}
    return memory_config


_STORAGE_WRITERS = {STORAGE_FLAT_JSON: _write_provider_flat, STORAGE_PROVIDER: _write_provider_own}


def _update_memory_provider_config(provider: ProviderConfigSchema, values: dict[str, str]) -> None:
    writer = _STORAGE_WRITERS.get(provider.storage)
    if writer is None:  # an unknown kind must not fall back to writing a stray flat file
        raise ValueError(f"Memory provider {provider.name} declares unsupported config storage {provider.storage!r}")
    _require_secret_envs_writable(_submitted_secrets(provider, values))
    writer(provider, values)
    with CONFIG_MUTATION_LOCK:  # RMW span vs. the dashboard's config autosave
        config = load_config()
        memory_config = _memory_section(config)
        if memory_config.get("provider") != provider.name:
            memory_config["provider"] = provider.name
            save_config(config)


# ── Setup: dependency installation ────────────────────────────────────────────

def _trim_setup_output(value: Optional[str], limit: int = 4000) -> str:
    text = str(value or "")
    return text if len(text) <= limit else f"{text[:limit]}\n... truncated ..."


def _command_result(
    *, kind: str, name: str, status: str, command: str = "",
    completed: Optional[subprocess.CompletedProcess] = None, error: Optional[str] = None,
) -> dict[str, Any]:
    return {
        "kind": kind, "name": name, "status": status, "command": command,
        "returncode": None if completed is None else completed.returncode,
        "stdout": "" if completed is None else _trim_setup_output(completed.stdout),
        "stderr": _trim_setup_output(error or ("" if completed is None else completed.stderr)),
    }


def _install_memory_provider_python_dependencies(name: str) -> list[dict[str, Any]]:
    from hermes_cli.memory_setup import prepare_memory_provider_dependencies

    command = "hermes pm install"
    try:
        _manifest, status = prepare_memory_provider_dependencies(name)
    except Exception as exc:
        return [_command_result(kind="pip", name=name, status="failed", command=command, error=str(exc))]
    return [_command_result(kind="pip", name=name, status=status, command=command)] if status else []


def _run_setup_step(results: list, kind: str, name: str, command: str, status_of, **kwargs) -> Optional[int]:
    """Run a setup command, append its result row; returncode or None on spawn failure."""
    try:
        completed = _run_setup_command(command if kwargs.get("shell") else shlex.split(command), display=command, **kwargs)
    except Exception as exc:
        results.append(_command_result(kind=kind, name=name, status=status_of(None), command=command, error=str(exc)))
        return None
    results.append(_command_result(kind=kind, name=name, status=status_of(completed.returncode == 0), command=command, completed=completed))
    return completed.returncode


def _install_memory_provider_external_dependencies(dependencies: list[dict[str, str]]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for dep in dependencies:
        name = dep.get("name") or "dependency"
        check_cmd = dep.get("check") or ""
        install_cmd = dep.get("install") or ""
        # Check first: "already_installed" short-circuits; a failed check is
        # "missing" when an install step can fix it, "failed" otherwise.
        if check_cmd and _run_setup_step(
            results, "external_check", name, check_cmd,
            lambda ok: "already_installed" if ok else ("missing" if install_cmd else "failed"), timeout=20,
        ) == 0:
            continue
        if not install_cmd:
            continue
        rc = _run_setup_step(  # noqa: S604 -- install step the provider's setup manifest declares, run on the user's setup request
            results, "external_install", name, install_cmd, lambda ok: "installed" if ok else "failed",
            shell=True, timeout=300,
        )
        if check_cmd and rc == 0:
            _run_setup_step(results, "external_check", name, check_cmd, lambda ok: "verified" if ok else "failed", timeout=20)
    return results


def _install_memory_provider_setup(name: str) -> dict[str, Any]:
    provider = _load_memory_provider(name)
    manifest = _memory_provider_manifest(name)
    if provider is None and not manifest:
        raise _unknown_provider(name)
    results = _install_memory_provider_python_dependencies(name)
    try:
        setup, _inputs = _memory_provider_setup_manifest(name)
    except Exception as exc:
        results.append(_command_result(kind="setup", name=name, status="failed", error=str(exc)))
        setup = {"external_dependencies": []}
    results.extend(_install_memory_provider_external_dependencies(setup["external_dependencies"]))
    if not results:
        results.append(_command_result(kind="setup", name=name, status="no_declared_steps"))
    ok = all(result["status"] != "failed" for result in results)
    return {"ok": ok, "provider": name, "results": results, "status": _named_memory_provider_status(name)}


# ── Legacy provider surface (provider.config_schema()) ────────────────────────

def _memory_provider_payload(name: str, provider: Any) -> dict[str, Any]:
    data = _read_memory_provider_existing_values(name)
    fields = [
        {
            **{k: field[k] for k in ("key", "label", "kind", "description", "placeholder", "required")},
            "value": "" if field["kind"] == "secret" else _field_value(field, data),
            "is_set": _field_is_set(field, data), "options": field.get("options", []), "url": field.get("url", ""),
            **{k: field.get(k) for k in ("when", "minimum", "maximum", "step")},
        }
        for field in _normalize_memory_provider_schema(name, provider)
    ]
    return {
        "name": name, "label": name.replace("_", " ").replace("-", " ").title(), "fields": fields,
        "setup": _memory_provider_setup_info(name),
    }


def _coerce_schema_number(field: dict[str, Any], raw: Any) -> int | float:
    value = raw if raw is not None and raw != "" else _field_default(field)
    try:
        if isinstance(value, bool) or not math.isfinite(result := float(value)):
            raise ValueError
        if field["kind"] == "integer":
            if not result.is_integer():
                raise ValueError
            result = int(result)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid numeric value for '{field['key']}'") from exc
    minimum, maximum = field.get("minimum"), field.get("maximum")
    if minimum is not None and result < minimum:
        raise ValueError(f"'{field['key']}' must be at least {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"'{field['key']}' must be at most {maximum}")
    return result


def _coerce_schema_field(field: dict[str, Any], raw: Any) -> Any:
    kind = field["kind"]
    if kind == "boolean":
        return _coerce_bool(raw, default=_coerce_bool(_field_default(field), default=False))
    if kind in {"integer", "number"}:
        return _coerce_schema_number(field, raw)
    value = str(raw if raw is not None else "").strip()
    if kind == "select":
        value = value or str(_field_default(field))
        if value not in {opt["value"] for opt in field.get("options", [])}:
            raise ValueError(f"Invalid value for '{field['key']}'")
        return value
    return value or _field_default(field)


def _save_memory_provider_native_config(name: str, provider: Any, values: dict[str, Any]) -> None:
    if provider is not None and hasattr(provider, "save_config"):
        try:
            from agent.memory_provider import MemoryProvider as _BaseMemoryProvider
        except Exception:
            _BaseMemoryProvider = None
        if _BaseMemoryProvider is None or type(provider).save_config is not _BaseMemoryProvider.save_config:
            provider.save_config(values, str(get_hermes_home()))
            return
    with CONFIG_MUTATION_LOCK:  # RMW span vs. the dashboard's config autosave
        cfg = load_config()
        memory_cfg = _memory_section(cfg)
        current = memory_cfg.get(name)
        memory_cfg[name] = {**(current if isinstance(current, dict) else {}), **values}
        save_config(cfg)


def _write_memory_provider_config_values(name: str, provider: Any, values: dict[str, Any]) -> None:
    existing = _read_memory_provider_existing_values(name)
    fields = _normalize_memory_provider_schema(name, provider)
    fields_by_key = {field["key"]: field for field in fields}
    config_values: dict[str, Any] = {}
    secrets: dict[str, str] = {}
    for field in fields:
        if not _field_visible(field, {**existing, **config_values}, fields_by_key):
            continue
        key = field["key"]
        if field["kind"] == "secret":
            submitted = str(values.get(key) or "").strip()
            if submitted and field.get("_env_key"):
                secrets[str(field["_env_key"])] = submitted
            continue
        raw = values[key] if key in values else existing.get(key, _field_default(field))
        config_values[key] = _coerce_schema_field(field, raw)
    for env_key in secrets:
        env_write_allowed_or_409(env_key, "set")
    _save_memory_provider_native_config(name, provider, config_values)
    for env_key, secret in secrets.items():
        save_env_value(env_key, secret)


# ── Routes ────────────────────────────────────────────────────────────────────

def _require_valid_memory_provider_name(name: str) -> None:
    """Reject provider names that could traverse outside the plugin dirs.

    ``name`` is interpolated into filesystem paths by ``find_provider_dir()``
    and gates which plugin manifest's setup commands run; a strict charset
    allowlist (no path separators, no dots) makes traversal impossible.
    """
    if not _MEMORY_PROVIDER_NAME_RE.fullmatch(name or ""):
        raise _unknown_provider(name)


@router.get("/api/memory/providers/{name}/config")
async def get_memory_provider_config(name: str, surface: Optional[str] = None, profile: Optional[str] = None):
    _require_valid_memory_provider_name(name)

    def _run():
        # Undeclared providers (e.g. builtin) have no config surface; an
        # empty schema makes the generic panel render nothing.
        if surface == "declared":
            declared = _declared_schema(name)
            if declared is None:
                return {"name": name, "label": name, "docs_url": "", "fields": []}
            return _declared_provider_payload(declared)
        provider = _load_memory_provider(name)
        if provider is None:
            from plugins.memory import parked_provider_notice
            setup = {**_memory_provider_setup_info(name), "parked_notice": parked_provider_notice(name)}
            return {"name": name, "label": name, "fields": [], "setup": setup}
        return _memory_provider_payload(name, provider)

    with _value_errors_as_http("GET /api/memory/providers/%s/config failed", name):
        return await scoped_to_thread(profile, _run)


@router.post("/api/memory/providers/{name}/setup")
async def setup_memory_provider(name: str, body: MemoryProviderSetupRequest,
                                profile: Optional[str] = None):
    _require_valid_memory_provider_name(name)

    def _run():
        if body.values:
            config_write_allowed_or_409(f"save memory provider {name} configuration")
        # plugins.disabled parks the provider's code. Setup would still install its Python
        # dependencies and run the install commands of its manifest in a shell.
        from plugins.memory import parked_provider_notice
        if parked := parked_provider_notice(name):
            raise HTTPException(status_code=409, detail=parked)
        provider = _load_memory_provider(name)
        if provider is None and not _memory_provider_manifest(name):
            # No discoverable plugin directory -> no manifest that could declare
            # setup commands; refuse before the command-running path. (provider
            # may be None with a manifest present when its pip deps aren't
            # installed yet — that's the setup use case.)
            raise _unknown_provider(name)
        if provider is not None and body.values:
            with _value_errors_as_http("Failed to persist memory provider setup values for %s", name,
                                       passthrough_http=False), SAVE_GATE.save():
                _write_memory_provider_config_values(name, provider, body.values)
        _invalidate_plugins_hub_cache()
        return _install_memory_provider_setup(name)

    return await scoped_to_thread(profile, _run)


@router.put("/api/memory/providers/{name}/config")
async def update_memory_provider_config(
    name: str, body: MemoryProviderConfigUpdate, surface: Optional[str] = None, profile: Optional[str] = None
):
    _require_valid_memory_provider_name(name)
    values = body.values or {}

    def _run():
        config_write_allowed_or_409(f"save memory provider {name} configuration")
        if surface == "declared":
            declared = _declared_schema(name)
            if declared is None:
                raise _unknown_provider(name)
            with SAVE_GATE.save():
                _update_memory_provider_config(declared, {k: _stringify_submitted(v) for k, v in values.items()})
            _invalidate_plugins_hub_cache()
            return {"ok": True}
        provider = _load_memory_provider(name)
        if provider is None:
            from plugins.memory import parked_provider_notice
            if notice := parked_provider_notice(name):
                raise HTTPException(status_code=503, detail=notice)
            raise _unknown_provider(name)
        # The settings and the activation are one save to a reader, so the readiness check between them holds
        # reads up too: each external dependency the provider declares can take its check's 20 s.
        with SAVE_GATE.save():
            _write_memory_provider_config_values(name, provider, values)
            _require_memory_provider_ready(name)
            with CONFIG_MUTATION_LOCK:  # RMW span vs. the dashboard's config autosave
                config = load_config()
                _memory_section(config)["provider"] = name
                save_config(config)
        _invalidate_plugins_hub_cache()
        return {"ok": True, "active": name}

    with _value_errors_as_http("PUT /api/memory/providers/%s/config failed", name):
        return await scoped_to_thread(profile, _run)
