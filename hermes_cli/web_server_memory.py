"""Memory-provider dashboard helpers: manifest/schema loading, setup-env and dependency probes, configured-status discovery.
"""

import logging
import json
import os
import shlex
import subprocess
from fastapi import HTTPException
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils.booleans import parse_bool_token

# Same logger the code used before extraction (record parity).
_log = logging.getLogger("hermes_cli.web_server")

def _normalize_memory_provider_name(name: Any) -> str:
    from agent.memory_provider import is_core_memory_provider
    provider = str(name or "").strip()
    return "" if is_core_memory_provider(provider) else provider


def _load_memory_provider(name: str, *, register_skills: Optional[bool] = None):
    try:
        from plugins.memory import load_memory_provider

        return load_memory_provider(name, register_skills=register_skills)
    except Exception:
        _log.debug("Failed to load memory provider %s", name, exc_info=True)
        return None


def _memory_provider_manifest(name: str) -> dict[str, Any]:
    try:
        from hermes_cli.memory_setup import memory_provider_dependency_inputs

        manifest, _inputs = memory_provider_dependency_inputs(name)
        return manifest
    except Exception:
        _log.debug("Failed to read memory provider manifest for %s", name, exc_info=True)
        return {}


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _memory_provider_setup_manifest(name: str) -> tuple[dict, dict]:
    from hermes_cli.memory_setup import memory_provider_dependency_inputs
    from plugins.memory import find_provider_dir
    from pm.plugin_declarations import read_python_declaration

    manifest, inputs = memory_provider_dependency_inputs(name)
    plugin_dir = find_provider_dir(name)
    external_dependencies: list[dict[str, str]] = []
    for raw in manifest.get("external_dependencies") or []:
        if not isinstance(raw, dict):
            continue
        dep = {k: str(raw.get(k) or "").strip() for k in ("name", "install", "check")}
        if any(dep.values()):
            external_dependencies.append(dep)
    return {
        # Display only; neither import names nor these labels determine readiness. Shown from the
        # same declaration PM installs (an authored pyproject.toml wins over the manifest lists).
        "pip_dependencies": list(read_python_declaration(plugin_dir).install_requirements) if plugin_dir else [],
        "python_dependencies_declared": bool(inputs),
        "external_dependencies": external_dependencies,
        "required_env": _string_list(manifest.get("requires_env")),
    }, inputs


def _memory_provider_setup_info(name: str, *, run_checks: bool = True) -> dict[str, Any]:
    """The provider's declared setup and whether it is in place. ``run_checks=False`` reads the
    declaration without starting the ``external_dependencies`` checks."""
    import pm

    try:
        setup, inputs = _memory_provider_setup_manifest(name)
    except Exception:
        _log.debug("Invalid dependency declaration for %s", name, exc_info=True)
        return {"pip_dependencies": [], "python_dependencies_declared": True,
                "external_dependencies": [], "required_env": [], "dependencies_installed": False}
    if not run_checks and setup["external_dependencies"]:  # not looked up, so not reported as in place
        return {**setup, "dependencies_installed": False}
    try:
        python_ready = not inputs or pm.venv_is_current(**inputs)
    except Exception:
        _log.debug("Could not read dependency state for %s", name, exc_info=True)
        python_ready = False
    setup["dependencies_installed"] = python_ready and _memory_provider_external_dependencies_installed(setup)
    return setup


def _memory_provider_setup_env() -> dict[str, str]:
    # External package-manager child (npm/uv/pip): exact env preservation —
    # scrubbing or HOME rewriting could break user tool auth/config.
    from terminal_backends.local import build_subprocess_env
    env = build_subprocess_env(scrub_secrets=False, inherit_profile_home=False)
    home = Path.home()
    extra_bins = [home / ".local" / "bin", home / ".npm-global" / "bin", Path("/usr/local/bin")]
    prefix = os.pathsep.join(str(path) for path in extra_bins if path.exists())
    if prefix:
        env["PATH"] = prefix + os.pathsep + env.get("PATH", "")
    return env


def _run_setup_command(
    command: Any, *, display: str, shell: bool = False, timeout: int = 180
) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        shell=shell,
        executable="/bin/bash" if shell else None,
        env=_memory_provider_setup_env(),
        capture_output=True,
        text=True,
        # Lossy UTF-8 decode — setup tools emit UTF-8; a locale-mismatched byte must never raise.
        # Force UTF-8 with lossy decoding so child output containing bytes that are invalid in the system
        # locale (e.g. GBK on Chinese Windows) can't raise UnicodeDecodeError inside the drain threads and
        # crash the gateway. See #53137.
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _memory_provider_external_dependencies_installed(setup: dict[str, Any]) -> bool:
    external_ok = True
    for dep in setup.get("external_dependencies") or []:
        if not isinstance(dep, dict):
            continue
        check_cmd = str(dep.get("check") or "").strip()
        if not check_cmd:
            if str(dep.get("install") or "").strip():
                external_ok = False
            continue
        try:
            completed = _run_setup_command(shlex.split(check_cmd), display=check_cmd, timeout=20)
        except Exception:
            external_ok = False
            continue
        if completed.returncode != 0:
            external_ok = False
    return external_ok


def _schema_field_kind(raw: dict[str, Any], choices: list) -> str:
    """Field kind from explicit ``kind``/``type`` hints, else inferred from ``default``."""
    explicit_kind = str(raw.get("kind") or raw.get("type") or "").strip().lower()
    default = raw.get("default")
    if raw.get("secret"):
        return "secret"
    if choices:
        return "select"
    if explicit_kind in {"bool", "boolean"} or isinstance(default, bool):
        return "boolean"
    if explicit_kind in {"int", "integer"} or (isinstance(default, int) and not isinstance(default, bool)):
        return "integer"
    if explicit_kind in {"float", "number"} or isinstance(default, float):
        return "number"
    return "text"


def _raw_memory_provider_schema(name: str, provider: Any) -> Optional[list[dict[str, Any]]]:
    """The provider's raw schema list, or None when reading it raised."""
    if provider is None or not hasattr(provider, "get_config_schema"):
        return []
    try:
        raw = provider.get_config_schema()
    except Exception:  # health: allow BLE001 -- a provider's get_config_schema() is arbitrary plugin code; its failure must not 500 the listing
        _log.exception("Failed to read memory provider schema for %s", name)
        return None
    if not isinstance(raw, list):
        return []
    return [field for field in raw if isinstance(field, dict)]


def _normalize_provider_schema_fields(raw_schema: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields: list[dict[str, Any]] = []
    for raw in raw_schema:
        key = str(raw.get("key") or "").strip()
        if not key:
            continue
        choices = raw.get("choices") or raw.get("options") or []
        if not isinstance(choices, list):
            choices = []
        fields.append({
            "key": key,
            "label": str(raw.get("label") or key.replace("_", " ").title()),
            "kind": _schema_field_kind(raw, choices),
            "description": str(raw.get("description") or ""),
            "placeholder": str(raw.get("placeholder") or ""),
            "required": bool(raw.get("required", False)),
            "default": raw.get("default", ""),
            "options": [{"value": str(c), "label": str(c), "description": ""} for c in choices],
            "url": str(raw.get("url") or ""),
            "when": raw.get("when") if isinstance(raw.get("when"), dict) else None,
            "minimum": raw.get("minimum"),
            "maximum": raw.get("maximum"),
            "step": raw.get("step"),
            "_env_key": str(raw.get("env_var") or "") or None,
        })
    return fields


def _normalize_memory_provider_schema(name: str, provider: Any) -> list[dict[str, Any]]:
    return _normalize_provider_schema_fields(_raw_memory_provider_schema(name, provider) or [])


def _read_json_file(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    except Exception:
        _log.debug("Failed to read JSON config from %s", path, exc_info=True)
        return {}
    return data if isinstance(data, dict) else {}


def _read_memory_provider_existing_values(name: str) -> dict[str, Any]:
    """Best-effort read of existing provider config across legacy/native stores."""
    from hermes_cli.config import get_hermes_home, load_config

    hermes_home = get_hermes_home()
    values: dict[str, Any] = {}
    for path in (hermes_home / f"{name}.json", hermes_home / name / "config.json"):
        values.update(_read_json_file(path))

    try:
        cfg = load_config()
    except Exception:
        cfg = {}
    if not isinstance(cfg, dict):
        cfg = {}

    memory_cfg = cfg.get("memory")
    if isinstance(memory_cfg, dict):
        provider_cfg = memory_cfg.get(name)
        if isinstance(provider_cfg, dict):
            values.update(provider_cfg)
        legacy_cfg = memory_cfg.get("provider_config")
        if isinstance(legacy_cfg, dict):
            values = {**legacy_cfg, **values}

    # Holographic stores under plugins.hermes-memory-store.
    plugins_cfg = cfg.get("plugins")
    if name == "holographic" and isinstance(plugins_cfg, dict):
        holographic_cfg = plugins_cfg.get("hermes-memory-store")
        if isinstance(holographic_cfg, dict):
            values.update(holographic_cfg)
    return values


def _env_lookup(env_key: Optional[str]) -> str:
    from hermes_cli.config import load_env
    if not env_key:
        return ""
    return str(load_env().get(env_key) or os.environ.get(env_key) or "")


def _coerce_bool(value: Any, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    parsed = parse_bool_token(str(value))
    if parsed is not None:
        return parsed
    raise ValueError(f"Invalid boolean value: {value}")


def _field_default(field: dict[str, Any]) -> Any:
    default = field.get("default", "")
    if field["kind"] == "boolean":
        return _coerce_bool(default, default=False)
    return default


def _field_raw_value(field: dict[str, Any], data: dict[str, Any]) -> Any:
    """The stored value, else the environment value; empty when neither is set."""
    value = data.get(field["key"])
    if value in (None, ""):
        value = _env_lookup(field.get("_env_key"))
    return value


def _field_state(field: dict[str, Any], data: dict[str, Any], *, warn: bool = False) -> tuple[Any, bool]:
    """The display value and validity of one field.

    A boolean whose stored or environment value is not a recognized token displays as the
    field default but is not valid, so readiness checks treat it as missing rather than as
    configured input.
    """
    if field["kind"] == "secret":
        return "", bool(_env_lookup(field.get("_env_key")) or data.get(field["key"]))
    raw = _field_raw_value(field, data)
    if field["kind"] == "boolean":
        default = _field_default(field)
        if raw in (None, ""):
            return default, True
        try:
            return _coerce_bool(raw, default=default), True
        except ValueError:
            # A hand-edited or migrated value that is not a recognized boolean reads as the
            # field default, the same degrade the select branch applies to unknown options.
            if warn:
                _log.warning(
                    "memory provider field %s has an unrecognized boolean value; using default %r",
                    field.get("key"), default,
                )
            return default, False
    value = _field_default(field) if raw in (None, "") else raw
    if field["kind"] == "select":
        allowed = {opt["value"] for opt in field.get("options", [])}
        value = str(value)
        value = value if value in allowed else str(_field_default(field))
    else:
        value = str(value)
    return value, value not in (None, "")


def _field_value(field: dict[str, Any], data: dict[str, Any]) -> Any:
    return _field_state(field, data)[0]


def _field_is_set(field: dict[str, Any], data: dict[str, Any]) -> bool:
    return _field_state(field, data, warn=True)[1]


def _field_visible(
    field: dict[str, Any], data: dict[str, Any], fields_by_key: Optional[dict[str, dict[str, Any]]] = None
) -> bool:
    when = field.get("when")
    if not isinstance(when, dict) or not when:
        return True
    for dep_key, expected in when.items():
        dep_field = (fields_by_key or {}).get(str(dep_key)) or {
            "key": str(dep_key), "kind": "text", "default": "", "_env_key": None
        }
        if str(_field_value(dep_field, data)) != str(expected):
            return False
    return True


def _memory_provider_is_configured(
    name: str, provider: Any, fields: Optional[list[dict[str, Any]]] = None
) -> bool:
    data = _read_memory_provider_existing_values(name)
    if fields is None:
        fields = _normalize_memory_provider_schema(name, provider)
    fields_by_key = {field["key"]: field for field in fields}
    return all(
        _field_is_set(field, data)
        for field in fields
        if field.get("required") and _field_visible(field, data, fields_by_key)
    )


def _memory_provider_status(row: dict[str, Any], setup: dict[str, Any], configured: bool, schema_fields: list) -> str:
    from plugins.memory import parked_provider_notice

    if row["missing"]:
        return "missing"
    if parked_provider_notice(row["name"]):  # plugins.disabled parks it: it will not load
        return "unavailable"
    if not setup.get("dependencies_installed", True):
        return "unavailable"
    if not configured or (not row["available"] and schema_fields):
        return "needs_config"
    return "ready" if row["available"] else "unavailable"


def _active_memory_provider_name() -> str:
    from hermes_cli.config import load_config
    mem = load_config().get("memory")
    return _normalize_memory_provider_name(mem.get("provider")) if isinstance(mem, dict) else ""


def _missing_memory_provider(name: str) -> dict[str, Any]:
    return {"name": name, "description": "Configured provider was not found.", "available": False, "missing": True}


def _evaluated_status_row(row: dict[str, Any]) -> dict[str, Any]:
    """The status row of one provider, loaded and with its dependency checks run."""
    name, missing = row["name"], row["missing"]
    provider = None if missing else _load_memory_provider(name)
    setup = _memory_provider_setup_info(name)
    try:
        raw_schema = [] if missing else _raw_memory_provider_schema(name, provider)
        schema_fields = _normalize_provider_schema_fields(raw_schema or [])
        # A schema that failed to load is not an empty schema: readiness is unknown, not ready.
        configured = (
            False if missing or raw_schema is None
            else _memory_provider_is_configured(name, provider, schema_fields)
        )
    except Exception:  # health: allow BLE001 -- one provider's bad stored value or provider code must not 500 the whole listing; the traceback is logged
        # One provider's bad stored value or broken schema must not 500 the whole listing.
        _log.exception("memory provider %s readiness evaluation failed", name)
        configured, schema_fields = False, []
    return {
        "name": name,
        "description": row["description"],
        "available": row["available"],
        "configured": configured,
        "status": _memory_provider_status(row, setup, configured, schema_fields),
        "setup": setup,
    }


def _not_loaded_status_row(row: dict[str, Any]) -> dict[str, Any]:
    """The status row of a provider that is not turned on, from its manifest alone. ``not_loaded`` says
    that ``available``, ``configured`` and ``setup.dependencies_installed`` were not looked up: the
    provider's settings route answers those once the user opens it."""
    from plugins.memory import memory_provider_turned_off

    name = row["name"]
    return {
        "name": name,
        "description": row["description"],
        "available": False,
        "configured": False,
        "status": "unavailable" if memory_provider_turned_off(name) else "needs_config",
        "setup": _memory_provider_setup_info(name, run_checks=False),
        "not_loaded": True,
    }


def _discover_memory_provider_statuses() -> list[dict[str, Any]]:
    discovered: dict[str, dict[str, Any]] = {}
    not_loaded: frozenset[str] = frozenset()
    try:
        from plugins.memory import discover_memory_providers, memory_providers_not_turned_on

        not_loaded = memory_providers_not_turned_on()
        for name, description, available in discover_memory_providers():
            discovered[str(name)] = {
                "name": str(name),
                "description": str(description or ""),
                "available": bool(available),
                "missing": False,
            }
    except Exception:
        _log.exception("discover_memory_providers failed")

    active = _active_memory_provider_name()
    if active and active not in discovered:
        discovered[active] = _missing_memory_provider(active)
    return [_not_loaded_status_row(discovered[name]) if name in not_loaded else _evaluated_status_row(discovered[name])
            for name in sorted(discovered)]


def _named_memory_provider_status(name: str) -> Optional[dict[str, Any]]:
    """The status row of the one provider the user named, loaded whether or not it is turned on yet (one
    in ``plugins.disabled`` still is not); None when nothing by that name is installed or configured."""
    from plugins.memory import find_provider_dir, list_memory_provider_names
    from plugins.plugin_loader import probe_availability, read_plugin_description

    if name not in list_memory_provider_names():
        return _evaluated_status_row(_missing_memory_provider(name)) if name == _active_memory_provider_name() else None
    provider_dir = find_provider_dir(name)
    return _evaluated_status_row({
        "name": name,
        "description": str(read_plugin_description(provider_dir) or "") if provider_dir else "",
        "available": bool(probe_availability(lambda: _load_memory_provider(name))),
        "missing": False,
    })


def _require_memory_provider_ready(name: str) -> None:
    if not name:
        return
    from plugins.memory import parked_provider_notice
    if notice := parked_provider_notice(name):  # no setting makes it ready: name the way back on
        raise HTTPException(status_code=400, detail=notice)
    row = _named_memory_provider_status(name)
    if row is None:
        raise HTTPException(status_code=400, detail=f"Unknown memory provider '{name}'.")
    if row["status"] != "ready":
        raise HTTPException(
            status_code=400,
            detail=(
                f"Memory provider '{name}' is not ready "
                f"({row['status'].replace('_', ' ')}). Configure it in the dashboard first."
            ),
        )
