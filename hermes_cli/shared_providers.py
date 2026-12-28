"""Opt-in read-only model-provider sharing from the default Hermes root to named profiles.

When the default root ``config.yaml`` sets ``profiles.share_model_providers: true``, named profiles
under ``<root>/profiles/<name>`` inherit model-provider capability read-only unless they opt out
with ``profiles.inherit_model_providers: false``:

1. **Provider catalog entries** (``providers:`` / legacy ``custom_providers:``) via read-only
   merged views 鈥?never merged into ``load_config()`` so read-modify-write ``save_config()`` calls
   on a child profile never materialize or shadow shared entries.
2. **Provider credentials & base URLs** via a strictly whitelisted ``Layer.SHARED_PROVIDER_DOTENV``
   layer in ``hermes_cli.secret_snapshot`` (and CLI startup gap-fill in ``hermes_cli.env_loader``).
   Messaging bot tokens, server keys, MCP/tool secrets, and arbitrary env vars are never shared.
3. **Catalog exclusions** (``model_catalog.excluded_providers``) unioned read-only.

Local profile definitions always take precedence over shared root definitions on key collision,
and each profile keeps its own default model selection, sessions, memories, skills, and channels.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

from hermes_cli import profile_env, profiles_run_elsewhere
from hermes_cli.config_backend import ConfigBackendUnavailable, read_config_doc_readonly
from hermes_constants import (
    get_hermes_home,
    hermes_home_key,
    is_launch_only_env_key,
    named_profile_home,
)

logger = logging.getLogger(__name__)

_ENV_VAR_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-[^}]*)?\}")
_ENV_EXPAND_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

_FORBIDDEN_EXACT_ENV_KEYS = frozenset({
    "API_SERVER_KEY",
    "WEBHOOK_SECRET",
    "GATEWAY_ALLOW_ALL_USERS",
    "OP_SERVICE_ACCOUNT_TOKEN",
    "BITWARDEN_ACCESS_TOKEN",
    "BWS_ACCESS_TOKEN",
})

_FORBIDDEN_ENV_PREFIXES = (
    "TELEGRAM_",
    "DISCORD_",
    "SLACK_",
    "MATRIX_",
    "WHATSAPP_",
    "SIGNAL_",
    "DINGTALK_",
    "FEISHU_",
    "LARK_",
    "WECOM_",
    "QQ_",
    "HOMEASSISTANT_",
    "HASS_",
    "GATEWAY_RELAY_",
    "HERMES_GATEWAY_",
)


def _read_config_mapping_readonly(home: Path) -> Mapping[str, Any]:
    """Read raw config mapping for *home* via ``config_backend`` (never calls ``load_config()``)."""
    try:
        parsed = read_config_doc_readonly(home / "config.yaml")
    except (FileNotFoundError, OSError, ConfigBackendUnavailable):
        return {}
    except Exception:  # health: allow BLE001 -- broken YAML on root/child must degrade safely without crashing unrelated reads
        logger.debug("shared_providers: could not read config for %s", home, exc_info=True)
        return {}
    return parsed if isinstance(parsed, Mapping) else {}


def _resolve_target_home(home: Optional[Path]) -> Path:
    return Path(home) if home is not None else Path(get_hermes_home())


def shared_root_home_for(home: Optional[Path] = None) -> Optional[Path]:
    """Return the default Hermes root for a named profile home, else ``None``.

    Only a genuine ``<root>/profiles/<name>`` directory (never the root itself, never an unrelated
    standalone ``HERMES_HOME``, and never a home owned by a remote backend) qualifies.
    """
    target = _resolve_target_home(home)
    try:
        named = named_profile_home(target)
        if named is None or hermes_home_key(named) != hermes_home_key(target):
            return None
        if profiles_run_elsewhere.home_runs_elsewhere(target):
            return None
        root = named.parent.parent
        if hermes_home_key(root) == hermes_home_key(target):
            return None
        return root
    except OSError:
        return None


def is_shared_model_providers_enabled(home: Optional[Path] = None) -> bool:
    """True when *home* is a named profile opted into root model-provider sharing."""
    root = shared_root_home_for(home)
    if root is None:
        return False
    root_cfg = _read_config_mapping_readonly(root)
    root_profiles = root_cfg.get("profiles")
    if not (isinstance(root_profiles, Mapping) and root_profiles.get("share_model_providers") is True):
        return False
    target = _resolve_target_home(home)
    child_cfg = _read_config_mapping_readonly(target)
    child_profiles = child_cfg.get("profiles")
    if isinstance(child_profiles, Mapping) and child_profiles.get("inherit_model_providers") is False:
        return False
    return True


def _is_forbidden_shared_env_name(name: str, non_provider_declared: frozenset[str]) -> bool:
    if not name or name in _FORBIDDEN_EXACT_ENV_KEYS or name in non_provider_declared:
        return True
    if name.startswith(_FORBIDDEN_ENV_PREFIXES):
        return True
    if is_launch_only_env_key(name) or profile_env.is_global_env(name):
        return True
    return False


def _declared_env_sets() -> tuple[frozenset[str], frozenset[str]]:
    """Return ``(provider_declared, non_provider_declared)`` from core registries without config I/O."""
    provider_vars: set[str] = set()
    non_provider_vars: set[str] = set()
    try:
        from hermes_cli.config_defaults import OPTIONAL_ENV_VARS
        for var_name, meta in OPTIONAL_ENV_VARS.items():
            if not isinstance(meta, dict):
                continue
            cat = str(meta.get("category") or "").strip().lower()
            if cat == "provider":
                provider_vars.add(var_name)
            elif cat:
                non_provider_vars.add(var_name)
    except Exception:
        logger.debug("shared_providers: could not inspect OPTIONAL_ENV_VARS", exc_info=True)

    try:
        from hermes_cli.provider_catalog import provider_catalog
        for desc in provider_catalog():
            for var in getattr(desc, "api_key_env_vars", ()) or ():
                if isinstance(var, str) and var.strip():
                    provider_vars.add(var.strip())
            base_var = getattr(desc, "base_url_env_var", None)
            if isinstance(base_var, str) and base_var.strip():
                provider_vars.add(base_var.strip())
    except Exception:
        logger.debug("shared_providers: could not inspect provider_catalog", exc_info=True)

    try:
        from hermes_cli.profile_channels import declared_channel_env_keys
        non_provider_vars.update(declared_channel_env_keys())
    except Exception:
        logger.debug("shared_providers: could not inspect declared_channel_env_keys", exc_info=True)

    return frozenset(provider_vars - non_provider_vars), frozenset(non_provider_vars)


def _extract_env_refs_from_value(value: Any, out: set[str]) -> None:
    if isinstance(value, str):
        for match in _ENV_VAR_REF_RE.finditer(value):
            out.add(match.group(1))
    elif isinstance(value, Mapping):
        for v in value.values():
            _extract_env_refs_from_value(v, out)
    elif isinstance(value, list):
        for item in value:
            _extract_env_refs_from_value(item, out)


def _extract_custom_provider_env_names(root_cfg: Mapping[str, Any]) -> set[str]:
    """Env vars explicitly referenced by enabled ``providers:`` / ``custom_providers:`` blocks."""
    from hermes_cli.config_providers import is_provider_enabled

    names: set[str] = set()
    entries: list[Mapping[str, Any]] = []
    providers = root_cfg.get("providers")
    if isinstance(providers, Mapping):
        for entry in providers.values():
            if isinstance(entry, Mapping) and is_provider_enabled(entry):
                entries.append(entry)
    legacy = root_cfg.get("custom_providers")
    if isinstance(legacy, list):
        for entry in legacy:
            if isinstance(entry, Mapping) and is_provider_enabled(entry):
                entries.append(entry)

    for entry in entries:
        for key_field in ("key_env", "api_key_env", "keyEnv", "apiKeyEnv"):
            raw = entry.get(key_field)
            if isinstance(raw, str) and raw.strip():
                names.add(raw.strip())
        for ref_field in ("api_key", "apiKey", "base_url", "baseUrl", "url", "api", "extra_headers"):
            if ref_field in entry:
                _extract_env_refs_from_value(entry[ref_field], names)
    return names


def shared_provider_env_names(root_home: Path) -> frozenset[str]:
    """Strict whitelist of env var names eligible for sharing from *root_home*."""
    provider_declared, non_provider_declared = _declared_env_sets()
    root_cfg = _read_config_mapping_readonly(root_home)
    custom_refs = _extract_custom_provider_env_names(root_cfg)
    candidates = provider_declared | custom_refs
    return frozenset(
        name for name in candidates
        if not _is_forbidden_shared_env_name(name, non_provider_declared)
    )


def _expand_string_with_env(text: str, env_map: Mapping[str, str]) -> str:
    if "${" not in text:
        return text

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default = match.group(2)
        val = env_map.get(var_name)
        if val is not None and val != "":
            return val
        if default is not None:
            return default
        return match.group(0)

    return _ENV_EXPAND_RE.sub(_replace, text)


def _expand_structure(obj: Any, env_map: Mapping[str, str]) -> Any:
    if isinstance(obj, str):
        return _expand_string_with_env(obj, env_map)
    if isinstance(obj, dict):
        return {k: _expand_structure(v, env_map) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_structure(v, env_map) for v in obj]
    return obj


def shared_provider_env_values(home: Optional[Path] = None) -> dict[str, str]:
    """Whitelisted model-provider env values inherited from the default root for *home*.

    Returns ``{}`` when sharing is disabled, when *home* is the default root itself, or when *home*
    is not a named profile. Values are read from the root ``.env`` (plus any root external secret
    sources recorded in-process), filtered strictly to :func:`shared_provider_env_names`.
    """
    if not is_shared_model_providers_enabled(home):
        return {}
    root = shared_root_home_for(home)
    if root is None:
        return {}
    allowed = shared_provider_env_names(root)
    if not allowed:
        return {}

    root_dotenv = profile_env.load_env_file(root / ".env")
    values: dict[str, str] = {}
    for name in allowed:
        val = root_dotenv.get(name)
        if val is not None:
            values[name] = val

    # Include external secret sources hydrated for the root home, obeying the same whitelist.
    try:
        from hermes_cli.env_loader import cleaned_credential, get_secret_source_record
        sources, overrides = get_secret_source_record(root)
        for name, val in sources.items():
            if name not in allowed:
                continue
            if name in overrides or not cleaned_credential(name, values.get(name, "")).strip():
                values[name] = val
    except Exception:
        logger.debug("shared_providers: could not inspect root secret sources", exc_info=True)

    if not values:
        return {}

    # Expand ${VAR} inside winning values strictly against process-global + whitelisted root vars.
    lookup = {**profile_env.global_env_snapshot(root), **values}
    expanded: dict[str, str] = {}
    for name, val in values.items():
        resolved = _expand_string_with_env(val, lookup) if "${" in val else val
        if resolved.strip():
            expanded[name] = resolved
    return expanded


def shared_root_raw_providers_map(home: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    """Un-expanded ``providers:`` mapping from the default root when sharing is enabled, else ``{}``."""
    if not is_shared_model_providers_enabled(home):
        return {}
    root = shared_root_home_for(home)
    if root is None:
        return {}
    root_cfg = _read_config_mapping_readonly(root)
    raw_providers = root_cfg.get("providers")
    if not isinstance(raw_providers, Mapping):
        return {}
    from hermes_cli.config_providers import coerce_provider_id
    out: dict[str, dict[str, Any]] = {}
    for k, v in raw_providers.items():
        key = coerce_provider_id(k)
        if key and isinstance(v, Mapping):
            out[key] = dict(v)
    return out


def shared_root_providers_map(home: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    """Env-expanded ``providers:`` mapping from the default root when sharing is enabled, else ``{}``."""
    raw_map = shared_root_raw_providers_map(home)
    if not raw_map:
        return {}
    root = shared_root_home_for(home)
    lookup = {
        **(profile_env.global_env_snapshot(root) if root is not None else {}),
        **shared_provider_env_values(home),
    }
    return {k: _expand_structure(v, lookup) for k, v in raw_map.items()}


def shared_root_legacy_custom_providers(home: Optional[Path] = None) -> list[dict[str, Any]]:
    """Env-expanded legacy ``custom_providers:`` entries from the default root when enabled."""
    if not is_shared_model_providers_enabled(home):
        return []
    root = shared_root_home_for(home)
    if root is None:
        return []
    root_cfg = _read_config_mapping_readonly(root)
    legacy = root_cfg.get("custom_providers")
    if not isinstance(legacy, list):
        return []
    lookup = {**profile_env.global_env_snapshot(root), **shared_provider_env_values(home)}
    return [_expand_structure(dict(entry), lookup) for entry in legacy if isinstance(entry, Mapping)]


def shared_root_excluded_providers(home: Optional[Path] = None) -> list[str]:
    """``model_catalog.excluded_providers`` from the default root when sharing is enabled."""
    if not is_shared_model_providers_enabled(home):
        return []
    root = shared_root_home_for(home)
    if root is None:
        return []
    root_cfg = _read_config_mapping_readonly(root)
    catalog = root_cfg.get("model_catalog")
    excluded = catalog.get("excluded_providers") if isinstance(catalog, Mapping) else None
    if not isinstance(excluded, list):
        return []
    return [str(item) for item in excluded if item]


def effective_providers_map(
    config: Optional[Mapping[str, Any]] = None,
    *,
    home: Optional[Path] = None,
) -> dict[str, Any]:
    """Read-only merged ``providers:`` mapping: shared root base overlaid by local entries.

    Never mutates *config* and never persists back to disk. Local entries always win on key match.
    """
    from hermes_cli.config_providers import stringify_provider_map

    if config is None:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
    local = stringify_provider_map(config.get("providers") if isinstance(config, Mapping) else None)
    shared = shared_root_providers_map(home)
    if not shared:
        return local
    merged = dict(shared)
    merged.update(local)
    return merged


def inherited_provider_keys(
    config: Optional[Mapping[str, Any]] = None,
    *,
    home: Optional[Path] = None,
) -> frozenset[str]:
    """Provider keys visible in *config* solely via shared-root inheritance (not locally defined)."""
    from hermes_cli.config_providers import stringify_provider_map

    shared = shared_root_providers_map(home)
    if not shared:
        return frozenset()
    local = stringify_provider_map(config.get("providers") if isinstance(config, Mapping) else None)
    return frozenset(k for k in shared if k not in local)


def effective_excluded_providers(
    config: Optional[Mapping[str, Any]] = None,
    *,
    home: Optional[Path] = None,
) -> list[str]:
    """Read-only union of local and shared-root ``model_catalog.excluded_providers``."""
    catalog = config.get("model_catalog") if isinstance(config, Mapping) else None
    local = catalog.get("excluded_providers") if isinstance(catalog, Mapping) else None
    local_list = [str(item) for item in local if item] if isinstance(local, list) else []
    shared_list = shared_root_excluded_providers(home)
    if not shared_list:
        return local_list
    seen: set[str] = set()
    out: list[str] = []
    for item in (*local_list, *shared_list):
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(item)
    return out
