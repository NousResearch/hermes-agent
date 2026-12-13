"""Pre-import fast path for local read-only ``hermes config get <key>``.

Runs before ``hermes_cli/main.py``'s heavy import wall (``env_loader``,
3,600-line ``hermes_cli.config``, ``boot_bootstrap``, ``agent.redact``) when
and ONLY when every safety and equivalence precondition holds:

- Local file backend only (no ``HERMES_CONFIG_BACKEND`` / remote deployment).
- No NixOS container routing or sticky non-default profile override.
- No ``.env`` / ``.op.env`` / managed overlay files on disk.
- Key is a recognized lowercase ``DEFAULT_CONFIG`` key (not env-shaped, not a
  legacy platform redirect, not ``moa`` preset-merged, not secret-named).
- Config has no ``secrets:`` external source section, and no resolved value
  looks secret-shaped (fail-closed fallback to full ``agent.redact`` path).
- Config reads go strictly through ``hermes_cli.config_effective`` ->
  ``hermes_cli.config_backend`` (never direct file opens).

Any ambiguity or edge case returns ``False`` so the canonical slow path runs
unchanged.
"""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any

from hermes_cli._startup_fast import container_mode_may_be_active
from hermes_cli.main_subcommands import can_use_preimport_local_query, emit_passive_runtime_warning

_MISSING = object()

# Conservative key-segment and value patterns: anything remotely secret-like falls
# back to the canonical path with full ``agent.redact`` + ``config_secret_display``.
_SECRET_KEY_PARTS = (
    "key",
    "secret",
    "token",
    "password",
    "passwd",
    "pass",
    "ssh",
    "credential",
    "auth",
    "webhook",
    "dsn",
    "cookie",
    "private",
    "cert",
    "bearer",
    "api",
    "jwt",
)
# Matches hermes_cli/config.py::_ENV_CONFIG_KEYS / _NON_SECRET_KEY_SUFFIXES so every
# env-routed credential key inside a config section fails closed to canonical masking.
_ENV_CREDENTIAL_KEY_NAMES = frozenset({
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "VOICE_TOOLS_OPENAI_KEY",
    "EXA_API_KEY",
    "PARALLEL_API_KEY",
    "FIRECRAWL_API_KEY",
    "FIRECRAWL_API_URL",
    "TOOL_GATEWAY_USER_TOKEN",
    "TAVILY_API_KEY",
    "PERPLEXITY_API_KEY",
    "API_SERVER_KEY",
    "BROWSERBASE_API_KEY",
    "BROWSER_USE_API_KEY",
    "FAL_KEY",
    "TELEGRAM_BOT_TOKEN",
    "DISCORD_BOT_TOKEN",
    "TERMINAL_SSH_KEY",
    "SUDO_PASSWORD",
    "SLACK_BOT_TOKEN",
    "SLACK_APP_TOKEN",
    "GITHUB_TOKEN",
})
_NON_SECRET_KEY_SUFFIXES = ("_url", "_host", "_user", "_id", "_domain", "_scheme")
_SECRET_VALUE_RE = re.compile(
    r"(?:^|\b)(?:sk-|pk_|gh[pousr]_|xox[baprs]-|AIza|AKIA|ASIA|Bearer\s|Basic\s|-----BEGIN|eyJ[A-Za-z0-9_-]+\.)"
    r"|://[^/\s:@]+:[^/\s@]+@",
)


def _parse_fast_config_get_argv(argv: list[str]) -> tuple[str, bool, bool] | None:
    """Parse ``['config', 'get', <key>, --json?, --raw?]``, else None."""
    if len(argv) < 3 or argv[0] != "config" or argv[1] != "get":
        return None
    key: str | None = None
    as_json = False
    raw = False
    for token in argv[2:]:
        if token == "--json":
            as_json = True
        elif token == "--raw":
            raw = True
        elif token.startswith("-"):
            return None
        elif key is None:
            key = token
        else:
            return None
    if not key:
        return None
    return key, as_json, raw


def _is_secret_key_name(name: str) -> bool:
    low = name.lower().replace("-", "_")
    if any(part in low for part in _SECRET_KEY_PARTS):
        return True
    upper = name.upper()
    if upper in _ENV_CREDENTIAL_KEY_NAMES or upper.startswith("TERMINAL_SSH"):
        return not low.endswith(_NON_SECRET_KEY_SUFFIXES)
    return False


def _value_may_contain_secret(value: Any) -> bool:
    """Conservative check: True if any key or string in *value* might be redacted."""
    if isinstance(value, str):
        return len(value) > 160 or bool(_SECRET_VALUE_RE.search(value))
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str) and _is_secret_key_name(k):
                return True
            if _value_may_contain_secret(v):
                return True
        return False
    if isinstance(value, list):
        return any(_value_may_contain_secret(item) for item in value)
    return False


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Mirror ``hermes_cli.config._deep_merge``: recurse dict-over-dict, ignore None over dict."""
    merged = copy.deepcopy(base)
    for k, v in override.items():
        over_dict = isinstance(merged.get(k), dict)
        if over_dict and isinstance(v, dict):
            merged[k] = _deep_merge_dicts(merged[k], v)
        elif not (over_dict and v is None):
            merged[k] = copy.deepcopy(v)
    return merged


def _resolve_key_fast(effective: dict[str, Any], defaults: dict[str, Any], parts: list[str]) -> Any:
    """Resolve *parts* identically to ``_deep_merge(defaults, effective)`` lookup (or ``_MISSING``)."""
    def_node: Any = defaults
    user_node: Any = effective
    for part in parts:
        def_node = def_node[part] if isinstance(def_node, dict) and part in def_node else _MISSING
        if isinstance(user_node, dict) and part in user_node:
            nxt = user_node[part]
            # Canonical _deep_merge ignores None over a dict section (#58277).
            user_node = _MISSING if (isinstance(def_node, dict) and nxt is None) else nxt
        elif isinstance(user_node, dict):
            # Partial section override: un-overridden sibling leaf inherits DEFAULT_CONFIG.
            user_node = _MISSING
        elif user_node is not _MISSING:
            # User replaced an ancestor dict with a non-dict value -> child key does not exist.
            return _MISSING
    if user_node is _MISSING:
        return copy.deepcopy(def_node) if def_node is not _MISSING else _MISSING
    if isinstance(def_node, dict) and isinstance(user_node, dict):
        return _deep_merge_dicts(def_node, user_node)
    return user_node


def _is_known_default_key(defaults: dict[str, Any], parts: list[str]) -> bool:
    """True when *parts* walks cleanly through ``DEFAULT_CONFIG`` (no phantom-key notice needed)."""
    current: Any = defaults
    for part in parts:
        if not isinstance(current, dict) or part not in current:
            return False
        current = current[part]
    return True


def _redact_enabled_fast(effective: dict[str, Any]) -> bool:
    env_val = os.environ.get("HERMES_REDACT_SECRETS")
    if env_val is not None:
        return env_val.strip().lower() not in ("0", "false", "no", "off")
    sec = effective.get("security")
    if isinstance(sec, dict) and sec.get("redact_secrets") is not None:
        return str(sec["redact_secrets"]).strip().lower() not in ("0", "false", "no", "off")
    return True


def _format_value(value: Any, *, as_json: bool) -> str:
    if as_json:
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (dict, list)):
        import hermes_yaml as yaml  # health: allow PLC0415 -- lazy import only when formatting structured values

        return yaml.safe_dump(value, sort_keys=False).rstrip()  # config-writer: ok — renders a value for display, never written to disk
    return str(value)


def try_fast_config_get(argv: list[str]) -> bool:
    """Answer unambiguous local ``hermes config get <key>`` before the heavy import wall."""
    parsed = _parse_fast_config_get_argv(argv)
    if parsed is None:
        return False
    key, as_json, raw = parsed
    if container_mode_may_be_active():
        return False
    # Lowercase non-redirect YAML keys only; uppercase/mixed env names or redirects take slow path.
    if key != key.lower() or key.startswith(("gateway.platforms", "display.platforms", "moa")):
        return False
    parts = key.split(".")
    if any(not p or _is_secret_key_name(p) for p in parts):
        return False

    home = can_use_preimport_local_query()
    if home is None:
        return False

    from hermes_cli.config_backend import config_exists  # health: allow PLC0415 -- canonical config backend check
    from hermes_cli.config_defaults import DEFAULT_CONFIG  # health: allow PLC0415 -- canonical schema defaults
    from hermes_cli.config_effective import load_user_config_effective  # health: allow PLC0415 -- canonical config reader

    if not _is_known_default_key(DEFAULT_CONFIG, parts):
        return False

    cfg_path = home / "config.yaml"
    if not config_exists(cfg_path):
        return False
    try:
        effective = load_user_config_effective(cfg_path)
    except Exception:  # health: allow BLE001 -- any parse/read issue falls back to canonical handler
        return False
    if not isinstance(effective, dict) or effective.get("secrets"):
        return False
    # Legacy top-level `max_turns` relocation and non-mapping `agent:` normalization stay on config.py.
    if parts[0] in ("agent", "max_turns") and (
        "max_turns" in effective or ("agent" in effective and not isinstance(effective.get("agent"), dict))
    ):
        return False

    value = _resolve_key_fast(effective, DEFAULT_CONFIG, parts)
    if value is _MISSING:
        return False

    if not raw and _redact_enabled_fast(effective) and _value_may_contain_secret(value):
        return False

    emit_passive_runtime_warning()
    print(_format_value(value, as_json=as_json), flush=True)
    return True
