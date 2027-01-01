"""Configuration-file checks for hermes doctor: .env, config.yaml validation, drift, deprecations.
Split out of ``hermes_cli/doctor.py``."""

from __future__ import annotations
from typing import Any, Callable, Optional

import os
from utils import is_truthy_value
from hermes_cli.doctor_report import (
    Finding, _fail_and_issue, _section, check_bool, check_fail, check_info, check_ok, check_warn, doctor_check,
    warn_on_error,
)


# Legacy config keys still read for back-compat: warn-only with the modern replacement, never auto-migrated
# (migrations live in config.py). (section, key, replacement)
_DEPRECATED_CONFIG_KEYS: tuple[tuple[str, str, str], ...] = (
    ("display", "tool_progress_overrides", "display.platforms"),
    ("delegation", "max_async_children", "delegation.max_concurrent_children"),
    ("compression", "summary_model", "auxiliary.compression"),
    ("compression", "summary_provider", "auxiliary.compression"), ("compression", "summary_base_url", "auxiliary.compression"),
)


# Deprecated env vars (checked in the .env FILE, not process env, so config→env bridges like terminal.cwd →
# TERMINAL_CWD do not false-positive). HERMES_TOOL_PROGRESS is silently ignored since the v12 config floor
# removed its only consumer; HERMES_TOOL_PROGRESS_MODE is still read by the gateway as a back-compat fallback.
_DEPRECATED_ENV_VARS: tuple[tuple[str, str], ...] = (
    ("HERMES_TOOL_PROGRESS", "display.tool_progress in config.yaml — ignored/unsupported since config floor v12"),
    ("HERMES_TOOL_PROGRESS_MODE", "display.tool_progress in config.yaml"),
    ("TERMINAL_CWD", "terminal.cwd in config.yaml"), ("MESSAGING_CWD", "terminal.cwd in config.yaml"),
    ("QQ_HOME_CHANNEL", "QQBOT_HOME_CHANNEL"), ("QQ_HOME_CHANNEL_NAME", "QQBOT_HOME_CHANNEL_NAME"),
)


def collect_deprecated_config_keys(raw_config: dict | None) -> list[tuple[str, str]]:
    """``(legacy_path, replacement)`` for deprecated keys in the on-disk YAML (empty containers still count)."""
    if not isinstance(raw_config, dict):
        return []
    return [(f"{section}.{key}", replacement) for section, key, replacement in _DEPRECATED_CONFIG_KEYS
            if isinstance(raw_config.get(section), dict) and key in raw_config[section]]


def collect_deprecated_env_vars(env_map: dict | None) -> list[tuple[str, str]]:
    """``(legacy_env, replacement)`` for deprecated vars in *env_map* (the on-disk ``.env``, not ``os.environ``,
    so bridged runtime vars do not false-positive)."""
    if not isinstance(env_map, dict):
        return []
    return [(name, replacement) for name, replacement in _DEPRECATED_ENV_VARS
            if env_map.get(name) is not None and str(env_map[name]).strip() != ""]


def collect_relay_plugin_cutover_findings(raw_config: dict | None, env_map: dict | None) -> list[tuple[str, str]]:
    """Return actionable findings for the removed Hermes Relay plugin."""
    from hermes_cli.relay_plugin_cutover import (LEGACY_RELAY_EXPORT_ENV_VARS, RELAY_PLUGINS_CONFIG_ENV,
                                                 configured_legacy_relay_env_vars, legacy_relay_plugin_keys)
    findings: list[tuple[str, str]] = []
    plugins = raw_config.get("plugins") if isinstance(raw_config, dict) else None
    if isinstance(plugins, dict):
        findings += [(f"plugins.enabled: {key}", "remove it and configure a standard user or system Relay plugins.toml; "
                     f"use {RELAY_PLUGINS_CONFIG_ENV} for an explicit user-file override")
                     for key in legacy_relay_plugin_keys(plugins.get("enabled"))]
    effective_env = dict(env_map or {})
    # Fall through to process env ONLY when no explicit env_map was given: run_doctor passes None and wants
    # live-process vars, but an explicit map describes a complete environment (merging os.environ breaks hermeticity).
    if env_map is None:
        for name in (*LEGACY_RELAY_EXPORT_ENV_VARS, RELAY_PLUGINS_CONFIG_ENV):
            if name not in effective_env and os.environ.get(name) is not None:
                effective_env[name] = os.environ[name]
    if not str(effective_env.get(RELAY_PLUGINS_CONFIG_ENV, "")).strip():
        findings += [(name, f"run `hermes migrate relay` to generate relay-plugins.toml and set {RELAY_PLUGINS_CONFIG_ENV}; "
                            "this legacy variable is now ignored and does not configure an exporter")
                     for name in configured_legacy_relay_env_vars(effective_env)]
    return findings


def report_deprecated_config_and_env(raw_config: dict | None = None, env_map: dict | None = None) -> list[tuple[str, str]]:
    """Emit non-failing doctor warnings for deprecated config keys and env vars; returns the findings reported.
    Does not mutate config/env and does not append to the blocking ``issues`` list."""
    deprecated = collect_deprecated_config_keys(raw_config) + collect_deprecated_env_vars(env_map)
    # Unlike obsolete key names, the opt-in depends on expansion and managed overrides.
    from hermes_cli.config import cfg_get, load_config_readonly
    with warn_on_error("Could not check the effective micro-compaction setting"):
        if is_truthy_value(cfg_get(load_config_readonly(), "compression", "micro_compact")):
            deprecated.append(("compression.micro_compact", "compression.micro_compact: false"))
    relay_cutover = collect_relay_plugin_cutover_findings(raw_config, env_map)
    findings = deprecated + relay_cutover
    if not findings:
        check_ok("No deprecated config keys or env vars")
        return findings
    for legacy, replacement in deprecated:
        check_warn(f"Deprecated: {legacy}", f"(use {replacement} instead)")
        check_info(f"Replace {legacy} → {replacement} (warn-only; not auto-migrated here)")
    for legacy, replacement in relay_cutover:
        check_warn(f"Breaking Relay migration: {legacy}", f"({replacement})")
        check_info(f"Migrate {legacy}: {replacement}")
    return findings


@doctor_check("Relay plugin check failed: {e}")
def _check_relay_plugins(should_fix: bool, f: Finding) -> None:
    """Name the plugins.toml files Relay applies to Hermes, including ones outside the Hermes home."""
    from agent.relay_runtime import resolve_plugin_sources
    try:
        sources = resolve_plugin_sources()
    except ModuleNotFoundError as exc:
        if exc.name != "nemo_relay":
            raise
        check_ok("NeMo Relay is not available on this platform")
        return
    except Exception as exc:
        check_warn("Relay plugin configuration could not be read", "(Hermes runs without Relay plugins)")
        _relay_info_lines(cause for cause in (exc, exc.__cause__) if cause is not None)
        f.manual_issues.append("Fix the Relay plugin configuration shown under NeMo Relay Plugins.")
        return
    if not sources.config_paths:
        check_ok("No Relay plugin files found")
        return
    if sources.errors:
        check_warn("Relay will reject this plugin configuration", "(Hermes runs without Relay plugins)")
        f.manual_issues.append("Fix the Relay plugin configuration shown under NeMo Relay Plugins.")
    else:
        # Validation cannot load dynamic plugins, so Relay reports what it cannot confirm as a warning.
        report = check_warn if sources.warnings else check_ok
        if sources.enabled:
            report("Relay plugins enabled", "(applies to every profile a Hermes process hosts)")
        else:
            report("Relay plugin files found, nothing enabled")
    _relay_info_lines((*sources.config_paths, *sources.errors, *sources.warnings))


def _relay_info_lines(lines) -> None:
    """Print Relay paths and messages as doctor detail rows, keeping multi-line parser errors indented."""
    for line in lines:
        check_info("\n      ".join(part for part in str(line).strip().splitlines() if part.strip()))


def managed_scope_check() -> None:
    """Report the active managed scope (resolved dir + pinned key counts); silent when none. A HERMES_MANAGED_DIR
    override is surfaced too — a redirected scope is the documented foot-gun (docs/design/managed-scope.md §7)."""
    managed_dir = None
    with warn_on_error(""):  # diagnostics must never crash
        from hermes_cli import managed_scope
        managed_dir = managed_scope.get_managed_dir()
    if managed_dir is None:
        return
    n_cfg, n_env = len(managed_scope.managed_config_keys()), len(managed_scope.load_managed_env())
    check_ok(f"Managed scope active: {n_cfg} config key(s), {n_env} env key(s) pinned by {managed_dir}")
    if os.environ.get("HERMES_MANAGED_DIR", "").strip():
        check_info(f"managed dir set via HERMES_MANAGED_DIR={managed_dir}")


@doctor_check("MCP security check failed: {e}")
def _check_mcp_security(should_fix: bool, f: Finding) -> None:
    """Flag mcp_servers entries with suspicious stdio commands."""
    from hermes_cli.config import load_config
    from hermes_cli.mcp_security import validate_mcp_server_entry
    servers = load_config().get("mcp_servers") or {}
    suspicious = 0
    for name, entry in sorted(servers.items()) if isinstance(servers, dict) else ():
        issues_found = validate_mcp_server_entry(name, entry) if isinstance(entry, dict) else None
        if not issues_found:
            continue
        suspicious += 1
        check_warn(f"MCP server '{name}' has suspicious stdio command", "; ".join(issues_found))
        f.manual_issues.append(f"Review/remove mcp_servers.{name} in config.yaml; rotate any credentials that may have been exposed.")
    if suspicious == 0:
        check_ok("No suspicious MCP stdio commands")


# Curated base of provider env-var names the gateway reads from ~/.hermes/.env at startup.
# A provider key set in the user's interactive shell but never written to a dotenv layer the
# gateway reads is not visible to a gateway started by launchd / systemd (those units do not
# inherit the shell env), so a chat call that uses that provider can fail with HTTP 401.
# This tuple is the seed for
# _dotenv_required_provider_keys(), which unions it with the *_API_KEY names declared in
# hermes_cli.auth.PROVIDER_REGISTRY so first-party providers added there are covered
# without editing this list. It is kept as an explicit base (and to retain names the
# registry filter drops: GOOGLE_API_KEY / GEMINI_API_KEY and the non-*_API_KEY
# ANTHROPIC_TOKEN / HF_TOKEN). Not covered: providers a user defines only in config via
# providers.*.key_env -- those live in config.yaml, not the registry.
_DOTENV_REQUIRED_PROVIDER_KEYS: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_TOKEN",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENCODE_ZEN_API_KEY",
    "OPENCODE_GO_API_KEY",
    "DEEPSEEK_API_KEY",
    "GLM_API_KEY",
    "ZAI_API_KEY",
    "Z_AI_API_KEY",
    "KIMI_API_KEY",
    "KIMI_CN_API_KEY",
    "MINIMAX_API_KEY",
    "MINIMAX_CN_API_KEY",
    "DASHSCOPE_API_KEY",
    "KILOCODE_API_KEY",
    "GMI_API_KEY",
    "ARCEEAI_API_KEY",
    "STEPFUN_API_KEY",
    "HF_TOKEN",
    "AI_GATEWAY_API_KEY",
    "NVIDIA_API_KEY",
    "XIAOMI_API_KEY",
    "TOKENHUB_API_KEY",
)


def _dotenv_required_provider_keys() -> tuple[str, ...]:
    """Return the provider API-key env-var names to check for shell/.env drift.

    Derived from hermes_cli.auth.PROVIDER_REGISTRY so first-party providers are
    covered without maintaining a parallel list: the *_API_KEY names declared by
    each provider are unioned with the curated
    _DOTENV_REQUIRED_PROVIDER_KEYS base.  The *_API_KEY suffix filter keeps the
    derivation to provider credentials and excludes shared git/OAuth tokens
    (GITHUB_TOKEN, GH_TOKEN, CLAUDE_CODE_OAUTH_TOKEN) that are commonly exported
    in the shell for unrelated reasons; the curated base still carries the
    non-suffixed provider keys (ANTHROPIC_TOKEN, HF_TOKEN).  Falls back to the
    curated base alone if the registry import fails.
    """
    keys = set(_DOTENV_REQUIRED_PROVIDER_KEYS)
    with warn_on_error(""):
        from hermes_cli.auth import PROVIDER_REGISTRY
        for provider in PROVIDER_REGISTRY.values():
            for name in getattr(provider, "api_key_env_vars", ()):
                if name.endswith("_API_KEY"):
                    keys.add(name)
    return tuple(sorted(keys))


def _gateway_dotenv_keys() -> set[str]:
    """Provider key names the gateway can load from a dotenv layer other than ~/.hermes/.env.

    Mirrors the layers ``load_hermes_dotenv`` publishes (hermes_cli/env_loader.py): the
    home's ``.op.env``, the project ``.env`` (``gateway/run.py`` passes the project root's
    ``.env`` at startup), the administrator-managed ``.env`` and the configured external
    secret sources. A key any of those supply with a non-empty value is visible to the
    gateway even when ~/.hermes/.env does not define it, so it is not a shell-only key. Each
    layer is read best-effort: a failure drops only that layer.
    """
    from hermes_cli.config import get_env_path, get_project_root
    from hermes_cli.env_loader import resolve_home_dotenv_layers, source_supplied_names
    from hermes_cli.profile_env import load_env_file

    home = get_env_path().parent
    home_env = home / ".env"
    names: set[str] = set(source_supplied_names())
    with warn_on_error(""):
        _own, managed = resolve_home_dotenv_layers(home)
        names.update(name for name, value in managed.items() if str(value or "").strip())
    # When ~/.hermes/.env exists, .op.env and the project .env only fill names it does not
    # define (load_hermes_dotenv loads them with override=False); without it, the project .env
    # overrides everything.
    home_exists = home_env.exists()
    home_defined = set(load_env_file(home_env)) if home_exists else set()
    if not os.environ.get("OP_SERVICE_ACCOUNT_TOKEN"):
        with warn_on_error(""):
            op_env = load_env_file(home / ".op.env")
            names.update(name for name, value in op_env.items()
                          if str(value or "").strip() and name not in home_defined)
    with warn_on_error(""):
        project = load_env_file(get_project_root() / ".env")
        names.update(name for name, value in project.items()
                      if str(value or "").strip() and (not home_exists or name not in home_defined))
    return names


def _shell_env_dotenv_mismatches() -> list[str]:
    """Return provider env vars set in the shell that no gateway-loaded dotenv source defines.

    A provider key in the user's interactive shell is not seen by a gateway started by
    launchd / systemd (those units do not inherit the shell env); the gateway reads
    ~/.hermes/.env, the project .env, the home's .op.env, the managed .env and external
    secret sources. Keys the gateway can load from any of those are excluded here (see
    :func:`_gateway_dotenv_keys`), so a returned name is one the managed gateway may not
    see and a chat call that uses that provider can fail with HTTP 401.

    Returns a list of env var names where the shell value is non-empty but ~/.hermes/.env
    and every other gateway-loaded source has no non-empty value for the same name.
    """
    from hermes_cli.config import load_env
    dotenv_vars = None
    with warn_on_error(""):
        dotenv_vars = load_env()
    if not isinstance(dotenv_vars, dict):
        return []
    gateway_keys = _gateway_dotenv_keys()
    mismatches: list[str] = []
    for name in _dotenv_required_provider_keys():
        if not os.environ.get(name, "").strip():
            continue
        if name in gateway_keys:
            continue
        if not str(dotenv_vars.get(name, "") or "").strip():
            mismatches.append(name)
    return mismatches


@doctor_check()
def _check_env_file(should_fix: bool, f: Finding) -> None:
    """Managed scope plus ~/.hermes/.env presence and provider credentials."""
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.doctor import HERMES_HOME, PROJECT_ROOT, _DHH
    managed_scope_check()
    env_path = HERMES_HOME / '.env'
    if env_path.exists():
        check_ok(f"{_DHH}/.env file exists")
        if source := _config_credential_source(load_user_config_effective(HERMES_HOME / "config.yaml")):
            check_ok("API key or custom endpoint configured", f"({source})")
        else:
            check_warn(f"No API key found in {_DHH}/.env, config.yaml or the credential pool")
            f.issues.append("Run 'hermes setup' to configure API keys")
    elif (PROJECT_ROOT / '.env').exists():  # project root as fallback
        check_ok(".env file exists (in project directory)")
    else:
        check_fail(f"{_DHH}/.env file missing")
        if should_fix:
            env_path.parent.mkdir(parents=True, exist_ok=True)
            env_path.touch()
            # .env holds API keys — touch() obeys umask (commonly 0o022, world-readable); tighten explicitly.
            with warn_on_error(""):
                os.chmod(str(env_path), 0o600)
            check_ok(f"Created empty {_DHH}/.env")
            check_info("Run 'hermes setup' to configure API keys")
            f.fixed += 1
        else:
            check_info("Run 'hermes setup' to create one")
            f.issues.append("Run 'hermes setup' to create .env")

    # Surface provider keys set in the user's interactive shell that no gateway-loaded
    # dotenv source defines. The gateway (launchd / systemd unit) does not inherit the shell
    # env, so a key only in the shell may be invisible to it and a chat call that uses that
    # provider can fail with HTTP 401. Advisory only: an exported key for an unused provider
    # must not fail `hermes doctor`. Fires regardless of whether .env exists; if it doesn't,
    # every shell-only provider key is a mismatch.
    mismatches = _shell_env_dotenv_mismatches()
    if mismatches:
        shown = ", ".join(mismatches[:5])
        extra = f" (+{len(mismatches) - 5} more)" if len(mismatches) > 5 else ""
        check_warn(
            f"{len(mismatches)} provider key(s) set in shell but missing from .env: {shown}{extra}",
            f"(the managed gateway may not see these keys; add them to {_DHH}/.env or run 'hermes setup')",
        )


def _known_provider_ids(cfg: dict) -> tuple[set, list, Optional[Callable[..., Any]], Optional[Callable[..., Any]], Optional[Callable[..., Any]]]:
    """Return (known ids, custom providers, resolve_auth, normalize, resolve_full); any import failure leaves
    the matching resolver as None so validation degrades to "unavailable" rather than crashing doctor."""
    known: set = set()
    resolve_auth = normalize = resolve_full = aliases = None
    custom_providers: list = []
    with warn_on_error(""):
        from hermes_cli.auth import PROVIDER_REGISTRY, resolve_provider as resolve_auth
        known = set(PROVIDER_REGISTRY.keys()) | {"openrouter", "custom", "auto", "moa"}
    with warn_on_error(""):
        from hermes_cli.config import get_compatible_custom_providers
        from hermes_cli.providers import custom_provider_aliases as aliases, normalize_provider as normalize, resolve_provider_full as resolve_full
        with warn_on_error(""):
            custom_providers = get_compatible_custom_providers(cfg)
    user_providers = cfg.get("providers")
    if isinstance(user_providers, dict):
        from hermes_cli.config import is_provider_enabled
        known.update(str(name).strip().lower() for name, prov_cfg in user_providers.items()
                     if str(name).strip() and is_provider_enabled(prov_cfg))
    for entry in custom_providers if aliases is not None else ():
        name = str(entry.get("name") or "").strip() if isinstance(entry, dict) else ""
        if name:
            known.update(aliases(name, str(entry.get("provider_key") or "").strip()))
    return known, custom_providers, resolve_auth, normalize, resolve_full


# Vendor/model slugs are valid on aggregators and any custom provider; Fireworks' native IDs are slash-form
# (accounts/fireworks/models/...) and DeepInfra's catalog is exclusively vendor/model.
_VENDOR_SLUG_PROVIDERS = {
    "openrouter", "auto", "ai-gateway", "kilocode", "opencode-zen", "huggingface", "lmstudio", "nous", "nvidia",
    "fireworks", "deepinfra",
}


def _custom_entry_field_reader(cfg: dict, provider: str):
    """``field(name) -> str`` over the raw config entry the runtime routes ``model.provider`` through
    (``named_custom_provider_config_path``: ``providers:`` first, then the legacy list), else None."""
    if provider.strip().lower() in {"", "auto", "custom"}:
        return None
    from hermes_cli.runtime_provider_custom import named_custom_provider_config_path
    path = named_custom_provider_config_path(provider, cfg)
    if not path:
        return None
    entry = (cfg.get(path[0]) or {})[path[1]]
    if not isinstance(entry, dict):
        return None
    if path[0] == "custom_providers":  # legacy camelCase spellings (apiKey, keyEnv) normalize as the runtime reads them
        from hermes_cli.config_providers import _normalize_custom_provider_entry
        entry = {**entry, **(_normalize_custom_provider_entry(entry) or {})}
    return lambda name: str(entry.get(name) or "").strip()


# Refresh-free login snapshots (the ones the "Auth Providers" section prints): doctor never refreshes a token.
_OAUTH_STATUS_GETTERS = {
    "nous": "get_nous_auth_status_local", "openai-codex": "get_codex_auth_status",
    "minimax-oauth": "get_minimax_oauth_auth_status", "xai-oauth": "get_xai_oauth_auth_status",
}


def _env_set(name: str) -> bool:
    from hermes_cli.config import get_env_value
    return bool(str(get_env_value(name) or "").strip())


def _provider_credential_present(provider: str) -> bool:
    """The provider's own credential lookup, read-only: an API-key provider through
    ``_provider_has_credentials``, an OAuth provider through its refresh-free login snapshot."""
    from hermes_cli import auth
    getter = _OAUTH_STATUS_GETTERS.get(provider)
    if getter is None:
        pconfig = auth.PROVIDER_REGISTRY.get(provider)
        if provider == "openrouter" or (pconfig and pconfig.auth_type == "api_key"):
            return _provider_has_credentials(provider)
        if provider == "qwen-oauth":
            # get_qwen_auth_status refreshes an expiring token over HTTP and saves it; read it as stored.
            from hermes_cli.auth_constants import AuthError
            from hermes_cli.auth_qwen import resolve_qwen_runtime_credentials
            try:
                return bool(resolve_qwen_runtime_credentials(refresh_if_expiring=False).get("api_key"))
            except AuthError:
                return False
        return bool((auth.get_auth_status(provider) or {}).get("logged_in"))
    if (getattr(auth, getter)() or {}).get("logged_in"):
        return True
    # MiniMax's ~15 min access token lapses between sessions; a turn renews it from the refresh token.
    return provider == "minimax-oauth" and bool(
        str((auth.get_provider_auth_state("minimax-oauth") or {}).get("refresh_token") or "").strip())


def _config_credential_source(cfg: dict) -> str:
    """Where a turn of the configured provider finds its credential, else ``""``.

    Asked of the runtime's own resolution instead of a list of key names: ``resolve_provider``
    names the provider a turn would use (an ``auto`` config picks it from env keys, the credential
    pool or a signed-in OAuth provider), then that provider's own credential lookup answers, so
    every registry provider's ``api_key_env_vars``, a ``hermes auth add`` pool key and an OAuth
    login all count. A custom endpoint is a working setup without a key (a local llama.cpp or
    ollama server); a remote base URL under ``auto`` with no key is not (#119105).
    """
    from hermes_cli.auth import resolve_provider
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.runtime_provider import _config_base_url_trustworthy_for_bare_custom
    model_cfg = cfg.get("model")
    if not isinstance(model_cfg, dict):
        model_cfg = {}
    provider_raw = str(model_cfg.get("provider") or "").strip()
    # A named entry's route reads the entry's own credential, never model.api_key / model.key_env.
    field = _custom_entry_field_reader(cfg, provider_raw)
    if field is not None:
        key_env = field("key_env") or field("api_key_env")
        if field("api_key") or field("key_cmd") or (key_env and _env_set(key_env)):
            return f"from provider '{provider_raw}' in config.yaml"
        return f"custom endpoint '{provider_raw}', no key"
    key_env = str(model_cfg.get("key_env") or "").strip()
    if str(model_cfg.get("api_key") or "").strip() or (key_env and _env_set(key_env)):
        return "from model in config.yaml"
    base_url = str(model_cfg.get("base_url") or "").strip()
    if provider_raw.lower() in {"", "auto", "custom"} and _config_base_url_trustworthy_for_bare_custom(base_url, provider_raw):
        return f"custom endpoint {base_url}"
    if source := _direct_alias_credential_source(provider_raw):
        return source
    try:
        provider = resolve_provider(provider_raw or "auto")
    except AuthError:  # no provider configured, or an unknown name (_validate_model_config reports that)
        return ""
    # Local-server aliases (ollama, vllm, llamacpp, local) resolve to custom, and LM Studio runs
    # keyless on loopback: the runtime accepts both without a key.
    if provider in {"custom", "lmstudio"} and _keyless_local_endpoint_ok(provider, base_url, provider_raw):
        return f"custom endpoint {base_url}" if base_url else f"local {provider} endpoint"
    if provider != "custom" and _provider_credential_present(provider):
        return f"for provider '{provider}'"
    return ""


def _direct_alias_credential_source(provider_raw: str) -> str:
    """A direct REST alias (``provider: openai``, no ``providers.openai`` entry) is not in the registry:
    the runtime expands it to ``custom`` at the alias's endpoint (``expand_direct_api_alias``) and sends
    the pool row, owning entry's key or host-gated env key found there. Read through the runtime's
    refresh-free probe of that endpoint, so no pool row is counted and no ``key_cmd`` is run."""
    from hermes_cli.runtime_provider_custom import expand_direct_api_alias, main_endpoint_key_for
    if provider_raw.strip().lower() in {"", "auto", "custom"}:
        return ""
    expanded, alias_base = expand_direct_api_alias(provider_raw, None)
    if expanded != "custom" or not alias_base:
        return ""
    if main_endpoint_key_for({"provider": "custom", "base_url": alias_base}, alias_base):
        return f"for provider '{provider_raw}'"
    return ""


def _keyless_local_endpoint_ok(provider: str, base_url: str, provider_raw: str) -> bool:
    from hermes_cli.runtime_provider import _config_base_url_trustworthy_for_bare_custom, _loopback_hostname
    from utils import base_url_hostname
    if provider == "custom":
        return _config_base_url_trustworthy_for_bare_custom(base_url, provider_raw)
    return not base_url or _loopback_hostname(base_url_hostname(base_url))


def _check_custom_provider_key_env(cfg: dict, provider_raw: str, issues: list) -> None:
    """A named custom provider whose ``key_env`` names an unset variable.

    Named providers are not in PROVIDER_REGISTRY, so ``_provider_has_credentials`` skips them
    entirely. The runtime resolves their key as key_env, then inline api_key, then key_cmd
    (``hermes_cli/runtime_provider.py``), so an unset key_env passed doctor and only failed at
    the first request with an auth error.
    """
    from hermes_cli.config import get_env_value
    from hermes_cli.doctor import _DHH
    _field = _custom_entry_field_reader(cfg, provider_raw)
    if _field is None:
        return
    key_env = _field("key_env") or _field("api_key_env")
    if not key_env or _field("api_key") or _field("key_cmd"):
        return
    if str(get_env_value(key_env) or "").strip():
        return
    _fail_and_issue(
        f"model.provider '{provider_raw}' reads its API key from {key_env}, which is not set",
        f"(set {key_env} in {_DHH}/.env)",
        f"Custom provider '{provider_raw}' declares key_env: {key_env} but that variable is unset "
        f"and the entry has no inline api_key or key_cmd, so every request will fail with an auth "
        f"error. Set {key_env} in {_DHH}/.env or add api_key to the provider entry.", issues)


def _provider_has_credentials(runtime_provider: str) -> bool:
    """Only API-key providers in PROVIDER_REGISTRY, plus openrouter, are checked; OAuth/SDK/custom providers have
    their own checks elsewhere. Each answer is the runtime's own lookup: openrouter (absent from the registry)
    through auto-detection's env-key / sk-or- OPENAI_API_KEY / credential-pool check, the rest through
    ``provider_has_credentials`` (env and .env keys, auth status, credential pool), so a ``hermes auth add``
    key counts."""
    from hermes_cli.auth import PROVIDER_REGISTRY, _openrouter_auto_detected
    from hermes_cli.config import get_env_value
    from hermes_cli.models_detect import provider_has_credentials
    if runtime_provider == "openrouter":
        return _openrouter_auto_detected(lambda name: str(get_env_value(name) or ""))
    pconfig = PROVIDER_REGISTRY.get(runtime_provider)
    if pconfig and getattr(pconfig, "auth_type", "") == "api_key":
        return provider_has_credentials(runtime_provider)
    return True


def _validate_model_config(config_path, issues: list) -> None:
    """Validate model.provider / model.default against the provider registry (raw file)."""
    # Detect stale root-level model keys (known bug source — PR #4329)
    from hermes_cli.config import read_user_config_raw
    cfg = read_user_config_raw(config_path)
    model_section = cfg.get("model") or {}
    provider_raw = (model_section.get("provider") or "").strip()
    provider = provider_raw.lower()
    default_model = (model_section.get("default") or model_section.get("model") or "").strip()
    known_providers, custom_providers, resolve_auth, normalize, resolve_full = _known_provider_ids(cfg)
    valid_provider_ids = set(known_providers)
    accept = {provider} if provider else set()
    if normalize is not None:
        for known_provider in known_providers:
            try:
                valid_provider_ids.add(normalize(known_provider))
            except Exception:
                continue
    runtime_provider = catalog_provider = provider
    if provider and provider not in {"auto", "custom"}:
        if resolve_auth is not None:
            try:
                runtime_provider = resolve_auth(provider)
                accept.add(runtime_provider)
            except Exception:
                runtime_provider = provider
        if resolve_full is not None:
            provider_def = resolve_full(provider, cfg.get("providers"), custom_providers)
            catalog_provider = provider_def.id if provider_def is not None else None
            accept.update({catalog_provider} - {None})
    if provider and provider != "auto" and (catalog_provider is None or (known_providers and not (accept & valid_provider_ids))):
        known_list = ", ".join(sorted(known_providers)) if known_providers else "(unavailable)"
        _fail_and_issue(f"model.provider '{provider_raw}' is not a recognised provider", f"(known: {known_list})",
                        f"model.provider '{provider_raw}' is unknown. Valid providers: {known_list}. "
                        f"Fix: run 'hermes config set model.provider <valid_provider>'", issues)
    policy_id = str(runtime_provider or catalog_provider or "").strip().lower()
    accepts_vendor_slug = policy_id in _VENDOR_SLUG_PROVIDERS or policy_id == "custom" or policy_id.startswith("custom:")
    # openai-api pointed at a non-OpenAI endpoint (local router, proxy) is an aggregator in all but name:
    # the router owns the model namespace, so vendor/model slugs are the correct IDs there.
    model_base_url = str(model_section.get("base_url") or "").strip()
    if policy_id == "openai-api" and model_base_url:
        from utils import base_url_host_matches
        accepts_vendor_slug = accepts_vendor_slug or not base_url_host_matches(model_base_url, "api.openai.com")
    if default_model and "/" in default_model and policy_id and not accepts_vendor_slug:
        check_warn(f"model.default '{default_model}' uses a vendor/model slug but provider is '{provider_raw}'",
                   "(vendor-prefixed slugs belong to aggregators like openrouter)")
        issues.append(f"model.default '{default_model}' is vendor-prefixed but model.provider is '{provider_raw}'. "
                      "Either set model.provider to 'openrouter', or drop the vendor prefix.")
    _warn_builtin_name_owned_by_entry(provider_raw, cfg.get("providers"), issues)
    if runtime_provider and runtime_provider not in ("auto", "custom"):
        from hermes_cli.doctor import _DHH
        with warn_on_error(""):
            if not _provider_has_credentials(runtime_provider):
                _fail_and_issue(f"model.provider '{runtime_provider}' is set but no API key is configured",
                                f"(add it to {_DHH}/.env or run 'hermes setup')",
                                f"No credentials found for provider '{runtime_provider}'. Run 'hermes setup' or set the provider's "
                                f"API key in {_DHH}/.env, or switch providers with 'hermes config set model.provider <name>'", issues)
    with warn_on_error(""):
        # Presence-sensitive: the key must be read where a turn reads it (managed overlay, ${VAR}).
        from hermes_cli.config_effective import load_user_config_effective
        _check_custom_provider_key_env(load_user_config_effective(config_path), provider_raw, issues)


def _warn_builtin_name_owned_by_entry(provider_raw: str, providers, issues: list) -> None:
    """``model.provider`` names a built-in, but a ``providers:`` entry under that key (any case)
    declares its own base_url: the turn runs on the user's endpoint, not the built-in (#151775)."""
    with warn_on_error(""):
        from hermes_cli.providers import custom_provider_slug
        from hermes_cli.runtime_provider_custom import builtin_name_user_entry
        owner = builtin_name_user_entry(provider_raw, providers)
        if owner is None:
            return
        slug = custom_provider_slug(owner, owner)
        url = str(providers[owner].get("base_url") or providers[owner].get("api") or providers[owner].get("url") or "").strip()
        check_warn(f"model.provider '{provider_raw}' runs on your providers.{owner} endpoint, not the built-in",
                   f"({url})")
        issues.append(f"model.provider '{provider_raw}' names a built-in, but providers.{owner} declares its own base_url, "
                      f"so requests go to {url} (with that entry's credential when it declares one). Run 'hermes config set model.provider "
                      f"{slug}' to say so explicitly, or remove providers.{owner}.base_url to use the built-in provider.")


def _validate_auxiliary_config(config_path, issues: list) -> None:
    """Resolve every routed ``auxiliary.<task>`` block through the real entry point the tasks use and report
    the ones that fail — an unresolvable block otherwise silently runs the task on the main model (#116055)."""
    from hermes_cli.config import read_user_config_raw
    from hermes_cli.left_core_migration import provider_install_hint
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from utils import base_url_hostname
    aux = read_user_config_raw(config_path).get("auxiliary")
    routed = {name: block for name, block in (aux.items() if isinstance(aux, dict) else ())
              if isinstance(block, dict) and str(block.get("provider") or "").strip().lower() not in ("", "auto")}
    ok = []
    for task, block in sorted(routed.items()):
        provider, model, base_url, api_key = (str(block.get(k) or "").strip() or None for k in ("provider", "model", "base_url", "api_key"))
        try:
            runtime = resolve_runtime_provider(requested=provider, target_model=model, explicit_api_key=api_key, explicit_base_url=base_url)
        except Exception as exc:
            reason, moved = str(exc).splitlines()[0], provider_install_hint(provider or "")
            _fail_and_issue(f"auxiliary.{task}.provider '{provider}' does not resolve", f"({reason})",
                            f"auxiliary.{task}.provider '{provider}' cannot be resolved ({reason}); the task silently runs "
                            f"on the main model. " + (moved or f"Fix the provider name/credentials in auxiliary.{task}."),
                            issues)
            continue
        if not runtime.get("api_key") and not runtime.get("command"):
            check_warn(f"auxiliary.{task}.provider '{provider}' resolved without credentials", f"({runtime.get('provider')} @ {runtime.get('base_url')})")
            continue
        ok.append(f"{task}→{runtime.get('provider')}@{base_url_hostname(str(runtime.get('base_url') or '')) or '?'}")
    if ok:
        check_ok("auxiliary task routing resolves: " + ", ".join(ok))


@doctor_check()
def _check_config_file(should_fix: bool, f: Finding) -> None:
    """config.yaml presence; model/provider validation."""
    from hermes_cli.config_backend import config_exists, get_config_backend
    from hermes_cli.doctor import HERMES_HOME, PROJECT_ROOT, _DHH
    config_path = HERMES_HOME / 'config.yaml'
    backend = get_config_backend()
    if not backend.supports_file_tooling() and not _check_config_backend(backend, HERMES_HOME, f):
        return
    if config_exists(config_path):
        if backend.supports_file_tooling():
            check_ok(f"{_DHH}/config.yaml exists")
        with warn_on_error("Could not validate model/provider config"):
            _validate_model_config(config_path, f.issues)
        with warn_on_error("Could not validate auxiliary task routing"):
            _validate_auxiliary_config(config_path, f.issues)
    elif should_fix:
        from hermes_cli.config import seed_config_file
        from_template = seed_config_file(config_path, PROJECT_ROOT / 'cli-config.yaml.example')
        check_ok(f"Created {_DHH}/config.yaml from {'cli-config.yaml.example' if from_template else 'defaults'}")
        f.fixed += 1
    else:
        check_warn("config.yaml not found", "(using defaults)")


def _check_config_backend(backend, home, f: Finding) -> bool:
    """A backend without a config file (§4.7): report where config comes from instead of the file
    checks, plus the backend's own warnings (remote mode flags an ignored managed config.yaml, D18)."""
    try:
        backend.read_user_doc(home)
        check_ok(f"Config backend: {backend.describe(home)}")
    except SystemExit as exc:  # ConfigBackendUnavailable: the plane cannot serve this profile
        check_fail(f"Config backend {backend.name!r} unavailable", str(exc.code or ""))
        f.issues.append(f"Config backend {backend.name!r} cannot serve config for {home}")
        return False
    for warning, hint, issue in backend.doctor_warnings(home):
        check_warn(warning, hint)
        f.issues.append(issue)
    return True


def _drift_config_version(f: Finding, should_fix: bool, config_path) -> None:
    from hermes_cli.config import check_config_version, migrate_config, newer_stamp_message
    current_ver, latest_ver = check_config_version()
    if current_ver > latest_ver:
        check_warn(f"Config version v{current_ver} is newer than this build (v{latest_ver})", "(read as is)")
        f.manual_issues.append(newer_stamp_message(current_ver))
        return
    from hermes_cli.config_migrations import migration_due
    failing = _failing_boot_migration()
    outdated = (f"Config version outdated (v{current_ver} → v{latest_ver})" if current_ver < latest_ver
                else f"Config v{current_ver} still holds keys a migration step retires",
                f"(the last start's migration stopped: {failing})" if failing
                else "(new settings available)" if current_ver < latest_ver else "(a migration step is due)")
    if check_bool(not migration_due(current_ver, latest_ver), f"Config version up to date (v{current_ver})", outdated):
        return
    if not should_fix:
        f.issues.append("Run 'hermes doctor --fix' or 'hermes setup' to migrate config")
        return
    try:
        results = migrate_config(interactive=False, quiet=False)
        if results.get("failed_step") is not None:
            check_warn(f"Config migration stopped at v{results['failed_step']}",
                       f"(kept the steps before it, now v{check_config_version()[0]})")
            f.manual_issues.append(results["failed_warning"])
            return
        check_ok("Config migrated to latest version")
        f.fixed += 1
    except Exception as mig_err:
        check_warn(f"Auto-migration failed: {mig_err}")
        f.issues.append("Run 'hermes setup' to migrate config")


def _failing_boot_migration():
    """Why this install's last boot migration stopped at a failing step, else None."""
    try:
        from hermes_cli.boot_bootstrap import owed_config_migration, read_last_known, record_path
        from pm.paths import install_root
        owed = owed_config_migration(read_last_known(record_path(install_root())))
    except (ImportError, OSError, ValueError):
        return None
    return (owed.get("failed_warning") or owed.get("error")) if owed else None


def _drift_stale_root_keys(f: Finding, should_fix: bool, config_path) -> None:
    """Root-level ``provider``/``base_url`` belong under ``model:`` (raw-file diagnostic)."""
    from hermes_cli.config import atomic_config_replace, read_user_config_raw
    raw_config = read_user_config_raw(config_path)
    stale_root_keys = [k for k in ("provider", "base_url") if k in raw_config and isinstance(raw_config[k], str)]
    if not stale_root_keys:
        return
    check_warn(f"Stale root-level config keys: {', '.join(stale_root_keys)}", "(should be under 'model:' section)")
    if not should_fix:
        f.issues.append("Stale root-level provider/base_url in config.yaml — run 'hermes doctor --fix'")
        return
    # Coerce scalar/None ``model:`` into a dict before mutation (setdefault would hand back a scalar).
    raw_model = raw_config.get("model")
    if not isinstance(raw_model, dict):
        raw_model = raw_config["model"] = {"default": raw_model.strip()} if isinstance(raw_model, str) and raw_model.strip() else {}
    for k in stale_root_keys:
        value = raw_config.pop(k)
        if not raw_model.get(k):
            raw_model[k] = value
    atomic_config_replace(config_path, raw_config)
    check_ok("Migrated stale root-level keys into model section")
    f.fixed += 1


def _drift_max_iterations_ghost(f: Finding, should_fix: bool, config_path) -> None:
    """A stale HERMES_MAX_ITERATIONS in .env shadows agent.max_turns in config.yaml.

    The setup wizard used to dual-write the budget. The gateway bridge derives HERMES_MAX_ITERATIONS from
    agent.max_turns, but if it bails on an earlier config-parse error the .env value silently wins. Read the
    .env FILE (load_env), not get_env_value/os.environ, which the bridge may have overridden already.
    """
    from hermes_cli.doctor import _DHH
    # Detect stale HERMES_MAX_ITERATIONS ghost in .env shadowing agent.max_turns in config.yaml (issue
    # #17534). The setup wizard used to dual-write the iteration budget to both stores; users who later edit
    # only config.yaml are left with a .env ghost. The gateway bridge normally derives HERMES_MAX_ITERATIONS
    # from agent.max_turns at startup, but if that bridge bails (any earlier config-parse error), the stale
    # .env value silently wins and the agent runs at the wrong budget — e.g. config says 400 but the
    # activity line reads N/90.
    from hermes_cli.config import load_env, read_user_config_raw, remove_env_value
    raw_config = read_user_config_raw(config_path)
    agent_cfg = raw_config.get("agent")
    cfg_max_turns = agent_cfg.get("max_turns") if isinstance(agent_cfg, dict) else None
    if cfg_max_turns is None:
        cfg_max_turns = raw_config.get("max_turns")  # legacy root-level key counts too
    env_ghost = load_env().get("HERMES_MAX_ITERATIONS")
    if cfg_max_turns is None or env_ghost is None or str(cfg_max_turns).strip() == str(env_ghost).strip():
        return
    check_warn(f"HERMES_MAX_ITERATIONS={env_ghost} in .env shadows agent.max_turns={cfg_max_turns} in config.yaml",
               "(stale ghost from an earlier `hermes setup` run)")
    if not should_fix:
        f.issues.append("Stale HERMES_MAX_ITERATIONS in .env shadows config.yaml — run 'hermes doctor --fix'")
    elif remove_env_value("HERMES_MAX_ITERATIONS"):
        check_ok(f"Removed stale HERMES_MAX_ITERATIONS from .env (config.yaml agent.max_turns={cfg_max_turns} is now authoritative)")
        f.fixed += 1
    else:
        check_warn("Could not remove HERMES_MAX_ITERATIONS from .env")
        f.manual_issues.append(f"Manually delete the HERMES_MAX_ITERATIONS line from {_DHH}/.env — config.yaml agent.max_turns is authoritative.")


def _drift_deprecations(f: Finding, should_fix: bool, config_path) -> None:
    """Warn-only deprecation sweep over the raw file + on-disk .env (process env would false-positive)."""
    from hermes_cli.config import load_env, read_user_config_raw
    raw = read_user_config_raw(config_path) if config_path is not None else {}
    env = {}
    with warn_on_error(""):
        env = load_env()
    report_deprecated_config_and_env(raw, env)


def _drift_structure(f: Finding, should_fix: bool, config_path) -> None:
    """Structural validation (malformed custom_providers, etc.)."""
    from hermes_cli.config import validate_config_structure
    config_issues = validate_config_structure()
    if not config_issues:
        return
    _section("Config Structure")
    for ci in config_issues:
        (check_fail if ci.severity == "error" else check_warn)(ci.message)
        for hint_line in ci.hint.splitlines():
            check_info(hint_line)
        f.issues.append(ci.message)


def _endpoint_url(entry: dict) -> str:
    """Comparable endpoint URL of a legacy list entry (``base_url``/``url``) or a ``providers:`` entry (``api``)."""
    url = entry.get("api") or entry.get("base_url") or entry.get("url") or ""
    return str(url).strip().rstrip("/").lower()


def _drift_legacy_custom_providers(f: Finding, should_fix: bool, config_path) -> None:
    """Legacy ``custom_providers`` list entries with no ``providers:`` twin (raw-file diagnostic).

    The v11→v12 migration (config_migrations._migrate_to_12) moves the list into ``providers:`` ONCE, at
    the version bump; an entry hand-written afterwards lives on in the retired list store (dual-read by the
    picker and the Custom Endpoints page) instead of the ``providers:`` map every other surface edits.
    """
    from hermes_cli.config import read_user_config_raw
    raw_config = read_user_config_raw(config_path)
    legacy = raw_config.get("custom_providers")
    if not isinstance(legacy, list):
        return
    providers = raw_config.get("providers")
    twins = {_endpoint_url(e) for e in (providers.values() if isinstance(providers, dict) else ()) if isinstance(e, dict)}
    for entry in legacy:
        if not isinstance(entry, dict) or not _endpoint_url(entry) or _endpoint_url(entry) in twins:
            continue
        label = str(entry.get("name") or "").strip() or _endpoint_url(entry)
        check_warn(f"Legacy custom_providers entry '{label}' has no providers: twin",
                   "(still read from the retired list store; every other surface edits providers:)")
        f.manual_issues.append(
            f"Move custom_providers entry '{label}' into config.yaml providers: as `providers.<key>.api: "
            f"{_endpoint_url(entry)}` and delete it from the list — the v12 list migration ran once and does not re-fire")


_CONFIG_DRIFT_STEPS = (
    _drift_config_version, _drift_stale_root_keys, _drift_max_iterations_ghost, _drift_deprecations, _drift_structure,
    _drift_legacy_custom_providers,
)


def _warn_ignored_profile_channel_records() -> None:
    """Warn (read-only) when a named profile's config.yaml contains ignored ``update.installs``.

    A warning, never an issue: clones made before channels moved to the root copied its records
    verbatim, so most hits are harmless duplicates that must not turn doctor's exit status red."""
    from hermes_cli.config import require_readable_config_before_write
    from hermes_cli.config_backend import supports_file_tooling
    from hermes_cli.update_channel import _install_records, channel_config_path, install_id
    from hermes_constants import get_hermes_home

    if not supports_file_tooling():
        return  # an effective remote document can't say which records the profile itself holds
    active_home = get_hermes_home()
    root_cfg_path = channel_config_path(active_home)
    profile_cfg_path = active_home / "config.yaml"
    try:  # resolve() raises RuntimeError on a symlink loop before Python 3.13
        if profile_cfg_path.resolve() == root_cfg_path.resolve():
            return  # the root itself, or a profile config linked to the root's: its records are the root's
        profile_cfg = require_readable_config_before_write(profile_cfg_path)
    except (OSError, RuntimeError, ValueError):
        return
    records = _install_records(profile_cfg)
    if not records:
        return
    here = install_id()
    for sha16, record in records.items():
        record = record if isinstance(record, dict) else {}
        channel = record.get("channel")
        named = isinstance(channel, str) and channel.strip()
        if sha16 != here:  # --set-channel sets the checkout it runs from: a bare command would retarget this one
            reapply = f"It names the checkout at {record.get('path') or '<no path>'}" + (
                f" on channel {channel}; set it there with that checkout's own `hermes update --set-channel` "
                "if intended, and " if named else "; ")
        elif named:
            reapply = f"Run `hermes update --set-channel {channel}` to apply it at the root if intended, and "
        else:
            reapply = ""
        detail = (
            f"(update.installs.{sha16} in {profile_cfg_path} is ignored; update channels are "
            f"install-wide in {root_cfg_path}. {reapply}"
            f"Remove `update.installs` (or `update:`) from {profile_cfg_path} to clear this warning.)"
        )
        check_warn(f"Ignored profile channel record: {sha16}", detail)


def _check_channel_record_hygiene() -> None:
    """Report stale ``update.installs.<sha16>`` records in root config.yaml.

    Same report-don't-delete posture as the state sweep. Three shapes
    (hermes_cli.update_channel.stale_channel_records): a record whose path
    holds a DIFFERENT install now (``replaced``), a record whose path is
    gone (``missing``), and a record no live install-state folder claims
    (``unclaimed``). Keep-on-doubt: doctor names the config key, the user
    removes it. The ``unclaimed`` hint never says "safe to remove":
    the record it names can hold a non-default channel, and dropping it
    makes ``resolve_update_channel()`` fall back to the default channel.
    """
    from hermes_cli.config_backend import ConfigBackendUnavailable

    try:
        from hermes_cli.update_channel import read_channel_config, stale_channel_records

        stale = stale_channel_records(read_channel_config())
    except (Exception, ConfigBackendUnavailable) as exc:  # health: allow BLE001 -- a report line, never the end of doctor (the outage is a SystemExit)
        check_warn("Channel-record hygiene unreadable", f"({exc})")
        stale = []
    for sha16, record, reason in stale:
        recorded = record.get("path") or "<no path>"
        if reason == "replaced":
            detail = f"(the install at {recorded} is a different install now — stale channel entry)"
        elif reason == "missing":
            detail = f"(nothing at {recorded} — safe to remove update.installs.{sha16})"
        else:  # unclaimed
            detail = (
                f"(no live install claims {sha16} — removing update.installs.{sha16} "
                f"also drops its recorded channel; the install then follows the default channel)"
            )
        check_warn(f"Stale channel record: {sha16}", detail)
    _warn_ignored_profile_channel_records()


@doctor_check()
def _check_config_drift(should_fix: bool, f: Finding) -> None:
    """Config version, stale root keys, HERMES_MAX_ITERATIONS ghost, deprecations, structure.

    Each step is independent and best-effort: a failure in one never hides the next.
    """
    from hermes_cli.config_backend import config_exists
    from hermes_cli.doctor import HERMES_HOME
    config_path = HERMES_HOME / 'config.yaml'
    if not config_exists(config_path):
        config_path = None
    for step in _CONFIG_DRIFT_STEPS if config_path else (_drift_deprecations,):
        with warn_on_error(""):
            step(f, should_fix, config_path)
    # Stale per-install update-channel records (update.installs.<sha16>):
    # report-don't-delete, same posture as the state sweep.
    _check_channel_record_hygiene()


@doctor_check("xAI retirement check skipped", "({e})")
def _check_xai_retirement(should_fix: bool, f: Finding) -> None:
    from hermes_cli.config import load_config
    from hermes_cli.xai_retirement import find_retired_xai_refs, format_issue, guide_urls
    retired_refs = find_retired_xai_refs(load_config())
    if not retired_refs:
        check_ok("No retired xAI models in config")
        return
    for ref in retired_refs:
        check_warn(format_issue(ref))
    guides = guide_urls(retired_refs)
    for guide_url in guides:
        check_info(f"Migration guide: {guide_url}")
    f.manual_issues.append(
        f"Update {len(retired_refs)} retired xAI model reference(s) in config.yaml — see {', '.join(guides)}")


@doctor_check("Retired-model check skipped", "({e})")
def _check_retired_primary_model(should_fix: bool, f: Finding) -> None:
    """Report a retired configured primary; the replacement is the user's pick, never auto-applied."""
    from hermes_cli.config import load_config
    from hermes_cli.model_retirement import find_retired_primary_model, format_retirement_notice
    issue = find_retired_primary_model(load_config())
    if issue is None:
        check_ok("Configured model is not a retired model")
        return
    check_warn(format_retirement_notice(issue))
    f.manual_issues.append(format_retirement_notice(issue))


@doctor_check("Session reset check skipped", "({e})")
def _check_retired_session_reset(should_fix: bool, f: Finding) -> None:
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.session_reset_retirement import format_notice, reset_plugin_enabled, retired_reset_policy
    found = retired_reset_policy(load_user_config_effective())
    if found is None:
        check_ok("No idle/daily session_reset policy configured")
    elif reset_plugin_enabled():
        check_ok(f"{found[0]}.mode: {found[1]} is applied by the session reset plugin")
    else:
        check_warn(format_notice(*found))
        f.manual_issues.append(format_notice(*found))


@doctor_check("Dashboard sign-in", "(could not check: {e})")
def _check_dashboard_sign_in(should_fix: bool, f: Finding) -> None:
    """Warn when a configured dashboard sign-in can admit more than one account: each one acts as the owner.
    A warning, not an issue: who may sign in is the operator's call, and nothing here can fix it."""
    from hermes_cli.dashboard_auth.single_owner import DOCS_URL, multi_account_providers
    from hermes_cli.plugins import discover_plugins
    discover_plugins()  # the dashboard-auth plugins register a provider only when it is configured
    names = multi_account_providers()
    if not names:
        check_ok("Dashboard sign-in admits one account at most", "(or none is configured)")
        return
    check_warn("Dashboard sign-in can admit more than one account", f"({', '.join(names)})")
    check_info("Everyone who signs in acts as you: the same chats, memory, agent and terminal.")
    check_info("Give each person their own Hermes profile or instance, or limit the login app to your account.")
    check_info(DOCS_URL)
