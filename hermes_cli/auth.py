"""Multi-provider authentication system for Hermes Agent.

- ``ProviderConfig`` / ``PROVIDER_REGISTRY`` describe every known inference provider.
- The auth store (``~/.hermes/auth.json``) holds per-provider state, the credential pool and
  suppression markers; ``_auth_store_lock`` / ``_load_auth_store`` / ``_save_auth_store`` are the
  only I/O primitives (cross-process flock, atomic 0o600 writes).
- ``resolve_provider()`` picks the active provider via the documented priority chain.
- ``OAUTH_PROVIDER_FLOWS`` maps each OAuth provider to its resolver/status builder; the flows live in
  ``auth_nous``/``auth_codex``/``auth_xai``/``auth_qwen``/``auth_minimax``/``auth_openrouter`` and are
  re-imported here so ``hermes_cli.auth.<name>`` stays the public/patchable surface."""

from __future__ import annotations

from pm import install_hint
import errno
import json
import logging
import os
import shutil
import shlex
import threading
import time
import webbrowser

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Literal, Optional, Tuple, overload
from urllib.parse import urlparse

from agent.auxiliary_unavailable import no_provider_message_for_profile
from hermes_cli._subprocess_compat import pid_exists_stdlib
from hermes_constants import OPENROUTER_BASE_URL, display_hermes_home, hermes_home_key, mkdir_under_hermes_home, secure_parent_dir
from agent.credential_persistence import sanitize_borrowed_credential_payload
from hermes_cli.auth_store_paths import _resolved_key, open_lock_file, store_lock_path
from hermes_cli.auth_store_read import read_store_text
from utils import atomic_json_write, env_float, file_cache_version, is_truthy_value
from hermes_cli.auth_zai_kimi import (
    ZAI_ENDPOINTS, detect_zai_endpoint)
from hermes_cli.auth_declared_providers import (
    provider_env_base_url, resolve_declared_api_key_provider, resolve_provider_base_url)
from hermes_cli.auth_model_picker import (
    _prompt_model_selection, _save_model_choice)
from hermes_cli.auth_device_flow import (
    _can_open_graphical_browser, _default_verify, _is_remote_session,
    _nous_device_auth_timeout_message, _offer_existing_oauth_credentials,
    _poll_device_token_generic, _poll_for_token, _print_device_code_instructions,
    _print_login_success, _print_loopback_ssh_hint, _prompt_yes_no, _request_device_code,
    _resolve_verify, _ssh_user_at_host)
default_httpx_verify = _default_verify
from hermes_cli.auth_oauth_grants import (
    SINGLE_USE_REFRESH_POOL_PROVIDERS, _oauth_heal_clean_marks, _oauth_heal_notices,
    consume_oauth_heal_notices, heal_forked_single_use_oauth_grants,
    strip_cloned_single_use_oauth_grants, uses_single_use_refresh_grants)
from hermes_cli.auth_nous import (
    NOUS_SESSION_TERMINAL, NOUS_SESSION_UNKNOWN, NOUS_SESSION_VALID, _ALLOWED_NOUS_INFERENCE_HOSTS,
    _agent_key_is_usable, _apply_nous_refreshed_tokens, _assert_nous_inference_jwt_usable,
    _compute_nous_auth_status, _format_nous_entitlement_auth_error, _healed_nous_inference_url,
    _login_nous, _merge_shared_nous_oauth_state, _migrate_stale_nous_portal_url,
    _nous_device_code_login, _nous_inference_env_override, _nous_invoke_jwt_is_usable,
    _nous_http_client, _nous_invoke_jwt_status, _nous_portal_base_url, _nous_portal_env_override,
    _nous_shared_store_lock,
    _nous_shared_store_path, _pool_first_oauth_status, _quarantine_nous_oauth_state,
    _quarantine_nous_pool_entries, _read_shared_nous_state, _refresh_access_token,
    _refresh_nous_or_quarantine, _select_nous_invoke_jwt, _sync_nous_pool_from_auth_store,
    _token_fingerprint, _try_import_shared_nous_state, _validate_nous_inference_url_from_network,
    _write_shared_nous_state, fetch_nous_models, get_nous_auth_status_local,
    get_nous_session_validity, persist_nous_credentials, refresh_nous_oauth_from_state,
    resolve_nous_runtime_credentials, step_up_nous_billing_scope)
nous_portal_base_url = _nous_portal_base_url
from hermes_cli.auth_minimax import (
    _MINIMAX_OAUTH_ERROR_BODY_LIMIT, _login_minimax_oauth, _minimax_oauth_login, _minimax_pkce_pair,
    _minimax_poll_token, _minimax_post_form, _minimax_request_user_code,
    _minimax_resolve_token_expiry_unix, _minimax_response_error_text, _minimax_save_auth_state,
    _refresh_minimax_oauth_state, build_minimax_oauth_token_provider,
    resolve_minimax_oauth_runtime_credentials)
from hermes_cli.auth_xai import (
    XAI_GROK_PROXY_REQUIRED_HEADERS, _login_xai_oauth, _read_xai_oauth_tokens, _refresh_xai_oauth_tokens,
    _save_xai_oauth_tokens, _write_through_xai_oauth_to_global_root, _xai_access_token_is_expiring,
    _xai_oauth_device_code_login, _xai_oauth_discovery, _xai_oauth_poll_device_token,
    _xai_oauth_request_device_code, _xai_proactive_refresh_skew_seconds, _xai_validate_inference_base_url,
    apply_xai_grok_proxy_headers, refresh_xai_oauth_pure, resolve_xai_oauth_runtime_credentials, xai_grok_proxy_headers_for)
from hermes_cli.auth_codex import (
    _codex_access_token_is_expiring, _codex_device_code_login, _codex_http_client,
    _codex_pool_rate_limit_status, _codex_quota_probe_cache, _codex_usage_probe_url,
    _import_codex_cli_tokens, _is_codex_rate_limit_shaped, _login_openai_codex,
    _probe_codex_quota_restored, _read_codex_tokens, _refresh_codex_auth_tokens,
    _refresh_expired_codex_probe_token, _save_codex_tokens, clear_codex_pool_quota_cooldowns,
    refresh_codex_oauth_pure, resolve_codex_catalog_credentials, resolve_codex_runtime_credentials)
from hermes_cli.auth_openrouter import _openrouter_pkce_login, get_openrouter_auth_status
from hermes_cli.guest_handoff import note_store_write
from hermes_cli.auth_qwen import (
    _qwen_access_token_is_expiring, _qwen_base_url, _qwen_cli_auth_path, _read_qwen_cli_tokens,
    _refresh_qwen_cli_tokens, _save_qwen_cli_tokens, get_qwen_auth_status, resolve_qwen_runtime_credentials)
from hermes_cli.login_inheritance import inherits_default_logins, login_setting_held, root_auth_file_path
from hermes_cli.auth_constants import (
    _decode_jwt_claims, jwt_expiring, AUTH_STORE_VERSION, CLI_LOGIN_REFUSAL_CODES, AUTH_LOCK_TIMEOUT_SECONDS, DEFAULT_NOUS_PORTAL_URL,
    DEFAULT_NOUS_INFERENCE_URL, DEFAULT_NOUS_CLIENT_ID, NOUS_BILLING_MANAGE_SCOPE,
    DEFAULT_NOUS_SCOPE, NOUS_DEVICE_CODE_SOURCE, NOUS_AUTH_PATH_INVOKE_JWT,
    ACCESS_TOKEN_REFRESH_SKEW_SECONDS, NOUS_INVOKE_JWT_MIN_TTL_SECONDS, DEFAULT_CODEX_BASE_URL,
    DEFAULT_XAI_OAUTH_BASE_URL, MINIMAX_OAUTH_CLIENT_ID, MINIMAX_OAUTH_SCOPE,
    MINIMAX_OAUTH_GLOBAL_BASE, MINIMAX_OAUTH_CN_BASE, MINIMAX_OAUTH_GLOBAL_INFERENCE,
    MINIMAX_OAUTH_CN_INFERENCE, MINIMAX_OAUTH_REFRESH_SKEW_SECONDS, DEFAULT_QWEN_BASE_URL,
    DEFAULT_OLLAMA_CLOUD_BASE_URL, DEFAULT_ACTUAL_BASE_URL, DEFAULT_ACTUAL_LOCAL_BASE_URL, STEPFUN_STEP_PLAN_INTL_BASE_URL,
    STEPFUN_STEP_PLAN_CN_BASE_URL, CODEX_OAUTH_CLIENT_ID, CODEX_OAUTH_TOKEN_URL,
    CODEX_ACCESS_TOKEN_REFRESH_SKEW_SECONDS, XAI_OAUTH_CLIENT_ID, XAI_OAUTH_SCOPE,
    XAI_ACCESS_TOKEN_REFRESH_SKEW_SECONDS, QWEN_ACCESS_TOKEN_REFRESH_SKEW_SECONDS,
    LMSTUDIO_NOAUTH_PLACEHOLDER,
    ACTUAL_LOCAL_NOAUTH_PLACEHOLDER, CODEX_RATE_LIMITED_CODE, MODEL_RATE_LIMITED_CODE, AuthError, _nous_err, httpx)

logger = logging.getLogger(__name__)

try:
    import fcntl
except Exception:
    fcntl = None
try:
    import msvcrt
except Exception:
    msvcrt = None

def is_actual_local_base_url(base_url: str) -> bool:
    """Return True for Actual's loopback local API endpoint."""
    try:
        host = (urlparse(base_url or "").hostname or "").lower().rstrip(".")
    except Exception:
        return False
    return host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def normalize_actual_base_url(base_url: str) -> str:
    """Return Actual's OpenAI-compatible base URL (hosted api.actual.inc or the loopback local server;
    both expose a /v1 surface for the selected OpenAI-compatible transport)."""
    url = str(base_url or "").strip().rstrip("/")
    if not url:
        return DEFAULT_ACTUAL_BASE_URL
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower().rstrip(".")
        path = parsed.path.rstrip("/")
    except Exception:
        return url
    if path in {"", "/"} and (host == "api.actual.inc" or is_actual_local_base_url(url)):
        return url + "/v1"
    return url


# ── Provider Registry ───────────────────────────────────────────────────────────────────────────────

@dataclass
class ProviderConfig:
    """Describes a known inference provider."""
    id: str
    name: str
    auth_type: str  # "oauth_device_code", "oauth_external", "oauth_minimax", "api_key", ...
    portal_base_url: str = ""
    inference_base_url: str = ""
    client_id: str = ""
    scope: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    api_key_env_vars: tuple = ()  # API-key providers: env vars to check, in priority order
    base_url_env_var: str = ""  # optional env var overriding the base URL


def _api_key_provider(
    id: str, name: str, inference_base_url: str, api_key_env_vars: tuple,
    base_url_env_var: str = "", auth_type: str = "api_key") -> ProviderConfig:
    """Compact constructor for the common env-var-keyed provider shape."""
    return ProviderConfig(
        id=id, name=name, auth_type=auth_type, inference_base_url=inference_base_url,
        api_key_env_vars=api_key_env_vars, base_url_env_var=base_url_env_var)


# Registry rows in priority order (resolve_provider() scans api_key rows in this order). A tuple
# row is ``_api_key_provider(id, name, inference_base_url, api_key_env_vars[, base_url_env_var
# [, auth_type]])``; OAuth / bespoke rows are full ``ProviderConfig`` objects.
_REGISTRY_ROWS: tuple[Any, ...] = (
    ProviderConfig(
        "nous", "Nous Portal", "oauth_device_code", portal_base_url=DEFAULT_NOUS_PORTAL_URL,
        inference_base_url=DEFAULT_NOUS_INFERENCE_URL, client_id=DEFAULT_NOUS_CLIENT_ID,
        scope=DEFAULT_NOUS_SCOPE),
    ProviderConfig("openai-codex", "OpenAI Codex", "oauth_external", inference_base_url=DEFAULT_CODEX_BASE_URL),
    ("openai-api", "OpenAI API", "https://api.openai.com/v1", ("OPENAI_API_KEY",), "OPENAI_BASE_URL"),
    ProviderConfig(
        "xai-oauth", "xAI Grok OAuth (SuperGrok / Premium+)", "oauth_external",
        inference_base_url=DEFAULT_XAI_OAUTH_BASE_URL),
    ProviderConfig("qwen-oauth", "Qwen OAuth", "oauth_external", inference_base_url=DEFAULT_QWEN_BASE_URL),
    ("lmstudio", "LM Studio", "http://127.0.0.1:1234/v1", ("LM_API_KEY",), "LM_BASE_URL"),
    ("zai", "Z.AI / GLM", "https://api.z.ai/api/paas/v4",
     ("GLM_API_KEY", "ZAI_API_KEY", "Z_AI_API_KEY"), "GLM_BASE_URL"),
    ("kimi-coding", "Kimi / Moonshot", "https://api.moonshot.ai/v1",
     ("KIMI_API_KEY", "KIMI_CODING_API_KEY"), "KIMI_BASE_URL"),
    ("kimi-coding-cn", "Kimi / Moonshot (China)", "https://api.moonshot.cn/v1", ("KIMI_CN_API_KEY",)),
    ("stepfun", "StepFun Step Plan", STEPFUN_STEP_PLAN_INTL_BASE_URL, ("STEPFUN_API_KEY",), "STEPFUN_BASE_URL"),
    ("arcee", "Arcee AI", "https://api.arcee.ai/api/v1", ("ARCEEAI_API_KEY",), "ARCEE_BASE_URL"),
    ("gmi", "GMI Cloud", "https://api.gmi-serving.com/v1", ("GMI_API_KEY",), "GMI_BASE_URL"),
    ("actual", "Actual Computer", DEFAULT_ACTUAL_BASE_URL, ("ACTUAL_API_KEY",), "ACTUAL_BASE_URL"),
    ("minimax", "MiniMax", "https://api.minimax.io/anthropic", ("MINIMAX_API_KEY",), "MINIMAX_BASE_URL"),
    ProviderConfig(
        "minimax-oauth", "MiniMax (OAuth \u00b7 minimax.io)", "oauth_minimax",
        portal_base_url=MINIMAX_OAUTH_GLOBAL_BASE, inference_base_url=MINIMAX_OAUTH_GLOBAL_INFERENCE,
        client_id=MINIMAX_OAUTH_CLIENT_ID, scope=MINIMAX_OAUTH_SCOPE,
        extra={"region": "global", "cn_portal_base_url": MINIMAX_OAUTH_CN_BASE,
               "cn_inference_base_url": MINIMAX_OAUTH_CN_INFERENCE}),
    # CLAUDE_CODE_OAUTH_TOKEN is NOT an API key despite auth_type="api_key": `claude setup-token`
    # yields an `sk-ant-oat01…` OAuth token (401s as x-api-key, 429s as bare Bearer). It stays in
    # this tuple because the tuple doubles as the credential-DISCOVERY list
    # (agent/credential_pool.py builds its env scan from it); the adapter routes it down the OAuth
    # path by prefix. Only ANTHROPIC_API_KEY and ANTHROPIC_TOKEN are usable as literal API keys.
    ("anthropic", "Anthropic", "https://api.anthropic.com",
     ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"), "ANTHROPIC_BASE_URL"),
    ("alibaba", "Qwen Cloud", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
     ("DASHSCOPE_API_KEY",), "DASHSCOPE_BASE_URL"),
    ("alibaba-coding-plan", "Alibaba Cloud (Coding Plan)", "https://coding-intl.dashscope.aliyuncs.com/v1",
     ("ALIBABA_CODING_PLAN_API_KEY", "DASHSCOPE_API_KEY"), "ALIBABA_CODING_PLAN_BASE_URL"),
    ("minimax-cn", "MiniMax (China)", "https://api.minimaxi.com/anthropic", ("MINIMAX_CN_API_KEY",),
     "MINIMAX_CN_BASE_URL"),
    ("deepseek", "DeepSeek", "https://api.deepseek.com/v1", ("DEEPSEEK_API_KEY",), "DEEPSEEK_BASE_URL"),
    ("xai", "xAI", "https://api.x.ai/v1", ("XAI_API_KEY",), "XAI_BASE_URL"),
    ("nvidia", "NVIDIA NIM", "https://integrate.api.nvidia.com/v1", ("NVIDIA_API_KEY",), "NVIDIA_BASE_URL"),
    ("ai-gateway", "Vercel AI Gateway", "https://ai-gateway.vercel.sh/v1", ("AI_GATEWAY_API_KEY",),
     "AI_GATEWAY_BASE_URL"),
    ("opencode-zen", "OpenCode Zen", "https://opencode.ai/zen/v1", ("OPENCODE_ZEN_API_KEY",),
     "OPENCODE_ZEN_BASE_URL"),
    # OpenCode Go mixes API surfaces by model (GLM/Kimi: OpenAI chat under /v1; MiniMax and
    # Qwen 3.7: Anthropic Messages under /v1/messages). Keep the base at /v1; api_mode is per-model.
    ("opencode-go", "OpenCode Go", "https://opencode.ai/zen/go/v1", ("OPENCODE_GO_API_KEY",),
     "OPENCODE_GO_BASE_URL"),
    ("kilocode", "Kilo Code", "https://api.kilo.ai/api/gateway", ("KILOCODE_API_KEY",), "KILOCODE_BASE_URL"),
    ("huggingface", "Hugging Face", "https://router.huggingface.co/v1", ("HF_TOKEN",), "HF_BASE_URL"),
    ("xiaomi", "Xiaomi MiMo", "https://api.xiaomimimo.com/v1", ("XIAOMI_API_KEY",), "XIAOMI_BASE_URL"),
    ("tencent-tokenhub", "Tencent TokenHub", "https://tokenhub.tencentmaas.com/v1", ("TOKENHUB_API_KEY",),
     "TOKENHUB_BASE_URL"),
    ("tencent-tokenplan", "Tencent TokenPlan", "https://api.lkeap.cloud.tencent.com/plan/anthropic",
     ("TOKENPLAN_API_KEY",), "TOKENPLAN_BASE_URL"),
    ("ollama-cloud", "Ollama Cloud", DEFAULT_OLLAMA_CLOUD_BASE_URL, ("OLLAMA_API_KEY",), "OLLAMA_BASE_URL"),
    ("bedrock", "AWS Bedrock", "https://bedrock-runtime.us-east-1.amazonaws.com", (), "BEDROCK_BASE_URL",
     "aws_sdk"),
    # No static inference_base_url: Vertex's endpoint is computed per request from project_id +
    # region (agent/vertex_adapter.py build_vertex_base_url), not a fixed host.
    ("vertex", "Google Vertex AI", "", (), "", "vertex"),
    ("azure-foundry", "Azure Foundry", "", ("AZURE_FOUNDRY_API_KEY",), "AZURE_FOUNDRY_BASE_URL"))
from hermes_cli.auth_plugin_providers import HomeScopedRegistry  # mirrored rows are read per home
PROVIDER_REGISTRY: dict[str, ProviderConfig] = HomeScopedRegistry(
    (p.id, p) for p in (r if isinstance(r, ProviderConfig) else _api_key_provider(*r) for r in _REGISTRY_ROWS))
# The rows above, before any plugin touches the dict (a user plugin may override these; #48450).
BUILTIN_PROVIDER_IDS = frozenset(dict.keys(PROVIDER_REGISTRY))

# ``hermes_cli.config`` discovers model-provider plugins while importing, and a plugin may read this
# module's registry during that discovery. Keep the import below ProviderConfig / PROVIDER_REGISTRY so
# a plugin never observes a partially initialized auth module (CONTRACT: during discovery a plugin may
# rely only on ``ProviderConfig`` and ``PROVIDER_REGISTRY`` from here — nothing defined below).
from hermes_cli.config import (
    atomic_config_replace, config_exists, get_hermes_home, get_config_path, read_raw_config, require_writable_config,
    user_config_edit)

# Plugin profiles (plugins/model-providers/<name>/) are mirrored into PROVIDER_REGISTRY with the
# auth_type they declare; the mirror lives in the sibling so it can be re-run after discovery.
from hermes_cli.auth_plugin_providers import (
    canonical_registry_rows as _canonical_registry_rows, get_plugin_oauth_auth_status, pool_is_per_profile,
    registry_lookup as _registry_lookup, sync_plugin_provider_registry)

PROVIDER_REGISTRY.sync_before_first_read()  # not at import: listing providers reads config


def get_anthropic_key() -> str:
    """First usable Anthropic credential (``.env`` preferred over a stale shell export), or ``""``.

    Order mirrors ``PROVIDER_REGISTRY["anthropic"].api_key_env_vars``.

    Checks both the ``.env`` file and the process environment, preferring ``~/.hermes/.env`` so a deliberate
    key rotation isn't shadowed by a stale shell export (matches the api-key resolution path — see #20591).
    """
    from hermes_cli.config import get_env_value_prefer_dotenv
    env_vars = PROVIDER_REGISTRY["anthropic"].api_key_env_vars
    return next((v for v in (get_env_value_prefer_dotenv(var) or "" for var in env_vars) if v), "")


# ── Secret validation ───────────────────────────────────────────────────────────────────────────────

_PLACEHOLDER_SECRET_VALUES = {
    "*", "**", "***", "changeme", "your_api_key", "your_api_key_here", "your-api-key",
    "placeholder", "example", "dummy", "null", "none"}


# The two placeholder shapes this repo ships itself, in ``.env.example`` (four providers) and in
# the quickstart / MCP / skill references (``ghp_xxx``, ``hf_xxx``, ``sk-xxxxxxxx``). Both are
# copied verbatim by users, so both must read as "not configured" rather than as a credential.
_PLACEHOLDER_KEY_PREFIXES = ("sk-", "ghp_", "hf_")


def _is_placeholder_shape(value: str) -> bool:
    """True for the placeholder shapes shipped in .env.example and the docs."""
    lowered = value.lower()
    if lowered.startswith("your_") and lowered.endswith("_here"):
        return True
    for prefix in _PLACEHOLDER_KEY_PREFIXES:
        if lowered.startswith(prefix):
            tail = lowered[len(prefix):]
            if tail and all(c == "x" for c in tail):
                return True
    stripped = lowered.replace(" ", "").replace("-", "").replace("_", "")
    return bool(stripped) and all(c == "x" for c in stripped)


def has_usable_secret(value: Any, *, min_length: int = 4) -> bool:
    """Return True when a configured secret looks usable, not empty/placeholder."""
    if not isinstance(value, str):
        return False
    cleaned = value.strip()
    return (len(cleaned) >= min_length
            and cleaned.lower() not in _PLACEHOLDER_SECRET_VALUES
            and not _is_placeholder_shape(cleaned))


# Known API-key prefixes per provider. Only listed providers get prefix validation; everyone else
# is fail-open. Keeps an obviously malformed key in .env (truncated paste, wrong provider's key)
# from silently shadowing a valid credential-pool entry and producing opaque 401s.
# See #93593.
KNOWN_PROVIDER_KEY_PREFIXES: dict[str, tuple] = {
    "openrouter": ("sk-or-",),  # all OpenRouter keys are sk-or-... (currently sk-or-v1-)
}


def _matches_key_prefix(provider_id: str, val: str) -> bool:
    """True when *val* starts with one of *provider_id*'s declared key prefixes (False when the
    provider declares none)."""
    return val.startswith(KNOWN_PROVIDER_KEY_PREFIXES.get(provider_id, ()))


def looks_like_openrouter_key(value: Any) -> bool:
    """True when *value* carries an OpenRouter key prefix. OPENAI_API_KEY is a legacy home for an
    OpenRouter key, so only a value shaped like one may be read as an OpenRouter credential: a real
    OpenAI key must never be auto-routed to, or sent to, openrouter.ai."""
    return _matches_key_prefix("openrouter", str(value or "").strip())


def _usable_declared_secret(provider_id: str, value: Any, source: str) -> Optional[str]:
    """*value* stripped when it is a usable, prefix-valid secret; None (after warning on a provable
    prefix mismatch, so it never shadows a later credential source) otherwise. Providers without a
    declared prefix are fail-open."""
    val = str(value or "").strip()
    if not has_usable_secret(val):
        return None
    prefixes = KNOWN_PROVIDER_KEY_PREFIXES.get(provider_id)
    if prefixes and not _matches_key_prefix(provider_id, val):
        logger.warning(
            "Ignoring %s for provider %r: value does not match the expected key "
            "prefix (%s). Falling back to the next credential source. Fix or "
            "remove the malformed key to silence this warning.",
            source, provider_id, " or ".join(prefixes))
        return None
    return val


def _model_level_key_env(provider_id: str) -> str:
    """``model.key_env`` when config.yaml's main model targets *provider_id*, else ``""``.

    The Desktop settings UI saves registry-provider keys as a credential pointer
    (``model.key_env`` → ``$HERMES_HOME/.env``) instead of the registry's canonical env var,
    so credential resolution must consult it (#106336).
    """
    try:
        from hermes_cli.config import load_config
        model_cfg = (load_config() or {}).get("model")
    except Exception:
        return ""
    if not isinstance(model_cfg, dict):
        return ""
    if str(model_cfg.get("provider") or "").strip().lower() != provider_id:
        return ""
    return str(model_cfg.get("key_env") or model_cfg.get("api_key_env") or "").strip()


def _resolve_api_key_provider_secret(provider_id: str, pconfig: ProviderConfig) -> tuple[str, str]:
    """Resolve an API-key provider's token and indicate where it came from."""
    profile = _credential_profile(provider_id)
    owned = profile.resolve_api_key_secret() if profile else None
    if owned is not None:  # provider-owned resolution (token validation / exchange) is final
        return owned

    # Prefer ~/.hermes/.env over os.environ so a deliberate key rotation in .env isn't shadowed by
    # a stale shell export inherited from a parent process (Codex CLI, test runners, etc.).
    from hermes_cli.config import get_env_value_prefer_dotenv

    # Desktop-saved credential pointer: the settings UI persists registry-provider keys as
    # model.key_env → $HERMES_HOME/.env (e.g. HERMES_CUSTOM_LMSTUDIO_API_KEY) while keeping
    # model.provider on the registry id, so the pointer must be honored here or the UI-saved
    # key is silently ignored and lmstudio falls through to its no-auth placeholder (#106336).
    key_env = _model_level_key_env(provider_id)
    if key_env:
        val = _usable_declared_secret(provider_id, get_env_value_prefer_dotenv(key_env), key_env)
        if val:
            return val, key_env

    for env_var in pconfig.api_key_env_vars:
        val = _usable_declared_secret(provider_id, get_env_value_prefer_dotenv(env_var), env_var)
        if val:
            # A provably malformed key (declared prefix mismatch) must not shadow a valid credential-pool
            # entry (#93593). Warn and keep looking instead of returning it.
            return val, env_var

    # Fallback: credential pool (e.g. zai key stored via auth.json). Prefer the pool's own
    # selection (peek) but try the rest too so one malformed entry doesn't block a valid one.
    pool_source = f"credential_pool:{provider_id}"
    try:
        from agent.credential_pool import STATUS_DEAD, load_pool
        pool = load_pool(provider_id)
        if pool and pool.has_credentials():
            entry = pool.peek()
            candidates = [entry] if entry is not None else []
            try:
                for extra in pool.entries():
                    if extra is not None and getattr(extra, "last_status", None) != STATUS_DEAD and all(extra is not c for c in candidates):
                        candidates.append(extra)
            except Exception:
                pass
            for entry in candidates:
                key = getattr(entry, "access_token", "") or getattr(entry, "runtime_api_key", "")
                val = _usable_declared_secret(provider_id, key, pool_source)
                if val:
                    return val, pool_source
    except Exception:
        pass
    return "", ""


# ── Error formatting (AuthError itself lives in auth_constants) ─────────────────────────────────────

def is_rate_limited_auth_error(error: Exception) -> bool:
    """True when an :class:`AuthError` is upstream rate-limiting / quota: transient, and
    re-authenticating cannot fix it, so callers should say "retry later", not ``hermes auth``."""
    return (isinstance(error, AuthError) and not error.relogin_required
            and error.code in (CODEX_RATE_LIMITED_CODE, MODEL_RATE_LIMITED_CODE))


def primary_failure_wording(error: Exception) -> tuple[str, str]:
    """``(log_phrase, user_phrase)`` for a primary-provider failure that triggers the fallback
    chain. A 429/quota AuthError leaves the credentials valid; labelling it "auth failed" sends
    operators hunting for an expired token (#117482), so it reads as quota at every surface."""
    if is_rate_limited_auth_error(error):
        return "rate-limited (429)", "Primary provider quota exhausted"
    return "auth failed", "Primary auth failed"


# Entitlement failures: Nous gets a Portal-aware message; other providers a fixed generic one (or
# the raw error when no generic text exists for the code).
_GENERIC_ENTITLEMENT_MESSAGES = {
    "subscription_required": "No active paid subscription found. Please purchase/activate a subscription, then retry.",
    "insufficient_credits": "Subscription credits are exhausted. Top up/renew credits, then retry."}
_ENTITLEMENT_ERROR_CODES = frozenset(_GENERIC_ENTITLEMENT_MESSAGES) | {
    "subscription_expired", "no_usable_credits", "account_missing", "member_spend_cap_exceeded"}


def format_auth_error(error: Exception) -> str:
    """Map auth failures to concise user-facing guidance."""
    if not isinstance(error, AuthError) or is_rate_limited_auth_error(error) or error.code in CLI_LOGIN_REFUSAL_CODES:
        # Quota is not a credential problem, and a CLI provider's refusal names its own fix: no "re-authenticate".
        return str(error)
    if error.relogin_required:
        # Profile-aware: a bare `hermes model` from a named profile re-signs the ROOT store (#114012).
        from hermes_constants import profile_cli_selector

        return f"{error} Run `hermes {profile_cli_selector()}model` to re-authenticate."
    if error.code in _ENTITLEMENT_ERROR_CODES:
        if error.provider == "nous":
            return _format_nous_entitlement_auth_error(error)
        generic = _GENERIC_ENTITLEMENT_MESSAGES.get(error.code)
        if generic:
            return generic
    if error.code == "temporarily_unavailable":
        return f"{error} Please retry in a few seconds."
    return str(error)


def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


# ── Auth Store — persistence layer for ~/.hermes/auth.json ──────────────────────────────────────────

def _auth_file_path() -> Path:
    path = get_hermes_home() / "auth.json"
    # Seat belt: under pytest, refuse to touch the real user's auth store (tests that forgot to
    # monkeypatch HERMES_HOME or escaped the hermetic conftest). In production: one dict lookup.
    if (os.environ.get("PYTEST_CURRENT_TEST")
            and _same_path(path, Path.home() / ".hermes" / "auth.json")):
        raise RuntimeError(
            f"Refusing to touch real user auth store during test run: {path}. "
            "Set HERMES_HOME to a tmp_path in your test fixture, or run "
            "via scripts/run_tests.sh for hermetic CI-parity env.")
    return path


def _global_auth_file_path() -> Optional[Path]:
    """Global-root auth.json in profile mode; None at the root itself or with ``auth.inherit_default_logins: false``.

    Read-only fallback path, so no pytest seat belt here (it lives on ``_auth_file_path()``)."""
    root = root_auth_file_path()
    return root if root is not None and inherits_default_logins() else None


def _load_global_auth_store() -> dict[str, Any]:
    """Load the global-root auth store (read-only fallback, mtime-memoised); ``{}`` when absent or
    unreadable — a malformed global store must never break profile reads."""
    global _global_auth_store_cache
    global_path = _global_auth_file_path()
    if global_path is None or not global_path.exists():
        _global_auth_store_cache = None
        return {}
    try:
        cache_key: Optional[tuple[str, tuple[Any, ...]]] = (
            str(global_path.resolve(strict=False)), file_cache_version(global_path))
    except Exception:
        cache_key = None
    cached = _global_auth_store_cache
    if cache_key is not None and cached is not None and cached[:2] == cache_key:
        return cached[2]
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("HOME"):
        real_root = Path(os.environ["HOME"]) / ".hermes" / "auth.json"
        try:
            if os.path.normcase(os.path.abspath(global_path)) == os.path.normcase(os.path.abspath(real_root)):
                _global_auth_store_cache = None
                return {}
        except Exception:
            pass
    try:
        store = _load_auth_store(global_path)
    except Exception:
        _global_auth_store_cache = None
        return {}
    if cache_key is not None:
        _global_auth_store_cache = (*cache_key, store)
    return store


_auth_target_lock_holders: dict[str, threading.local] = {}
_auth_target_lock_holders_guard = threading.Lock()


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.resolve(strict=False) == right.resolve(strict=False)
    except Exception:
        return left == right


def _is_same_auth_store(left: Path, right: Path) -> bool:
    """True when two auth paths name ONE store rather than two copies.
    ``_same_path`` resolves symlinks and ``..``; ``samefile`` adds hardlinks and bind-mounts
    (same inode under two resolved names). Used by the forked-grant heal: a shared store has
    no "other side" to consolidate.

    See #101356.
    """
    if _same_path(left, right):
        return True
    try:
        return left.samefile(right)
    except OSError:
        return False


def _auth_lock_holder_for(target_path: Path) -> threading.local:
    """Return a reentrancy tracker keyed to one canonical auth-store path."""
    with _auth_target_lock_holders_guard:
        return _auth_target_lock_holders.setdefault(_resolved_key(target_path), threading.local())


def _kernel_lock(lock_file: Any, acquire: bool) -> None:
    """Non-blocking exclusive flock (fcntl) or 1-byte msvcrt lock at offset 0; ``acquire=False`` releases."""
    if fcntl:
        fcntl.flock(lock_file.fileno(), (fcntl.LOCK_EX | fcntl.LOCK_NB) if acquire else fcntl.LOCK_UN)
    else:
        lock_file.seek(0)
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK if acquire else msvcrt.LK_UNLCK, 1)


# Errnos that mean the lock is held rather than broken. POSIX flock contention is a
# ``BlockingIOError`` (EAGAIN); msvcrt reports contention as EACCES — which a real ACL denial
# also uses, so EACCES stays retried rather than aborting every Windows lock. Anything else
# (ENOSYS, EOPNOTSUPP, EIO, ...) cannot clear by retrying and must propagate immediately.
_LOCK_CONTENTION_ERRNOS = frozenset(
    code for code in (errno.EACCES, errno.EAGAIN, getattr(errno, "EDEADLK", None)) if code is not None)


def _is_lock_contention(exc: OSError) -> bool:
    if isinstance(exc, BlockingIOError):
        return True
    return exc.errno in _LOCK_CONTENTION_ERRNOS


def _lock_holder_hint(lock_path: Path) -> str:
    """Live-holder hint from the pid a holder stamps into the lock file; empty when there is none.

    Holders stamp their pid on acquire and clear it on release, so a leftover pid from a dead
    process is filtered by a liveness probe — stay silent instead of blaming a ghost."""
    try:
        first_token = lock_path.read_text(encoding="utf-8-sig", errors="replace").split()[0]
        pid = int(first_token)
    except (OSError, ValueError, IndexError):
        return ""
    if pid <= 0 or pid == os.getpid():
        return ""
    if not pid_exists_stdlib(pid):
        return ""
    # No example holder: many stores use this lock; the caller's timeout_message names which one.
    return f"another hermes process (pid {pid}) probably still holds it"


def _stamp_lock_holder_pid(lock_file: Any) -> None:
    """Best-effort pid stamp so a timing-out waiter can name the holder (#124533)."""
    try:
        lock_file.truncate(0)
        lock_file.write(f"{os.getpid()}\n")  # "a+" writes land at the (now empty) end
        lock_file.flush()
    except OSError:
        pass


def _clear_stamped_lock_holder_pid(lock_file: Any) -> None:
    try:
        lock_file.truncate(0)
        if msvcrt:
            lock_file.write(" ")  # msvcrt.locking needs a non-empty file
        lock_file.flush()
    except OSError:
        pass


@contextmanager
def _file_lock(
    lock_path: Path, holder: threading.local, timeout_seconds: float, timeout_message: str):
    """Yield the locked file (or None), reentrant per-thread via ``holder.depth``.

    Falls back to a depth-only guard when neither ``fcntl`` nor ``msvcrt`` is available. Callers
    supply their own ``threading.local`` so independent locks (profile store vs global root vs the
    shared Nous store) track reentrancy separately."""
    if getattr(holder, "depth", 0) > 0:
        holder.depth += 1
        try:
            yield holder.lock_file
        finally:
            holder.depth -= 1
        return

    mkdir_under_hermes_home(lock_path.parent)  # a deleted/renamed profile home is never recreated
    with ExitStack() as stack:
        lock_file = None
        if fcntl is not None or msvcrt is not None:
            # msvcrt.locking needs a non-empty file with the pointer at 0. This convenience write can
            # race another holder's byte-range lock and raise PermissionError (reproduced with 20
            # concurrent processes on Windows); losing the race just means the file already has
            # content, so swallow it.
            if msvcrt and (not lock_path.exists() or lock_path.stat().st_size == 0):
                try:
                    lock_path.write_text(" ", encoding="utf-8")
                except (OSError, PermissionError):
                    pass
            lock_file = stack.enter_context(open_lock_file(lock_path, "r+" if msvcrt else "a+"))
            deadline = time.monotonic() + (0.0 if timeout_seconds <= 0 else max(1.0, timeout_seconds))
            while True:
                try:
                    _kernel_lock(lock_file, True)
                    break
                except (BlockingIOError, OSError, PermissionError) as exc:
                    if not _is_lock_contention(exc):
                        # Permanent failure (flock-unsupported filesystem, bad fd, ...): retrying
                        # to the deadline would burn the timeout blaming a holder that does not
                        # exist. Let the original error through instead.
                        raise
                    if time.monotonic() >= deadline:
                        hint = _lock_holder_hint(lock_path)
                        raise TimeoutError(f"{timeout_message}; {hint}" if hint else timeout_message)
                    time.sleep(0.05)

        holder.depth, holder.lock_file = 1, lock_file
        try:
            if lock_file is not None:
                _stamp_lock_holder_pid(lock_file)
            yield lock_file
        finally:
            holder.depth, holder.lock_file = 0, None
            if lock_file is not None:
                _clear_stamped_lock_holder_pid(lock_file)
                try:
                    _kernel_lock(lock_file, False)
                except OSError:
                    pass


@contextmanager
def _auth_store_lock(
    timeout_seconds: float = AUTH_LOCK_TIMEOUT_SECONDS, *, target_path: Optional[Path] = None):
    """Cross-process advisory lock for one auth.json read/write transaction.

    ``target_path`` is required for profile-to-global write-throughs: each path has its own
    reentrancy tracker and kernel lock. Lock ordering invariant: ``_auth_store_lock`` FIRST (outer),
    ``_nous_shared_store_lock`` SECOND (inner), else deadlock against a concurrent shared import."""
    auth_path = target_path if target_path is not None else _auth_file_path()
    lock_path = store_lock_path(auth_path)
    with login_setting_held(), _file_lock(
        lock_path, _auth_lock_holder_for(auth_path), timeout_seconds,
        f"Timed out waiting for auth store lock ({lock_path})"):
        yield


def _empty_auth_store() -> dict[str, Any]:
    return {"version": AUTH_STORE_VERSION, "providers": {}}


def _load_auth_store(auth_file: Optional[Path] = None, *, preserve_corrupt: bool = True) -> dict[str, Any]:
    auth_file = auth_file or _auth_file_path()
    if preserve_corrupt and not auth_file.exists():
        return _empty_auth_store()
    try:
        raw = json.loads(read_store_text(auth_file))  # rides out a Windows reader colliding with a save
    except OSError as exc:
        if not preserve_corrupt:
            if isinstance(exc, FileNotFoundError):
                return _empty_auth_store()
            raise ValueError("Unreadable Hermes credential inventory") from None
        # Still unreadable (EMFILE, EACCES, EIO, stalled mount): contents are not bad, and this module
        # read-modify-writes everywhere, so an empty store here would erase every credential. Fail loudly.
        logger.warning(
            "auth: could not read %s, leaving the store on disk untouched "
            "rather than degrading to an empty one",
            auth_file, exc_info=True)
        raise
    except Exception as exc:
        if not preserve_corrupt:
            raise ValueError("Unreadable Hermes credential inventory") from None
        # Genuine corruption: unparseable JSON or non-UTF-8 bytes. Preserve a copy, but never
        # advertise a backup that was not written.
        corrupt_path = auth_file.with_suffix(".json.corrupt")
        try:
            shutil.copy2(auth_file, corrupt_path)
            preserved = True
        except Exception:
            preserved = False
            logger.debug("auth: could not preserve a copy of the corrupt store at %s", corrupt_path,
                         exc_info=True)
        logger.warning(
            "auth: failed to parse %s (%s), starting with empty store. %s %s",
            auth_file, exc,
            "Corrupt file preserved at" if preserved else "A copy could NOT be preserved at",
            corrupt_path)
        return _empty_auth_store()

    if isinstance(raw, dict) and (
        isinstance(raw.get("providers"), dict) or isinstance(raw.get("credential_pool"), dict)):
        raw.setdefault("providers", {})
        if isinstance(raw.get("providers"), dict):
            _migrate_stale_nous_portal_url(raw["providers"])
        return raw

    if isinstance(raw, dict) and isinstance(raw.get("systems"), dict):  # legacy "systems" format
        systems = raw["systems"]
        providers = {"nous": systems["nous_portal"]} if "nous_portal" in systems else {}
        return {**_empty_auth_store(), "providers": providers,
                "active_provider": "nous" if providers else None}
    return _empty_auth_store()


def _save_private_json(target: Path, data: Any, *, fsync_dir: bool = False, **dump_kwargs: Any) -> None:
    """0600 credential JSON under a 0700 parent (``secure_parent_dir`` refuses ``/``, top-level dirs
    and the install tree). ``atomic_json_write`` creates the temp file 0600 before any byte lands."""
    from hermes_constants import mkdir_under_hermes_home
    mkdir_under_hermes_home(target.parent)
    secure_parent_dir(target)
    atomic_json_write(target, data, mode=0o600, fsync_dir=fsync_dir, **dump_kwargs)


def _save_auth_store(auth_store: dict[str, Any], target_path: Optional[Path] = None) -> Path:
    """Atomically persist *auth_store* (0o600, parent tightened to 0o700) to the active store, or to
    an explicit *target_path* (e.g. the global-root write-through for rotating xAI OAuth grants)."""
    auth_file = target_path if target_path is not None else _auth_file_path()
    auth_store["version"] = AUTH_STORE_VERSION
    auth_store["updated_at"] = datetime.now(UTC).isoformat()
    _save_private_json(auth_file, auth_store, fsync_dir=True)
    if target_path is not None:
        # A write-through to the global root must not be masked by the mtime memo: on coarse-mtime
        # filesystems a read-after-write in the same tick would keep serving the pre-write store.
        global _global_auth_store_cache
        _global_auth_store_cache = None
    return auth_file


def _store_section(auth_store: dict[str, Any], key: str) -> dict[str, Any]:
    """Return ``auth_store[key]`` as a dict, replacing a missing/non-dict value in place."""
    section = auth_store.get(key)
    if not isinstance(section, dict):
        section = auth_store[key] = {}
    return section


def _provider_state_in(store: dict[str, Any], provider_id: str) -> Optional[dict[str, Any]]:
    """Shallow copy of ``store["providers"][provider_id]`` when it is a dict, else None."""
    providers = store.get("providers") if store else None
    state = providers.get(provider_id) if isinstance(providers, dict) else None
    return dict(state) if isinstance(state, dict) else None


def _load_provider_state_with_source(
    auth_store: dict[str, Any], provider_id: str,
) -> tuple[Optional[dict[str, Any]], Optional[Path]]:
    """Provider state plus the auth.json path it came from (profile first, then the global root).

    Refresh paths that rotate single-use OAuth refresh tokens must write the updated chain back to
    the same store they read."""
    state = _provider_state_in(auth_store, provider_id)
    if state is not None:
        return state, _auth_file_path()
    global_state = _provider_state_in(_load_global_auth_store(), provider_id)
    return (global_state, _global_auth_file_path()) if global_state is not None else (None, None)


def _load_provider_state(auth_store: dict[str, Any], provider_id: str) -> Optional[dict[str, Any]]:
    """Provider state; in profile mode falls back to the global-root ``auth.json`` per provider (same
    shadowing as ``read_credential_pool``), so profile workers see globally-authed providers."""
    return _load_provider_state_with_source(auth_store, provider_id)[0]


@contextmanager
def _provider_state_transaction(
        provider_id: str, timeout_seconds: float = AUTH_LOCK_TIMEOUT_SECONDS):
    """Lock the active auth store and any global fallback source, in that order.

    Re-reading the source after its lock is acquired prevents stale refreshes and whole-file lost
    updates without inverting the documented auth -> shared lock order. ``timeout_seconds`` applies
    to BOTH locks: a transaction that spans a network call must let waiters outlive that call."""
    with _auth_store_lock(timeout_seconds):
        auth_store = _load_auth_store()
        state, source_path = _load_provider_state_with_source(auth_store, provider_id)
        if source_path is None or _same_path(source_path, _auth_file_path()):
            yield auth_store, state, source_path
            return
        with _auth_store_lock(timeout_seconds, target_path=source_path):
            yield auth_store, _provider_state_in(_load_auth_store(source_path), provider_id), source_path


def _store_provider_state(auth_store: dict[str, Any], provider_id: str, state: dict[str, Any], *, set_active: bool = True) -> None:
    note_store_write(auth_store, provider_id, state)
    _store_section(auth_store, "providers")[provider_id] = state
    if set_active:
        auth_store["active_provider"] = provider_id


def _save_provider_state(auth_store: dict[str, Any], provider_id: str, state: dict[str, Any]) -> None:
    """Write *state* under ``providers`` and make *provider_id* the active provider."""
    _store_provider_state(auth_store, provider_id, state, set_active=True)


def _save_active_provider_state(provider_id: str, state: dict[str, Any]) -> Path:
    """Lock, load, write *state* as the active provider, save. Returns the auth store path."""
    with _auth_store_lock():
        auth_store = _load_auth_store()
        _save_provider_state(auth_store, provider_id, state)
        return _save_auth_store(auth_store)


def _persist_provider_state_to_store(
    provider_id: str, state: dict[str, Any], target_path: Path, *, set_active: bool = False,
) -> Path:
    """Merge one provider into a specific auth store under that store's lock."""
    with _auth_store_lock(target_path=target_path):
        auth_store = _load_auth_store(target_path)
        _store_provider_state(auth_store, provider_id, dict(state), set_active=set_active)
        return _save_auth_store(auth_store, target_path=target_path)


def _save_provider_state_to_source(
    auth_store: dict[str, Any], provider_id: str, state: dict[str, Any], source_path: Optional[Path],
) -> None:
    """Persist provider state back to the auth store it was read from.

    A token refresh rewrites credentials, not the user's choice of provider: ``active_provider`` is
    left as it is (a Nous free-tier identity refreshed for a connector call must not become the
    inference provider of an install that has its own key)."""
    if source_path is None or _same_path(source_path, _auth_file_path()):
        _store_provider_state(auth_store, provider_id, state, set_active=False)
        _save_auth_store(auth_store)
    else:
        _persist_provider_state_to_store(provider_id, state, source_path, set_active=False)


def mark_provider_active_if_unset(provider_id: str) -> None:
    """Set ``active_provider`` only when none is set yet: the first ``hermes auth add`` credential must
    make its provider active (else setup reports "No inference provider configured"); later adds
    leave the user's choice untouched."""
    with _auth_store_lock():
        auth_store = _load_auth_store()
        if not (auth_store.get("active_provider") or "").strip():
            auth_store["active_provider"] = provider_id
            _save_auth_store(auth_store)


def is_known_auth_provider(provider_id: str) -> bool:
    normalized = (provider_id or "").strip().lower()
    return _registry_lookup(normalized) is not None


def get_auth_provider_display_name(provider_id: str) -> str:
    normalized = (provider_id or "").strip().lower()
    if normalized in PROVIDER_REGISTRY:
        return PROVIDER_REGISTRY[normalized].name
    return provider_id


def is_runtime_provider_routable(provider_id: str) -> bool:
    """Whether runtime resolution recognizes a provider identity (a capability check, not a credential
    check): ``resolve_provider`` normalization plus the special runtime identities outside the registry."""
    normalized = (provider_id or "").strip().lower()
    if not normalized:
        return False
    if normalized in {"auto", "openrouter", "custom", "moa"} or normalized.startswith("custom:"):
        return True
    try:
        resolve_provider(normalized)
    except AuthError:
        return False
    return True


def _strict_pool_section(store: dict[str, Any], role: str) -> dict[str, list]:
    """The store's ``credential_pool`` section, rejecting malformed shapes.

    A missing section is empty (a providers-only store is well-formed); a
    present-but-misshapen section or a non-list route value raises — the
    inventory must never silently certify a store it could not fully read.
    """
    pool = store.get("credential_pool", {})
    if not isinstance(pool, dict):
        raise ValueError(f"Malformed Hermes credential inventory ({role} store)") from None
    for entries in pool.values():
        if not isinstance(entries, list):
            raise ValueError(f"Malformed Hermes credential inventory ({role} store)") from None
    return pool


def _strict_providers_section(store: dict[str, Any], role: str) -> dict[str, dict]:
    """The store's ``providers`` section, rejecting malformed shapes."""
    providers = store.get("providers", {})
    if not isinstance(providers, dict):
        raise ValueError(f"Malformed Hermes credential inventory ({role} store)") from None
    for state in providers.values():
        if not isinstance(state, dict):
            raise ValueError(f"Malformed Hermes credential inventory ({role} store)") from None
    return providers


def _strict_global_auth_store() -> dict[str, Any]:
    """The global-root auth store for strict inventory, or ``{}`` when absent.

    Unlike :func:`_load_global_auth_store` (which degrades to ``{}`` so a bad
    fallback can never break profile reads), an unreadable or corrupt global
    store raises: routes the profile lacks would be unknown, and the inventory
    must not certify them absent. Never quarantines, migrates, or creates.
    """
    try:
        global_path = _global_auth_file_path()
    except Exception:
        raise ValueError("Unreadable Hermes credential inventory (global store)") from None
    if global_path is None:
        return {}
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("HOME"):
        # Same seat belt as _load_global_auth_store: under pytest, never touch
        # the real user's fallback store (tests that forgot to isolate HERMES_HOME).
        real_root = Path(os.environ["HOME"]) / ".hermes" / "auth.json"
        try:
            if os.path.normcase(os.path.abspath(global_path)) == os.path.normcase(
                    os.path.abspath(real_root)):
                return {}
        except Exception:
            pass
    try:
        global_path.stat()
    except FileNotFoundError:
        return {}
    except OSError:
        raise ValueError("Unreadable Hermes credential inventory (global store)") from None
    return _load_auth_store(global_path, preserve_corrupt=False)


def configured_credential_slot_counts() -> dict[str, int]:
    """Return route IDs and counts of persisted credential slots.

    Effective inventory with Hermes's documented profile-wins shadowing: the
    active profile's pool first, then the read-only global-root fallback for
    routes the profile has zero entries for (``hermes auth add`` in the
    profile shadows global). Agent-CLI (``external_process``) logins never
    fall back — they belong to one profile — mirroring
    :func:`read_credential_pool`, for pool rows and singleton states alike.
    Routes with pool entries report row counts; routes with a persisted
    providers-section state but no pool entries count one slot —
    structurally, without validity assessment (a stored state occupies its
    slot the way a pool row does, live or dead). Empty pools and empty states
    are omitted; custom route IDs are included.

    Read-only and secret-free: no store is created, migrated, quarantined, or
    written; no entry values, labels, or secret material are read or returned.
    An unreadable, corrupt, or malformed relevant store raises ``ValueError``
    with a static message rather than certify an incomplete inventory.

    Absence is unknown, not zero: this covers persisted pool and
    providers-section slots only. It does not seed entries from environment
    variables or other sources, so callers must treat a missing route as
    "not evidenced", never as "unconfigured".
    """
    profile_store = _load_auth_store(preserve_corrupt=False)
    profile_pool = _strict_pool_section(profile_store, "profile")
    profile_providers = _strict_providers_section(profile_store, "profile")
    global_store = _strict_global_auth_store()
    global_pool = _strict_pool_section(global_store, "global")
    global_providers = _strict_providers_section(global_store, "global")

    merged = {slug: rows for slug, rows in profile_pool.items() if rows}
    for slug, rows in global_pool.items():
        if rows and slug not in merged and not pool_is_per_profile(slug):
            merged[slug] = rows
    counts = {slug: len(rows) for slug, rows in merged.items()}

    for slug, state in profile_providers.items():
        if slug not in counts and state:
            counts[slug] = 1
    for slug, state in global_providers.items():
        # Same carve-out as the pool merge: an agent CLI's logins belong to one
        # profile, so a global singleton state never evidences a per-profile
        # route (fail closed to unknown, never zero).
        if slug not in counts and state and not pool_is_per_profile(slug):
            counts[slug] = 1
    return counts


@overload
def read_credential_pool(provider_id: None = None) -> dict[str, Any]: ...
@overload
def read_credential_pool(provider_id: str) -> list[Any]: ...
def read_credential_pool(provider_id: Optional[str] = None) -> dict[str, Any] | list[Any]:
    """Return the persisted credential pool, or one provider slice (global auth.json fallback per provider when empty)."""
    pool = raw if isinstance(raw := _load_auth_store().get("credential_pool"), dict) else {}
    global_pool = graw if isinstance(graw := _load_global_auth_store().get("credential_pool"), dict) else {}
    if provider_id is None:
        merged = dict(pool)
        for gp_key, gp_entries in global_pool.items():
            existing = merged.get(gp_key)
            if not (isinstance(gp_entries, list) and gp_entries):
                continue
            if not (isinstance(existing, list) and existing) and not pool_is_per_profile(gp_key):  # profile wins
                merged[gp_key] = list(gp_entries)
        return merged

    provider_entries = pool.get(provider_id)
    if isinstance(provider_entries, list) and provider_entries:
        return list(provider_entries)
    global_entries = global_pool.get(provider_id) if not pool_is_per_profile(provider_id) else None  # agent-CLI logins
    return list(global_entries) if isinstance(global_entries, list) else []


_POOL_STATUS_FIELDS = (
    "last_status", "last_status_at", "last_error_code", "last_error_reason", "last_error_message",
    "last_error_reset_at", "status_cleared_at")
_POOL_TOKEN_GENERATION_FIELDS = (
    "access_token", "refresh_token", "expires_at", "expires_at_ms", "expires_in", "obtained_at",
    "last_refresh", "agent_key", "agent_key_expires_at", "agent_key_expires_in", "agent_key_id",
    "agent_key_obtained_at", "agent_key_reused",
    # Refresh-coupled metadata: a Nous refresh rewrites scope and the validated
    # inference route together with the new pair, so they travel with it.
    "scope", "inference_base_url",
)


def _credential_token_pair(row: Any) -> tuple[Any, Any]:
    if not isinstance(row, dict):
        return (None, None)
    return row.get("access_token"), row.get("refresh_token")


def _token_pairs_by_id(rows: Iterable[Any]) -> dict[str, tuple[Any, Any]]:
    """Token-generation base per row id, INCLUDING ``(None, None)`` for token-less rows.

    A blank base is a known generation ("no pair when we last looked"), so a peer that
    later lands a pair on that row is kept by ``_merge_pool_row_generation`` on every
    flush alike; dropping blank bases would make the first and later flushes disagree."""
    from agent.credential_pool_selection import TokenBases
    by_id = _entry_ids(rows)
    return TokenBases({row_id: _credential_token_pair(row) for row_id, row in by_id.items()}, {
        row_id: fp for row_id, row in by_id.items() if (fp := row.get("secret_fingerprint"))})


def _merge_pool_row_generation(
    entry: dict[str, Any],
    disk_entry: Optional[dict[str, Any]],
    provider_id: str,
    *,
    base_pair: Optional[tuple[Any, Any]] = None, base_fingerprint: Optional[str] = None,
    status_cleared: bool = False,
) -> dict[str, Any]:
    """Keep a newer on-disk token generation authoritative during stale writes.

    Only a terminal auth verdict (``last_status == dead``) is scoped to the token pair
    it was observed on; account-wide cooldowns (402 billing, 429 throttle) from the
    stale writer still apply to the rotated pair and go through the ordinary recency
    merge in ``_merge_disk_cooldown_state``."""
    from agent.credential_pool import STATUS_DEAD

    merge_disk = None if status_cleared else disk_entry
    disk_pair = _credential_token_pair(disk_entry)
    if disk_entry is None or base_pair is None or not any(disk_pair) or disk_pair == base_pair:
        return _merge_disk_cooldown_state(entry, merge_disk, provider_id, base_fingerprint=base_fingerprint)

    merged = dict(entry)

    def _take_from_disk(fields: Iterable[str]) -> None:
        # Absent-on-disk fields are popped, not set to None: a None would make the
        # UPDATE-only root merge see a changed row and force a spurious save.
        for name in fields:
            if name in disk_entry:
                merged[name] = disk_entry[name]
            else:
                merged.pop(name, None)

    _take_from_disk(_POOL_TOKEN_GENERATION_FIELDS)
    if not status_cleared and entry.get("last_status") == STATUS_DEAD:
        _take_from_disk((*_POOL_STATUS_FIELDS, "failure_reason"))
    return _merge_disk_cooldown_state(merged, merge_disk, provider_id, base_fingerprint=base_fingerprint)


def _merge_disk_cooldown_state(
    entry: dict[str, Any], disk_entry: Optional[dict[str, Any]], provider_id: str, *, base_fingerprint: Optional[str] = None,
) -> dict[str, Any]:
    """Keep a newer on-disk cooldown/quarantine over a stale in-memory one.

    ``write_credential_pool`` persists an in-memory snapshot that may predate another process
    marking the same credential exhausted/dead; without this merge the later rewrite resurrects a
    rate-limited key as healthy and both processes resume hammering it. The mirror image is a
    ``hermes auth reset`` that postdates the snapshot's cooldown (``status_cleared_at`` newer than
    its ``last_status_at``): the disk row wins there too, or a live session's next ordinary flush
    would write the reset cooldown straight back (#89415); one it never saw cleared its model cooldowns (#148937)."""
    if not isinstance(disk_entry, dict):
        return entry
    try:
        from agent.credential_pool import (
            PooledCredential, STATUS_DEAD, STATUS_EXHAUSTED, _exhausted_until, _parse_absolute_timestamp,
        )
        # Per model, the latest cooldown wins; a newer reset wins for the cooldowns (and kinds) it cleared, and a
        # re-authed entry cleared its status on purpose: no old cooldown is resurrected onto the fresh credential.
        from agent.credential_pool_model_cooldowns import merge_row_model_cooldowns
        from agent.credential_pool_selection import with_disk_status
        cleared_ts = _parse_absolute_timestamp(disk_entry.get("status_cleared_at")) or 0.0
        if cleared_ts > (_parse_absolute_timestamp(entry.get("status_cleared_at")) or 0.0):
            reset_fields = ("model_cooldowns", "model_cooldown_kinds", "status_cleared_at", "model_cooldown_provider_dated")
            entry = {**entry, **{f: disk_entry.get(f) for f in reset_fields}}
        merged, reauthed = merge_row_model_cooldowns(entry, disk_entry, base_fingerprint)

        mem_ts = _parse_absolute_timestamp(entry.get("last_status_at")) or 0.0
        if entry.get("last_status") in (STATUS_DEAD, STATUS_EXHAUSTED) and cleared_ts > mem_ts:
            return with_disk_status(merged, disk_entry)
        disk_status = disk_entry.get("last_status")
        if disk_status not in (STATUS_DEAD, STATUS_EXHAUSTED):
            return merged
        if reauthed:
            return entry
        disk_ts = _parse_absolute_timestamp(disk_entry.get("last_status_at")) or 0.0
        if disk_ts <= mem_ts:
            return merged
        if disk_status == STATUS_EXHAUSTED:
            until = _exhausted_until(PooledCredential.from_dict(provider_id, disk_entry))
            if until is None or until <= time.time():
                return merged
        return with_disk_status(merged, disk_entry)
    except Exception:  # pragma: no cover - best-effort merge
        return entry


def _entry_ids(entries: Iterable[Any]) -> dict[str, dict[str, Any]]:
    return {e.get("id"): e for e in entries if isinstance(e, dict) and e.get("id")}


def write_credential_pool(
    provider_id: str, entries: list[dict[str, Any]], *,
    removed_ids: Optional[Iterable[str]] = None,
    status_cleared_ids: Optional[Iterable[str]] = None,
    token_bases: Optional[dict[str, tuple[Any, Any]]] = None,
) -> list[dict[str, Any]]:
    """Persist one provider's credential pool under auth.json.

    Final disk-boundary sanitizer for borrowed credentials (callers may pass raw dicts). Entries on
    disk but missing from *entries* (added concurrently) are merged back unless in *removed_ids*,
    so a rotation/exhaustion rewrite never drops a concurrent credential. Entries in
    *status_cleared_ids* were cleared deliberately (``hermes auth reset``) and skip the
    recency merge, which would otherwise read their cleared ``last_status_at`` (None ->
    epoch 0) as a stale snapshot and copy a still-binding cooldown back."""
    removed = {rid for rid in (removed_ids or ()) if rid}
    bases = token_bases or {}
    with _auth_store_lock():
        auth_store = _load_auth_store()
        pool = _store_section(auth_store, "credential_pool")
        sanitized = [
            sanitize_borrowed_credential_payload(e, provider_id) if isinstance(e, dict) else e
            for e in entries]
        existing_list = pool.get(provider_id)
        existing_list = existing_list if isinstance(existing_list, list) else []
        existing_by_id = _entry_ids(existing_list)
        new_ids = set(_entry_ids(sanitized))
        status_cleared = {cid for cid in (status_cleared_ids or ()) if cid}
        merged: list[dict[str, Any]] = [
            _merge_pool_row_generation(
                e, existing_by_id.get(e.get("id")), provider_id,
                base_pair=bases.get(e.get("id")), base_fingerprint=getattr(bases, "fingerprints", {}).get(e.get("id")),
                status_cleared=e.get("id") in status_cleared,
            )
            if isinstance(e, dict) else e
            for e in sanitized]
        for disk_entry in existing_list:
            disk_id = disk_entry.get("id") if isinstance(disk_entry, dict) else None
            if disk_id and disk_id not in new_ids and disk_id not in removed:
                merged.append(sanitize_borrowed_credential_payload(disk_entry, provider_id))
        pool[provider_id] = merged
        _save_auth_store(auth_store)
        return merged


def _suppressed_source_list(suppressed: dict[str, Any], provider_id: str) -> Optional[list[str]]:
    """Canonical (list-form) suppressed sources for *provider_id*; a legacy mapping (keys = source
    names) is migrated to the list form in place."""
    raw_sources = suppressed.get(provider_id)
    if isinstance(raw_sources, list):
        return raw_sources
    if isinstance(raw_sources, dict):
        suppressed[provider_id] = [str(name) for name in raw_sources]
        return suppressed[provider_id]
    return None


def suppress_credential_source(provider_id: str, source: str) -> None:
    """Mark a credential source as suppressed so it won't be re-seeded."""
    with _auth_store_lock():
        auth_store = _load_auth_store()
        suppressed = _store_section(auth_store, "suppressed_sources")
        provider_list = _suppressed_source_list(suppressed, provider_id)
        if provider_list is None:
            provider_list = suppressed[provider_id] = []
        if source not in provider_list:
            provider_list.append(source)
        _save_auth_store(auth_store)


def is_source_suppressed(provider_id: str, source: str) -> bool:
    """Check if a credential source has been suppressed by the user."""
    try:
        return source in _load_auth_store().get("suppressed_sources", {}).get(provider_id, [])
    except Exception:
        return False


def suppressed_credential_sources(provider_id: str) -> frozenset[str]:
    """Every credential source the user suppressed for *provider_id* (unreadable store = none)."""
    try:
        section = _load_auth_store().get("suppressed_sources")
    except OSError:  # unreadable store (logged by the loader): nothing to honour, as before
        return frozenset()
    listed = section.get(provider_id) if isinstance(section, dict) else None
    return frozenset(map(str, listed)) if isinstance(listed, (list, dict)) else frozenset()


def unsuppress_credential_source(provider_id: str, source: str) -> bool:
    """Clear a suppression marker so the source will be re-seeded on the next load."""
    with _auth_store_lock():
        auth_store = _load_auth_store()
        suppressed = auth_store.get("suppressed_sources")
        if not isinstance(suppressed, dict):
            return False
        provider_list = _suppressed_source_list(suppressed, provider_id)
        if provider_list is None or source not in provider_list:
            return False
        provider_list.remove(source)
        if not provider_list:
            suppressed.pop(provider_id, None)
        if not suppressed:
            auth_store.pop("suppressed_sources", None)
        _save_auth_store(auth_store)
        return True


def get_provider_auth_state(provider_id: str) -> Optional[dict[str, Any]]:
    """Persisted auth state for a provider (profile first, global-root fallback), or None."""
    return _load_provider_state(_load_auth_store(), provider_id)


def nous_token_has_billing_scope() -> bool:
    """Return True if the currently-held Nous token carries ``billing:manage``.

    Reads the persisted ``scope`` string saved at login (``_save_provider_state``
    stores ``token_data.get("scope") or scope``). A space-delimited match. Used by
    the lazy step-up: if False, the first billing call will 403 ``insufficient_scope``
    anyway, but checking up front lets a surface skip a doomed round-trip.
    """
    try:
        state = get_provider_auth_state("nous") or {}
    except Exception:
        return False
    scope = state.get("scope")
    if not isinstance(scope, str):
        return False
    return NOUS_BILLING_MANAGE_SCOPE in scope.split()


def get_active_provider() -> Optional[str]:
    """Return the currently active provider ID from auth store."""
    return _load_auth_store().get("active_provider")


def _active_provider_is(normalized: str) -> bool:
    active = (_load_auth_store().get("active_provider") or "").strip().lower()
    return bool(active) and active == normalized


def _slot_selects(slot: Any, normalized: str) -> bool:
    return isinstance(slot, dict) and (slot.get("provider") or "").strip().lower() == normalized


def _config_selects_provider(normalized: str) -> bool:
    """config.yaml ``model.provider``, or a MoA advisor/aggregator slot naming the provider.

    MoA presets are explicit model selections too: ``provider: anthropic`` in a MoA slot opts into
    Anthropic credentials for that slot even when the main model is another provider; otherwise
    Claude Code OAuth entries get pruned by ``load_pool("anthropic")`` and MoA advisors fail with
    "no ANTHROPIC_API_KEY" while the picker says Anthropic is logged in."""
    from hermes_cli.config import load_config
    cfg = load_config()
    if _slot_selects(cfg.get("model"), normalized):
        return True
    # ``auxiliary.<task>.provider: <id>`` selects the provider for that task the same way a MoA
    # slot does — without this the seeder treats the credential as merely discovered (#114740).
    aux_cfg = cfg.get("auxiliary")
    if isinstance(aux_cfg, dict) and any(_slot_selects(s, normalized) for s in aux_cfg.values()):
        return True

    def _moa_block_matches(block: Any) -> bool:
        return isinstance(block, dict) and (
            any(_slot_selects(s, normalized) for s in block.get("reference_models") or [])
            or _slot_selects(block.get("aggregator"), normalized))

    moa_cfg = cfg.get("moa")
    if not isinstance(moa_cfg, dict):
        return False
    presets = moa_cfg.get("presets")
    presets = presets.values() if isinstance(presets, dict) else ()
    return _moa_block_matches(moa_cfg) or any(_moa_block_matches(p) for p in presets)


def _explicit_pool_entry_present(normalized: str) -> bool:
    """Pool rows from EXPLICIT Hermes flows (manual add / device-code / PKCE) or live env keys;
    ambient borrowed sources (gh_cli / claude_code / qwen-cli) are deliberately excluded."""
    return any(_pool_entry_is_explicit(entry) for entry in read_credential_pool(normalized))


# Set by Claude Code itself, not by the user explicitly configuring anthropic in Hermes.
_IMPLICIT_ENV_VARS = frozenset({"CLAUDE_CODE_OAUTH_TOKEN"})
_EXPLICIT_POOL_SOURCES = frozenset({"device_code", "loopback_pkce", "hermes_pkce", "manual"})
_VERTEX_PROVIDER_IDS = ("vertex", "google-vertex", "vertex-ai", "gcp-vertex", "vertexai")


def _env_secret(name: str) -> bool:
    """True when *name* resolves to a usable secret in the active profile scope.

    Must not read raw ``os.getenv``: under ``hermes serve`` / Desktop multiplex the
    process environ is the *launch* profile, so a DeepSeek key pasted into another
    profile's ``.env`` would be invisible to ``explicit_only`` Settings → Model
    until a Bot-chat Refresh ran against that profile's own backend.
    Same reader as the credential resolver (``get_env_value_prefer_dotenv``: the current
    HERMES_HOME ``.env`` first, then the scope-checked environ) so the gate and the key that
    actually authenticates never disagree — an empty ``DEEPSEEK_API_KEY=`` export in the parent
    shell must not hide a real key in ``.env`` (#77007).
    """
    from hermes_cli.config import get_env_value_prefer_dotenv
    return has_usable_secret(get_env_value_prefer_dotenv(name) or "")


def _explicit_env_credentials_present(normalized: str) -> bool:
    """True when the user has pasted an explicit credential env var for *normalized*.

    Falls back to the models.dev ``ProviderDef`` (same shape) for non-registry providers such as
    openrouter. AWS SDK providers are checked via explicit env vars only — NOT boto3's chain, so
    ambient EC2 IMDS / SSO profiles never auto-surface."""
    pconfig = PROVIDER_REGISTRY.get(normalized)
    if pconfig is None:
        from hermes_cli.providers import get_provider
        pconfig = get_provider(normalized)
        if not pconfig:
            return False
    if pconfig.auth_type == "api_key":
        return any(_env_secret(v) for v in pconfig.api_key_env_vars if v not in _IMPLICIT_ENV_VARS)
    if pconfig.auth_type == "aws_sdk":
        return _env_secret("AWS_BEARER_TOKEN_BEDROCK") or (
            _env_secret("AWS_ACCESS_KEY_ID") and _env_secret("AWS_SECRET_ACCESS_KEY"))
    return False


def _pool_entry_is_explicit(entry: Any) -> bool:
    """True for pool rows the user created via an explicit Hermes flow (or a still-live env key)."""
    if not isinstance(entry, dict):
        return False
    source = str(entry.get("source") or "").strip().lower()
    if source.startswith("env:"):
        # A stale env-seeded entry survives in auth.json after the user deletes the env var: only
        # count it when the referenced var still resolves to a usable secret NOW.
        # See #55790.
        env_var = entry.get("source", "").split(":", 1)[1].strip()
        return bool(env_var and _env_secret(env_var))
    return bool(source) and (source in _EXPLICIT_POOL_SOURCES or source.startswith("manual:"))


def _keyless_provider_has_explicit_config(normalized: str) -> bool:
    """Vertex / Bedrock count as explicit when Hermes-scoped routing config is present.

    Uses has_explicit_vertex_config(), NOT has_vertex_credentials(): the latter also counts an
    ambient GOOGLE_APPLICATION_CREDENTIALS path (commonly set for unrelated GCP work). Only
    Hermes-scoped signals (VERTEX_PROJECT_ID / vertex.project_id / VERTEX_CREDENTIALS_PATH) count
    here."""
    if normalized in _VERTEX_PROVIDER_IDS:
        from agent.vertex_adapter import has_explicit_vertex_config
        return bool(has_explicit_vertex_config())
    if normalized == "bedrock":
        from hermes_cli.config import load_config
        bedrock_cfg = load_config().get("bedrock")
        return isinstance(bedrock_cfg, dict) and bool(str(bedrock_cfg.get("region") or "").strip())
    return False


# Ordered explicit-configuration checks: ``(check, best_effort)``. Best-effort checks treat an
# exception as "no"; the env-var check is NOT best-effort — a failure there must surface rather
# than let a later, weaker signal decide.
_EXPLICIT_CONFIG_CHECKS: tuple[tuple[Callable[[str], bool], bool], ...] = (
    (_active_provider_is, True), (_config_selects_provider, True),
    (_explicit_env_credentials_present, False), (_explicit_pool_entry_present, True),
    (_keyless_provider_has_explicit_config, True))


def is_provider_explicitly_configured(provider_id: str) -> bool:
    """True only if the user explicitly configured this provider: auth.json ``active_provider``,
    config.yaml ``model.provider`` / MoA slots, a pasted provider env var, a pool entry from a
    Hermes-initiated flow, or Hermes-scoped routing config for keyless cloud-SDK providers. Ambient
    borrowed credentials (gh CLI, qwen-cli, ~/.claude/.credentials.json) never count."""
    normalized = (provider_id or "").strip().lower()
    for check, best_effort in _EXPLICIT_CONFIG_CHECKS:
        try:
            if check(normalized):
                return True
        except Exception as exc:
            if not best_effort:
                raise
            logger.debug("explicit-config check %s failed for %s: %s", check.__name__, provider_id, exc)
    return False


def clear_provider_auth(provider_id: Optional[str] = None) -> bool:
    """Clear auth state for a provider (the active one when *provider_id* is None). Used by
    ``hermes logout``. Returns True if something was cleared."""
    with _auth_store_lock():
        auth_store = _load_auth_store()
        target = provider_id or auth_store.get("active_provider")
        if not target:
            return False
        cleared = False
        for section in ("providers", "credential_pool"):
            entries = _store_section(auth_store, section)
            if target in entries:
                del entries[target]
                cleared = True
        if auth_store.get("active_provider") == target:
            auth_store["active_provider"] = None
            cleared = True
        if cleared:
            _save_auth_store(auth_store)
        return cleared


def deactivate_provider() -> None:
    """Clear active_provider without deleting credentials: used when the user switches to a non-OAuth
    provider (OpenRouter, custom) so auto-resolution doesn't keep picking the OAuth provider."""
    with _auth_store_lock():
        auth_store = _load_auth_store()
        auth_store["active_provider"] = None
        _save_auth_store(auth_store)


# ── Provider Resolution — picks which provider to use ───────────────────────────────────────────────


def _refuse_env_adoption_if_config_corrupt() -> None:
    """Refuse env-key/pool auto-adoption of openrouter while config.yaml is corrupt.

    A corrupt config loads as ``DEFAULT_CONFIG`` (no ``model.provider``), so the env sniff would
    silently adopt the PAID openrouter provider over whatever the broken config really names.
    Fires ONLY on the auto path and clears itself once the file parses again."""
    try:
        from hermes_cli.config_read_errors import get_active_config_parse_failure
        err = get_active_config_parse_failure()
        if not err:
            return
        path = get_config_path()
    except Exception as e:
        logger.debug("Could not probe config parse-failure state: %s", e)
        return
    raise AuthError(
        f"config.yaml at {path} is corrupt ({err}) — refusing to auto-select "
        f"an inference provider from environment keys. Fix the YAML (a backup "
        f"was saved next to it) or run hermes setup.",
        code="corrupt_config")


# Provider aliases accepted by resolve_provider(). Plugin-declared aliases
# (plugins/model-providers/<name>/) are layered on at call time; this hardcoded
# table remains authoritative for existing names.
_PROVIDER_ALIASES: dict[str, str] = {
    "glm": "zai", "z-ai": "zai", "z.ai": "zai", "zhipu": "zai",
    "google": "gemini", "google-gemini": "gemini", "google-ai-studio": "gemini",
    "x-ai": "xai", "x.ai": "xai", "grok": "xai",
    "xai-oauth": "xai-oauth", "x-ai-oauth": "xai-oauth",
    "grok-oauth": "xai-oauth", "xai-grok-oauth": "xai-oauth",
    "kimi": "kimi-coding", "kimi-for-coding": "kimi-coding", "moonshot": "kimi-coding",
    "kimi-cn": "kimi-coding-cn", "moonshot-cn": "kimi-coding-cn",
    "step": "stepfun", "stepfun-coding-plan": "stepfun",
    "arcee-ai": "arcee", "arceeai": "arcee",
    "gmi-cloud": "gmi", "gmicloud": "gmi",
    "actual-computer": "actual", "actualcomputer": "actual", "aci": "actual",
    "minimax-china": "minimax-cn", "minimax_cn": "minimax-cn",
    "minimax-portal": "minimax-oauth", "minimax-global": "minimax-oauth", "minimax_oauth": "minimax-oauth",
    "alibaba_coding": "alibaba-coding-plan", "alibaba-coding": "alibaba-coding-plan",
    "alibaba_coding_plan": "alibaba-coding-plan",
    "claude": "anthropic", "claude-code": "anthropic",
    "aigateway": "ai-gateway", "vercel": "ai-gateway", "vercel-ai-gateway": "ai-gateway",
    "opencode": "opencode-zen", "zen": "opencode-zen",
    "qwen-portal": "qwen-oauth", "qwen-cli": "qwen-oauth", "qwen-oauth": "qwen-oauth",
    "hf": "huggingface", "hugging-face": "huggingface", "huggingface-hub": "huggingface",
    "mimo": "xiaomi", "xiaomi-mimo": "xiaomi",
    "tencent": "tencent-tokenhub", "tokenhub": "tencent-tokenhub",
    "tencent-cloud": "tencent-tokenhub", "tencentmaas": "tencent-tokenhub",
    "tokenplan": "tencent-tokenplan", "tencent-lkeap": "tencent-tokenplan",
    "aws": "bedrock", "aws-bedrock": "bedrock", "amazon-bedrock": "bedrock", "amazon": "bedrock",
    "go": "opencode-go", "opencode-go-sub": "opencode-go",
    "kilo": "kilocode", "kilo-code": "kilocode", "kilo-gateway": "kilocode",
    "lmstudio": "lmstudio", "lm-studio": "lmstudio", "lm_studio": "lmstudio",
    "chatgpt": "openai-codex", "chatgpt-codex": "openai-codex",
    # Local server aliases — route through the generic custom provider
    "local": "custom",
    "ollama": "custom", "ollama_cloud": "ollama-cloud",
    "vllm": "custom", "llamacpp": "custom",
    "llama.cpp": "custom", "llama-cpp": "custom"}


def _plugin_aliases() -> dict[str, str]:
    """``_PROVIDER_ALIASES`` extended with aliases declared in plugins/model-providers/<name>/."""
    aliases = dict(_PROVIDER_ALIASES)
    try:
        from providers import list_providers as _lp
        for _pp in _lp():
            for _alias in _pp.aliases:
                aliases.setdefault(_alias, _pp.name)
    except Exception:
        pass
    return aliases


def _scoped_key_env_reader() -> Callable[[str], str]:
    """Scope-aware key reader for provider auto-detection.

    Under multiplex a secondary profile's keys live only in its secret scope, not os.environ. Catch
    ONLY ImportError: any other auxiliary_client failure must propagate rather than silently
    falling back to os.getenv (a traceless fail-open)."""
    try:
        # Scope-aware key reads: under multiplex a secondary profile's API keys live only in its secret
        # scope, not os.environ — a bare getenv here would find nothing and auto-resolution would report "No
        # LLM provider configured" for every secondary profile (same class as #86905).
        from agent.auxiliary_client import _scoped_key_env
        return _scoped_key_env
    except ImportError:
        logger.warning(
            "agent.auxiliary_client unavailable (%s); provider auto-detection "
            "will read keys from the process environment only — under "
            "multiplex, secondary profiles may report 'No LLM provider'.",
            "import failed")
        return lambda name: os.getenv(name) or ""


def _openrouter_auto_detected(scoped_key_env: Callable[[str], str]) -> bool:
    """True when an OpenRouter credential exists via env key or the credential pool (a key added via
    `hermes auth add openrouter` has no env var; without the pool check it is invisible to
    auto-detection and requests go out with no Authorization header)."""
    if has_usable_secret(scoped_key_env("OPENROUTER_API_KEY")):
        return True
    # OPENAI_API_KEY counts only when it holds an OpenRouter-shaped key (legacy home); a real OpenAI
    # key falls through to the ``openai-api`` registry row instead of being shipped to OpenRouter.
    legacy_key = scoped_key_env("OPENAI_API_KEY")
    if has_usable_secret(legacy_key) and looks_like_openrouter_key(legacy_key):
        return True
    try:
        # Auto-detect an OpenRouter credential in the pool (#42130); skip DEAD-only pools (#134398).
        from agent.credential_pool import STATUS_DEAD, load_pool as _load_pool
        return any(getattr(e, "last_status", None) != STATUS_DEAD for e in _load_pool("openrouter").entries())
    except Exception as e:
        logger.debug("Could not check OpenRouter credential pool: %s", e)
        return False


def _logged_in_oauth_active_provider(*, skip_free_tier: bool = False, login_status: Optional[Callable] = None) -> Optional[str]:
    """auth.json ``active_provider`` when it is a registry provider that reports logged in."""
    try:
        _maybe = _load_auth_store().get("active_provider")
        if _maybe == "nous":
            from hermes_cli.anon_auth import free_inference_active, has_guest
            if has_guest() and (skip_free_tier or not free_inference_active()):
                return None  # this guest carries no inference here (or is being discounted): not a login
        if _maybe and _maybe in PROVIDER_REGISTRY and ((st := (login_status or get_auth_status)(_maybe)).get("logged_in") or st.get("needs_refresh")):
            return _maybe
    except Exception as e:
        logger.debug("Could not pre-read active auth provider: %s", e)
    return None


def _config_model_provider() -> tuple[Any, Optional[str]]:
    """``(model_cfg, provider)`` from config.yaml when ``model.provider`` names a registry provider
    or a custom OpenAI-compatible endpoint (``custom``, ``custom:<name>``, ``vllm``/``ollama``/...).
    A ``model.provider: openrouter`` pin and a bare ``providers:`` entry name are explicit intent too.

    The normal chat/gateway path resolves config.provider upstream in resolve_requested_provider();
    this is the safety net for the direct ``resolve_provider("auto")`` callers. A configured custom
    endpoint is explicit intent like any registry pin: without this rung the boot inventory
    (``free_tier_bootstrap``) read a llama.cpp/vLLM install as "nothing configured" and the
    dashboard's Ink chat parked every session on Setup Required while ``hermes chat`` worked
    (#108383)."""
    try:
        from hermes_cli.config import load_config
        model_cfg = (load_config() or {}).get("model")
        provider = model_cfg.get("provider") if isinstance(model_cfg, dict) else None
        provider = provider.strip().lower() if isinstance(provider, str) else ""
        provider = _plugin_aliases().get(provider, provider)
        if provider == "custom" or provider.startswith("custom:"):
            return model_cfg, "custom"
        # openrouter is absent from PROVIDER_REGISTRY on purpose, so it needs its own rung (#109397);
        # a non-openrouter base_url under it is a deliberate mirror (#10622), not a contradiction.
        if provider == "openrouter" or provider in PROVIDER_REGISTRY:
            return model_cfg, provider
        # Bare ``providers:`` name (the ``custom:<name>`` intent spelled without the prefix); reuse the
        # runtime's own lookup so disabled / endpoint-less entries stay excluded.
        if provider:
            from hermes_cli.runtime_provider_custom import has_named_custom_provider
            if has_named_custom_provider(provider):
                return model_cfg, "custom"
        # No provider pin but a base_url the bare-custom runtime rung would honour (a loopback
        # llama.cpp/vLLM/ollama server) — same explicit intent, spelled by URL.
        base_url = str(model_cfg.get("base_url") or "").strip() if isinstance(model_cfg, dict) else ""
        if base_url:
            from hermes_cli.runtime_provider import _config_base_url_trustworthy_for_bare_custom
            if _config_base_url_trustworthy_for_bare_custom(base_url, provider):
                return model_cfg, "custom"
        return model_cfg, None
    except Exception as e:
        logger.debug("Could not read config.yaml model.provider for auto-resolution: %s", e)
        return None, None


# API-key providers never auto-selected from env: LM Studio is a local server whose availability
# isn't implied by LM_API_KEY (may be offline; no-auth setup uses a placeholder), and a profile with
# ``ambient_credentials`` reads tokens commonly present for other purposes (repo/tool access) that
# must not hijack inference. Both need an explicit choice.
_NO_AUTO_DETECT_PROVIDERS = frozenset({"lmstudio"})


def _credential_profile(provider_id: str) -> Any:
    """The provider's registered profile (credential seams), or None."""
    from providers import get_provider_profile
    return get_provider_profile(provider_id)


def _env_key_auto_detected(
    scoped_key_env: Callable[[str], str], oauth_active: Optional[str]) -> Optional[str]:
    """First registry api_key provider (registry order) with a usable env key, warning when it
    preempts a logged-in OAuth provider so a stale key in ~/.hermes/.env never switches silently."""
    from providers import list_providers

    ambient = {p.name for p in list_providers() if p.ambient_credentials}  # never per-pid lookups: a miss walks the ladder
    for pid, pconfig in _canonical_registry_rows():
        if pconfig.auth_type != "api_key" or pid in _NO_AUTO_DETECT_PROVIDERS or pid in ambient:
            continue
        for env_var in pconfig.api_key_env_vars:
            if has_usable_secret(scoped_key_env(env_var)):
                if oauth_active and oauth_active != pid:
                    logger.warning(
                        # An exported API key now wins over a logged-in OAuth provider (the #29285 fix).
                        # Surface that so a user who deliberately uses OAuth but has a stale key in
                        # ~/.hermes/.env isn't silently switched without knowing why.
                        "Provider resolved to %r via %s, preempting your "
                        "logged-in OAuth provider %r. If you meant to use the "
                        "OAuth login, unset %s or set `model.provider` "
                        "explicitly.",
                        pid, env_var, oauth_active, env_var)
                return pid
    return None


def resolve_provider(
    requested: Optional[str] = None,
    *,
    explicit_api_key: Optional[str] = None,
    explicit_base_url: Optional[str] = None,
    skip_free_tier: bool = False, login_status: Optional[Callable] = None) -> str:
    """Determine which inference provider to use.

    "auto" priority (explicit intent beats a stale OAuth login): 1. CLI api_key/base_url ->
    "openrouter"; 2. config.yaml ``model.provider``; 3. OPENROUTER_API_KEY (or an sk-or- key in
    OPENAI_API_KEY) -> "openrouter"; 4. OpenRouter pool; 5. provider env keys; 6. auth.json ``active_provider``;
    7. Nous free tier when a claimed guest exists on the desktop's local backend (never created here);
    8. AWS Bedrock chain; 9. AuthError(no_provider_configured).

    ``skip_free_tier`` hides rungs 6-for-a-free-tier-identity and 7: the boot bootstrap asks
    "what would carry inference if the free tier did not exist?" to decide whether a fresh identity
    may become ``active_provider``. ``login_status`` replaces ``get_auth_status``, which may renew a login.

    1. 3. 4. 5. Provider-specific API keys (GLM, Kimi, MiniMax, ...) -> that provider 7. 8. Error (no
    provider configured) See #29285.
    """
    normalized = (requested or "auto").strip().lower()
    normalized = _plugin_aliases().get(normalized, normalized)

    if normalized in ("openrouter", "custom") or _registry_lookup(normalized) is not None:
        return normalized
    if normalized != "auto":
        from hermes_cli.auth_error_copy import unknown_provider_hint
        hint = unknown_provider_hint(normalized)
        tail = (f"\n\n{hint}" if hint else " Check 'hermes model' for available providers, "
                "or run 'hermes doctor' to diagnose config issues.")
        raise AuthError(f"Unknown provider '{normalized}'." + tail, code="invalid_provider")

    if explicit_api_key or explicit_base_url:  # one-off CLI creds always mean openrouter/custom
        return "openrouter"

    _model_cfg, cfg_provider = _config_model_provider()
    if cfg_provider:
        return cfg_provider

    _scoped_key_env = _scoped_key_env_reader()
    if _openrouter_auto_detected(_scoped_key_env):
        _refuse_env_adoption_if_config_corrupt()
        return "openrouter"

    # Determined up front so the env-key tier can warn when an exported key preempts it; the actual
    # OAuth fallback still happens after the env-key tier.
    _oauth_active = _logged_in_oauth_active_provider(skip_free_tier=skip_free_tier, login_status=login_status)
    env_pid = _env_key_auto_detected(_scoped_key_env, _oauth_active)
    if env_pid:
        return env_pid

    # Logged-in OAuth provider is a LAST-RESORT fallback (it used to sit above the env/config
    # checks, so a stale login silently overrode explicit intent).
    # Logged-in OAuth provider (auth.json `active_provider`) — a LAST-RESORT fallback, chosen only when the
    # user expressed no other preference above. Demoted here so explicit intent always wins. See #29285.
    if _oauth_active:
        if isinstance(_model_cfg, dict) and _model_cfg and not _model_cfg.get("provider"):
            logger.warning(
                "Provider resolved to logged-in OAuth provider %r because "
                "config.yaml `model` has no `provider` key. If you meant a "
                "different provider, set `model.provider` explicitly.",
                _oauth_active)
        return _oauth_active

    # Nous free tier, when this guest claimed the welcome trial and this is the desktop's local
    # backend (``anon_auth.free_inference_active``). This rung sits ABOVE the Bedrock
    # chain on purpose: every rung above this line is explicit user intent (CLI creds, config, env
    # keys, a sign-in); the boto chain below is implicit host state, and a leftover ~/.aws profile
    # used to win the first turn of a fresh install (NS-829). The rung never CREATES the identity:
    # only the desktop's trial claim does (welcome_trial), so provider resolution stays free of network.
    if not skip_free_tier:
        try:
            from hermes_cli.anon_auth import free_inference_active
            if free_inference_active():
                return "nous"
        except Exception as exc:
            logger.debug("free tier check during provider resolution skipped: %s", exc)
    # AWS Bedrock via the boto3 credential chain (IAM roles, SSO, env vars): implicit host state,
    # below explicit keys and below the free tier.
    try:
        from agent.bedrock_adapter import has_aws_credentials
        from hermes_cli.anon_auth import on_local_desktop_backend  # a laptop: no EC2 metadata lookup
        if has_aws_credentials(instance_metadata=not on_local_desktop_backend()):
            return "bedrock"
    except ImportError:
        pass  # boto3 not installed
    raise AuthError(no_provider_message_for_profile() or (
        "Hermes is not connected to any AI provider yet. Run `hermes model` to pick one, type `/login` in chat, "
        f"or add a key with `hermes auth add <provider>`. (Advanced: put an API key such as OPENROUTER_API_KEY in "
        f"{display_hermes_home()}/.env.)"),
        code="no_provider_configured")


# ── Timestamp / TTL helpers ─────────────────────────────────────────────────────────────────────────

def _utc_now_z() -> str:
    """Current UTC time as an ISO-8601 string with a ``Z`` suffix (last_refresh format)."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _parse_iso_timestamp(value: Any) -> Optional[float]:
    text = value.strip() if isinstance(value, str) else ""
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except Exception:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def _is_expiring(expires_at_iso: Any, skew_seconds: int) -> bool:
    expires_epoch = _parse_iso_timestamp(expires_at_iso)
    return expires_epoch is None or expires_epoch <= (time.time() + skew_seconds)


def _tls_state_from_verify(verify: Any) -> dict[str, Any]:
    """Persistable ``tls`` block derived from an httpx ``verify`` value."""
    return {"insecure": verify is False, "ca_bundle": verify if isinstance(verify, str) else None}


def _last_auth_error_marker(
    provider: str, error: AuthError, *, reason: str, default_code: Optional[str] = None,
) -> dict[str, Any]:
    """The ``last_auth_error`` record persisted when dead OAuth material is quarantined."""
    return {
        "provider": provider, "message": str(error), "reason": reason, "relogin_required": True,
        "code": error.code if default_code is None else (error.code or default_code),
        "at": datetime.now(UTC).isoformat()}


_FLAT_OAUTH_TOKEN_KEYS = ("access_token", "refresh_token", "expires_at", "expires_in", "obtained_at")


def _quarantine_flat_oauth_state(state: dict[str, Any], provider: str, exc: AuthError) -> None:
    """Strip dead tokens from a flat OAuth state after a terminal runtime refresh failure so
    subsequent calls fail fast without a network retry (mirrors the Nous / xAI / Codex pattern)."""
    for _k in _FLAT_OAUTH_TOKEN_KEYS:
        state.pop(_k, None)
    state["last_auth_error"] = _last_auth_error_marker(
        provider, exc, reason="runtime_refresh_failure", default_code="refresh_failed")


def _coerce_ttl_seconds(expires_in: Any) -> int:
    try:
        return max(0, int(expires_in))
    except Exception:
        return 0


def _optional_base_url(value: Any) -> Optional[str]:
    cleaned = value.strip().rstrip("/") if isinstance(value, str) else ""
    return cleaned or None


# Valid Nous Portal hosts; a stored portal_base_url outside this set is a misconfiguration and falls
# back to the default. localhost / 127.0.0.1 are for local development and testing.
_NOUS_PORTAL_ALLOWED_HOSTS: frozenset[str] = frozenset({
    "portal.nousresearch.com", "localhost", "127.0.0.1"})

# Collapse managed-tool startup checks into one locked resolution per profile. Requests bound
# to a Portal origin must instead check the current sign-in, even inside the startup burst.
_RESOLVE_TOKEN_CACHE_LOCK = threading.Lock()
_RESOLVE_TOKEN_CACHE: dict[str, tuple[float, str]] = {}
_RESOLVE_TOKEN_CACHE_TTL_S = 5.0


def resolve_nous_access_token(
    *, timeout_seconds: float = 15.0, insecure: Optional[bool] = None, ca_bundle: Optional[str] = None,
    expected_portal_origin: tuple[str, str, int | None] | None = None,
    refresh_skew_seconds: int = ACCESS_TOKEN_REFRESH_SKEW_SECONDS, stale_access_token: Optional[str] = None) -> str:
    """Refresh-aware Nous Portal token for managed tool gateways, connectors and account reads, never
    the free model: a guest gets a live held token, else a connectors-only mint NAS never challenges
    (a NAS from before hermes-portal#1516 does; worked here). Never ``stale_access_token`` or a dead JWT."""
    from hermes_cli.anon_challenge import run_with_challenge
    return run_with_challenge(lambda: _resolve_nous_access_token(
        timeout_seconds=timeout_seconds, insecure=insecure, ca_bundle=ca_bundle, stale_access_token=stale_access_token,
        refresh_skew_seconds=refresh_skew_seconds, expected_portal_origin=expected_portal_origin))


def _resolve_nous_access_token(
    *, timeout_seconds: float, insecure: Optional[bool], ca_bundle: Optional[str], stale_access_token: Optional[str],
    refresh_skew_seconds: int, expected_portal_origin: tuple[str, str, int | None] | None) -> str:
    memoable = expected_portal_origin is None and not insecure and ca_bundle is None
    cache_key = hermes_home_key()
    spent = lambda token: token == stale_access_token or jwt_expiring(token, refresh_skew_seconds)
    with _RESOLVE_TOKEN_CACHE_LOCK:
        cached = _RESOLVE_TOKEN_CACHE.get(cache_key) if memoable else None
    if cached is not None and (time.monotonic() - cached[0]) < _RESOLVE_TOKEN_CACHE_TTL_S and not spent(cached[1]):
        return cached[1]

    def _memo(token: str) -> str:
        if memoable:
            with _RESOLVE_TOKEN_CACHE_LOCK:
                _RESOLVE_TOKEN_CACHE[cache_key] = (time.monotonic(), token)
        return token

    with _provider_state_transaction("nous") as (auth_store, state, state_source_path):
        if not state:
            raise _nous_err("Hermes is not logged into Nous Portal.", "nous_auth_missing", relogin=True)
        persist = lambda: _save_provider_state_to_source(auth_store, "nous", state, state_source_path)

        lock_timeout = max(timeout_seconds + 5.0, AUTH_LOCK_TIMEOUT_SECONDS)
        with _nous_shared_store_lock(timeout_seconds=lock_timeout):
            from hermes_cli.anon_auth import held_connectors_token, is_guest_state, refresh_guest_state
            guest = is_guest_state(state)
            merged_shared = not guest and _merge_shared_nous_oauth_state(state)
            portal_base_url = _nous_portal_base_url(state)
            if expected_portal_origin is not None:
                from hermes_cli.urllib_security import url_origin
                # Check the actual issuer after shared-store adoption, before any refresh or mint.
                stored = _optional_base_url(state.get("portal_base_url")) or portal_base_url
                if not url_origin(stored) == url_origin(portal_base_url) == expected_portal_origin:
                    raise _nous_err("Nous Portal sign-in changed.", "nous_portal_mismatch", relogin=True)
            verify = _resolve_verify(insecure=insecure, ca_bundle=ca_bundle, auth_state=state)
            if guest:
                # A live held token serves (an inference one is a superset); else mint connectors-only.
                if access_token := held_connectors_token(state, skew_seconds=refresh_skew_seconds, dead=spent):
                    return _memo(access_token)
                with _nous_http_client(timeout_seconds or 15.0, verify) as client:
                    minted = refresh_guest_state(state, client, purpose="connectors", portal_base_url=portal_base_url)
                persist()
                _write_shared_nous_state(state, renewal=True)
                return _memo(minted)

            client_id = str(state.get("client_id") or DEFAULT_NOUS_CLIENT_ID)
            access_token = state.get("access_token")
            refresh_token = state.get("refresh_token")
            if not isinstance(access_token, str) or not access_token:
                raise _nous_err(
                    "No access token found for Nous Portal login.", "nous_auth_missing_access_token", relogin=True)

            if not _is_expiring(state.get("expires_at"), refresh_skew_seconds) and not spent(access_token):
                if merged_shared:
                    persist()
                return _memo(access_token)

            if not isinstance(refresh_token, str) or not refresh_token:
                raise _nous_err(
                    "Session expired and no refresh token is available.", "nous_auth_missing_refresh_token",
                    relogin=True)

            with _nous_http_client(timeout_seconds or 15.0, verify) as client:
                refreshed = _refresh_nous_or_quarantine(
                    client=client, auth_store=auth_store, state=state, portal_base_url=portal_base_url,
                    client_id=client_id, refresh_token=refresh_token,
                    reason="managed_access_token_refresh_failure", persist=persist)

            _apply_nous_refreshed_tokens(state, refreshed, refresh_token)
            state["portal_base_url"] = portal_base_url
            state["client_id"] = client_id
            state["tls"] = _tls_state_from_verify(verify)
            persist()
            _write_shared_nous_state(state, renewal=True)
            return _memo(state["access_token"])


# ── Status helpers ──────────────────────────────────────────────────────────────────────────────────

# Process-level memo for get_nous_auth_status(): it validates via a synchronous refresh POST
# (~350ms) and read-only UI surfaces call it many times per render (~31x per menu paint), burning
# single-use refresh tokens. Keyed on auth.json path + file_cache_version so profile switches don't share a memo
# and login/logout/add/remove invalidate naturally.
_NOUS_AUTH_STATUS_CACHE_TTL = 15.0  # seconds
_nous_auth_status_cache: Optional[tuple[float, str, Optional[tuple[Any, ...]], dict[str, Any]]] = None

# Memo for _load_global_auth_store(): (path, file_cache_version, store); same invalidation rule.
_global_auth_store_cache: Optional[tuple[str, tuple[Any, ...], dict[str, Any]]] = None


def _auth_file_cache_key() -> tuple[str, Optional[tuple[Any, ...]]]:
    auth_file = _auth_file_path()
    try:
        return _resolved_key(auth_file), file_cache_version(auth_file)
    except Exception:  # missing file included: key without an mtime
        return _resolved_key(auth_file), None


def invalidate_nous_auth_status_cache() -> None:
    """Clear the get_nous_auth_status() memo (for code paths that mutate Nous auth state without
    touching auth.json, e.g. tests; login/logout invalidate via the mtime check automatically)."""
    global _nous_auth_status_cache
    _nous_auth_status_cache = None


def get_nous_auth_status() -> dict[str, Any]:
    """Status snapshot for Nous auth, memoised ~15s keyed on the auth.json mtime.

    Prefers the auth-store provider state (the live source of truth for refresh) and validates it by
    resolving runtime credentials so revoked refresh sessions do not show up as a healthy login."""
    global _nous_auth_status_cache
    now = time.monotonic()
    auth_file_key, mtime = _auth_file_cache_key()
    cached = _nous_auth_status_cache
    if (cached is not None and cached[1:3] == (auth_file_key, mtime)
            and (now - cached[0]) < _NOUS_AUTH_STATUS_CACHE_TTL):
        return dict(cached[3])
    status = _compute_nous_auth_status()
    _nous_auth_status_cache = (now, auth_file_key, mtime, dict(status))
    return status


@dataclass(frozen=True)
class OAuthProviderFlow:
    """Per-provider OAuth plumbing, keyed by provider id in ``OAUTH_PROVIDER_FLOWS``.

    Callables are named (strings) and looked up in this module at call time so
    ``monkeypatch.setattr("hermes_cli.auth.resolve_codex_runtime_credentials", ...)`` applies."""
    provider_id: str
    resolve_fn: str
    status_fn: str
    terminal_refresh_codes: frozenset[str] = frozenset()  # retrying the same refresh token cannot succeed
    # ``hermes logout`` with no active provider falls back to config.yaml ``model.provider`` only
    # for providers whose credentials live in auth.json.
    logout_from_config: bool = False

    def resolve(self, **kwargs: Any) -> dict[str, Any]:
        return globals()[self.resolve_fn](**kwargs)

    def status(self) -> dict[str, Any]:
        return globals()[self.status_fn]()

    def is_terminal_refresh_error(self, exc: Exception) -> bool:
        return (
            isinstance(exc, AuthError) and exc.provider == self.provider_id
            and exc.code in self.terminal_refresh_codes and bool(exc.relogin_required))


_OAUTH_GRANT_DEAD_CODES = frozenset({"invalid_grant", "invalid_token", "refresh_token_reused"})

# Nous state-shape failures raised BEFORE any refresh POST (no login, no token pair): retrying
# cannot succeed either, so the pool must not bench them as a transient outage (#113718).
_NOUS_AUTH_MISSING_CODES = frozenset({
    "nous_auth_missing", "nous_auth_missing_access_token", "nous_auth_missing_refresh_token"})

OAUTH_PROVIDER_FLOWS: dict[str, OAuthProviderFlow] = {
    "nous": OAuthProviderFlow(
        "nous", "resolve_nous_runtime_credentials", "get_nous_auth_status",
        terminal_refresh_codes=_OAUTH_GRANT_DEAD_CODES | _NOUS_AUTH_MISSING_CODES, logout_from_config=True),
    "openai-codex": OAuthProviderFlow(
        "openai-codex", "resolve_codex_runtime_credentials", "get_codex_auth_status",
        terminal_refresh_codes=_OAUTH_GRANT_DEAD_CODES | {"codex_refresh_failed", "codex_auth_missing_refresh_token"},
        logout_from_config=True),
    "xai-oauth": OAuthProviderFlow(
        "xai-oauth", "resolve_xai_oauth_runtime_credentials", "get_xai_oauth_auth_status",
        terminal_refresh_codes=frozenset({"xai_refresh_failed", "xai_auth_missing_refresh_token"}),
        logout_from_config=True),
    "qwen-oauth": OAuthProviderFlow(
        "qwen-oauth", "resolve_qwen_runtime_credentials", "get_qwen_auth_status"),
    "minimax-oauth": OAuthProviderFlow(
        "minimax-oauth", "resolve_minimax_oauth_runtime_credentials", "get_minimax_oauth_auth_status"),
}


def _is_terminal_refresh_error(exc: Exception, provider: str) -> bool:
    """True when retrying the same *provider* refresh token cannot succeed."""
    return OAUTH_PROVIDER_FLOWS[provider].is_terminal_refresh_error(exc)


_is_terminal_nous_refresh_error = partial(_is_terminal_refresh_error, provider="nous")
_is_terminal_xai_oauth_refresh_error = partial(_is_terminal_refresh_error, provider="xai-oauth")
_is_terminal_codex_oauth_refresh_error = partial(
    _is_terminal_refresh_error, provider="openai-codex")


def _codex_pool_rate_limited_status() -> Optional[dict[str, Any]]:
    rate_limit = _codex_pool_rate_limit_status()
    if not rate_limit:
        return None
    return {
        "logged_in": True, "auth_store": str(_auth_file_path()),
        "last_refresh": rate_limit.get("last_refresh"), "auth_mode": "chatgpt",
        "source": f"pool:{rate_limit.get('label') or 'unknown'}", "rate_limited": True,
        "error_code": CODEX_RATE_LIMITED_CODE,
        "error": (rate_limit.get("message")
                  or "Codex provider quota exhausted; retry after the usage limit resets."),
        "reset_at": rate_limit.get("reset_at")}


def get_codex_auth_status() -> dict[str, Any]:
    """Status snapshot for Codex auth (pool first, then legacy provider state).

    Read-only by contract: status/doctor must never adopt, refresh or persist a credential (#68004)."""
    status = _pool_first_oauth_status(
        "openai-codex", is_expiring=_codex_access_token_is_expiring, auth_mode="chatgpt",
        resolve=lambda: resolve_codex_runtime_credentials(read_only=True),
        on_pool_miss=_codex_pool_rate_limited_status)
    if str(status.get("source") or "").startswith("pool:"):
        # Pool rows keep the canonical URL; the chat route may send this key to model.base_url.
        from hermes_cli.auth_codex import _codex_pool_route_base_url
        status["base_url"] = _codex_pool_route_base_url(status.get("base_url"))
    return status


def get_xai_oauth_auth_status() -> dict[str, Any]:
    # auth_mode is display/telemetry only; device-code is the only xAI OAuth flow, so report it
    # unconditionally (auth.json may still carry a legacy ``oauth_pkce`` label).
    return _pool_first_oauth_status(
        "xai-oauth", is_expiring=_xai_access_token_is_expiring, auth_mode="oauth_device_code",
        resolve=lambda: resolve_xai_oauth_runtime_credentials(refresh_if_expiring=False))


def get_api_key_provider_status(provider_id: str, pconfig: Optional[ProviderConfig] = None) -> dict[str, Any]:
    """Status snapshot for API-key providers; ``pconfig`` serves one PROVIDER_REGISTRY omits."""
    pconfig = pconfig or _registry_lookup(provider_id)
    if not pconfig or pconfig.auth_type != "api_key":
        return {"configured": False}
    api_key, key_source = _resolve_api_key_provider_secret(provider_id, pconfig)
    env_url = provider_env_base_url(pconfig)
    if provider_id in {"kimi-coding", "kimi-coding-cn", "actual"}:
        from providers import bundled_profile
        profile = bundled_profile(provider_id)
        base_url = profile.runtime_base_url(api_key=api_key, default=pconfig.inference_base_url, env_url=env_url) if profile else None
        if base_url is None:
            base_url = env_url or pconfig.inference_base_url
    else:
        base_url = env_url or pconfig.inference_base_url
    actual_local_noauth = False
    if provider_id == "actual":
        actual_local_noauth = not api_key and is_actual_local_base_url(base_url)
    configured = bool(api_key) or actual_local_noauth
    return {  # logged_in mirrors configured for compat with the OAuth status shape
        "configured": configured, "provider": provider_id, "name": pconfig.name,
        "key_source": key_source or ("local-offline" if actual_local_noauth else ""),
        "base_url": base_url, "logged_in": configured}


def _external_process_auth_evidence(provider_id: str, resolved_command: Optional[str], base_url: str = "") -> tuple[bool, Optional[str]]:
    """Best-effort POSITIVE evidence ``(verified, source)`` that an external-process CLI is authed.

    False means "not verifiable from here", NOT "signed out". Subprocess-free (spawning the CLI from
    status endpoints/pickers re-creates a cold-start stall). Generic evidence
    for any external-process profile is its binary resolving: the subprocess owns real auth and Hermes
    has nothing else to inspect, so out-of-tree ACP rows pass credential-gated surfaces (Desktop
    ``explicit_only`` picker); a profile whose CLI exposes readable token stores answers
    ``external_auth_evidence()`` instead. An ``acp+tcp://`` endpoint is the same evidence (no local binary)."""
    evidence = _credential_profile(provider_id)
    evidence = evidence.external_auth_evidence() if evidence else None
    if evidence is not None:
        return evidence
    return (True, f"command: {resolved_command}") if resolved_command else (
        (True, f"endpoint: {base_url}") if base_url.startswith("acp+tcp://") else (False, None))


def _external_process_spec(
    pconfig: ProviderConfig) -> tuple[str, list[str], str, Optional[str], tuple[str, ...]]:
    """``(command, args, base_url, resolved_command, command_env_vars)`` for an ACP provider.

    Launch details come from the provider's own profile (``process_command`` and its env overrides),
    so out-of-tree providers describe their binary."""
    base_url = provider_env_base_url(pconfig) or pconfig.inference_base_url
    try:
        from providers import get_provider_profile as _get_provider_profile
        profile = _get_provider_profile(pconfig.id)
    except Exception:
        profile = None
    command_env_vars = tuple(getattr(profile, "process_command_env_vars", ()) or ())
    args_env_var = str(getattr(profile, "process_args_env_var", "") or "")
    from hermes_cli.auth_external_process import external_process_command_and_path
    command, resolved_command = external_process_command_and_path(profile)
    raw_args = os.getenv(args_env_var, "").strip() if args_env_var else ""
    args = shlex.split(raw_args) if raw_args else list(getattr(profile, "process_args", ()) or [])
    return command, args, base_url, resolved_command, command_env_vars


def get_external_process_provider_status(provider_id: str) -> dict[str, Any]:
    """Status snapshot for providers that run a local subprocess.

    ``configured``/``logged_in`` are structural (executable resolves or TCP endpoint set): the
    subprocess owns real auth. ``auth_verified``/``auth_source`` carry positive evidence only."""
    pconfig = _registry_lookup(provider_id)
    if not pconfig or pconfig.auth_type != "external_process":
        return {"configured": False}
    command, args, base_url, resolved_command, _ = _external_process_spec(pconfig)
    available = bool(resolved_command or base_url.startswith("acp+tcp://"))
    auth_verified, auth_source = _external_process_auth_evidence(provider_id, resolved_command, base_url)
    return {
        "configured": available, "provider": provider_id, "name": pconfig.name, "command": command,
        "args": args, "resolved_command": resolved_command, "base_url": base_url,
        "logged_in": available, "auth_verified": auth_verified, "auth_source": auth_source}


def _get_aws_sdk_auth_status(target: str) -> dict[str, Any]:
    """AWS SDK providers (Bedrock) — check via boto3 credential chain."""
    try:
        from agent.bedrock_adapter import has_aws_credentials
        return {"logged_in": has_aws_credentials(), "provider": target}
    except ImportError:
        return {"logged_in": False, "provider": target, "error": "boto3 not installed"}


def get_auth_status(provider_id: Optional[str] = None) -> dict[str, Any]:
    """Generic auth status dispatcher: bespoke builders (``OAUTH_PROVIDER_FLOWS`` plus Azure
    Foundry) first, then the registry ``auth_type`` so a whole provider class (e.g. every
    external-process ACP backend) gets a real status. Builders are looked up by NAME at call time so
    tests that patch ``hermes_cli.auth.get_*_auth_status`` still apply."""
    target = (provider_id or get_active_provider() or "").strip().lower()
    if not target:
        return {"logged_in": False}
    status_fn_name = _BESPOKE_STATUS_FUNCTIONS.get(target)
    if status_fn_name:
        return globals()[status_fn_name]()
    pconfig = _registry_lookup(target)
    if pconfig and pconfig.auth_type in _STATUS_BY_AUTH_TYPE:
        return globals()[_STATUS_BY_AUTH_TYPE[pconfig.auth_type]](target)
    return {"logged_in": False}


# Bespoke status builders (name -> looked up in this module at call time) win over the
# auth_type-keyed fallbacks below.
_BESPOKE_STATUS_FUNCTIONS: dict[str, str] = {
    **{pid: flow.status_fn for pid, flow in OAUTH_PROVIDER_FLOWS.items()},
    "azure-foundry": "_get_azure_foundry_auth_status", "openrouter": "get_openrouter_auth_status"}
_STATUS_BY_AUTH_TYPE: dict[str, str] = {
    "external_process": "get_external_process_provider_status",
    "api_key": "get_api_key_provider_status",
    "aws_sdk": "_get_aws_sdk_auth_status",
    # OAuth-shaped plugin providers (their login lives in the plugin's auth_handler, tokens in the pool).
    "oauth_device_code": "get_plugin_oauth_auth_status",
    "oauth_external": "get_plugin_oauth_auth_status"}


def _get_azure_foundry_auth_status() -> dict[str, Any]:
    """Structural auth status for Azure Foundry.

    ``entra_id``: ``azure-identity`` importable — never invokes the Entra credential chain (keeps
    CLI startup flat; ``hermes doctor`` runs the live probe). ``api_key`` (default): usable
    ``AZURE_FOUNDRY_API_KEY``."""
    info: dict[str, Any] = {"provider": "azure-foundry"}
    try:
        from hermes_cli.config import load_config, get_env_value_prefer_dotenv
        cfg = load_config()
    except Exception:
        cfg = {}
    model_cfg = cfg.get("model") if isinstance(cfg, dict) else None
    if not isinstance(model_cfg, dict):
        model_cfg = {}
    auth_mode = str(model_cfg.get("auth_mode") or "api_key").strip().lower() or "api_key"
    info["auth_mode"] = auth_mode
    info["base_url"] = str(model_cfg.get("base_url") or "").strip()

    if auth_mode == "entra_id":
        try:
            from agent.azure_identity_adapter import (
                EntraIdentityConfig, SCOPE_AI_AZURE_DEFAULT, has_azure_identity_installed)
            installed = has_azure_identity_installed()
            entra_cfg = model_cfg["entra"] if isinstance(model_cfg.get("entra"), dict) else {}
            identity_config = EntraIdentityConfig.from_dict(entra_cfg, default_scope=SCOPE_AI_AZURE_DEFAULT)
            info.update(
                azure_identity_installed=installed, scope=identity_config.scope, credential_probe="not_run",
                credential_verified=False, logged_in=bool(installed),
                hint=(
                    "azure-identity is installed; live credential validation "
                    "is skipped here. Run `hermes doctor` to verify token acquisition."
                ) if installed else (
                    "azure-identity not installed. From the Hermes environment, run: "
                    f"{install_hint('azure-identity')}. "
                    "Then restart Hermes."))
        except Exception as exc:
            info["logged_in"] = False
            info["error"] = f"azure-identity check failed: {exc}"
        return info

    try:
        api_key = get_env_value_prefer_dotenv("AZURE_FOUNDRY_API_KEY") or ""
    except Exception:
        api_key = os.getenv("AZURE_FOUNDRY_API_KEY", "")
    info["logged_in"] = has_usable_secret(api_key)
    return info


def resolve_api_key_provider_credentials(provider_id: str) -> dict[str, Any]:
    """Resolve API key and base URL for an API-key provider."""
    pconfig = _registry_lookup(provider_id)
    if not pconfig:
        return resolve_declared_api_key_provider(provider_id)
    if pconfig.auth_type != "api_key":
        raise AuthError(
            f"Provider '{provider_id}' is not an API-key provider.",
            provider=provider_id, code="invalid_provider")

    api_key, key_source = _resolve_api_key_provider_secret(provider_id, pconfig)
    # No-auth LM Studio: a placeholder so runtime / auxiliary_client see the local server as
    # configured. doctor still reports unconfigured because the status path uses the raw secret.
    if not api_key and provider_id == "lmstudio":
        api_key = LMSTUDIO_NOAUTH_PLACEHOLDER
        key_source = key_source or "default"

    env_url = provider_env_base_url(pconfig)
    base_url = resolve_provider_base_url(provider_id, api_key, pconfig.inference_base_url, env_url)
    # An API-key provider must never hand back an empty base URL (a set-but-empty
    # <PROVIDER>_BASE_URL env override otherwise wedges chat inference).
    if not _nonempty_str(base_url):
        base_url = pconfig.inference_base_url

    if not api_key and provider_id == "actual" and is_actual_local_base_url(base_url):
        api_key = ACTUAL_LOCAL_NOAUTH_PLACEHOLDER
        key_source = key_source or "local-offline"
    return {
        "provider": provider_id, "api_key": api_key, "base_url": base_url.rstrip("/"),
        "source": key_source or "default"}


def resolve_external_process_provider_credentials(provider_id: str, *, login: Literal["peek", "select"] = "peek") -> dict[str, Any]:
    """Runtime details for subprocess providers; ``login``: see ``external_process_login`` (``select`` adds its pool)."""
    pconfig = _registry_lookup(provider_id)
    if not pconfig or pconfig.auth_type != "external_process":
        raise AuthError(
            f"Provider '{provider_id}' is not an external-process provider.",
            provider=provider_id, code="invalid_provider")

    command, args, base_url, resolved_command, _ = _external_process_spec(pconfig)
    if not resolved_command and not base_url.startswith("acp+tcp://"):
        from hermes_cli.auth_external_process import missing_command_message
        raise AuthError(missing_command_message(_credential_profile(provider_id), provider_id),
                        provider=provider_id, code="missing_external_process_cli")
    # api_key names the pooled login (`hermes auth add <provider>`), else it is a placeholder keyed on the provider id.
    from agent.credential_pool_plugin import external_process_login
    pooled = external_process_login(provider_id, mode=login)  # raises when every pooled login is out
    return {
        "provider": provider_id, "api_key": pooled.api_key.strip() if pooled else pconfig.id or provider_id,
        "base_url": base_url.rstrip("/"), "command": resolved_command or command, "args": args,
        "source": "pool" if pooled else "process",
        "credential_pool": pooled.pool if pooled and login == "select" else None}


# ── CLI Commands — login / logout ───────────────────────────────────────────────────────────────────

def _update_config_for_provider(
    provider_id: str, inference_base_url: str, default_model: Optional[str] = None,
    *, clear_default: bool = False) -> Path:
    """Update config.yaml and auth.json to reflect the active provider.

    *default_model*, when given, is written as ``model.default`` in the same step so the gateway
    (which re-reads config per message) can't pick up the new provider before model selection
    finishes and send an OpenRouter-style ``vendor/model`` name to a direct API. *clear_default*
    removes ``model.default`` in that same write, for a caller that has no model to offer and must
    not leave the previous provider's model paired with the new host."""
    config_path = get_config_path()
    config_path.parent.mkdir(parents=True, exist_ok=True)
    require_writable_config(config_path)  # before auth.json, which alone switches the provider
    with _auth_store_lock():  # so auto-resolution picks this provider
        auth_store = _load_auth_store()
        auth_store["active_provider"] = provider_id
        _save_auth_store(auth_store)

    # Another process may be saving a different setting: lock from this read to the write.
    with user_config_edit(config_path) as config:
        current_model = config.get("model")
        model_cfg = (dict(current_model) if isinstance(current_model, dict)
                     else {"default": current_model.strip()} if _nonempty_str(current_model) else {})
        model_cfg["provider"] = provider_id
        if inference_base_url and inference_base_url.strip():
            model_cfg["base_url"] = inference_base_url.rstrip("/")
        else:
            model_cfg.pop("base_url", None)  # clear stale base_url when switching providers

        # Built-in providers resolve credentials from env/auth state, not inline model.api_key left
        # over from a previous custom provider.
        from hermes_cli.config import clear_model_endpoint_credentials
        clear_model_endpoint_credentials(model_cfg)

        # An OpenRouter-formatted default like "anthropic/claude-opus-4.6" fails on direct-API
        # providers.
        if default_model:
            cur_default = model_cfg.get("default", "")
            if not cur_default or "/" in cur_default:
                model_cfg["default"] = default_model
        elif clear_default:
            model_cfg.pop("default", None)
        config["model"] = model_cfg
        atomic_config_replace(config_path, config)
    return config_path


def _get_config_provider() -> Optional[str]:
    """Return model.provider from config.yaml, normalized, if present."""
    try:
        config = read_raw_config()
    except Exception:
        return None
    model = config.get("model") if config else None
    provider = model.get("provider") if isinstance(model, dict) else None
    return (provider.strip().lower() or None) if isinstance(provider, str) else None


def _should_reset_config_provider_on_logout(provider_id: Optional[str]) -> bool:
    """True when logout should reset model.provider (a registry provider config.yaml selects)."""
    normalized = (provider_id or "").strip().lower()
    return normalized in PROVIDER_REGISTRY and _get_config_provider() == normalized


def _logout_default_provider_from_config() -> Optional[str]:
    """Fallback logout target when auth.json has no active provider but config.yaml still selects an
    OAuth provider (e.g. openai-codex) — otherwise logout said "No provider is currently logged in"
    and never reset model.provider."""
    provider = _get_config_provider()
    flow = OAUTH_PROVIDER_FLOWS.get(provider or "")
    return provider if flow and flow.logout_from_config else None


def _reset_config_provider() -> Path:
    """Reset config.yaml provider back to auto after logout."""
    config_path = get_config_path()
    if not config_exists(config_path):
        return config_path
    with user_config_edit(config_path) as config:
        if not config:
            return config_path
        model = config.get("model")
        if isinstance(model, dict):
            model["provider"] = "auto"
            if "base_url" in model:
                model["base_url"] = OPENROUTER_BASE_URL
        atomic_config_replace(config_path, config)
    return config_path


def login_command(args) -> None:
    """Deprecated: use 'hermes model' or 'hermes setup' instead."""
    print("The 'hermes login' command has been removed.\nUse 'hermes auth' to manage credentials,\n"
          "'hermes model' to select a provider, or 'hermes setup' for full setup.")
    raise SystemExit(0)


def get_minimax_oauth_auth_status() -> dict[str, Any]:
    """Return auth status dict for MiniMax OAuth provider."""
    state = get_provider_auth_state("minimax-oauth")
    if not state or not state.get("access_token"):
        return {"logged_in": False, "provider": "minimax-oauth"}
    try:
        token_valid = datetime.fromisoformat(state.get("expires_at", "")).timestamp() > time.time()
    except Exception:
        token_valid = True  # access_token is known non-empty here
    return {
        "logged_in": token_valid, "provider": "minimax-oauth",
        "region": state.get("region", "global"), "expires_at": state.get("expires_at")}


def logout_command(args) -> None:
    """Clear auth state for a provider."""
    provider_id = getattr(args, "provider", None)
    if provider_id and not is_known_auth_provider(provider_id):
        print(f"Unknown provider: {provider_id}")
        raise SystemExit(1)
    target = provider_id or get_active_provider() or _logout_default_provider_from_config()
    if not target:
        print("No provider is currently logged in.")
        return
    if target == "nous":
        from hermes_cli.anon_auth import FREE_TIER_NOT_SIGNED_IN, is_guest_state
        if is_guest_state(get_provider_auth_state("nous")):
            # Free tier is not a login; there is nothing to log out of and nothing is cleared.
            print(FREE_TIER_NOT_SIGNED_IN)
            return
    should_reset_config = _should_reset_config_provider_on_logout(target)
    provider_name = get_auth_provider_display_name(target)
    if not (clear_provider_auth(target) or should_reset_config):
        print(f"No auth state found for {provider_name}.")
        return
    if target == "nous":
        # A profile logout must not be re-adopted from the cross-profile store on the next boot.
        from hermes_cli.nous_logout import clear_shared_login
        clear_shared_login(_reset_config_provider if should_reset_config else None)
    elif should_reset_config:
        _reset_config_provider()
    print(f"Logged out of {provider_name}.")
    if not should_reset_config:
        print("Model provider configuration was unchanged.")
    elif os.getenv("OPENROUTER_API_KEY"):
        print("Hermes will use OpenRouter for inference.")
    else:
        print("Run `hermes model` or configure an API key to use Hermes.")
