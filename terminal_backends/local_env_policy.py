"""Secret-scrub policy for Hermes child processes: pure data + predicates for which env
names are Hermes-managed credentials. The env *builders* applying it (``_make_run_env``,
``_sanitize_subprocess_env``, ``hermes_subprocess_env``) live in ``terminal_backends.local``."""

import functools
import logging
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from agent.secret_sources.registry import _active_profile_name, _profile_alias_target, bootstrap_token_names
from gateway.bridged_env import BRIDGED_ENV_MARKER_PREFIX
from hermes_cli import managed_scope
from hermes_cli.config import FailedConfigRead, read_raw_config_readonly
from hermes_cli.config_backend import get_config_backend
from hermes_constants import get_hermes_home, get_routing_process_hermes_home, hermes_home_key
from utils import file_cache_version

logger = logging.getLogger(__name__)

# Prefix a caller uses in ``extra_env`` to force a blocklisted var through.
_HERMES_PROVIDER_ENV_FORCE_PREFIX = "_HERMES_FORCE_"

# Hermes-managed AWS *inference* credentials for ``auth_type="aws_sdk"`` (Bedrock):
# only the Bedrock bearer token, which no aws/terraform/boto3 toolchain uses. The
# general AWS chain stays inheritable on purpose — the local terminal is the user's
# trusted operator shell (SECURITY.md §3.2) and env_passthrough can never re-allow a
# blocklisted name (GHSA-rhgp-j443-p4rf), so blocking it would be unrecoverable.
_AWS_SDK_CREDENTIAL_ENV_VARS = frozenset({"AWS_BEARER_TOKEN_BEDROCK"})

# URLs a hosting deployment stamps into the gateway's launch environment, each with its credential:
# the status report URL and the brokered sleep URL. Tier 1, so the scrub drops them (the terminal
# tool, credentialed CLIs) and ``served_profile_child_env`` drops them whatever its base; the
# gateway launch builders (``gateway_child_env``) put them back.
DEPLOYMENT_STAMP_ENV: frozenset[str] = frozenset({
    "GATEWAY_STATUS_REPORT_URL", "GATEWAY_RELAY_SLEEP_URL", "HERMES_POOL_CLAIM_SECRET",
})

# The dashboard basic-auth login's username and password verifier: Tier 1 with the password (the
# username alone makes every plugin-loading child warn of a half-configured login), kept only for
# the launch profile's own gateway restart (``gateway_child_env``): either may live only in the
# process env (systemd ``Environment=``).
DASHBOARD_LAUNCH_LOGIN_ENV = ("HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD_HASH")

_STATIC_PROVIDER_ENV_BLOCKLIST = DEPLOYMENT_STAMP_ENV | frozenset({
    "OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_API_BASE", "OPENAI_ORG_ID",
    "OPENAI_ORGANIZATION", "OPENROUTER_API_KEY", "ANTHROPIC_BASE_URL",
    "ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "LLM_MODEL", "GOOGLE_API_KEY",
    "GEMINI_API_KEY", "GEMINI_BASE_URL",
    # Path to a GCP service-account JSON, not a bare key, so OPTIONAL_ENV_VARS
    # marks it password=False and the registry loop skips it.
    "VERTEX_CREDENTIALS_PATH", "GOOGLE_APPLICATION_CREDENTIALS", "DEEPSEEK_API_KEY",
    "MISTRAL_API_KEY", "GROQ_API_KEY", "TOGETHER_API_KEY", "PERPLEXITY_API_KEY",
    "COHERE_API_KEY", "FIREWORKS_API_KEY", "XAI_API_KEY", "HELICONE_API_KEY",
    "PARALLEL_API_KEY", "FIRECRAWL_API_KEY", "FIRECRAWL_API_URL",
    "TELEGRAM_HOME_CHANNEL", "TELEGRAM_HOME_CHANNEL_NAME", "DISCORD_HOME_CHANNEL",
    "DISCORD_HOME_CHANNEL_NAME", "DISCORD_REQUIRE_MENTION",
    "DISCORD_FREE_RESPONSE_CHANNELS", "DISCORD_AUTO_THREAD", "SLACK_HOME_CHANNEL",
    "SLACK_HOME_CHANNEL_NAME", "SLACK_ALLOWED_USERS", "WHATSAPP_ENABLED",
    "WHATSAPP_MODE", "WHATSAPP_ALLOWED_USERS", "SIGNAL_HTTP_URL", "SIGNAL_ACCOUNT",
    "SIGNAL_ALLOWED_USERS", "SIGNAL_GROUP_ALLOWED_USERS", "SIGNAL_HOME_CHANNEL",
    "SIGNAL_HOME_CHANNEL_NAME", "SIGNAL_IGNORE_STORIES",
    "EMAIL_ADDRESS", "EMAIL_PASSWORD", "EMAIL_IMAP_HOST", "EMAIL_SMTP_HOST",
    "EMAIL_HOME_ADDRESS", "EMAIL_HOME_ADDRESS_NAME", "HERMES_DASHBOARD_SESSION_TOKEN",
    # The dashboard PTY child's WS URLs carry that token (or the gated internal
    # credential) in their query string; the TUI reads them at start-up, no child does.
    "HERMES_TUI_SIDECAR_URL", "HERMES_TUI_GATEWAY_URL",
    # OSC 7577 Program Resume token authenticates terminal resume records for the pane.
    "OSC7577_TOKEN",
    "GATEWAY_ALLOWED_USERS", "GH_TOKEN", "GITHUB_APP_ID", "GITHUB_APP_PRIVATE_KEY_PATH",
    "GITHUB_APP_INSTALLATION_ID", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET",
    "DAYTONA_API_KEY", "GATEWAY_RELAY_ID", "GATEWAY_RELAY_SECRET",
    "GATEWAY_RELAY_DELIVERY_KEY", "VERCEL_OIDC_TOKEN", "VERCEL_TOKEN",
    "VERCEL_PROJECT_ID", "VERCEL_TEAM_ID",
    # Keys the OAuth provider profiles (nous, qwen-oauth) also accept when pasted. The auth
    # registry mirrors env_vars only for api_key profiles, and discovering the provider plugins
    # from here, at import, would re-mirror them over a plugin's own registry entry.
    "NOUS_API_KEY", "QWEN_API_KEY",
    # Hermes' own secrets read in code: the anonymous-inference secret, dashboard auth
    # (basic, OIDC, drain) and the Google Meet realtime key.
    "HERMES_ANON_API_SECRET", "HERMES_DASHBOARD_BASIC_AUTH_USERNAME",
    "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD", "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD_HASH",
    "HERMES_DASHBOARD_BASIC_AUTH_SECRET", "HERMES_DASHBOARD_DRAIN_SECRET",
    "HERMES_DASHBOARD_OIDC_CLIENT_SECRET", "HERMES_MEET_REALTIME_KEY",
    # Keys read in code that no registry row declares: the Hugging Face token aliases trace upload
    # accepts beside HF_TOKEN (``agent.trace_upload._TOKEN_ENV_VARS``), the Azure Foundry Claude key
    # (``runtime_provider``) and the custom endpoint's fallback key (``auth_declared_providers``).
    "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGINGFACE_TOKEN",
    "AZURE_ANTHROPIC_KEY", "CUSTOM_API_KEY",
    # Keys of the ByteRover/RetainDB providers (now Hermes Labs plugins): a profile's .env still loads
    # them, and no OPTIONAL_ENV_VARS row declares them any more.
    "BRV_API_KEY", "RETAINDB_API_KEY", "RETAINDB_BASE_URL",
    "HINDSIGHT_LLM_API_KEY",
})


def _secret_source_bootstrap_env(secrets_cfg: dict | None = None) -> frozenset[str]:
    """Env names holding a secret source's bootstrap credential (``BWS_ACCESS_TOKEN``,
    ``OP_SERVICE_ACCOUNT_TOKEN``, ...): the one token that unlocks every other secret.
    No spawned child needs it; each source hands it to its own CLI explicitly
    (``_run_bws_list``, ``_op_child_env``), so it is Tier 1 on every spawn path. Every registered
    source under every profile scope, by default name and by the name *secrets_cfg* renames it to
    (:func:`agent.secret_sources.registry.bootstrap_token_names`)."""
    return bootstrap_token_names(secrets_cfg or {})


_BOOTSTRAP_TOKEN_ENV_KNOWN: dict[str, frozenset[str]] = {}
# Held from the config read to the publish, so an older read never replaces a newer one's names.
_BOOTSTRAP_TOKEN_ENV_LOCK = threading.Lock()


def _bootstrap_token_env_now() -> frozenset[str]:
    """:func:`_secret_source_bootstrap_env` at call time with the bound profile's ``secrets:`` config,
    upper-folded. Built-in sources register while this module imports, so the frozen sets
    (``_ALWAYS_STRIP_KEYS``, ``_HERMES_PROVIDER_ENV_BLOCKLIST``) carry their default names; a plugin source registers during plugin discovery, after those sets
    froze, and its token kept reaching spawned children (#161034). While config.yaml cannot be
    read, the names this home already withheld stay withheld (per home, as
    :func:`_home_declared_key_env` keeps its names) instead of turning ordinary."""
    with _BOOTSTRAP_TOKEN_ENV_LOCK:
        raw = read_raw_config_readonly()
        failed = isinstance(raw, FailedConfigRead)
        if failed:
            raw = _raw_config_behind_effective()
        secrets_cfg = raw.get("secrets") if isinstance(raw, dict) else None
        names = frozenset(name.upper() for name in _secret_source_bootstrap_env(secrets_cfg))
        key = hermes_home_key()
        if failed:
            names |= _BOOTSTRAP_TOKEN_ENV_KNOWN.get(key, frozenset())
        _BOOTSTRAP_TOKEN_ENV_KNOWN[key] = names
        return names


def _per_call_secret_env() -> frozenset[str]:
    """The upper-folded names :func:`_is_provider_env_blocklisted` cannot know at import: the bound
    profile's adapter secrets and config-declared key holders, and every registered secret source's
    bootstrap token. Loops build it once per env and pass it as ``_registered``."""
    return _registered_adapter_secret_env() | _home_declared_key_env() | _bootstrap_token_env_now()


def _left_core_env(*, secrets_only: bool) -> frozenset:
    """Env of features that left core for a catalog plugin (``hermes_cli.left_core_migration``):
    stripped exactly as when core shipped them, plugin installed or not."""
    from hermes_cli.left_core_migration import LEFT_CORE
    return frozenset(name for feature in LEFT_CORE
                     for name in feature.secret_env + (() if secrets_only else feature.private_env))


def _build_provider_env_blocklist() -> frozenset:
    """Derive the blocklist from provider, tool, and gateway config."""
    blocked: set[str] = (set(_STATIC_PROVIDER_ENV_BLOCKLIST) | _left_core_env(secrets_only=False)
                         | _secret_source_bootstrap_env())
    try:
        from hermes_cli.auth import PROVIDER_REGISTRY
        for pconfig in PROVIDER_REGISTRY.values():
            blocked.update(pconfig.api_key_env_vars)
            if pconfig.auth_type == "aws_sdk":
                blocked.update(_AWS_SDK_CREDENTIAL_ENV_VARS)
            if pconfig.base_url_env_var:
                blocked.add(pconfig.base_url_env_var)
    except ImportError:
        pass
    try:
        from hermes_cli.config import OPTIONAL_ENV_VARS
        for name, metadata in OPTIONAL_ENV_VARS.items():
            category = metadata.get("category")
            if category in {"tool", "messaging"} or (
                    category == "setting" and metadata.get("password")):
                blocked.add(name)
    except ImportError:
        pass
    # CLAUDE_CODE_OAUTH_TOKEN (via the anthropic registry entry) belongs to the user's
    # Claude Code install, not Hermes: stripping it made agent-spawned ``claude`` CLIs
    # fall through to the shared Keychain / ~/.claude store and, on auth failure, wipe
    # it — logging the user out. BUZZ_* is deliberately NOT discarded: this list feeds
    # every scrub surface, so an import-time discard would leak BUZZ_PRIVATE_KEY into
    # non-terminal children; the Buzz carve-out is terminal-only and context-gated
    # (``_is_terminal_first_party_env``).
    # It is set and owned by the user's Claude Code install (subscription OAuth), not a Hermes-managed
    # inference credential — Claude subscription auth is not a working Hermes provider path. It arrives via
    # the registry loop above (anthropic api_key_env_vars), so remove it explicitly. See #55878.
    blocked.discard("CLAUDE_CODE_OAUTH_TOKEN")
    # BUZZ_* is deliberately NOT discarded here, even for Buzz-managed agents (BUZZ_MANAGED_AGENT set by the
    # buzz-acp harness). See #76243, #78026, #78065, #78511.
    return frozenset(blocked)


def _build_adapter_secret_env() -> frozenset:
    """Secrets the messaging adapters declare, process-wide: core ``password`` messaging entries
    of OPTIONAL_ENV_VARS, the bundled platform plugin manifests' secret entries, and the
    secret-named keys the gateway env-override table reads (FEISHU_ENCRYPT_KEY, ...).
    Declared names only: a user's own ``SLACK_USER_TOKEN`` or ``LOCAL_LLM_API_KEY`` is not Hermes's.
    A profile's user-installed platform plugins are per home: :func:`_home_adapter_secret_env`.
    Nothing here fails soft: an unreadable bundled manifest or env table fails the import rather
    than dropping its secrets from the policy."""
    from hermes_cli.config import (
        CORE_DECLARED_ENV_NAMES, OPTIONAL_ENV_VARS, PLATFORM_SECRET_ENV_SUFFIXES, platform_manifest_secret_envs)
    from hermes_cli.profile_channels import config_env_table_keys
    # Read in code only, declared nowhere else: the Microsoft Graph app secret and webhook
    # clientState, the QQ bot's speech-to-text key, and secrets only a plugin's ``env_overrides``
    # reads (Feishu webhook keys; Yuanbao's legacy app key and the QQ bot's client secret, kept while their
    # catalog plugins are absent: gateway_restart_env reads this set too). Those rows live on the adapter's
    # PlatformEntry, which this import-time policy cannot load without importing every adapter;
    # tests/gateway/test_platform_env_overrides.py pins that every such secret is listed here.
    names: set[str] = {"MSGRAPH_CLIENT_SECRET", "MSGRAPH_WEBHOOK_CLIENT_STATE", "QQ_STT_API_KEY", "QQ_CLIENT_SECRET",
                       "FEISHU_ENCRYPT_KEY", "FEISHU_VERIFICATION_TOKEN", "YUANBAO_APP_KEY"}
    names.update(name.upper() for name, meta in OPTIONAL_ENV_VARS.items()
                 if name in CORE_DECLARED_ENV_NAMES
                 and meta.get("category") == "messaging" and meta.get("password"))
    names |= platform_manifest_secret_envs(source="bundled", strict=True)
    names.update(n.upper() for n in config_env_table_keys() if n.upper().endswith(PLATFORM_SECRET_ENV_SUFFIXES))
    # A platform that left core: its manifest secrets stay adapter secrets while the plugin is absent.
    from hermes_cli.left_core_migration import LEFT_CORE
    names.update(name for feature in LEFT_CORE if feature.platform for name in feature.secret_env)
    return frozenset(names)


# Provider blocklist first: it imports hermes_cli.auth before hermes_cli.config, whose import
# discovers provider plugins that expect a fully initialized auth registry.
_PROVIDER_ENV_BLOCKLIST = _build_provider_env_blocklist()
_ADAPTER_SECRET_ENV = _build_adapter_secret_env()
_HERMES_PROVIDER_ENV_BLOCKLIST = _PROVIDER_ENV_BLOCKLIST | _ADAPTER_SECRET_ENV

_HOME_ADAPTER_SECRET_CACHE: dict[str, tuple] = {}


def _home_adapter_secret_env() -> frozenset:
    """Secrets declared by the bound profile's own user-installed platform plugins. Per home, not
    process-wide: under multiplex profile A's plugin must neither strip a same-named value from
    profile B's children nor be missing from A's. Cached per home and keyed on every manifest's
    file signature, so an edit, replacement or deletion takes effect on the next spawn. A plugin
    manifest under ``plugins/platforms/`` that cannot be read raises. A partial scan (a plugin dir
    or flat manifest unreadable or unparsable) keeps the names this home already had and is not
    cached, so a failed discovery never releases a known denial and recovery is seen at once."""
    from hermes_cli.config import platform_manifest_secret_scan, platform_manifest_stamp
    from hermes_constants import get_hermes_home, hermes_home_key
    home = get_hermes_home()
    key, stamp = hermes_home_key(home), platform_manifest_stamp(home)
    cached = _HOME_ADAPTER_SECRET_CACHE.get(key)
    if cached is None or cached[0] is None or cached[0] != stamp:
        names, complete = platform_manifest_secret_scan(home)
        names -= _ADAPTER_SECRET_ENV
        if not complete and cached is not None:
            names |= cached[1]
        cached = (stamp if complete else None, names)
        _HOME_ADAPTER_SECRET_CACHE[key] = cached
    return cached[1]


def _registry_adapter_secret_env() -> frozenset:
    """Secret-named ``required_env`` of the adapters registered in the current profile scope.
    Tier 2 only: ``required_env`` is an unchecked setup list, so a plugin naming OPENAI_API_KEY
    must not strip it from credentialed children. No blanket fallback: a registry error surfaces
    instead of an empty (fail-open) set."""
    from gateway.platform_registry import platform_registry
    from hermes_cli.config import PLATFORM_SECRET_ENV_SUFFIXES
    return frozenset(n.upper() for n in platform_registry.required_env_names()
                     if n.upper().endswith(PLATFORM_SECRET_ENV_SUFFIXES))


def _registered_adapter_secret_env() -> frozenset:
    """Per-call adapter secrets: the bound profile's user-plugin declarations (Tier 1, see
    :func:`_home_adapter_secret_env`) plus the registered adapters' (Tier 2,
    :func:`_registry_adapter_secret_env`)."""
    return _registry_adapter_secret_env() | _home_adapter_secret_env()


_HOME_DECLARED_KEY_ENV_CACHE: dict[str, tuple] = {}


def _home_declared_key_env() -> frozenset:
    """Env names the bound profile's config.yaml points a credential at, upper-folded: pointer
    fields (``key_env``, ``api_key_env``, ``keyEnv``, ... :func:`_config_declared_key_envs`) and
    ``${VAR}`` refs in credential fields (:func:`_config_credential_env_refs`), ``mcp_servers``
    skipped but for its ``headers``; the managed-scope file's names join them
    (:func:`_managed_declared_key_env`). A custom endpoint's key lives under a name the operator chose, which neither
    ``PROVIDER_REGISTRY`` nor ``OPTIONAL_ENV_VARS`` can know, so it reached terminal children and
    the persisted session snapshot (#147329). Provider tier, not internal: a credentialed child
    still drives the endpoint.

    The raw file, not ``load_config``: the merged config holds expanded values, not names, and
    loading it creates the home as a side effect of a scrub. Per home, recomputed only when the
    read-only raw reader hands back a new object (it caches on the file signature), so an edit
    takes effect on the next spawn. An unreadable file falls back to the newest ``good`` backup and
    keeps the names this home already denied instead of reopening the leak."""
    from hermes_cli.config import FailedConfigRead, get_config_path, read_raw_config_readonly
    from hermes_cli.config_backups import load_newest_good_backup
    from hermes_constants import hermes_home_key

    key = hermes_home_key()
    raw = read_raw_config_readonly()
    cached = _HOME_DECLARED_KEY_ENV_CACHE.get(key)
    if cached is None or cached[0] is not raw:
        failed = isinstance(raw, FailedConfigRead)
        source = (load_newest_good_backup(get_config_path()) or {}) if failed else raw
        pointers = _config_declared_key_envs({k: v for k, v in source.items() if k != "mcp_servers"})
        names = frozenset(n.upper() for n in pointers | _config_credential_env_refs(source))
        templates = frozenset(p for p in pointers if "${" in p)
        if failed and cached is not None:
            names, templates = names | cached[1], templates | cached[2]
        cached = _HOME_DECLARED_KEY_ENV_CACHE[key] = (None if failed else raw, names, templates)
    managed_names, managed_templates = _managed_declared_key_env()
    return cached[1] | managed_names | _expanded_key_env_pointers(cached[2] | managed_templates)


_MANAGED_DECLARED_KEY_ENV_CACHE: dict[str, tuple] = {}
_MANAGED_DECLARED_KEY_ENV_LOCK = threading.Lock()


def _managed_declared_key_env() -> tuple[frozenset, frozenset]:
    """``(names, pointer templates)`` the managed-scope config.yaml points a credential at, read as
    :func:`_home_declared_key_env` reads the profile's own file: an administrator's
    ``api_key: ${VAR}``, ``key_env`` or remote MCP header is merged into every profile's config, so
    its variable is a Hermes credential in every profile. Nothing under a config backend that does
    not apply the managed file. Re-read when the file changes; a file that then yields nothing
    (unreadable, unparseable, emptied, its directory gone) keeps the names it already declared withheld, and those of
    the last good version this process parsed: Hermes may have loaded its config from that file
    before any child ran. A read that failed on I/O is not recorded, so the next call reads again."""
    managed_dir = managed_scope.configured_managed_dir()  # also while it is missing: see above
    if managed_dir is None or not get_config_backend().honors_managed_config():
        return frozenset(), frozenset()
    path = managed_dir / "config.yaml"
    with _MANAGED_DECLARED_KEY_ENV_LOCK:  # one refresh at a time: a slow one must not undo a newer one
        try:
            version: Optional[tuple] = file_cache_version(path)
        except OSError:  # absent or unreadable
            version = None
        cached = _MANAGED_DECLARED_KEY_ENV_CACHE.get(str(path))
        if cached is None or cached[0] != (True, version):
            try:
                source, settled = managed_scope.load_managed_config(strict=True), True
            except OSError:  # may read fine later with the file unchanged
                source, settled = {}, False
            except Exception:  # malformed content: only an edit, which changes the version, repairs it
                logger.warning("managed scope: cannot parse %s; child processes are still refused the "
                               "variables it named before", path, exc_info=True)
                source, settled = {}, True
            known_names, known_templates = cached[1:] if cached and not source else (frozenset(), frozenset())
            source = source or managed_scope.last_good_managed_config()
            pointers = _config_declared_key_envs({k: v for k, v in source.items() if k != "mcp_servers"})
            names = known_names | {n.upper() for n in pointers | _config_credential_env_refs(source)}
            templates = known_templates | {p for p in pointers if "${" in p}
            cached = _MANAGED_DECLARED_KEY_ENV_CACHE[str(path)] = ((settled, version), names, templates)
    return cached[1], cached[2]


def _expanded_key_env_pointers(templates: frozenset) -> frozenset:
    """The names ``key_env: "${KEY_SLOT}"``-style pointers name once the config loader expands them:
    the provider reads the expanded name, not the literal. Expanded on every call, not cached on the
    file signature, because the referenced value can change without the file changing."""
    if not templates:
        return frozenset()
    from hermes_cli.config import _expand_env_vars

    expanded = (str(_expand_env_vars(t)).strip() for t in templates)
    return frozenset(n.upper() for n in expanded if n and "${" not in n)


def _is_provider_env_blocklisted(name: str, _registered: frozenset | None = None) -> bool:
    """``name`` is a blocklisted provider/tool credential or adapter secret, matched the way the
    platform's environment resolves names: exact plus case-folded. On Windows the environment
    block is case-insensitive, so ``openai_api_key`` IS ``OPENAI_API_KEY``; consistent with
    ``_is_hermes_internal_secret``, which already folds (``key.upper()``). A trailing
    ``_<digits>`` suffix matches too: the credential pool reads ``VAR_2``, ``VAR_3``, ... for
    every declared VAR (``agent/credential_pool.py`` ``_env_key_var_candidates``), so
    ``NVIDIA_API_KEY_2`` is the same credential as ``NVIDIA_API_KEY``. Secret-source bootstrap
    tokens are matched as registered when the call is made, not when this module imported: a
    plugin source registers later, and the scrub paths, env_passthrough's GHSA-rhgp-j443-p4rf
    re-check and the remote implicit-forward filter all consult here. Those and the per-profile
    names (adapter secrets, config-declared key holders) default to :func:`_per_call_secret_env`;
    loops pass ``_registered`` so they are read once per env, not once per key."""
    upper = name.upper()
    if name in _HERMES_PROVIDER_ENV_BLOCKLIST or upper in _HERMES_PROVIDER_ENV_BLOCKLIST:
        return True
    if _registered is None:
        _registered = _per_call_secret_env()
    if upper in _registered:
        return True
    base = _NUMBERED_SIBLING_RE.sub("", upper)
    return base != upper and (base in _HERMES_PROVIDER_ENV_BLOCKLIST or base in _registered)


def _profile_alias_lookup(home: str | os.PathLike | None = None) -> Callable[[str], Optional[str]]:
    """``name -> <NAME>`` when *name* is the bound profile's ``<NAME>_<PROFILE>`` spelling, which
    secret-source hydration also applies as ``<NAME>`` (``_profile_alias_target``), else ``None``.
    That spelling is the profile's own ``<NAME>`` credential, so a scrub that judges it by its own
    name alone leaves the credential in the child under the second name. Upper-folded like every
    strip-set match; always ``None`` on the default profile. Loops build it once per env.
    *home* names the profile instead of the bound one: a child built for a home that is not bound."""
    profile = _active_profile_name(Path(home) if home else get_hermes_home())
    if not profile:
        return lambda name: None
    return lambda name: _profile_alias_target(name.upper(), profile)


def _profile_alias_lookups(target_home: str | os.PathLike | None = None) -> tuple[Callable[[str], Optional[str]], ...]:
    """One :func:`_profile_alias_lookup` per profile a child env is judged for: the bound one, the
    launch one (while another profile is served the process env still holds the launch profile's
    suffixed names, and they are that profile's credentials) and *target_home*'s. One lookup each,
    never merged: one profile's suffix can end with another's (``work``, ``key-work``)."""
    homes = dict.fromkeys(str(home) for home in (get_hermes_home(), get_routing_process_hermes_home(), target_home) if home)
    return tuple(_profile_alias_lookup(home) for home in homes)


def _profile_suffixed(names: Iterable[str]) -> frozenset[str]:
    """The bound and the launch profile's ``<NAME>_<PROFILE>`` spelling of each of *names* that has one (see above)."""
    profiles = {_active_profile_name(home) for home in (get_hermes_home(), get_routing_process_hermes_home())} - {""}
    spelled = ((name + "_" + profile.replace("-", "_").upper(), profile) for name in names for profile in profiles)
    return frozenset(spelling for spelling, profile in spelled if _profile_alias_target(spelling, profile))


def _is_withheld_credential_name(name: str, _registered: frozenset | None = None) -> bool:
    """*name* is one no model-run child gets by default: a Hermes-internal secret, a Tier-1 name or
    a blocklisted provider/tool credential. The scrubs apply it to a profile-suffixed name's target."""
    return (_is_hermes_internal_secret(name) or _is_always_strip(name)
            or _is_provider_env_blocklisted(name, _registered))


# First-party platform credentials (``BUZZ_*``, driving the platform-mandated ``buzz``
# CLI) carved out of the TERMINAL scrub only (``_make_run_env``,
# ``_sanitize_subprocess_env``); execute_code, hermes_subprocess_env, docker and
# env_passthrough registration stay sealed (GHSA-rhgp-j443-p4rf). CONTEXT-GATED via
# ``_buzz_terminal_context_active``: a Telegram/CLI/cron session on a host that also
# runs a Buzz gateway must not get the signing key. Values are used directly, never
# scope-resolved (UnscopedSecretError under multiplex); the snapshot treats them as
# profile-scoped. Prefix-based so future BUZZ_* names need no code change.
# First-party platform credentials the agent's own platform adapters need in terminal children (e.g. the
# ``BUZZ_*`` vars for the Buzz messaging platform, which drive the platform-mandated ``buzz`` CLI:
# BUZZ_PRIVATE_KEY, BUZZ_AUTH_TAG, BUZZ_RELAY_URL, and the other BUZZ_* names). These are the agent's OWN
# credentials — a Buzz community agent is expected to operate the ``buzz`` CLI — so they are carved out of
# the terminal scrub. CONTEXT-GATED: the carve-out applies ONLY when this process/session is actually
# operating as a Buzz agent — either the process is a Buzz-ACP managed agent (``BUZZ_MANAGED_AGENT`` is set,
# only by Buzz Desktop's buzz-acp harness; see #76243 / #78511) or the current session's platform is
# ``buzz`` (the gateway's ``HERMES_SESSION_PLATFORM`` ContextVar; concurrency safe under a multi-session
# host). A Telegram/CLI/cron session on a host that also runs a Buzz gateway does NOT get BUZZ_PRIVATE_KEY
# in its terminal children — blanket passthrough of a signing key to every terminal child on the host would
# be wrong (maintainer triage note on #76243: don't expose the key to unrelated shell commands).
# ``_sanitize_subprocess_env`` is also consumed by search workers (e.g. the ddgs web-search subprocess), the
# computer-use driver binary, and user-script runners (bang ``!`` commands, quick commands, cron scripts,
# webhook-filter scripts), so those children receive the vars too — matching the approved background/PTY
# scope. Every other surface stays sealed — execute_code scrubbing, :func:`hermes_subprocess_env` (browser /
# TUI host / ACP agent spawns), docker children, and ``env_passthrough`` registration (skills/config
# still cannot register these names). The GHSA-rhgp-j443-p4rf seal is preserved because no registration path
# is opened; this is a scrub-path exemption, not an allowlist addition. First-party matches use the merged
# env value directly — they are the process's own env values and are never scope-resolved (a profile secret
# scope under multiplex would otherwise raise UnscopedSecretError at passthrough-resolution call sites);
# only skill/config passthrough names resolve through the profile secret scope. The snapshot mechanism
# treats these names like profile-scoped passthrough names (see
# ``LocalEnvironment._additional_profile_scoped_passthrough_names``) so they never persist in the shared
# terminal snapshot across profiles. Contrast with CLAUDE_CODE_OAUTH_TOKEN above, which is discarded from
# the blocklist entirely because it is NOT a Hermes credential; these ARE Hermes-managed first-party
# platform credentials, so they stay IN the blocklist for every non-terminal surface. See issue #78026 (Buzz
# agents could not use ``buzz`` from the terminal tool) and #76243 (Buzz Desktop managed agent wakes but
# cannot reply).
_TERMINAL_FIRST_PARTY_ENV_PREFIXES = ("BUZZ_",)


def _matches_terminal_first_party_prefix(name: str) -> bool:
    """Pure name check (``BUZZ_*``), regardless of session context — the snapshot
    exclusion must stay conservative even when the carve-out is inactive.
    Case-folded: on Windows the env block is case-insensitive, so a
    lowercase-stored ``buzz_private_key`` IS the credential; it needs the
    carve-out (and the snapshot exclusion) just like the canonical name."""
    return name.upper().startswith(_TERMINAL_FIRST_PARTY_ENV_PREFIXES)


def _buzz_terminal_context_active() -> bool:
    """True when this process/session operates as a Buzz agent: ``BUZZ_MANAGED_AGENT`` in
    the process env (set only by Buzz Desktop's buzz-acp harness), or the live session's
    platform is ``buzz`` via the gateway ContextVar — authoritative under a concurrent
    multi-session host, so a sibling Telegram session resolves its OWN platform.

    Gateway / CLI / cron / kanban processes never carry it. See #76243.
    """
    if os.environ.get("BUZZ_MANAGED_AGENT"):
        return True
    try:
        from gateway.session_context import get_session_env

        return get_session_env("HERMES_SESSION_PLATFORM", "").strip().lower() == "buzz"
    except Exception:
        return False


def _is_terminal_first_party_env(name: str) -> bool:
    """``name`` is a first-party platform credential (``BUZZ_*``) AND the current
    process/session context entitles it to reach terminal children."""
    return _matches_terminal_first_party_prefix(name) and _buzz_terminal_context_active()


# Active-venv markers that must NOT leak: VIRTUAL_ENV/CONDA_PREFIX make uv/poetry sync
# ANOTHER project's deps into the Hermes venv (still reachable via PATH, so stripping
# is safe); PYTHONHOME redirects a child interpreter's stdlib to the Hermes venv
# (version-mismatch crashes). PYTHONPATH is handled separately (Hermes-owned entries only).
# The gateway runs inside its own venv, so its process environment carries VIRTUAL_ENV (and possibly
# CONDA_PREFIX). If those leak into commands the agent runs against OTHER Python projects, tools like
# ``uv``/``poetry`` treat the inherited value as the active environment and build/sync that other project's
# dependencies into the Hermes venv path instead of the project's own ``.venv`` — silently clobbering the
# Hermes environment (e.g. a project pinned to a different Python version overwrites it and breaks the
# gateway). PYTHONHOME is included because a gateway-inherited value redirects the standard-library search
# of ANY child interpreter — including unrelated system/venv Pythons — to the Hermes venv's stdlib, which
# crashes with version-mismatch errors before a child script even imports a package (#75018). Hermes itself
# treats PYTHONHOME as contamination in its own child processes (managed_uv.py, sqlite_runtime.py), so
# stripping it from subprocess envs is consistent. Users who need PYTHONHOME for a specific child can set it
# explicitly in the command. PYTHONPATH is NOT included here — it's handled by
# _strip_hermes_owned_pythonpath() which removes only Hermes-owned entries, preserving user-set paths.
_ACTIVE_VENV_MARKER_VARS = ("VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONHOME")

# Conda's "an environment is active" state is a SET of variables, not just CONDA_PREFIX:
# CONDA_SHLVL (activation depth), CONDA_DEFAULT_ENV (active env name) and
# CONDA_PROMPT_MODIFIER (prompt fragment) all survive a CONDA_PREFIX-only strip and leave
# the child claiming an active env with no prefix. That half-state is the one conda itself
# reports as invalid (conda/conda#16064: positive CONDA_SHLVL with CONDA_PREFIX unset), and
# its shell hook trips over it on every interactive bash (conda/conda#16764:
# _get_deactivate_scripts(None) raises TypeError where only OSError is caught -> full
# ERROR REPORT + failed base activation). Dropping the prefix must therefore drop its
# companions too (#125278).
# CONDA_EXE / _CE_M / _CE_CONDA / CONDA_PYTHON_EXE are NOT companions: the hook re-emits
# them and ``conda`` must stay runnable in children. VIRTUAL_ENV has no companion vars,
# so conda is the only marker with this hazard.
_CONDA_STATE_COMPANIONS = ("CONDA_SHLVL", "CONDA_DEFAULT_ENV", "CONDA_PROMPT_MODIFIER")


def _is_saved_conda_prefix(name: str) -> bool:
    """True for ``CONDA_PREFIX_<n>``: conda's saved stack of prefixes of the LOWER
    activation levels (``CONDA_PREFIX_1`` is the env active before the current one,
    ``CONDA_PREFIX_2`` the one before that, ...; conda/conda#82255). Stale state, not the
    crash trigger above: it is the parent's activation history, which the child no longer
    shares. Only numbered slots match; other ``CONDA_*`` names are left alone."""
    suffix = name.removeprefix("CONDA_PREFIX_")
    return suffix != name and suffix.isascii() and suffix.isdigit()


# Identity a supervisor hands to the ONE process it started, which no child of that process owns.
# HERMES_LAUNCHD_LABEL is the stderr-timestamp wrapper's re-export of its launchd job label for the
# gateway it starts (#120087); HERMES_GATEWAY_EXTERNAL_SUPERVISOR is stamped into the gateway's own
# environ by ``gateway run --external-supervisor``. Inherited, a gateway an agent starts from its
# terminal answers ``launchd``/supervised and takes the exit-75 restart route no supervisor answers.
# NOTIFY_SOCKET/WATCHDOG_* name the systemd unit's main process (sd_notify's unset_environment).
# Kept on purpose: XPC_SERVICE_NAME (launchd's own per-process stamp, "0" below the wrapper, which
# ``hermes update`` compares to tell it runs inside a job), INVOCATION_ID/JOURNAL_STREAM (systemd
# sets them for every process of the unit, and the gateway-child dispatch reads them there), and the
# launch markers HERMES_SUPERVISED_CHILD / HERMES_S6_SUPERVISED_CHILD (profile pinning, s6 redirect).
# HERMES_SERVE_HEADLESS is the headless ``hermes serve`` process's own mode flag: inherited by a
# descendant shell or restarted gateway, it disables the gateway's Webapp SPA (#158262).
_SUPERVISED_PROCESS_IDENTITY_VARS = (
    "HERMES_LAUNCHD_LABEL", "HERMES_GATEWAY_EXTERNAL_SUPERVISOR", "NOTIFY_SOCKET", "WATCHDOG_USEC", "WATCHDOG_PID",
    "HERMES_SERVE_HEADLESS",
    # ELECTRON_RUN_AS_NODE says how the process that launched Hermes was started (an editor's
    # extension host, an Electron app's helper). Inherited, it makes every Electron program the
    # agent runs (``code``, Desktop, Electron-based CLIs) start as bare Node and exit (#135635).
    "ELECTRON_RUN_AS_NODE",
)
_SUPERVISED_PROCESS_IDENTITY_FOLDED = frozenset(k.upper() for k in _SUPERVISED_PROCESS_IDENTITY_VARS)
# The supervisor markers are also profile pins: a CLI under them skips the sticky active_profile
# (``hermes_cli.main._under_gateway_supervisor``, #74872), and HERMES_GATEWAY_EXTERNAL_SUPERVISOR is an
# --external-supervisor gateway's ONLY one. A child that loses a marker keeps the pin under a name the
# restart-route and launch-identity probes never read, so it stays on the gateway's profile without
# claiming the supervisor.
GATEWAY_PROFILE_PIN_ENV = "HERMES_GATEWAY_PROFILE_PIN"


def carry_gateway_profile_pin(env: dict) -> dict:
    """Mark *env* with :data:`GATEWAY_PROFILE_PIN_ENV` while it still holds a pinning supervisor marker."""
    if env.get("HERMES_SUPERVISED_CHILD") or str(
            env.get("HERMES_GATEWAY_EXTERNAL_SUPERVISOR", "")).strip().lower() in {"1", "true", "yes", "on"}:
        env[GATEWAY_PROFILE_PIN_ENV] = "1"
    return env


def strip_supervised_process_identity(env: dict) -> dict:
    """Drop :data:`_SUPERVISED_PROCESS_IDENTITY_VARS` from a child env, in place; returns *env*.
    The profile pin they carried survives (:func:`carry_gateway_profile_pin`)."""
    carry_gateway_profile_pin(env)
    for key in [k for k in env if k.upper() in _SUPERVISED_PROCESS_IDENTITY_FOLDED]:
        del env[key]
    return env


# ``<KEY>_2``, ``<KEY>_3`` ...: the rotation-pool siblings of a declared key.
_NUMBERED_SIBLING_RE = re.compile(r"_\d+$")


def _is_hermes_internal_secret(key: str) -> bool:
    """True for Hermes-internal secrets injected under *dynamic* names the static
    blocklist cannot enumerate: ``AUXILIARY_<TASK>_API_KEY``/``_BASE_URL`` (per-task
    side-LLM credentials), the ``.env`` names config writers store model / delegation /
    custom-endpoint keys under (``HERMES_MODEL_API_KEY``, ``HERMES_DELEGATION_API_KEY``,
    ``HERMES_CUSTOM_<ID>_API_KEY``, ``HERMES_PROVIDER_<NAME>_API_KEY``;
    ``hermes_cli.config_secret_refs``) and
    ``GATEWAY_RELAY_*_SECRET``/``_KEY``/``_TOKEN`` (relay auth; non-secret routing hints stay
    visible). Stripped on every spawn path regardless of env_passthrough registration or
    ``inherit_credentials``. Also the YAML bridge's ``HERMES_BRIDGED_*`` ownership markers
    (``gateway.platforms._shared``): a child that is not the launch profile's own restart has
    no use for them, and ``served_profile_child_env`` puts back the ones whose value the child
    kept."""
    upper = key.upper()
    if upper.startswith(BRIDGED_ENV_MARKER_PREFIX):
        return True
    if upper.startswith("AUXILIARY_") and upper.endswith(("_API_KEY", "_BASE_URL")):
        return True
    if upper in {"HERMES_MODEL_API_KEY", "HERMES_DELEGATION_API_KEY"} or (
            upper.startswith(("HERMES_CUSTOM_", "HERMES_PROVIDER_")) and upper.endswith("_API_KEY")):
        return True
    return upper.startswith("GATEWAY_RELAY_") and upper.endswith(("_SECRET", "_KEY", "_TOKEN"))


# A field naming the env var a credential is read from: ``key_env``, ``api_key_env``, ``secret_env``
# (``hooks.outbound[]``), ``access_token_env`` / ``service_account_token_env`` (secret sources).
_CONFIG_KEY_ENV_FIELD_RE = re.compile(r"(?:^|_)(?:key|token|secret|password)_env$", re.IGNORECASE)


def _snake_field(key: Any) -> str:
    """*key* with camelCase folded to snake_case: the provider readers accept ``keyEnv`` /
    ``apiKeyEnv`` / ``apiKey`` for ``key_env`` / ``api_key`` (``config_providers._CAMEL_ALIASES``)."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(key))


def _config_declared_key_envs(node: Any) -> set:
    """Every env name a credential-pointer field (:data:`_CONFIG_KEY_ENV_FIELD_RE`) anywhere in
    *node* points at. The readers (``model``, ``custom_providers[]``, ``providers.*``,
    ``auxiliary.<task>``, ``fallback_providers[]``, ``image_gen.*``, ``hooks.outbound[]``, the
    secret sources) share that field convention, so the walk keys on the field shape rather than
    enumerating sections a new reader would be missing from."""
    if isinstance(node, list):
        return set().union(*(_config_declared_key_envs(item) for item in node))
    if not isinstance(node, dict):
        return set()
    names = {str(v).strip() for k, v in node.items()
             if isinstance(v, str) and _CONFIG_KEY_ENV_FIELD_RE.search(_snake_field(k))}
    names.discard("")
    return names.union(*(_config_declared_key_envs(value) for value in node.values()))


# A field holding a credential value: ``key``, ``*_key`` (``api_key``, Feishu's ``encrypt_key``,
# api_server's ``extra.key``), ``token``, ``*_token``, ``secret``, ``*_secret``, ``password``,
# ``*_password``. A non-credential ``*_key`` holding a ``${VAR}`` is withheld too: safe side, and a
# server that needs the name declares it in its own ``env:``.
_CONFIG_CREDENTIAL_FIELD_RE = re.compile(r"(?:^|_)(?:key|token|secret|password)$", re.IGNORECASE)


def _config_credential_env_refs(node: Any) -> set:
    """Every env name a credential field (:data:`_CONFIG_CREDENTIAL_FIELD_RE`) anywhere in the RAW
    *node* references as ``${VAR}`` / ``${env:VAR}``, whole-value or embedded
    (``api_key: "prefix-${VAR}"``), parsed exactly as the config loader expands them.
    Must be the unexpanded config: the merged one already holds the value, not the name. The
    top-level ``mcp_servers`` block is skipped: its ``env:`` refs are what a server is meant to get.
    Its ``headers`` are the exception: Hermes' own HTTP client sends them, no child reads them.
    ``terminal.ssh_key`` is skipped too: it holds the path of an identity file
    (``${HOME}/.ssh/id_ed25519``), and withholding ``HOME`` leaves ``git`` unable to run."""
    from hermes_cli.config import _ENV_REF_RE, _env_ref_var_name

    def ref_name(value: str) -> set:
        return {name for ref in _ENV_REF_RE.finditer(value) if (name := _env_ref_var_name(ref.group(1)))}

    def walk(item: Any) -> set:
        if isinstance(item, list):
            return set().union(*(walk(v) for v in item))
        if not isinstance(item, dict):
            return set()
        names = set()
        for key, value in item.items():
            if isinstance(value, str) and _CONFIG_CREDENTIAL_FIELD_RE.search(_snake_field(key)):
                names |= ref_name(value)
            else:
                names |= walk(value)
        return names

    if not isinstance(node, dict):
        return set()
    top = {k: v for k, v in node.items() if k != "mcp_servers"}
    if isinstance(top.get("terminal"), dict):
        top["terminal"] = {k: v for k, v in top["terminal"].items() if k != "ssh_key"}
    names = walk(top)
    servers = node.get("mcp_servers")
    for server in servers.values() if isinstance(servers, dict) else ():
        headers = server.get("headers") if isinstance(server, dict) else None
        if isinstance(headers, dict):
            names |= set().union(*(ref_name(v) for v in headers.values() if isinstance(v, str)))
    # ``model.api`` is read as the main model's key (runtime_provider_backends); elsewhere ``api``
    # is a base-URL alias, so only this one site counts.
    model = node.get("model")
    if isinstance(model, dict) and isinstance(model.get("api"), str):
        names |= ref_name(model["api"])
    return names


def _raw_config_behind_effective() -> Any:
    """The raw (unexpanded) config.yaml the effective config was expanded from. While the file
    fails to parse, the loader keeps serving its last-known-good, whose credentials stay in use;
    that is the file as of the last successful load, which the loader backs up as the newest
    ``good`` copy (``config_backups.backup_config``), so its refs come from there, not from ``{}``."""
    from hermes_cli.config import FailedConfigRead, get_config_path, read_raw_config_readonly
    from hermes_cli.config_backups import load_newest_good_backup

    raw = read_raw_config_readonly()
    if not isinstance(raw, FailedConfigRead):
        return raw
    try:
        return load_newest_good_backup(get_config_path()) or {}
    except OSError:  # an unreadable backups dir must not stop the stdio server from starting
        return {}


def hermes_consumed_credentials(names: Iterable[str]) -> frozenset:
    """The subset of *names* the ACTIVE profile itself consumes as a credential, for env that is
    forwarded implicitly (no skill, operator or server declared the name). Derived from the
    consumers, not listed: the blocklist and dynamic internal secrets; the tokens a messaging
    adapter connects with (``profile_channels.credential_env_keys``); the numbered siblings
    ``<KEY>_2``.. and the persisted ``env:VAR`` rows the credential pool rotates through
    (``credential_pool._env_key_var_candidates``); the names the profile's config.yaml points a
    credential at (``key_env``, ``secret_env``, ..., :func:`_config_declared_key_envs`) or that a
    credential field of it references as ``${VAR}`` (:func:`_config_credential_env_refs`); the
    managed-scope config's names exactly as a terminal child is refused them
    (:func:`_managed_declared_key_env`: numbered siblings, and kept while that file is broken); and a
    ``<NAME>_<PROFILE>`` source name that hydration also applies as ``<NAME>``
    (``secret_sources.registry._profile_alias_target``). Resolved per call: pool rows, config,
    plugin adapters and the profile differ per served profile."""
    from agent.secret_sources.registry import _active_profile_name, _profile_alias_target
    from hermes_cli.auth import read_credential_pool
    from hermes_cli.config import load_config_readonly
    from hermes_cli.profile_channels import credential_env_keys
    from hermes_constants import get_hermes_home

    adapter_keys = credential_env_keys()
    managed_names, managed_templates = _managed_declared_key_env()
    registered = (_registered_adapter_secret_env() | _bootstrap_token_env_now()
                  | managed_names | _expanded_key_env_pointers(managed_templates))
    pool_rows = {
        str(entry.get("source"))[len("env:"):].strip()
        for entries in read_credential_pool().values() if isinstance(entries, list)
        for entry in entries if isinstance(entry, dict) and str(entry.get("source")).startswith("env:")}
    # ``mcp_servers`` is skipped as in :func:`_config_credential_env_refs`: a server's own ``env:``
    # entry named like a pointer (``api_key_env: VENDOR_TOKEN``) is not a Hermes credential.
    effective = {k: v for k, v in load_config_readonly().items() if k != "mcp_servers"}
    declared = (pool_rows | _config_declared_key_envs(effective)
                | _config_credential_env_refs(_raw_config_behind_effective()))
    profile = _active_profile_name(get_hermes_home())

    def consumed(name: str) -> bool:
        upper = name.upper()
        return name in declared or _is_always_strip(name) or _is_hermes_internal_secret(name) or any(
            _is_provider_env_blocklisted(candidate, registered) or candidate in adapter_keys
            for candidate in (upper, _NUMBERED_SIBLING_RE.sub("", upper)))

    return frozenset(
        name for name in names
        if consumed(name) or consumed(_profile_alias_target(name, profile) or name))


# Authorization gates: the env names platform adapters read to decide WHO may talk to the
# agent (allow/deny lists, allow-all opt-ins, bot policy, channel scoping). Not credentials, so
# no secret scrub touches them, and most profiles' ``.env`` files do not define them, so the
# child's own dotenv load never overwrites an inherited value: a child spawned FOR profile B
# from a process that loaded profile A's gates (or a unit-file ``Environment=``) would enforce
# A's channel/user/role list as its own (#113270). The suffix is matched by shape so a gate
# added to any adapter is covered without a second edit, but ONLY under a platform prefix
# (``DISCORD_``, ``GATEWAY_``, a plugin adapter's name): an operator's own ``DEMO_ALLOWED_SENDER``
# is script data, not a Hermes gate, and deleting it by name shape broke routed ``no_agent``
# cron scripts (#119539). ``HERMES_*`` never counts (``HERMES_MEDIA_ALLOW_DIRS``,
# ``HERMES_ALLOW_PRIVATE_URLS`` are process settings, not adapter gates).
_PROFILE_GATE_ENV_MARKERS = (
    "_ALLOWED_", "_ALLOW_ALL_", "_ALLOW_FROM", "_ALLOW_BOTS", "_ALLOW_PUBLIC_", "_IGNORED_CHANNELS",
    "_NO_THREAD_CHANNELS", "_FREE_RESPONSE_CHANNELS", "_BACKFILL_CHANNELS", "_GROUP_ALLOWED",
)
# Gate owners that are not a ``Platform`` value: the cross-platform pairing gate and adapters whose
# env prefix differs from their platform name (``qqbot`` reads ``QQ_*``).
_EXTRA_GATE_ENV_PREFIXES = frozenset({"GATEWAY", "QQ"})


@functools.lru_cache(maxsize=1)
def _static_gate_env_prefixes() -> frozenset:
    """Built-in ``Platform`` values, platforms that left core (their ``LEFT_CORE`` row: gates owned while the
    plugin is absent, as when core shipped them) plus bundled platform plugins (directory names and manifest
    aliases) — fixed for the life of the process, so scanned once."""
    from hermes_cli.left_core_migration import LEFT_CORE
    names = set(_EXTRA_GATE_ENV_PREFIXES) | {feature.platform for feature in LEFT_CORE if feature.platform}
    try:
        from gateway.config import Platform
        names.update(m.value for m in Platform.__members__.values())
        from hermes_cli.left_core_migration import LEFT_CORE  # platforms that left core keep their gates
        names.update(f.platform for f in LEFT_CORE if f.platform)
        bundled, aliases = Platform._scan_bundled_plugin_platforms()
        names.update(bundled)
        names.update(aliases)
    except Exception:
        pass
    return frozenset(str(n).upper().replace("-", "_") for n in names if n)


def _platform_gate_env_prefixes() -> frozenset:
    """Upper-cased owners of authorization gates: the static set plus runtime-registered plugin
    adapters (``platform_registry``, dynamic and profile-scoped, so read per call — a cheap set
    union under the registry lock)."""
    names = set(_static_gate_env_prefixes())
    try:
        from gateway.platform_registry import platform_registry
        names.update(str(n).upper().replace("-", "_") for n in platform_registry.registered_names() if n)
    except Exception:
        pass
    return frozenset(names)


def is_profile_gate_env(name: str, _prefixes: Optional[frozenset] = None) -> bool:
    """True for a platform authorization gate (``DISCORD_ALLOWED_CHANNELS``, ``TELEGRAM_ALLOW_ALL_USERS``,
    ``GATEWAY_ALLOWED_USERS``, ``WHATSAPP_GROUP_ALLOW_FROM`` ...) — profile-scoped policy a child acting
    for ANOTHER profile must never inherit. A gate is a platform prefix AND a gate-shaped suffix;
    an operator variable that merely contains ``_ALLOWED_`` is not one."""
    upper = name.upper()
    if upper.startswith("HERMES_") or upper.startswith("_"):
        return False
    if not any(marker in upper for marker in _PROFILE_GATE_ENV_MARKERS):
        return False
    prefixes = _prefixes if _prefixes is not None else _platform_gate_env_prefixes()
    return any(upper.startswith(prefix + "_") for prefix in prefixes)


def strip_profile_gate_env(env: dict) -> dict:
    """Drop every authorization gate from *env* in place (see :func:`is_profile_gate_env`)."""
    prefixes = _platform_gate_env_prefixes()
    for key in [k for k in env if is_profile_gate_env(k, prefixes)]:
        del env[key]
    return env


# Inherited repo-location overrides pin every ``git`` in a child to the LAUNCHER's repository,
# whatever its cwd: a ``cd repoB && git cherry-pick`` would mutate repo A. Dropped from the
# inherited base only; a caller's explicit env (backend ``env``, ``env_vars``) still sets them.
# GIT_EDITOR, GIT_AUTHOR_*, GIT_CONFIG_* and the rest are user preferences and pass through.
_GIT_REPO_LOCATION_ENV = frozenset({
    "GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
})


def strip_git_repo_location_env(env: dict) -> dict:
    """Drop :data:`_GIT_REPO_LOCATION_ENV` from *env* in place (case-folded on Windows, whose
    env block is case-insensitive); returns *env*."""
    fold = str.upper if os.name == "nt" else (lambda k: k)
    for key in [k for k in env if fold(k) in _GIT_REPO_LOCATION_ENV]:
        del env[key]
    return env


def _plugin_terminal_env_strip_keys() -> frozenset:
    """Credential env keys owned by plugin-registered terminal backends or declared by provider
    profiles (``secret_env_vars``) (Tier-1: stripped from every spawned subprocess). Computed at
    call time because plugins register after import; fail-soft to empty."""
    try:
        from agent.terminal_env_registry import plugin_strip_env_keys

        return plugin_strip_env_keys() | _provider_profile_secret_env()
    except Exception:
        return _provider_profile_secret_env()


def _plugin_terminal_env_strip_folded() -> frozenset:
    """:func:`_plugin_terminal_env_strip_keys` upper-cased. A strip key matches every spelling of
    its name (a Windows env block is case-insensitive), so membership is ``name.upper() in`` this."""
    return frozenset(k.upper() for k in _plugin_terminal_env_strip_keys())


def _provider_profile_secret_env() -> frozenset:
    """``secret_env_vars`` declared by the provider profiles registered so far (Tier 1). Read from
    the live registry only: a scrub never triggers provider discovery. Fail-soft to empty."""
    providers_mod = sys.modules.get("providers")
    if providers_mod is None:
        return frozenset()
    try:
        profiles = (providers_mod.list_providers() if providers_mod._discovered
                    else list(providers_mod._REGISTRY.values()))
        return frozenset(str(name) for p in profiles for name in (getattr(p, "secret_env_vars", ()) or ()) if name)
    except Exception:
        logger.warning("Could not read provider-declared secret_env_vars", exc_info=True)
        return frozenset()


# 1Password vault access besides the service-account token: the Connect server credentials and the
# session tokens ``op signin`` exports (``OP_SESSION``, ``OP_SESSION_<account>``; the account part is
# open-ended, so :func:`_is_op_vault_auth` matches that one prefix). Tier 1 like the service token
# (:func:`_is_always_strip`); Hermes' own ``op`` children build their env from the process env.
_OP_VAULT_AUTH_ENV: frozenset[str] = frozenset({"OP_CONNECT_HOST", "OP_CONNECT_TOKEN", "OP_SESSION"})


def _is_op_vault_auth(key: str) -> bool:
    upper = key.upper()
    return upper in _OP_VAULT_AUTH_ENV or upper.startswith("OP_SESSION_")


# Tier-1 secrets: stripped from EVERY spawned subprocess even under inherit_credentials
# (claude/codex/gemini). Not provider credentials — no child needs them and they are the
# highest-value secrets to keep from a compromised dependency. Provider keys = Tier 2.
_ALWAYS_STRIP_KEYS: frozenset[str] = frozenset({
    # GitHub auth
    "GH_TOKEN", "GITHUB_TOKEN", "GITHUB_APP_ID", "GITHUB_APP_PRIVATE_KEY_PATH",
    "GITHUB_APP_INSTALLATION_ID",
    # Gateway / messaging bot tokens and access control
    "TELEGRAM_BOT_TOKEN", "DISCORD_BOT_TOKEN", "SLACK_BOT_TOKEN", "SLACK_APP_TOKEN",
    "SLACK_SIGNING_SECRET", "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS",
    # Gateway relay auth triplet. _SECRET/_DELIVERY_KEY are also matched by
    # _is_hermes_internal_secret, but _ID has no secret suffix, so it must be
    # enumerated here to stay stripped on the inherit_credentials=True path.
    "GATEWAY_RELAY_ID", "GATEWAY_RELAY_SECRET", "GATEWAY_RELAY_DELIVERY_KEY",
    "EMAIL_PASSWORD", "HERMES_DASHBOARD_SESSION_TOKEN", "HERMES_TUI_SIDECAR_URL", "HERMES_TUI_GATEWAY_URL",
    # OSC 7577 Program Resume token authenticates pane resume records; children must not inherit it.
    "OSC7577_TOKEN",
    # Dashboard auth: the basic-auth password and session-signing secret, the OIDC client
    # secret and the drain bearer. They let a holder mint or forge dashboard sessions, and no
    # child (credentialed CLIs included) consumes them. The basic-auth username goes with its
    # password: alone it makes every plugin-loading child warn of a half-configured login. The
    # password's scrypt verifier goes with it: a holder can guess the password offline.
    "HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD",
    "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD_HASH", "HERMES_DASHBOARD_BASIC_AUTH_SECRET",
    "HERMES_DASHBOARD_OIDC_CLIENT_SECRET", "HERMES_DASHBOARD_DRAIN_SECRET",
    # Local subscription-proxy caller token: grants spend access to the operator's OAuth subscription.
    "HERMES_PROXY_TOKEN",
    # Remote-compute / infrastructure secrets
    "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "DAYTONA_API_KEY",
}) | _ADAPTER_SECRET_ENV | _left_core_env(secrets_only=True) | _secret_source_bootstrap_env() | DEPLOYMENT_STAMP_ENV
# ^ every declared adapter secret, every secret source's bootstrap token and every deployment stamp is Tier 1
_ALWAYS_STRIP_FOLDED: frozenset[str] = frozenset(k.upper() for k in _ALWAYS_STRIP_KEYS)


def _is_always_strip(key: str) -> bool:
    """Tier 1 by name: :data:`_ALWAYS_STRIP_FOLDED` plus 1Password's :func:`_is_op_vault_auth` names."""
    return key.upper() in _ALWAYS_STRIP_FOLDED or _is_op_vault_auth(key)
