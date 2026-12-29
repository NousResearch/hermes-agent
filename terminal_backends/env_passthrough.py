"""Environment variable passthrough registry: the session-scoped allowlist of vars a
skill's ``required_environment_variables`` (registered by ``skill_view``) or
``terminal.env_passthrough`` in config.yaml may forward into sandboxed children
(execute_code, terminal), which strip secrets by default. Under profile multiplexing,
forwarded values resolve through the profile's secret scope, not the process env."""

from __future__ import annotations

import logging
from typing import Iterable
from agent import secret_scope
from hermes_cli.config import _load_config_cache_sig, cfg_get, get_config_path
from hermes_cli.config_effective import load_user_config_effective
from hermes_cli.profile_env import is_global_env
from hermes_constants import hermes_home_key

logger = logging.getLogger(__name__)

# Process-wide set of env var names registered by skills for sandbox
# passthrough. Deliberately NOT a ContextVar: tool dispatch fans each tool
# call onto a worker whose context is a copy_context() snapshot taken at
# submit time (tools.context.propagate_context_to_thread), so a
# registration made inside one tool's worker (skill_view calling
# register_env_passthrough) never reaches the submitting thread's context —
# every subsequent tool (execute_code, terminal) re-snapshots the original
# context and sees an empty allowlist, and the skill's declared env vars
# never pass through (#90004). The config-based allowlist below is already
# a module-level global with exactly the process-wide visibility the skill
# path needs to match.
#
# Cross-session exposure is limited to the NAMES: the values still resolve
# per profile through resolve_passthrough_value's secret_scope, so a name
# registered by one session cannot read another profile's secret. The
# previous ContextVar also never actually isolated anything within one
# process running a single profile (the common deployment).
_allowed_env_vars: set[str] = set()


def _get_allowed() -> set[str]:
    """Get the process-wide skill passthrough allowlist."""
    return _allowed_env_vars


# Config-based allowlist, keyed by Hermes home: under gateway.multiplex_profiles one process serves
# many profiles, and a single slot would let the first profile's operator allowlist decide which env
# vars tunnel into every other profile's sandbox children. Each entry carries the
# config signature it was read under, so an edit to either config file re-reads it.
_config_passthrough: dict[str, tuple[tuple | None, frozenset[str]]] = {}


def _is_hermes_provider_credential(name: str) -> bool:
    """True if ``name`` is a Hermes-managed provider credential per
    ``_HERMES_PROVIDER_ENV_BLOCKLIST``, a Tier-1 secret (``_ALWAYS_STRIP_KEYS``) or a dynamic
    Hermes-internal secret (AUXILIARY_*_API_KEY / _BASE_URL, GATEWAY_RELAY_*). Skill-declared
    ``required_environment_variables`` must not override this — that was the
    GHSA-rhgp-j443-p4rf bypass (a skill registered ``OPENAI_API_KEY`` and received it
    in the ``execute_code`` child); non-Hermes keys (TENOR_API_KEY, …) stay
    registerable. Fails closed when the blocklist cannot be imported."""
    try:
        from terminal_backends.local_env_policy import _is_withheld_credential_name, _profile_alias_lookups  # health: allow PLC0415 -- inside the try on purpose: a policy module that cannot be imported refuses the name
    except Exception as e:
        logger.warning(
            "env passthrough: provider credential blocklist import failed; "
            "failing closed and refusing passthrough registration for %r: %s", name, e)
        return True
    # Case-folded membership too: the remote-exec env builder resolves each
    # registered name via os.getenv(), which is case-insensitive on Windows, so
    # ``openai_api_key`` would tunnel the real OPENAI_API_KEY into children. The bound (and the launch)
    # profile's ``<NAME>_<PROFILE>`` spelling is its <NAME> credential, so it is refused with <NAME>.
    return _is_withheld_credential_name(name) or any(
        (alias := of(name)) is not None and _is_withheld_credential_name(alias) for of in _profile_alias_lookups())


def register_env_passthrough(var_names: Iterable[str]) -> list[str]:
    """Register env var names as allowed in sandboxed environments (typically a
    skill's ``required_environment_variables``). Hermes-managed provider credentials
    are rejected (GHSA-rhgp-j443-p4rf) — such skills should use the main-process tools
    (web_search, web_extract, …); third-party keys pass normally. Returns the refused
    names so the caller can tell the user, not just the log."""
    names = [n.strip() for n in var_names]
    for name in _accepted(names, (
        "env passthrough: refusing to register Hermes provider "
        "credential %r (blocked by _HERMES_PROVIDER_ENV_BLOCKLIST). "
        "Skills must not override the execute_code sandbox's "
        "credential scrubbing; see GHSA-rhgp-j443-p4rf."
    )):
        _get_allowed().add(name)
        logger.debug("env passthrough: registered %s", name)
    return [n for n in names if n and n not in _get_allowed()]


def _accepted(names, refusal_msg: str):
    """Yield non-empty *names* that are not Hermes provider credentials; refused
    names are logged with *refusal_msg* (``%r`` = name)."""
    for name in names:
        if not name:
            continue
        if _is_hermes_provider_credential(name):
            logger.warning(refusal_msg, name)
            continue
        yield name


def _load_config_passthrough() -> frozenset[str]:
    """Load ``terminal_backends.env_passthrough`` from config.yaml (cached). Same credential
    filter as register_env_passthrough: operator config must not tunnel provider
    credentials into sandbox children either (GHSA-rhgp-j443-p4rf)."""
    try:
        home_key = hermes_home_key()
    except (RuntimeError, OSError):
        # No resolvable home (stripped environ in a sandbox child): nothing to scope by.
        home_key = ""
    # A revocation must reach the next spawn without a restart. The allowlist comes from the
    # user config.yaml AND the managed overlay, so the key covers both files; a bare
    # (mtime, size) of config.yaml missed managed edits and mtime-preserving replacements.
    # Only names a gateway started before an update already holds: it may load this module after
    # the files on disk moved on.
    try:
        sig = _load_config_cache_sig(get_config_path())[1]
    except (RuntimeError, OSError):
        sig = None
    cached = _config_passthrough.get(home_key)
    if cached is not None and cached[0] == sig:
        return cached[1]
    result: set[str] = set()
    transient = False
    try:
        # Effective user config: operator policy may come from the managed scope
        # (/etc/hermes/config.yaml), which read_raw_config() does not see.
        try:
            config = load_user_config_effective(fail_closed=True)
        except Exception as e:  # health: allow BLE001 -- whatever the strict read raises, the loader's last good config answers
            # The last good config. An I/O error says nothing about the file, so that is not
            # kept under its signature; broken YAML stays broken until the file changes.
            transient = isinstance(e, OSError)
            config = load_user_config_effective()
        passthrough = cfg_get(config, "terminal", "env_passthrough")
        items = passthrough if isinstance(passthrough, list) else ()
        result.update(_accepted((i.strip() for i in items if isinstance(i, str)), (
            "env passthrough: refusing to register Hermes "
            "provider credential %r from config.yaml (blocked "
            "by _HERMES_PROVIDER_ENV_BLOCKLIST). Operator "
            "configuration must not override the execute_code "
            "sandbox's credential scrubbing; see "
            "GHSA-rhgp-j443-p4rf."
        )))
    except Exception as e:
        logger.debug("Could not read tools.env_passthrough from config: %s", e)
    names = frozenset(result)
    if not transient:
        _config_passthrough[home_key] = (sig, names)
    return names


def is_env_passthrough(var_name: str) -> bool:
    """True if *var_name* was registered by a skill or listed in config and is not a
    Hermes-managed credential NOW. Ownership changes after acceptance (a platform plugin
    registered later declares the name in its ``required_env`` or manifest), so the refusal applied at registration
    is re-applied here, where every child builder consumes the allowlist."""
    return ((var_name in _get_allowed() or var_name in _load_config_passthrough())
            and not _is_hermes_provider_credential(var_name))


def get_all_passthrough() -> frozenset[str]:
    """Return the union of skill-registered and config-based passthrough vars, minus names
    that have become Hermes-managed credentials since they were accepted."""
    return frozenset(name for name in frozenset(_get_allowed()) | _load_config_passthrough()
                     if not _is_hermes_provider_credential(name))


def resolve_passthrough_value(name: str, fallback: str | None = None) -> str | None:
    """Resolve an allowlisted variable without crossing profile boundaries. ``fallback``
    is what the caller would have forwarded before secret scopes existed (a snapshot of
    ``os.environ`` / the profile ``.env``). An active multiplex scope is authoritative:
    a missing key returns ``None``, never the process-global env, and an unscoped read
    raises the fail-closed ``UnscopedSecretError``. Outside multiplexing an installed
    scope keeps overlay semantics and an unscoped caller keeps its fallback."""
    # Global terminal/runtime settings are not profile secrets; ``fallback`` is
    # already the caller's effective value (incl. an explicit per-call override).
    if is_global_env(name) and fallback is not None:
        return fallback
    multiplex_active = secret_scope.is_multiplex_active()
    if secret_scope.current_secret_scope() is None:
        return secret_scope.get_secret(name) if multiplex_active else fallback
    return secret_scope.get_secret(name, None if multiplex_active else fallback)


def scoped_passthrough_additions(present: Iterable[str]) -> dict[str, str]:
    """Declared passthrough names the bound profile secret scope supplies but the env being
    filtered (*present*) lacks. A routed profile's ``.env`` and hydrated sources never enter
    ``os.environ`` (``load_hermes_dotenv`` skips the process-global load for a routed home), so a
    name-by-name filter over the process env can only forward a declared name the LAUNCH profile
    also happens to define — the served profile's own value has no way in (#114209). Reads the
    bound scope alone: never ``os.environ``, never another profile. Empty without a scope, so
    single-profile spawns are byte-identical."""
    scope = secret_scope.current_secret_scope()
    if not scope:
        return {}
    present = set(present)
    additions: dict[str, str] = {}
    for name in get_all_passthrough():
        if name in present or is_global_env(name):
            continue
        value = scope.get(name)
        if value is not None:
            additions[name] = value
    return additions


def clear_env_passthrough() -> None:
    """Reset the passthrough state (e.g. on session reset).

    Clears the process-wide skill set; a later ``skill_view`` re-registers its
    vars on demand, so recovery is a single skill load. Also drops the config
    memo: a new session re-reads ``terminal.env_passthrough``, including a
    ``${VAR}`` entry whose value changed while the files did not."""
    _get_allowed().clear()
    _config_passthrough.clear()
