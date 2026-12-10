"""Secret-source registry + apply orchestrator.

Owns everything that must be uniform across backends: registration
(name/scheme uniqueness, API-version gating), the wall-clock timeout around
``fetch()``, precedence (mapped beats bulk; within a shape ``secrets.sources``
order, else registration order; first claim wins), ``override_existing``
semantics (may beat .env/shell, never another source, never a protected var),
cross-source conflict warnings, and provenance. Startup entry point:
:func:`apply_all` via ``hermes_cli.env_loader``; plugins register through
``PluginContext.register_secret_source()`` → :func:`register_source`.
"""

from __future__ import annotations

import concurrent.futures
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, MutableMapping, Optional

from agent.provider_registry import ProviderRegistry, exact_key
from agent.secret_sources.base import (
    SECRET_SOURCE_API_VERSION, ErrorKind, FetchResult, SecretSource, is_valid_env_name,
    reset_source_environment, set_source_environment,
)
from hermes_constants import hermes_home_key, is_launch_only_env_key, normalize_scope

logger = logging.getLogger(__name__)

# Ordered registry: name → source. Dict insertion order doubles as the default
# apply order. Origin is recorded so consumers never infer ownership from names.
# Storage and the snapshot/restore pair are the shared ProviderRegistry; the lock is
# reentrant because ``_ensure_builtin_sources`` registers while holding it.
_registry: ProviderRegistry[SecretSource] = ProviderRegistry(
    label="Secret source", provider_cls=SecretSource, logger=logger, normalize=exact_key,
    lock=threading.RLock(),
)
_SOURCES: dict[str, SecretSource] = _registry._providers
_SOURCE_ORIGINS: dict[str, str] = {}
_SCOPED_SOURCES: dict[str, dict[str, SecretSource]] = _registry._scoped_providers
_BUILTINS_LOADED = False
_REGISTRY_LOCK = _registry._lock
# (scope, name) -> (source, name, default bootstrap env, token_env_key), recorded at registration. Keyed
# like the registry layers, not by the source (a dataclass source is unhashable), and pruned to the
# live registrations, so a replaced plugin-host proxy is still released.
_BOOTSTRAP_DECLS: dict[tuple, tuple] = {}

# (module, class, label) for the bundled sources, in registration order.
_BUILTIN_SOURCES = (
    ("agent.secret_sources.bitwarden", "BitwardenSource", "Bitwarden"),
    ("agent.secret_sources.onepassword", "OnePasswordSource", "1Password"),
    ("agent.secret_sources.command", "CommandSource", "command"),
)


@dataclass
class AppliedVar:
    """Provenance record for one env var the orchestrator set."""

    name: str
    source: str          # SecretSource.name
    shape: str           # "mapped" | "bulk"
    overrode_env: bool   # replaced a pre-existing .env/shell value
    # The source may beat .env/shell for this var (``override_existing`` and not ``preserve_existing``), so a
    # dotenv reload may re-assert it; a gap-fill or preserved name must keep following .env edits (#74265).
    authoritative: bool = False


@dataclass
class SourceReport:
    """One source's outcome within an :class:`ApplyReport`."""

    name: str
    label: str
    result: FetchResult
    applied: list[str] = field(default_factory=list)
    skipped_existing: list[str] = field(default_factory=list)   # .env/shell won
    skipped_claimed: list[str] = field(default_factory=list)    # earlier source won
    skipped_protected: list[str] = field(default_factory=list)  # bootstrap-auth guard
    skipped_invalid: list[str] = field(default_factory=list)    # bad env-var name


@dataclass
class ApplyReport:
    """Merged outcome of one orchestrated apply pass."""

    sources: list[SourceReport] = field(default_factory=list)
    provenance: dict[str, AppliedVar] = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)  # human-readable warnings

    @property
    def applied_any(self) -> bool:
        return bool(self.provenance)


# --- Registration -----------------------------------------------------------


def _validate_source(source: SecretSource) -> Optional[str]:
    """Reason a source is unregistrable (already formatted for the log), or None."""
    if not isinstance(source, SecretSource):
        return f"Ignoring secret source {source!r}: does not inherit from SecretSource"
    name = source.name or ""
    if not name or not name.replace("_", "").isalnum() or name != name.lower():
        return f"Ignoring secret source with invalid name {name!r}"
    if source.api_version != SECRET_SOURCE_API_VERSION:
        return (f"Ignoring secret source '{name}': built against secret-source API "
                f"v{source.api_version}, this Hermes speaks v{SECRET_SOURCE_API_VERSION}")
    if source.shape not in ("mapped", "bulk"):
        return f"Ignoring secret source '{name}': shape must be 'mapped' or 'bulk', got {source.shape!r}"
    return None


def register_source(source: SecretSource, *, replace: bool = False, builtin: bool = False,
                    scope: Optional[str] = None) -> bool:
    """Register a secret source; True on success. Rejections are logged, never
    raised. ``replace`` allows same-name override (last-writer-wins); scheme
    collisions across *different* names are always rejected."""
    problem = _validate_source(source)
    if problem:
        logger.warning(problem)
        return False
    scope = normalize_scope(scope)
    name = source.name
    decl = _bootstrap_decl(source)
    with _REGISTRY_LOCK:
        effective = dict(_SOURCES)
        if scope is not None:
            effective.update(_SCOPED_SOURCES.get(scope, {}))
        if name in effective and not replace:
            logger.warning("Secret source '%s' already registered; ignoring duplicate", name)
            return False
        owner = next((n for n, o in effective.items()
                      if n != name and source.scheme and o.scheme == source.scheme), None)
        if owner:
            logger.warning("Ignoring secret source '%s': scheme '%s://' is already owned by source '%s'",
                           name, source.scheme, owner)
            return False
        _registry._target(scope, create=True)[name] = source
        _BOOTSTRAP_DECLS[(scope, name)] = (source, *decl)
        if scope is None:
            _SOURCE_ORIGINS[name] = "builtin" if builtin else "plugin"
    return True


def get_source(name: str, *, scope: Optional[str] = None) -> Optional[SecretSource]:
    _ensure_builtin_sources()
    return _registry.merged(scope).get(name)


def snapshot_registration(name: str, *, scope: Optional[str] = None) -> Optional[SecretSource]:
    """Return the registration owned by exactly one registry layer."""
    _ensure_builtin_sources()
    return _registry.snapshot_registration(name, scope=scope)


def restore_registration(name: str, current: SecretSource, previous: Optional[SecretSource], *,
                         scope: Optional[str] = None) -> bool:
    """Restore a host-owned source registration if it is still current."""
    _ensure_builtin_sources()
    return _registry.restore_registration(name, current, previous, scope=scope)


def list_sources(*, scope: Optional[str] = None) -> list[SecretSource]:
    _ensure_builtin_sources()
    return list(_registry.merged(scope).values())


def list_plugin_sources() -> list[SecretSource]:
    """Sources registered outside the bundled set: global ``"plugin"`` origins
    plus every scoped registration (bundled sources register with scope=None).

    Includes both legacy global plugin registrations (``_SOURCE_ORIGINS == "plugin"``) and the current
    scope's profile-keyed registrations — every scoped entry is plugin-registered by definition, since
    bundled sources register with ``scope=None`` (#64229 profile isolation).
    """
    _ensure_builtin_sources()
    with _REGISTRY_LOCK:
        merged = {n: s for n, s in _SOURCES.items() if _SOURCE_ORIGINS.get(n) == "plugin"}
        merged.update(_SCOPED_SOURCES.get(hermes_home_key(), {}))
        return list(merged.values())


def _bootstrap_decl(source: SecretSource) -> tuple:
    """``(name, default bootstrap env, token_env_key)`` read from *source*. Read once, at registration,
    and kept as registry data: a plugin-host proxy answers each attribute with a live request, and a
    child-env scrub must neither stall on nor fail with another profile's exited host."""
    return (source.name, source.token_env({}), source.token_env_key)


def bootstrap_token_names(secrets_cfg: dict) -> frozenset[str]:
    """Bootstrap-token env names of every registered source, global and under EVERY profile scope:
    each source's default name and the one *secrets_cfg* renames it to (``secrets.<source>.<token_env_key>``,
    :meth:`SecretSource.token_env`'s rule, applied to the declaration recorded at registration).
    For the child-env scrub: no spawned child needs a vault's unlock token, and a token profile A's
    plugin source reads from the service environment must not reach profile B's children either."""
    _ensure_builtin_sources()
    with _REGISTRY_LOCK:
        entries = [((None, n), src) for n, src in _SOURCES.items()] + [
            ((scope, n), src) for scope, layer in _SCOPED_SOURCES.items() for n, src in layer.items()]
        for stale in _BOOTSTRAP_DECLS.keys() - {key for key, _ in entries}:
            del _BOOTSTRAP_DECLS[stale]
        known = dict(_BOOTSTRAP_DECLS)
    cfg = secrets_cfg if isinstance(secrets_cfg, dict) else {}
    names = set()
    for key, source in entries:
        decl = known.get(key)
        name, default, token_key = decl[1:] if decl is not None and decl[0] is source else _bootstrap_decl(source)
        names.add(default)
        if token_key:
            names.add(str(_section(cfg, name).get(token_key) or default))
    names.discard("")
    return frozenset(names)


def _ensure_builtin_sources() -> None:
    """Idempotently register the bundled sources (lazy so import stays cheap;
    per-source guarded so one broken source can't block the others)."""
    global _BUILTINS_LOADED
    with _REGISTRY_LOCK:
        if _BUILTINS_LOADED:
            return
        _BUILTINS_LOADED = True
        for module_name, class_name, label in _BUILTIN_SOURCES:
            try:
                module = __import__(module_name, fromlist=[class_name])
                register_source(getattr(module, class_name)(), builtin=True)
            except Exception:
                logger.warning("Failed to register bundled %s secret source", label, exc_info=True)


def _reset_registry_for_tests() -> None:
    global _BUILTINS_LOADED
    with _REGISTRY_LOCK:
        _registry.reset_for_tests()
        _SOURCE_ORIGINS.clear()
        _BUILTINS_LOADED = False


# --- Orchestrated apply -----------------------------------------------------


def _fetch_with_timeout(source: SecretSource, cfg: dict, home_path: Path,
                        environ: MutableMapping[str, str]) -> FetchResult:
    """Run source.fetch() under a wall-clock budget; never raises.

    A worker thread enforces the budget: a source that blows it is reported as
    TIMEOUT and its eventual result discarded (the thread may linger until
    process exit — acceptable for a startup-only path).
    """
    timeout = source.fetch_timeout_seconds(cfg)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"secret-src-{source.name}")
    try:
        def _fetch() -> FetchResult:
            token = set_source_environment(environ)
            try:
                return source.fetch(cfg, home_path)
            finally:
                reset_source_environment(token)

        future = executor.submit(_fetch)
        try:
            result = future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            return FetchResult().fail(f"fetch exceeded {timeout:.0f}s budget — startup continued "
                                      "without this source (raise secrets."
                                      f"{source.name}.timeout_seconds if the backend is just slow)",
                                      ErrorKind.TIMEOUT)
        except Exception as exc:
            return FetchResult().fail(f"fetch raised {type(exc).__name__}: {exc}", ErrorKind.INTERNAL)
    finally:
        executor.shutdown(wait=False)

    if not isinstance(result, FetchResult):
        return FetchResult().fail(f"fetch returned {type(result).__name__} instead of FetchResult",
                                  ErrorKind.INTERNAL)
    return result


def _section(secrets_cfg: dict, name: str) -> dict:
    cfg = secrets_cfg.get(name)
    return cfg if isinstance(cfg, dict) else {}


def _ordered_enabled_sources(secrets_cfg: dict, *, scope: Optional[str] = None) -> list[SecretSource]:
    """Enabled sources: ``secrets.sources`` order first, then registration order
    (mapped-vs-bulk precedence is applied on top by :func:`apply_all`)."""
    sources = {source.name: source for source in list_sources(scope=scope)}

    explicit = secrets_cfg.get("sources")
    names = [e for e in explicit if isinstance(e, str)] if isinstance(explicit, list) else []
    unknown = [n for n in names if n not in sources]
    if unknown:
        logger.warning("secrets.sources names unknown source(s): %s (known: %s)",
                       ", ".join(unknown), ", ".join(sources) or "none")
    order = dict.fromkeys([n for n in names if n in sources] + list(sources))  # insertion-ordered set

    enabled: list[SecretSource] = []
    for name in order:
        try:
            if sources[name].is_enabled(_section(secrets_cfg, name)):
                enabled.append(sources[name])
        except Exception:
            logger.warning("Secret source '%s' is_enabled() raised; skipping", name, exc_info=True)
    return enabled


def enabled_source_names(secrets_cfg: dict, home_path: Path) -> frozenset:
    """Names of the sources :func:`apply_all` would fetch for *home_path* right now (registered
    and enabled). A source missing here was removed or disabled, so a value it injected earlier
    is no longer backed by anything and must be revoked, not kept as process residue."""
    secrets_cfg = secrets_cfg if isinstance(secrets_cfg, dict) else {}
    return frozenset(s.name for s in _ordered_enabled_sources(secrets_cfg, scope=hermes_home_key(home_path)))


def _active_profile_name(home_path: Optional[Path]) -> str:
    """Active profile name (``~/.hermes/profiles/<name>``); "" for the default profile."""
    if home_path is not None:
        resolved = Path(home_path)
        if resolved.parent.name == "profiles" and resolved.name:
            return resolved.name
    for env_name in ("HERMES_PROFILE_NAME", "HERMES_PROFILE"):
        value = os.environ.get(env_name, "").strip()
        if value and value != "default":
            return value
    return ""


# Only credential-shaped names get auto-aliased — a random profile-suffixed
# var should not silently hydrate an unsuffixed name.
_ALIAS_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_KEY", "_PASSWORD")


def _profile_alias_target(var: str, profile: str) -> Optional[str]:
    """Map ``FOO_<PROFILE>`` to ``FOO`` for the active profile when safe."""
    suffix = "_" + profile.replace("-", "_").upper()
    if not profile or not var.endswith(suffix):
        return None
    alias = var[: -len(suffix)]
    return alias if alias and is_valid_env_name(alias) and alias.endswith(_ALIAS_SUFFIXES) else None


class _Applier:
    """Apply phase state for one orchestrated pass: sequential, first-wins, attributed."""

    def __init__(self, env: MutableMapping[str, str], report: ApplyReport,
                 protected: dict[str, str], preserve: frozenset) -> None:
        self.env, self.report, self.protected, self.preserve = env, report, protected, preserve
        self.claimed: dict[str, str] = {}  # var → source name that won it

    def apply_source(self, source: SecretSource, cfg: dict, result: FetchResult,
                     profile: str, supplied_directly: set) -> None:
        sr = SourceReport(name=source.name, label=source.label or source.name, result=result)
        self.report.sources.append(sr)
        if not result.ok:
            return
        try:
            override = source.override_existing(cfg)
        except Exception:
            override = False

        for var, value in result.secrets.items():
            if not isinstance(var, str) or not isinstance(value, str):
                continue
            if not self._try_apply(sr, source, override, var, value) or not profile:
                continue
            alias = _profile_alias_target(var, profile)
            if (alias and alias not in supplied_directly and alias not in self.claimed
                    and self._try_apply(sr, source, override, alias, value)):
                result.warnings.append(f"applied profile-scoped {var} as {alias} (active profile {profile!r})")

    def _try_apply(self, sr: SourceReport, source: SecretSource, override: bool,
                   var: str, value: str) -> bool:
        """Apply one var through the shared guard chain. True = applied."""
        if not is_valid_env_name(var):
            sr.skipped_invalid.append(var)
            return False
        if var in self.protected or is_launch_only_env_key(var):
            sr.skipped_protected.append(var)
            return False
        if var in self.claimed:
            sr.skipped_claimed.append(var)
            self.report.conflicts.append(f"{var}: kept value from {self.claimed[var]}; "
                                         f"{source.name} also supplies it (first source wins — "
                                         "remove one binding or reorder secrets.sources)")
            return False
        existed = bool(self.env.get(var))
        if existed and not overrides_existing(var, override, self.preserve):
            sr.skipped_existing.append(var)
            return False
        self.env[var] = value
        self.claimed[var] = source.name
        sr.applied.append(var)
        self.report.provenance[var] = AppliedVar(var, source.name, source.shape, overrode_env=existed,
                                                 authoritative=overrides_existing(var, override, self.preserve))
        return True


def preserve_existing_names(secrets_cfg: Optional[dict]) -> frozenset:
    """``secrets.preserve_existing``: names whose pre-existing value no source replaces."""
    raw = secrets_cfg.get("preserve_existing") if isinstance(secrets_cfg, dict) else None
    return frozenset(n.strip() for n in raw if isinstance(n, str) and n.strip()) if isinstance(raw, list) else frozenset()


def overrides_existing(var: str, override: bool, preserve: frozenset) -> bool:
    """Whether a source with *override* (its ``override_existing``) replaces a value *var* already has.
    The one rule startup applies and ``hermes secrets <source> sync`` previews and applies."""
    return override and var not in preserve


def apply_all(secrets_cfg: dict, home_path: Path,
              environ: Optional[MutableMapping[str, str]] = None) -> ApplyReport:
    """Fetch from every enabled source and apply the merged result to ``environ``
    (default ``os.environ``).

    Precedence per env var, most-specific intent first: (1) ``secrets.preserve_existing``
    names always keep a pre-existing value, even against ``override_existing: true``;
    (2) pre-existing .env/shell value, unless the winning source has
    ``override_existing: true``; (3) mapped sources in configured order; (4) bulk
    sources in configured order. First claim wins: a later source carrying the same
    var gets ``skipped_claimed`` plus a conflict warning — never a silent clobber,
    and ``override_existing`` never applies across sources.

    Profile aliasing: under a named profile an applied ``FOO_<PROFILE>``
    (credential-shaped suffixes only) also hydrates canonical ``FOO``, under the
    same guards; disabled with ``secrets.profile_alias: false``.

    1. 2. 3. 4. See #58073.
    See #51447.
    """
    env = environ if environ is not None else os.environ
    report = ApplyReport()
    secrets_cfg = secrets_cfg if isinstance(secrets_cfg, dict) else {}
    enabled = _ordered_enabled_sources(secrets_cfg, scope=hermes_home_key(home_path))
    if not enabled:
        return report

    preserve = preserve_existing_names(secrets_cfg)
    profile = _active_profile_name(home_path) if secrets_cfg.get("profile_alias", True) else ""

    # Mapped outranks bulk regardless of list order.
    ordered = [s for s in enabled if s.shape == "mapped"] + [s for s in enabled if s.shape == "bulk"]

    fetches: list[tuple[SecretSource, dict, FetchResult]] = []
    protected: dict[str, str] = {}  # var → source that protects it
    for source in ordered:
        cfg = _section(secrets_cfg, source.name)
        result = _fetch_with_timeout(source, cfg, home_path, env)
        fetches.append((source, cfg, result))
        try:
            for var in source.protected_env_vars(cfg):
                protected.setdefault(var, source.name)
        except Exception:
            pass

    # An alias never shadows a var some source supplies by its real name.
    supplied_directly = {v for _, _, r in fetches if r.ok for v in r.secrets if isinstance(v, str)}

    applier = _Applier(env, report, protected, preserve)
    for source, cfg, result in fetches:
        applier.apply_source(source, cfg, result, profile, supplied_directly)
    return report
