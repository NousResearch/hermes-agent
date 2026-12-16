"""Module-level registry for DashboardAuthProvider instances. Plugins call ``register_provider``
via the plugin context hook at startup; the auth gate iterates ``list_providers()`` and uses
``get_provider`` to dispatch on the session's ``provider`` field.

Storage, the per-profile overlays and the plugin snapshot/restore pair are the shared
:class:`agent.provider_registry.ProviderRegistry`. Registration, lookup and listing keep their own
contract below: names are exact (no normalization), a duplicate raises, and lists keep
registration order.

Every write path admits a provider the same way: ``provider.name`` is read exactly once, must be a
non-empty string, and that string is the registry key from then on. Consumers that advertise,
dispatch on, or record a provider's name use that key (:func:`list_provider_entries` and its filtered
siblings), never a later read of ``provider.name``, which a provider may change after admission.

A name in :data:`BUNDLED_PROVIDER_NAMES` is reserved for the provider class Hermes ships under it, in
the global map and in every per-profile overlay alike. Which class that is, the registry learns from
bundled discovery itself: when discovery imports a bundled ``dashboard_auth`` plugin it records each
provider class that module defines under the reserved name the class declares
(:func:`_record_bundled_module`). Every admission of a reserved name (the plugin hook, the published
``register_provider``, ``register_global_provider``, ``restore_registration``, a per-profile overlay)
must be an instance of exactly a recorded class: compared by identity, so a subclass, a mixin, a
class with another metaclass, a copy loaded from another file, or the same source imported under
another module name does not qualify, and neither does a different shipped class. Through the
plugin context hook, a plugin that is not bundled cannot use a reserved name at all, even with an
instance of a shipped class; a direct caller of ``register_provider``/``register_global_provider``
holding a genuine shipped instance is admitted (the class check is all the registry has). How an
admitted instance was configured the registry does not know, and code running in-process can still
rewrite interpreter state (patch the registry, swap an instance's class); only
``plugins.isolation: host`` keeps plugins out of the process."""
from __future__ import annotations

import logging
import types
import weakref
from typing import List, NamedTuple, Optional

from agent.provider_registry import ProviderRegistry, exact_key
from hermes_constants import hermes_home_key, normalize_scope
from hermes_cli.dashboard_auth.base import DashboardAuthProvider, assert_protocol_compliance

_log = logging.getLogger(__name__)

# Names the providers shipped in ``plugins/dashboard_auth/`` register under. They are reserved for
# those providers even when the bundled provider is not configured.
BUNDLED_PROVIDER_NAMES = frozenset({"basic", "drain-secret", "nous", "self-hosted", "session-token"})
# Reserved name -> the classes bundled discovery imported for it (one per load of the bundled plugin:
# a forced re-discovery imports it afresh, and every earlier load stays recognised while anything,
# such as a registered instance, still holds its class). Weak references compared by identity: a
# ``WeakSet`` would match by the referents' ``==``/``hash``, which a metaclass can redefine.
_shipped_classes: dict[str, list[weakref.ref[type]]] = {}
_registry: ProviderRegistry[DashboardAuthProvider] = ProviderRegistry(
    label="Dashboard-auth", provider_cls=DashboardAuthProvider, logger=_log, normalize=exact_key,
)
# Bound by hand rather than via ``export()``: register/get/list below keep this registry's own
# contract, so only the storage and the snapshot/restore pair come from the shared engine.
_providers = _registry._providers
_scoped_providers = _registry._scoped_providers
_lock = _registry._lock
_target = _registry._target
snapshot_registration = _registry.snapshot_registration


def _merged(scope: Optional[str] = None) -> dict[str, DashboardAuthProvider]:
    """Lock-free merge for callers already holding ``_lock``."""
    providers = dict(_providers)
    providers.update(_scoped_providers.get(hermes_home_key(scope), {}))
    return providers


def _is_shipped_class(name: str, cls: type) -> bool:
    """Whether bundled discovery loaded exactly ``cls`` as the class shipped under the reserved ``name``."""
    with _lock:
        return any(ref() is cls for ref in _shipped_classes.get(name, ()))


def _record_shipped_class(cls: type) -> None:
    """Record ``cls`` as a provider class Hermes ships, under the reserved name its own body declares
    (``name = "nous"``); a class that declares no reserved name is ignored."""
    name = vars(cls).get("name")
    if isinstance(name, str) and name in BUNDLED_PROVIDER_NAMES and issubclass(cls, DashboardAuthProvider):
        with _lock:
            live = [ref for ref in _shipped_classes.get(name, ()) if ref() is not None]
            if not any(ref() is cls for ref in live):
                live.append(weakref.ref(cls))
            _shipped_classes[name] = live


def _record_bundled_module(module: types.ModuleType) -> None:
    """Called by plugin discovery for each bundled ``dashboard_auth`` plugin module it imports: every
    provider class that module defines becomes a shipped class for the reserved name it declares.
    Recorded on import, not on registration, so a bundled provider that registers later (the Nous
    provider swapping in the Webapp's own client) is still recognised."""
    for value in list(vars(module).values()):
        if isinstance(value, type) and value.__module__ == module.__name__:
            _record_shipped_class(value)


def _admit(provider: DashboardAuthProvider, *, allow_reserved: bool = True) -> str:
    """The one stable key ``provider`` registers under. ``provider.name`` is read once here and the
    returned string is used for every later step, so a name that changes between reads cannot pass
    a check as one name and land as another.

    A reserved name is admitted only for an instance of exactly a shipped class, and never with
    ``allow_reserved=False`` (the plugin hook passes that for a plugin that is not bundled). Raises
    ``TypeError`` on protocol violation and ``ValueError`` on a non-string or reserved name."""
    assert_protocol_compliance(type(provider))
    raw = provider.name
    # A plain str, checked as one: a subclass cannot redefine equality, hashing or emptiness.
    key = str.__str__(raw) if isinstance(raw, str) else ""
    if not key:
        raise ValueError(f"dashboard-auth provider .name must be a non-empty string, got {type(raw).__name__}")
    if key in BUNDLED_PROVIDER_NAMES and not (allow_reserved and _is_shipped_class(key, type(provider))):
        raise ValueError(
            f"dashboard-auth provider name {key!r} is reserved for the provider bundled with Hermes; "
            "register this provider under another name")
    return key


def _log_registered(kind: str, name: str, provider: DashboardAuthProvider) -> None:
    _log.info("dashboard-auth: registered %s%r (%s)", kind, name, provider.display_name)


def register_provider(provider: DashboardAuthProvider, *, scope: Optional[str] = None) -> None:
    """Register in the global map, or in ``scope``'s overlay. Raises ``TypeError`` on protocol
    violation, ``ValueError`` on a duplicate name or one that is not a non-empty string."""
    name = _admit(provider)
    with _lock:
        scope = normalize_scope(scope)
        target = _target(scope, create=True)
        effective = target if scope is None else _merged(scope)
        if name in effective:
            raise ValueError(f"dashboard-auth provider already registered: {name!r}")
        target[name] = provider
    _log_registered("provider ", name, provider)


def get_provider(name: str, *, scope: Optional[str] = None) -> Optional[DashboardAuthProvider]:
    """Return the registered provider for ``name``, or None if unknown."""
    with _lock:
        return _merged(scope).get(name)


class ProviderEntry(NamedTuple):
    """A registered provider and its registry key: the one name Hermes advertises, dispatches on and
    records. ``provider.name`` is read once at admission; a later read may answer something else."""
    name: str
    provider: DashboardAuthProvider


def list_provider_entries(*, scope: Optional[str] = None) -> list[ProviderEntry]:
    """Every registration as ``(registry key, provider)``, in registration order."""
    with _lock:
        return [ProviderEntry(name, provider) for name, provider in _merged(scope).items()]


def list_token_entries() -> list[ProviderEntry]:
    """:func:`list_provider_entries` for providers with ``supports_token`` True."""
    return [e for e in list_provider_entries() if getattr(e.provider, "supports_token", False)]


def list_session_entries() -> list[ProviderEntry]:
    """:func:`list_provider_entries` for providers with ``supports_session`` True."""
    return [e for e in list_provider_entries() if getattr(e.provider, "supports_session", True)]


def list_interactive_entries() -> list[ProviderEntry]:
    """:func:`list_session_entries` for providers with ``interactive_login`` True."""
    return [e for e in list_session_entries() if getattr(e.provider, "interactive_login", True)]


def list_providers(*, scope: Optional[str] = None) -> list[DashboardAuthProvider]:
    """All registered providers, in registration order. Name them by :func:`list_provider_entries`."""
    return [e.provider for e in list_provider_entries(scope=scope)]


def list_token_providers() -> list[DashboardAuthProvider]:
    """Providers with ``supports_token`` True, in registration order. The ``token_auth`` seam
    consults only these, so OAuth/password-only providers are never asked to ``verify_token``;
    empty => a token-authable route fails closed (401)."""
    return [e.provider for e in list_token_entries()]


def list_session_providers() -> list[DashboardAuthProvider]:
    """Providers with ``supports_session`` True (interactive cookie sessions); the login page,
    /auth/login and the gate's verify/refresh loops use only these."""
    return [e.provider for e in list_session_entries()]


def list_interactive_providers() -> list[DashboardAuthProvider]:
    """Session providers that offer a sign-in flow (``interactive_login`` True). Every login
    surface — the login page, ``/api/auth/providers``, auto-SSO, native authorize selection and
    chooser, the ``native_pkce`` advertisement — uses these (through :func:`list_interactive_entries`
    wherever a name is shown or sent); the verify/refresh loops keep the session providers, so a
    provisioned-credential provider still authenticates."""
    return [e.provider for e in list_interactive_entries()]


def register_global_provider(provider: DashboardAuthProvider, *, allow_reserved: bool = True) -> str:
    """Register a host-owned provider in the process-global slot (upsert). The registry is shared
    across every profile one dashboard process serves, so these outlive any per-home plugin
    manager: always targets ``_providers`` (never a per-home overlay) and *replaces* a same-name
    entry instead of raising, so a forced plugin re-discovery (e.g. after a password change)
    rotates the provider in place. Pairs with ``unregister_global_provider``.

    Pairs with ``unregister_global_provider`` for teardown of the exact object still current (#91701).
    Returns the registry key (``provider.name`` as read once at admission); raises like
    :func:`register_provider`, except that a same-name entry is replaced. The plugin hook passes
    ``allow_reserved=False`` for a plugin that is not bundled: a reserved name is then refused even
    for a shipped class.
    """
    name = _admit(provider, allow_reserved=allow_reserved)
    with _lock:
        _providers[name] = provider
    _log_registered("global provider ", name, provider)
    return name


def unregister_global_provider(name: str, provider: DashboardAuthProvider) -> bool:
    """Remove a global registration if ``provider`` is still current (a stale handle whose
    provider was already replaced never clears the live one)."""
    with _lock:
        if _providers.get(name) is provider:
            _providers.pop(name, None)
            return True
    return False


def restore_registration(
    name: str, current: DashboardAuthProvider, previous: Optional[DashboardAuthProvider], *,
    scope: Optional[str] = None,
) -> bool:
    """Put ``previous`` back under ``name`` if ``current`` is still installed there (``None``
    removes the entry). A reserved ``name`` is only ever restored to an instance of a shipped class."""
    if previous is not None and name in BUNDLED_PROVIDER_NAMES and not _is_shipped_class(name, type(previous)):
        _log.warning("dashboard-auth: refusing to restore a provider that is not the bundled one under the "
                     "reserved name %r", name)
        return False
    return _registry.restore_registration(name, current, previous, scope=scope)


clear_providers = _registry.reset_for_tests  # Test-only: drop all registrations (recorded shipped classes stay).
