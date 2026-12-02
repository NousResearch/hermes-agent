"""Where the process-wide credential paths meet the secret store port.

The selected secret store (``HERMES_SECRET_STORE``, never from config; one per process, kept until
it restarts: :func:`selected_store_name`) serves every read and write of a profile's ``.env``-style
secrets and ``auth.json`` records that goes through:

- the profile ``.env`` read (:func:`read_profile_env`: the profile secret scope, ``load_env()``,
  every ``load_env_file(<home>/.env)`` reader), and the launch load of that file into
  ``os.environ`` (the ordinary dotenv loader, fenced by :func:`load_profile_dotenv`);
- ``save_env_value`` / ``remove_env_value`` (:func:`route_env_write`);
- the ``auth.json`` store's load and save (:func:`load_auth_store`, :func:`save_auth_store`) and the
  readers that parse the file themselves (:func:`read_auth_json`).

With the local store (the default) every function here is a pass-through to the code that ran
before it existed — the same file, read the same way — so a local install behaves exactly as it
did. With any other store (``files_backed`` false) the profile's local files keep only the store's
bootstrap entries (the names and records it needs to select, address and authenticate itself);
every other name and record is the store's, read from its view and written through it, and no
local entry outside the bootstrap set is ever read in its place.

A named store that is missing or unavailable stops the process (:class:`SecretStoreUnavailable`, a
``SystemExit`` like the config backend's): many readers fail open with ``except Exception``, and
reading the local files instead of the selected store is the silent failure this must not become.

``scripts/check_secret_file_access.py`` rejects new direct ``.env`` / ``auth.json`` access
outside this module and the local backend, with an allowlist for what legitimately stays local.
"""
from __future__ import annotations

import contextvars
import logging
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Optional

from hermes_secret_port.base import SECRET_STORE_ENV, SecretStoreProvider

logger = logging.getLogger(__name__)

ENV_FILENAME = ".env"
AUTH_FILENAME = "auth.json"
#: The ``auth.json`` record that carries the store's top-level metadata (``active_provider`` and
#: the like): everything but the per-provider states, the credential pool and the file's own
#: version stamp.
STORE_META_RECORD = "hermes:store"
#: Record-id prefix of one provider's credential-pool slice.
POOL_RECORD_PREFIX = "pool:"
_LOCAL_STORE_KEYS = ("version", "updated_at")
#: Names that only the launch decides (which home, which administrator scope), in any letter case:
#: never a profile secret, so never a store's.
LAUNCH_ONLY_ENV_NAMES = frozenset({"HERMES_HOME", "HERMES_MANAGED_DIR"})


class SecretStoreUnavailable(SystemExit):
    """The selected secret store cannot serve secrets. A ``SystemExit`` on purpose: serving the
    local files instead of the selected store is exactly the silent failure this must not be."""


_PROVIDERS: dict[str, SecretStoreProvider] = {}
_PROVIDERS_LOCK = threading.Lock()
_RESOLVING = threading.local()  # .name: the store this thread is resolving now
_SELECTION: list[str] = []  # [name] once the process has selected its store
_SELECTION_LOCK = threading.Lock()
_SELECTOR_CHANGES_NOTED: set[str] = set()


def _selector() -> str:
    return os.environ.get(SECRET_STORE_ENV, "").strip().lower() or "local"


def selected_store_name() -> str:
    """The process's secret store (``local`` when unset): ``HERMES_SECRET_STORE`` as the process first
    reads it once its deployment bootstrap has published the ``.env`` layers' selector
    (``hermes_cli.config_backend.deployment_published``), kept for the life of the process.

    A later change of the selector, by a ``.env`` edit a reload publishes, ``save_env_value`` (which
    writes it to the local ``.env``, never to a store) or the process env, applies when Hermes next
    starts, as a change a store makes to its values does: one store serves the whole process, so no
    load, publication or ``auth.json`` save ever runs across two. The change is logged once. A read
    before the bootstrap (an import-time one) is the environment's and fixes nothing."""
    if not _SELECTION:
        from hermes_cli.config_backend import deployment_published
        if not deployment_published():
            return _selector()
        with _SELECTION_LOCK:
            if not _SELECTION:
                # Read only now: a bootstrap that finished since the check above published this.
                _SELECTION.append(_selector())
    name = _SELECTION[0]
    live = _selector()
    if live != name and live not in _SELECTOR_CHANGES_NOTED:
        _SELECTOR_CHANGES_NOTED.add(live)
        logger.warning("%s is now %r: this process keeps the %r secret store it started with; the change "
                       "applies when Hermes restarts", SECRET_STORE_ENV, live, name)
    return name


def _provider_named(name: str) -> SecretStoreProvider:
    provider = _PROVIDERS.get(name)
    if provider is not None:
        return provider
    if getattr(_RESOLVING, "name", None) is not None:
        # Loading a store read a secret (a user plugin's isolation check reading a remote config
        # backend, whose credential is in auth.json), for this store or the one a bootstrap is
        # replacing: the lock below is this thread's own.
        raise SecretStoreUnavailable(
            f"{SECRET_STORE_ENV}={name!r}: loading the secret store {_RESOLVING.name!r} needs a secret "
            "a store would serve (a remote config backend's credential?); install it as a bundled "
            "store or select a file config backend.")
    with _PROVIDERS_LOCK:
        provider = _PROVIDERS.get(name)
        if provider is None:
            _RESOLVING.name = name
            try:
                # One store per process: its plugin is the process home's, never the first caller's profile.
                provider = contextvars.Context().run(_resolve_under_process_home, name)
            except LookupError as exc:
                raise SecretStoreUnavailable(
                    f"{SECRET_STORE_ENV}={name!r}: {exc}. Hermes does not start without its selected "
                    "secret store (it never falls back to the local .env / auth.json).") from None
            finally:
                _RESOLVING.name = None
            _PROVIDERS[name] = provider
    return provider


def _resolve_under_process_home(name: str) -> SecretStoreProvider:
    """Resolve *name* in the caller's fresh, empty context under the process's own (pinned) home:
    no profile override or bound scope applies, and a host that mirrors a served profile into
    ``HERMES_HOME`` still finds the plugin and its ``plugins.isolation`` policy at its own home."""
    from hermes_constants import get_routing_process_hermes_home, set_hermes_home_override
    from hermes_secret_port.base import resolve_secret_store
    # Home only, in this throwaway context: bind_state also binds a secret scope, and a secret read during
    # the resolution would ask for the very store being resolved.
    set_hermes_home_override(get_routing_process_hermes_home())  # health: allow HX016 -- home-only bind, see above
    return resolve_secret_store(name)


def get_secret_store_provider() -> SecretStoreProvider:
    """The provider ``HERMES_SECRET_STORE`` selects; :class:`SecretStoreUnavailable` when missing."""
    return _provider_named(selected_store_name())


def routed_provider() -> Optional[SecretStoreProvider]:
    """The selected provider when it keeps secrets somewhere other than today's files, else None
    (the local store: every caller runs today's file code)."""
    name = selected_store_name()
    if name == "local":
        return None
    provider = _provider_named(name)
    return None if provider.files_backed else provider


def reset_selection_for_tests() -> None:
    """Forget the process's store selection, as a restart does (tests only: each test starts afresh)."""
    with _SELECTION_LOCK:
        _SELECTION.clear()
        _SELECTOR_CHANGES_NOTED.clear()


def reset_for_tests() -> None:
    """Forget the selection, resolved providers and published views (tests only)."""
    reset_selection_for_tests()
    with _PROVIDERS_LOCK:
        _PROVIDERS.clear()
        _BOOTSTRAP_GENERATIONS.clear()
    from hermes_cli import env_loader
    with _PUBLISH_LOCK, env_loader.dotenv_publication_lock():
        _PUBLICATIONS.clear()
        _PUBLISHED_NAMES.clear()
        env_loader._ENV_LAST_WRITE_ORDER.clear()


# --- bootstrap and deployment ------------------------------------------------------------------

def bootstrap_env_names_for(kind: Optional[str]) -> frozenset[str]:
    """The env names the store *kind* (as the ``.env`` layers select it) needs before the first
    secret read, its selector included; just the selector for a kind this build lacks (selection
    refuses it afterwards)."""
    name = (kind or "").strip().lower() or "local"
    if name == "local":
        return frozenset({SECRET_STORE_ENV})
    try:
        return frozenset({SECRET_STORE_ENV}) | _provider_named(name).bootstrap_env_names()
    except SecretStoreUnavailable:
        return frozenset({SECRET_STORE_ENV})


def deployment_env_names() -> frozenset[str]:
    """The selected store's deployment env names (which store, where): never launch residue."""
    provider = routed_provider()
    if provider is None:
        return frozenset()
    return frozenset({SECRET_STORE_ENV}) | provider.deployment_env_names()


def supports_file_tooling() -> bool:
    """Whether tools that copy, back up or restore the ``.env`` / ``auth.json`` files may run."""
    provider = routed_provider()
    return provider is None or provider.supports_file_tooling()


def require_file_tooling(what: str) -> None:
    """Refuse *what* (a tool that copies the secret files) when the store keeps secrets elsewhere."""
    if not supports_file_tooling():
        raise SecretStoreUnavailable(
            f"{what} copies the local .env and auth.json, and the {selected_store_name()!r} secret "
            "store keeps this profile's secrets elsewhere (only its bootstrap entries are on disk). "
            "It is not available with this secret store.")


def _profile_home_of(path: Path, filename: str) -> Optional[Path]:
    """The profile home *path* is the ``filename`` of, or None (another file name, or the
    administrator-managed ``.env``, which is policy on disk and never a store's). Callers hand
    these functions profile files only; a store refuses a home that is not a profile's."""
    path = Path(path)
    if path.name != filename:
        return None
    home = path.parent
    if filename == ENV_FILENAME:
        try:
            from hermes_cli.managed_scope import get_managed_dir
            managed = get_managed_dir()
        except Exception:  # health: allow BLE001 -- no managed scope readable: nothing to exclude
            managed = None
        if managed is not None and Path(managed).resolve(strict=False) == home.resolve(strict=False):
            return None
    return home


# --- .env ----------------------------------------------------------------------------------------

def stays_local(provider: SecretStoreProvider, name: str) -> bool:
    """Whether env *name* stays in the profile's local ``.env`` under *provider* and is never sent
    to it: the store's bootstrap names, and every name Hermes treats as process-global (deployment
    settings, not profile secrets: ``agent.secret_scope._is_global_env``) or as a per-process
    credential a parent injects. The selector itself (in any letter case: Windows env names) is every
    store's bootstrap name."""
    if name.upper() == SECRET_STORE_ENV or name in provider.bootstrap_env_names() or name.upper() in LAUNCH_ONLY_ENV_NAMES:
        return True
    from agent.secret_scope import _is_global_env
    from hermes_cli.env_loader import _SPAWN_CREDENTIAL_KEYS
    return _is_global_env(name) or name in _SPAWN_CREDENTIAL_KEYS


def store_serves_home(home: Path) -> bool:
    """Whether the store's view stands in for *home*'s ``.env`` layer on this host: False while a
    plugin runs the profile elsewhere (``hermes_cli.profiles_run_elsewhere``). Main reads that
    layer as empty there and loads nothing from it, so no store is booted, read or published for
    it either. THE one decision every store read, boot and publication of a home asks; ``.env``
    writes still go to the store, as Hermes's own ``.env`` writers still write a marked home's file
    (its ``auth.json`` stays the file: main reads it, :func:`_routed_auth_home`)."""
    from hermes_cli.profiles_run_elsewhere import home_runs_elsewhere
    return not home_runs_elsewhere(Path(home))


def routed_provider_for(home: Path) -> Optional[SecretStoreProvider]:
    """:func:`routed_provider` when the store serves *home* (:func:`store_serves_home`), else None:
    every reader then runs main's file code for it."""
    provider = routed_provider()
    return provider if provider is not None and store_serves_home(home) else None


def _routed_env_home(env_path: Path, *, write: bool = False) -> tuple[Optional[SecretStoreProvider], Optional[Path]]:
    provider = routed_provider()
    if provider is None:
        return None, None
    home = _profile_home_of(env_path, ENV_FILENAME)
    if home is None or (not write and not store_serves_home(home)):
        return None, None
    return provider, home

_BOOTSTRAP_GENERATIONS = {}
_PROFILE_SNAPSHOT = ContextVar("raw_profile_snapshot", default=None)


@contextmanager
def profile_snapshot(home, snapshot):
    token = _PROFILE_SNAPSHOT.set((Path(home), snapshot))
    try:
        yield
    finally:
        _PROFILE_SNAPSHOT.reset(token)


def bootstrap_generation(home):
    return _BOOTSTRAP_GENERATIONS.get(Path(home), 0)


def live_bootstrap_env(home, provider):
    """Invalidate cached ordinary builders after a local bootstrap credential write."""
    _BOOTSTRAP_GENERATIONS[Path(home)] = bootstrap_generation(home) + 1


class ProfileRead(NamedTuple):
    """A profile ``.env`` as a store that keeps it off disk serves it: the merged values (the file's
    bootstrap names plus the store's view), and the store and snapshot version they came from.
    *store_keys* are the store's names among them (never a bootstrap name) and *home_key* the home's
    key, both decided here so the dotenv loader marks the store's names without calling the store."""
    values: dict[str, str]
    provider: SecretStoreProvider
    home: Path
    version: int
    store_keys: frozenset[str]
    home_key: str


def routed_profile_read(env_path: Path) -> Optional[ProfileRead]:
    """None with the local store (or a file that is not a profile ``.env``, or a home the store does
    not serve); with any other store, the profile's values and the store and snapshot behind them."""
    from agent import secret_scope
    from hermes_constants import hermes_home_key
    provider, home = _routed_env_home(env_path)
    if provider is None or home is None:
        return None
    merged = {k: v for k, v in secret_scope.load_env_file(env_path).items() if stays_local(provider, k)}
    pinned = _PROFILE_SNAPSHOT.get()
    snapshot = pinned[1] if pinned is not None and pinned[0] == Path(home) else provider.current_snapshot(home)
    store_keys = frozenset(k for k in snapshot.env if not stays_local(provider, k))
    merged.update((k, v) for k, v in snapshot.env.items() if k in store_keys)
    return ProfileRead(merged, provider, Path(home), snapshot.version, store_keys, hermes_home_key(home))


def read_profile_env(env_path: Path) -> dict[str, str]:
    """A profile ``.env``'s assignments: ``load_env_file(env_path)`` with the local store; with any
    other store, the local file's bootstrap names plus the store's view of the profile."""
    read = routed_profile_read(env_path)
    if read is None:
        from agent import secret_scope
        return secret_scope.load_env_file(env_path)
    return read.values


def read_env_text(env_path: Path, *, errors: Optional[str] = None) -> str:
    """A profile ``.env``'s text, for the readers that tokenize it themselves:
    ``env_path.read_text(encoding="utf-8-sig", errors=errors)`` with the local store (raising what
    it raises); with any other store, the merged view as dotenv lines."""
    provider, home = _routed_env_home(env_path)
    if provider is None or home is None:
        return Path(env_path).read_text(encoding="utf-8-sig", errors=errors)
    from hermes_cli.config import _quote_env_value
    return "".join(f"{k}={_quote_env_value(v)}\n" for k, v in read_profile_env(env_path).items())


def routed_profile_env(env_path: Path) -> Optional[dict[str, str]]:
    """None with the local store (or a file that is not a profile ``.env``); with any other store,
    :func:`read_profile_env`: for readers that parse the file themselves only when it is the store's."""
    read = routed_profile_read(env_path)
    return None if read is None else read.values


def env_file_exists(env_path: Path) -> bool:
    """``env_path.exists()`` with the local store; with any other store, whether the profile has
    any secret at all (local bootstrap or the store's view)."""
    provider, home = _routed_env_home(env_path)
    if provider is None or home is None:
        return Path(env_path).exists()
    return True  # an authoritative empty profile still occupies the dotenv layer


class _Publication(NamedTuple):
    """A home's store mirror in os.environ: the snapshot version it came from, the values it put
    there, and the order of the load that wrote them (an earlier write never replaces a later one's
    record)."""
    version: int
    values: dict[str, str]
    order: int


#: Home key -> the store's current publication there (:func:`record_profile_publication`).
_PUBLICATIONS: dict[str, _Publication] = {}
#: Home key -> every name the store ever published there, revoked ones too. The dotenv loader adds a
#: name under its lock before it writes the store's value (:func:`mark_store_published`), so a reader
#: that copies ``os.environ`` first and reads this afterwards never sees a store value unmarked. Both
#: maps are replaced, never mutated, so they are read without ``_PUBLISH_LOCK``: publication holds that
#: lock across the loader, which takes the config lock a secret read can already hold.
_PUBLISHED_NAMES: dict[str, frozenset[str]] = {}


def published_env_names(home):
    """Store-owned launch names, including revoked ones: never a frozen-env fallback."""
    from hermes_constants import hermes_home_key
    return set(_PUBLISHED_NAMES.get(hermes_home_key(home), ()))


def mark_store_published(home_key: str, name: str) -> None:
    """For the dotenv loader only, under its lock and before it writes *name* from a store's read."""
    _PUBLISHED_NAMES[home_key] = _PUBLISHED_NAMES.get(home_key, frozenset()) | {name}


def published_env_value(home, name: str) -> Optional[str]:
    """The value the store's current publication in *home* put in ``os.environ`` for *name*: None once
    a reload no longer publishes it (that reload dropped the mirror)."""
    from hermes_constants import hermes_home_key
    cell = _PUBLICATIONS.get(hermes_home_key(home))
    return None if cell is None else cell.values.get(name)

_PUBLISH_LOCK = threading.RLock()


def boot_secret_store(home: Path) -> None:
    """Boot without publishing: the ordinary dotenv loader owns publication."""
    provider = routed_provider_for(Path(home))
    pinned = _PROFILE_SNAPSHOT.get()
    if provider is not None and (pinned is None or pinned[0] != Path(home)):
        provider.boot(Path(home))


def load_profile_dotenv(loader, **kwargs):
    """Serialize the ordinary loader against snapshot publication, not a second loader."""
    from hermes_constants import (
        get_hermes_home, get_hermes_home_override, get_process_hermes_home, get_routing_process_hermes_home)
    from agent.secret_scope import is_multiplex_active
    from agent.safe_worker_policy import worker_config_snapshot
    home = Path(kwargs.get("hermes_home") or get_process_hermes_home())
    if worker_config_snapshot() is not None:
        return loader(**kwargs)
    launch = get_routing_process_hermes_home().resolve()  # the loader's own guard: a host mirroring HERMES_HOME pins it
    if (is_multiplex_active() and get_hermes_home_override() is not None
            and (home.resolve() != launch or get_hermes_home().resolve() != launch)):
        return loader(**kwargs)
    # Selection can be supplied by the local bootstrap file.
    from hermes_cli.config_backend import bootstrap_deployment
    if kwargs.get("home_elsewhere") is None:  # asked once per load: this bootstrap and the loader share it
        from hermes_cli.env_loader import _home_runs_elsewhere
        kwargs["home_elsewhere"] = _home_runs_elsewhere(home)
    bootstrap_deployment(home, kwargs.get("project_env"), home_elsewhere=kwargs["home_elsewhere"])
    provider = routed_provider()
    if provider is None or kwargs["home_elsewhere"]:  # a home run elsewhere: no store boot or publication
        return loader(**kwargs)
    if _PROFILE_SNAPSHOT.get() is not None:
        return loader(**kwargs)
    provider.boot(home)
    return publish(provider.current_snapshot(home), home=home, loader=loader, **kwargs)


def publish(snapshot, *, home, consumer=None, loader=None, **kwargs):
    """Derive every consumer from this captured immutable snapshot, never a later read: a live
    scope's *consumer*, or the ordinary dotenv *loader* (called with *kwargs*) for os.environ. A
    skipped publication returns ``[]``, the dotenv loader's list of the files it loaded."""
    with profile_snapshot(home, snapshot):
        if consumer is not None:
            return consumer(snapshot)
        from hermes_cli.env_loader import dotenv_publication_lock, resolve_home_dotenv
        from hermes_constants import hermes_home_key
        key = hermes_home_key(home)
        with _PUBLISH_LOCK:
            cell = _PUBLICATIONS.get(key)
            if cell is not None and snapshot.version < cell.version:
                return []  # the store already published a newer snapshot here
            served = resolve_home_dotenv(Path(home))
            with dotenv_publication_lock():
                _retire_unserved(cell, served)  # revoked
            # The loader's routed profile load records what it published (record_profile_publication).
            return loader(**kwargs)


def _retire_unserved(cell: Optional[_Publication], served: Mapping[str, str]) -> None:
    """Drop from ``os.environ`` each mirror *cell* recorded that *served* no longer has, while the
    store's load that recorded it is still the name's last dotenv writer and ``os.environ`` still
    holds the recorded value: a value another layer wrote since (managed, project, even with the same
    bytes) is that layer's. The caller holds ``_PUBLISH_LOCK``, then the dotenv publication lock."""
    from hermes_cli.env_loader import dotenv_last_write_order
    for name, value in (cell.values if cell is not None else {}).items():
        if name not in served and dotenv_last_write_order(name) == cell.order and os.environ.get(name) == value:
            os.environ.pop(name, None)


def record_profile_publication(read: ProfileRead, written: Mapping[str, str], order: int) -> None:
    """Record what one routed profile ``.env`` load put in ``os.environ`` as the store's mirror for its
    home, whoever loaded it (a :func:`publish` reload, or ``hermes send``'s direct one). The dotenv
    loader calls this after releasing its own lock and running its credential sanitizer: *order* is
    the load's place in the write order, taken under that lock and stamped on every name any dotenv
    load writes. Recorded: the store's names this load wrote (never a bootstrap name) that it is still
    the last dotenv writer of, where ``os.environ`` still holds them as the sanitizer left them; a name
    another layer has written since, even with the same bytes, is that layer's (the loader already
    marked every store name it wrote as :func:`published_env_names`). A load that wrote before
    the one already recorded does not replace it: it only drops its own writes that record does not own (the newer view does not serve them). Otherwise the previous
    record's names this read no longer serves are retired (:func:`_retire_unserved`). Everything is
    judged under ``_PUBLISH_LOCK`` and then the dotenv publication lock, as :func:`publish` takes them."""
    from hermes_cli.env_loader import dotenv_last_write_order, dotenv_publication_lock
    from hermes_constants import hermes_home_key
    key = hermes_home_key(read.home)
    with _PUBLISH_LOCK, dotenv_publication_lock():
        values = {}
        for name, value in written.items():
            if stays_local(read.provider, name):
                continue
            published = _as_published(name, value)
            if dotenv_last_write_order(name) == order and os.environ.get(name) == published:
                values[name] = published
        cell = _PUBLICATIONS.get(key)
        if cell is not None and cell.order > order:
            for name in values.keys() - cell.values.keys():
                os.environ.pop(name, None)
            return
        _retire_unserved(cell, read.values)
        _PUBLICATIONS[key] = _Publication(read.version, values, order)


def _as_published(name: str, value: str) -> str:
    """*value* as the loader left it in ``os.environ``: its credential sanitizer strips non-ASCII,
    and a revocation compares against what the environment holds."""
    live = os.environ.get(name)
    return live if live is not None and live == value.encode("ascii", "ignore").decode("ascii") else value


def route_env_write(env_path: Path, key: str, value: Optional[str]) -> Optional[bool]:
    """``save_env_value`` (*value* a string) / ``remove_env_value`` (*value* None) for *key* in the
    profile ``.env`` at *env_path*: None when the write is the file's (the local store, or a
    bootstrap name); otherwise the store's write — True when it set the name, or, for a removal,
    whether the view had it."""
    provider, home = _routed_env_home(env_path, write=True)
    if provider is None or home is None or stays_local(provider, key):
        return None
    if value is not None:
        provider.write_view(home, env_set={key: value})
        return True
    had = key in provider.env_view(home)
    provider.write_view(home, env_unset=(key,))  # always: another writer may have set it since the view's poll
    return had


# --- auth.json -------------------------------------------------------------------------------------

def auth_records(store: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """An ``auth.json`` store as records: each provider state under its provider id, each
    credential-pool slice under ``pool:<provider>`` (``{"entries": [...]}``), and the remaining
    top-level metadata under :data:`STORE_META_RECORD`. The file's own version stamp is not a
    record."""
    records: dict[str, dict[str, Any]] = {}
    providers = store.get("providers")
    for pid, state in (providers.items() if isinstance(providers, dict) else ()):
        if isinstance(state, dict):
            records[str(pid)] = state
    pool = store.get("credential_pool")
    for pid, entries in (pool.items() if isinstance(pool, dict) else ()):
        records[POOL_RECORD_PREFIX + str(pid)] = {"entries": entries}
    meta = {k: v for k, v in store.items() if k not in ("providers", "credential_pool", *_LOCAL_STORE_KEYS)}
    if meta:
        records[STORE_META_RECORD] = meta
    return records


def auth_store_from_records(records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The inverse of :func:`auth_records` (no version stamp)."""
    store: dict[str, Any] = {"providers": {}}
    for rid in sorted(records):
        record = records[rid]
        if rid == STORE_META_RECORD:
            store.update((k, v) for k, v in record.items()
                         if k not in ("providers", "credential_pool", *_LOCAL_STORE_KEYS))
        elif rid.startswith(POOL_RECORD_PREFIX):
            store.setdefault("credential_pool", {})[rid[len(POOL_RECORD_PREFIX):]] = record.get("entries", [])
        else:
            store["providers"][rid] = dict(record)
    return store


class _AuthImage(dict):
    """An ``auth.json`` store a load returned for a profile home, under any store. It carries where it
    was read, so its save goes there or nowhere: ``loaded_from`` is (home key, ``id`` of the store it
    read or None for the file, the store records it returned: the save's diff base)."""
    __slots__ = ("loaded_from",)


class AuthRouteChanged(RuntimeError):
    """An ``auth.json`` save refused, nothing written: since its load, the home moved between the
    store and its file (a plugin marked or cleared the profile)."""


def _auth_image(store: dict[str, Any], home: Path, provider: Optional[SecretStoreProvider],
                records: Optional[dict[str, Any]]) -> _AuthImage:
    from hermes_constants import hermes_home_key
    image = _AuthImage(store)
    image.loaded_from = (hermes_home_key(home), None if provider is None else id(provider), records)
    return image


def _routed_auth_home(auth_file: Path) -> tuple[Optional[SecretStoreProvider], Optional[Path]]:
    """The store and home behind a profile ``auth.json``, or ``(None, None)`` for main's file code.
    A home the store does not serve (:func:`store_serves_home`) keeps its file for reads, writes
    and locks alike: main reads that file, so a store write would be invisible to the next read."""
    provider = routed_provider()
    if provider is None:
        return None, None
    home = _profile_home_of(auth_file, AUTH_FILENAME)
    return (provider, home) if home is not None and store_serves_home(home) else (None, None)


def routed_auth_loader(load):
    """Decorates ``hermes_cli.auth._load_auth_store``: resolves the default path (the active
    profile's ``auth.json``) exactly as the loader did, runs the loader on it, and hands its result
    to :func:`load_auth_store`."""
    import functools

    @functools.wraps(load)
    def loader(auth_file: Optional[Path] = None) -> dict[str, Any]:
        if not auth_file:
            import sys
            auth_file = sys.modules["hermes_cli.auth"]._auth_file_path()
        return load_auth_store(auth_file, load(auth_file))
    return loader


def load_auth_store(auth_file: Path, local_store: dict[str, Any]) -> dict[str, Any]:
    """The auth store ``_load_auth_store`` returns: *local_store* (the file as today's loader read
    it) with the local store or for a home the store does not serve; with any other store, the
    file's bootstrap records plus the store's view, every other local record ignored. Either way a
    profile ``auth.json`` comes back as an image of where it was read, so a move between the load
    and its save (a plugin marking or clearing the profile) refuses the save instead of moving it."""
    provider, home = _routed_auth_home(auth_file)
    if provider is None:
        home = _profile_home_of(auth_file, AUTH_FILENAME)
        return local_store if home is None else _auth_image(local_store, home, None, None)
    import copy
    keep = provider.bootstrap_auth_records()
    records = {rid: r for rid, r in provider.auth_view(home).items() if rid not in keep}
    base = copy.deepcopy(records)
    records.update((rid, r) for rid, r in auth_records(local_store).items() if rid in keep)
    store = auth_store_from_records(copy.deepcopy(records))
    for k in _LOCAL_STORE_KEYS:
        if k in local_store:
            store[k] = local_store[k]
    return _auth_image(store, home, provider, base)


def save_auth_store(auth_file: Path, auth_store: dict[str, Any]) -> Optional[dict[str, Any]]:
    """For ``_save_auth_store``: None with the local store (save the whole store to the file as
    today). With any other store, every changed non-bootstrap record is written through the store
    (one write), and the store that remains for the local file — its bootstrap records only — is
    returned for the caller to save. Changes are judged against what the load of *auth_store*
    returned, so a record another writer changed since, which this save never touched, is not
    written back over theirs. :class:`AuthRouteChanged`, nothing written, when the home's side
    (store or file) changed since that load."""
    provider, home, base = _auth_save_route(auth_file, auth_store)
    if provider is None:
        return None
    keep = provider.bootstrap_auth_records()
    records = auth_records(auth_store)
    remote = {rid: r for rid, r in records.items() if rid not in keep}
    if base is None:
        base = provider.auth_view(home)
    changes: dict[str, Any] = {rid: r for rid, r in remote.items() if base.get(rid) != r}
    changes.update((rid, None) for rid in base if rid not in remote)
    if changes:
        provider.write_view(home, auth=changes)
        if isinstance(auth_store, _AuthImage):  # its next save diffs against what this one wrote
            import copy
            auth_store.loaded_from = (auth_store.loaded_from[0], id(provider), copy.deepcopy(remote))
    local = auth_store_from_records({rid: r for rid, r in records.items() if rid in keep})
    for k in _LOCAL_STORE_KEYS:
        if k in auth_store:
            local[k] = auth_store[k]
    return local


def _auth_save_route(auth_file: Path, auth_store: dict[str, Any]
                     ) -> tuple[Optional[SecretStoreProvider], Optional[Path], Optional[dict[str, Any]]]:
    """Where a save of *auth_store* to *auth_file* goes, with its diff base: :func:`_routed_auth_home`,
    which must still be where the image was loaded. A profile marked or cleared between a load and
    its save would otherwise put the store's records in the local file or the
    file's records over the store's. An image with no load of this home behind it (a restore, a
    merge) takes the current route, its base the store's view."""
    provider, home = _routed_auth_home(auth_file)
    loaded = getattr(auth_store, "loaded_from", None)
    target = _profile_home_of(auth_file, AUTH_FILENAME) if loaded is not None else None
    from hermes_constants import hermes_home_key
    if target is None or hermes_home_key(target) != loaded[0]:
        return provider, home, None
    if loaded[1] != (None if provider is None else id(provider)):
        raise AuthRouteChanged(
            f"not saving {AUTH_FILENAME} for {target}: it moved between the secret store and its file "
            "while this update ran; nothing was written, retry the update")
    return provider, home, loaded[2]


def auth_save_routed(auth_store: Any) -> bool:
    """Whether a writer that writes ``auth.json`` itself under the local store must hand *auth_store*
    to ``_save_auth_store`` instead: a store is selected, or the image was loaded from one, whose save
    is then refused there (nothing written) rather than putting the store's records on disk."""
    loaded = getattr(auth_store, "loaded_from", None)
    return routed_provider() is not None or (loaded is not None and loaded[1] is not None)


def auth_json_for_update(auth_file: Path) -> Any:
    """A profile ``auth.json`` for a writer that saves it itself under the local store (Photon), as
    an image of where it was read, so its save is refused rather than moved if the route changes first
    (:func:`auth_save_routed`). The file is parsed first under any store, raising what parsing it
    raises (an absent file is ``{}``; a non-object comes back as is for the caller to refuse): with a
    store selected the result is then ``_load_auth_store``'s, whose tolerant read would turn such a
    file into an empty store that the update's save writes back over it."""
    import json
    path = Path(auth_file)
    raw = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    if not isinstance(raw, dict):
        return raw
    if _routed_auth_home(path)[0] is not None:
        from hermes_cli.auth import _load_auth_store
        return _load_auth_store(path)
    home = _profile_home_of(path, AUTH_FILENAME)
    return _auth_image(raw, home, None, None) if home is not None else raw


def read_auth_json(auth_file: Path) -> Any:
    """A profile ``auth.json`` parsed, for the readers that parse it themselves:
    ``json.loads(auth_file.read_text(encoding="utf-8-sig"))`` with the local store (raising what
    it raises); with any other store, the merged store ``_load_auth_store`` returns."""
    provider, _home = _routed_auth_home(auth_file)
    if provider is None:
        import json
        return json.loads(Path(auth_file).read_text(encoding="utf-8-sig"))
    from hermes_cli.auth import _load_auth_store
    return _load_auth_store(Path(auth_file))


def auth_view_version(auth_file: Path) -> Optional[str]:
    """For caches of a parsed ``auth.json``: None with the local store (the file's own metadata
    is the cache key, as today); with any other store, the store's version of the profile's view
    (``view_version``), which changes whenever a record does where the file never moves."""
    provider, home = _routed_auth_home(auth_file)
    return None if provider is None else provider.view_version(home)


def auth_json_exists(auth_file: Path) -> bool:
    """``auth_file.exists()`` with the local store; with any other store, True (the store always
    has a view: an empty one reads as a store with no records)."""
    provider, _home = _routed_auth_home(auth_file)
    return Path(auth_file).exists() if provider is None else True
