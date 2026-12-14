"""Process-wide credential routing. Only bootstrap entries stay on disk for a non-file store."""

from __future__ import annotations

import contextvars
import functools
import json
import logging
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

from hermes_constants import hermes_home_key
from . import base
from .base import SECRET_STORE_ENV, SecretStoreProvider, thaw_secret

ENV_FILENAME = ".env"
AUTH_FILENAME = "auth.json"
STORE_META_RECORD = "hermes:store"
POOL_RECORD_PREFIX = "pool:"
LAUNCH_ONLY_ENV_NAMES = frozenset({"HERMES_HOME", "HERMES_MANAGED_DIR"})
_LOCAL_FIELDS = ("version", "updated_at")
_PROVIDERS: dict[str, SecretStoreProvider] = {}
_PROVIDERS_LOCK = threading.Lock()
_RESOLVING = threading.local()
_SELECTION_LOCK = threading.Lock()
_selected = None
_warned = False


class SecretStoreUnavailable(SystemExit):
    """Do not let best-effort readers silently fall back to the local file."""


class AuthRouteChanged(RuntimeError):
    """The loaded image no longer belongs to the destination."""


def selected_store_name() -> str:
    global _selected, _warned
    from hermes_cli.config_backend import deployment_published
    live = os.environ.get(SECRET_STORE_ENV, "").strip().lower() or "local"
    if _selected == live or (_selected is None and not deployment_published()):
        return live
    with _SELECTION_LOCK:
        if _selected is None:
            _selected = live
        elif live != _selected and not _warned:
            _warned = True
            logging.getLogger(__name__).warning("%s changed; keeping %r until restart", SECRET_STORE_ENV, _selected)
        return _selected


def _resolve(name):
    from hermes_constants import get_routing_process_hermes_home, set_hermes_home_override
    set_hermes_home_override(get_routing_process_hermes_home())  # health: allow HX016 -- fresh plugin context, no scope to switch
    return base.resolve_secret_store(name)


def _provider_named(name: str) -> SecretStoreProvider:
    if getattr(_RESOLVING, "active", False):
        raise SecretStoreUnavailable(f"Recursive secret store resolution for {name!r}")
    if name in _PROVIDERS:
        return _PROVIDERS[name]
    with _PROVIDERS_LOCK:
        if name not in _PROVIDERS:
            _RESOLVING.active = True
            try:
                _PROVIDERS[name] = contextvars.Context().run(_resolve, name)
            except LookupError as exc:
                raise SecretStoreUnavailable(f"{SECRET_STORE_ENV}={name!r}: {exc}") from None
            finally:
                _RESOLVING.active = False
        return _PROVIDERS[name]


def get_secret_store_provider() -> SecretStoreProvider:
    return _provider_named(selected_store_name())


def routed_provider() -> SecretStoreProvider | None:
    name = selected_store_name()
    if name == "local":
        return None
    provider = _provider_named(name)
    return None if provider.files_backed else provider


def store_serves_home(home: Path) -> bool:
    from hermes_cli.profiles_run_elsewhere import home_runs_elsewhere
    return not home_runs_elsewhere(Path(home))


def routed_provider_for(home: Path) -> SecretStoreProvider | None:
    provider = routed_provider()
    return provider if provider is not None and store_serves_home(home) else None


def reset_selection_for_tests():
    global _selected, _warned
    _selected, _warned = None, False


def reset_for_tests():
    reset_selection_for_tests()
    _PROVIDERS.clear()
    _PUBLICATIONS.clear()
    _PUBLISHED_NAMES.clear()


def bootstrap_env_names_for(kind: str | None) -> frozenset[str]:
    # A reload cannot change the process store or start resolving a different plugin.
    name = _selected or (kind or "local").strip().lower()
    names = frozenset({SECRET_STORE_ENV})
    return names if name in ("", "local") else names | _provider_named(name).bootstrap_env_names()


def deployment_env_names() -> frozenset[str]:
    provider = routed_provider()
    return frozenset() if provider is None else provider.deployment_env_names() | frozenset({SECRET_STORE_ENV})


def supports_file_tooling() -> bool:
    provider = routed_provider()
    return provider is None or provider.supports_file_tooling()


def require_file_tooling(what: str) -> None:
    if not supports_file_tooling():
        raise SecretStoreUnavailable(f"{what} copies only .env and auth.json; the {selected_store_name()!r} "
                                     "secret store keeps credentials outside those files.")


def stays_local(provider, name: str) -> bool:
    from hermes_cli.env_loader import _SPAWN_CREDENTIAL_KEYS
    from hermes_cli.profile_env import is_global_env
    key = name.upper() if os.name == "nt" else name
    return (name.upper() == SECRET_STORE_ENV or name.upper() in LAUNCH_ONLY_ENV_NAMES
            or key in provider.bootstrap_env_names() or is_global_env(key) or key in _SPAWN_CREDENTIAL_KEYS)


def _env_provider(path):
    if path.name != ENV_FILENAME or (provider := routed_provider_for(path.parent)) is None:
        return None
    from hermes_cli.managed_scope import get_managed_dir
    managed = get_managed_dir()
    return None if managed and hermes_home_key(managed) == hermes_home_key(path.parent) else provider


_PIN: contextvars.ContextVar[tuple[Path, base.SecretSnapshot] | None] = contextvars.ContextVar(
    "profile_secret_snapshot", default=None)


def current_profile_snapshot(home, provider):
    pin = _PIN.get()
    return pin[1] if pin and pin[0] == home else provider.current_snapshot(home)


@contextmanager
def profile_snapshot(home, snapshot=None):
    """Pin all profile and template reads in one operation to a single generation."""
    home = Path(home)
    if snapshot is None:
        provider = routed_provider_for(home)
        if provider is None:
            yield
            return
        snapshot = current_profile_snapshot(home, provider)
    token = _PIN.set((home, snapshot))
    try:
        yield
    finally:
        _PIN.reset(token)


class ProfileRead(NamedTuple):
    values: dict[str, str]
    provider: SecretStoreProvider
    home: Path
    version: int
    store_keys: frozenset[str]
    home_key: str


def routed_profile_read(env_path) -> ProfileRead | None:
    from hermes_cli.profile_env import _load_env_file_raw
    path = Path(env_path)
    provider = _env_provider(path)
    if provider is None:
        return None
    home = path.parent
    snapshot = current_profile_snapshot(home, provider)
    local = {k: v for k, v in _load_env_file_raw(path).items() if stays_local(provider, k)}
    remote = {k: v for k, v in snapshot.env.items() if not stays_local(provider, k)}
    return ProfileRead(local | remote, provider, home, snapshot.version, frozenset(remote), hermes_home_key(home))


def routed_profile_env(env_path):
    read = routed_profile_read(env_path)
    return read.values if read else None


def read_profile_env(env_path):
    from hermes_cli.profile_env import load_env_file
    return load_env_file(env_path)


def read_env_text(env_path, *, errors=None):
    values = routed_profile_env(env_path)
    if values is None:
        return Path(env_path).read_text(encoding="utf-8-sig", errors=errors)
    from hermes_cli.config import _quote_env_value
    return "".join(f"{k}={_quote_env_value(v)}\n" for k, v in values.items())


def env_file_exists(env_path):
    return _env_provider(Path(env_path)) is not None or Path(env_path).exists()


def route_env_write(env_path, key, value) -> bool | None:
    path = Path(env_path)
    provider = _env_provider(path)
    if provider is None or stays_local(provider, key):
        return None
    if value is not None:
        provider.write_view(path.parent, env_set={key: value})
        return True
    present = key in provider.env_view(path.parent)
    provider.write_view(path.parent, env_unset=(key,))
    return present


# Publication order distinguishes equal values installed by different dotenv layers.
_PUBLISH_LOCK = threading.RLock()
_PUBLICATIONS = {}
_PUBLISHED_NAMES = {}


def published_env_names(home):
    return frozenset(_PUBLISHED_NAMES.get(hermes_home_key(home), ()))


def mark_store_published(home_key, name):
    _PUBLISHED_NAMES.setdefault(home_key, set()).add(name)


def published_env_value(home, name):
    if not _PUBLICATIONS:
        return None
    entry = _PUBLICATIONS.get(hermes_home_key(home), (None, {}))[1].get(name)
    return entry[0] if entry else None


def record_store_write(home, name, value):
    from hermes_cli.env_loader import dotenv_last_write_order, dotenv_publication_lock
    key = hermes_home_key(home)
    with dotenv_publication_lock():
        mark_store_published(key, name)
        _PUBLICATIONS.setdefault(key, (-1, {}))[1][name] = (value, dotenv_last_write_order(name))


def boot_secret_store(home):
    provider = routed_provider_for(home)
    if provider is not None:
        provider.boot(Path(home))
    return provider


def load_profile_dotenv(loader, **kwargs):
    home = kwargs["hermes_home"]
    if kwargs["home_elsewhere"] or (provider := boot_secret_store(home)) is None:
        return loader(**kwargs)
    return publish(provider.current_snapshot(home), home=home, loader=loader, **kwargs)


def publish(snapshot, *, home, consumer=None, loader=None, **kwargs):
    with profile_snapshot(home, snapshot):
        if consumer is not None:
            return consumer(snapshot)
        if loader is None:
            raise TypeError("publish requires a loader or consumer")
        with _PUBLISH_LOCK:
            prior = _PUBLICATIONS.get(hermes_home_key(home))
            if prior and prior[0] > snapshot.version:
                return []
            return loader(**kwargs)


def record_profile_publication(read: ProfileRead, written, order):
    """Called with the dotenv lock held, before project and managed overlays."""
    from hermes_cli.env_loader import dotenv_last_write_order
    prior = _PUBLICATIONS.get(read.home_key)
    if prior:
        previous = prior[1]
        for key in previous.keys() - written.keys():
            value, last = previous[key]
            if dotenv_last_write_order(key) == last and os.environ.get(key) == value:
                os.environ.pop(key, None)
    _PUBLICATIONS[read.home_key] = (read.version, {k: (v, order) for k, v in written.items()})


def auth_records(store) -> dict[str, Any]:
    providers = store.get("providers")
    pool = store.get("credential_pool")
    records = {k: v for k, v in providers.items() if isinstance(v, dict)} if isinstance(providers, dict) else {}
    if isinstance(pool, dict):
        records.update({POOL_RECORD_PREFIX + k: {"entries": v} for k, v in pool.items()})
    meta = {k: v for k, v in store.items() if k not in (*_LOCAL_FIELDS, "providers", "credential_pool")}
    if meta:
        records[STORE_META_RECORD] = meta
    return records


def auth_store_from_records(records):
    store = {"providers": {}}
    for key, value in records.items():
        if key == STORE_META_RECORD:
            store.update((k, v) for k, v in value.items() if k not in (*_LOCAL_FIELDS, "providers", "credential_pool"))
        elif key.startswith(POOL_RECORD_PREFIX):
            store.setdefault("credential_pool", {})[key.removeprefix(POOL_RECORD_PREFIX)] = value.get("entries", [])
        else:
            store["providers"][key] = value
    return thaw_secret(store)


class _AuthImage(dict):
    def __init__(self, data, home, provider=None, diff_base=None):
        super().__init__(data)
        self.loaded_from = hermes_home_key(home), id(provider) if provider else None, diff_base


def _auth_provider(path):
    return routed_provider_for(path.parent) if path.name == AUTH_FILENAME else None


def routed_auth_loader(load):
    @functools.wraps(load)
    def loader(auth_file=None):
        if auth_file is None:
            from hermes_cli.auth import _auth_file_path
            auth_file = _auth_file_path()
        return load_auth_store(auth_file, load(auth_file))
    return loader


def load_auth_store(auth_file, local_store):
    path = Path(auth_file)
    if path.name != AUTH_FILENAME:
        return local_store
    provider = _auth_provider(path)
    if provider is None:
        return _AuthImage(local_store, path.parent)
    keep = provider.bootstrap_auth_records()
    base_records = {k: thaw_secret(v) for k, v in provider.auth_view(path.parent).items() if k not in keep}
    local = {k: v for k, v in auth_records(local_store).items() if k in keep}
    store = auth_store_from_records(base_records | local)
    store.update((k, local_store[k]) for k in _LOCAL_FIELDS if k in local_store)
    return _AuthImage(store, path.parent, provider, base_records)


def save_auth_store(auth_file, auth_store):
    path = Path(auth_file)
    provider = _auth_provider(path)
    prior = None
    if isinstance(auth_store, _AuthImage):
        key, identity, prior = auth_store.loaded_from
        if key != hermes_home_key(path.parent) or identity != (id(provider) if provider else None):
            raise AuthRouteChanged("Auth destination changed during update; reload before saving")
    if provider is None:
        return None
    keep = provider.bootstrap_auth_records()
    records = auth_records(auth_store)
    remote = {k: v for k, v in records.items() if k not in keep}
    if prior is None:
        prior = provider.auth_view(path.parent)
    changes = {k: v for k, v in remote.items() if prior.get(k) != v}
    changes.update((k, None) for k in prior.keys() - remote.keys() - keep)
    if changes:
        provider.write_view(path.parent, auth=changes)
        if isinstance(auth_store, _AuthImage):
            auth_store.loaded_from = (hermes_home_key(path.parent), id(provider), thaw_secret(remote))
    local = auth_store_from_records({k: v for k, v in records.items() if k in keep})
    local.update((k, auth_store[k]) for k in _LOCAL_FIELDS if k in auth_store)
    return local


def auth_save_routed(auth_store):
    return routed_provider() is not None or (isinstance(auth_store, _AuthImage) and auth_store.loaded_from[1] is not None)


def auth_json_for_update(auth_file):
    path = Path(auth_file)
    data = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    if not isinstance(data, dict):
        raise ValueError("Expected an auth object; not overwriting the file")
    return load_auth_store(path, data)


def read_auth_json(auth_file):
    path = Path(auth_file)
    if _auth_provider(path) is None:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    from hermes_cli.auth import _load_auth_store
    return _load_auth_store(path)


def auth_view_version(auth_file):
    path = Path(auth_file)
    provider = _auth_provider(path)
    return provider.view_version(path.parent) if provider else None


def auth_json_exists(auth_file):
    return _auth_provider(Path(auth_file)) is not None or Path(auth_file).exists()
