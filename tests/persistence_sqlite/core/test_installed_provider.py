"""Stores without a home folder, served by a provider package that is really installed (a distribution with an entry
point on ``sys.path``): how the host selects it, what one shared backend keeps apart, and that every failure to provide
one refuses instead of opening a local file."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import persistence_assembly as assembly
from hermes_constants import get_hermes_home, pin_process_hermes_home
from hermes_scope import Principal, Scope, carry, current_scope, push_state
from persistence import (
    CapabilityUnsupported,
    ProfileScope,
    SessionId,
    StorageProbe,
    StorageState,
    StoreScopeRefused,
    StoreUnavailable,
)
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.providers import installed_factory
from tests.persistence_sqlite.conftest import profile_home

# A provider over the contract suites' in-memory backend: every declared repository, for real. Its rows live in the
# module, as a remote database's outlive any one backend.
_PROVIDER = """
from tests.contracts._reference import InMemoryBackend

ROWS, BUILT = {}, []


class Backend(InMemoryBackend):
    def __init__(self, stores, read_only, patience):
        super().__init__()
        self.stores, self.read_only, self.patience = dict(stores), read_only, patience
        self._scopes = ROWS
        BUILT.append(self)

    def open(self, scope):
        store = super().open(scope)
        store.read_only = self.read_only
        return store

    def close(self):
        self._closed = True
        self.executor.shutdown(wait=True)


def factory(stores, *, read_only, read_patience_s):
    return Backend(stores, read_only, read_patience_s)
"""


def _by_scope(profile=None, *, home=None):
    """A host's resolver over the bound runtime scope, as a shared deployment writes one."""
    scope = current_scope()
    if scope is None or scope.is_local:
        raise StoreScopeRefused("no agent is bound")
    if profile is not None or home is not None:
        raise StoreScopeRefused("an agent cannot name a profile")
    key = json.dumps([scope.tenant, scope.agent], ensure_ascii=True, separators=(",", ":"))
    return ProfileScope(profile_dir=None, name="default", store_key=key)


def bound(tenant: str, agent: str, actor: str = "ann"):
    return push_state(scope=Scope(tenant, agent, Principal(actor), owner=Principal("ann"), can_administer=False))


@pytest.fixture
def install(tmp_path, monkeypatch):
    """Install a provider package: ``install(name, source, target)`` writes the module and its distribution metadata."""
    made = []

    def _install(name: str, source: str = _PROVIDER, target: str = "factory", package: str = "") -> str:
        module = package or f"provider_{name.replace('-', '_')}"
        site = tmp_path / f"site-{module}"
        info = site / f"{module}-1.0.dist-info"
        info.mkdir(parents=True)
        (site / f"{module}.py").write_text(textwrap.dedent(source), encoding="utf-8")
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {module}\nVersion: 1.0\n", encoding="utf-8")
        (info / "entry_points.txt").write_text(f"[hermes_agent.persistence]\n{name} = {module}:{target}\n", encoding="utf-8")
        monkeypatch.syspath_prepend(str(site))
        made.append(module)
        return module

    yield _install
    for module in made:
        sys.modules.pop(module, None)


def configure(text: str) -> None:
    (get_hermes_home() / "config.yaml").write_text(text, encoding="utf-8")


@pytest.fixture
def host(monkeypatch):
    """``host(config)`` starts a host as one starts itself: it writes the launch home's ``config.yaml``, pins that home
    and installs its resolver, in a process that has used no store yet."""
    monkeypatch.setattr(assembly, "_resolution", assembly._ScopeResolution())
    monkeypatch.setattr(assembly, "_folderless", assembly._FolderlessStores())
    installed_factory.cache_clear()

    def _start(config: str | None, *, pin: bool = True) -> None:
        if config is not None:
            configure(config)
        if pin:
            pin_process_hermes_home(get_hermes_home())
        assembly.set_scope_resolver(_by_scope)

    yield _start
    pin_process_hermes_home(None)
    assembly.close_all_stores()
    assert list(get_hermes_home().rglob("*.db")) == []  # no case here may leave a local store behind


_REMOTE = "persistence:\n  provider: remote-store\n"


@pytest.fixture
def provider(host, install):
    """The installed provider's module, selected by the host's configuration."""
    module = install("remote-store")
    host(_REMOTE)
    return lambda: sys.modules[module]


def seed(content: str) -> None:
    with assembly.open_persistence(assembly.profile_scope(), eager=True) as store:
        store.sessions.create(NewSession(session_id=SessionId("same-id"), source="cli"))
        store.messages.append(SessionId("same-id"), NewMessage(role="user", content=content))
        store.state_meta.set("owner", content)


# -- one backend, many stores --------------------------------------------------------------------


def test_equal_ids_stay_apart_across_tenants_and_agents_on_one_shared_backend(provider):
    owners = [("t1", "a1"), ("t1", "a2"), ("t2", "a1")]
    for tenant, agent in owners:
        with bound(tenant, agent):
            seed(f"{tenant}/{agent}")
    for tenant, agent in owners:
        with bound(tenant, agent), assembly.open_persistence(assembly.profile_scope()) as store:
            assert store.state_meta.get("owner") == f"{tenant}/{agent}"
            assert store.sessions.get(SessionId("same-id")) is not None
            assert store.sessions.count_sessions() == 1
    (backend,) = provider().BUILT
    assert (backend.stores, backend.read_only) == ({}, False)


def test_two_people_on_one_agent_reach_the_one_store(provider):
    with bound("t1", "a1", "ann"):
        store = assembly.open_persistence(assembly.profile_scope())
        store.state_meta.set("k", "shared")
    with bound("t1", "a1", "bob"):
        assert store.state_meta.get("k") == "shared"
        store.close()


def test_what_one_agent_kept_refuses_under_another_and_with_none_bound(provider):
    with bound("t1", "a1"):
        seed("t1/a1")
        store = assembly.open_persistence(assembly.profile_scope())
        repository, verb, aio = store.state_meta, store.state_meta.set, store.aio
        assert repository.get("owner") == "t1/a1"

    def uses():
        yield lambda: store.state_meta
        yield lambda: repository.get("owner")
        yield lambda: verb("owner", "stolen")
        yield lambda: asyncio.run(_awaited(aio, "owner"))

    with bound("t2", "a1"):
        for use in uses():
            with pytest.raises(StoreScopeRefused):
                use()
    for use in uses():
        with pytest.raises(StoreScopeRefused):
            use()
    with bound("t1", "a1"):
        assert asyncio.run(_awaited(aio, "owner")) == "t1/a1"
    store.close()


async def _awaited(aio, key):
    return await aio.state_meta.get(key)


def test_a_worker_thread_needs_the_activity_carried_to_it(provider):
    with bound("t1", "a1"):
        seed("t1/a1")
        store = assembly.open_persistence(assembly.profile_scope())
        with ThreadPoolExecutor(1) as pool:
            with pytest.raises(StoreScopeRefused):
                pool.submit(store.state_meta.get, "owner").result(30)
            assert pool.submit(carry(store.state_meta.get), "owner").result(30) == "t1/a1"
        store.close()


# -- lifecycle -----------------------------------------------------------------------------------


def test_the_backend_outlives_its_handles_and_closes_with_the_process(provider):
    with bound("t1", "a1"):
        seed("first")
        kept = assembly.open_persistence(assembly.profile_scope(), eager=True)
        assert len(provider().BUILT) == 1 and not provider().BUILT[0]._closed
    assert assembly.close_all_stores() == 1 and provider().BUILT[0]._closed
    assert assembly.close_all_stores() == 0
    with bound("t1", "a1"):
        with pytest.raises(RuntimeError):
            kept.state_meta.get("owner")
        with assembly.open_persistence(assembly.profile_scope()) as store:
            assert store.state_meta.get("owner") == "first"
    assert len(provider().BUILT) == 2


def test_provider_close_failure_does_not_leave_local_stores_open(host, install, monkeypatch, tmp_path):
    local = ProfileScope(tmp_path / "local", "default")
    local.home.mkdir()
    remote = _by_scope

    def resolve(profile=None, *, home=None):
        return local if current_scope() is None else remote(profile, home=home)

    def fail_close():
        raise RuntimeError("provider close failed")

    monkeypatch.setattr(sys.modules[__name__], "_by_scope", resolve)
    module = install("remote-store")
    host(_REMOTE)
    with assembly.open_persistence(assembly.profile_scope(), eager=True) as kept:
        kept.state_meta.set("key", "local")
        with bound("t1", "a1"):
            seed("first")
        monkeypatch.setattr(sys.modules[module].BUILT[0], "close", fail_close)
        with pytest.raises(RuntimeError, match="provider close failed"):
            assembly.close_all_stores()
        assert assembly.close_all_stores() == 0


def test_first_uses_that_race_assemble_one_backend(provider):
    ready = threading.Barrier(8)

    def first_use(number):
        with bound("t1", f"a{number}"), assembly.open_persistence(assembly.profile_scope()) as store:
            ready.wait(30)
            store.state_meta.set("owner", str(number))
            return store.state_meta.get("owner")

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(first_use, range(8))) == [str(number) for number in range(8)]
    assert len(provider().BUILT) == 1


def test_a_reader_owns_a_read_only_backend_on_the_current_store(provider):
    with bound("t1", "a1"):
        seed("t1/a1")
        scope = assembly.profile_scope()
        with assembly.open_persistence_reader(scope.profile_dir, patience_s=0.5) as reader:
            assert reader.read_only and reader.scope == scope and reader.state_meta.get("owner") == "t1/a1"
            kept = reader.state_meta
            with bound("t1", "a2"), pytest.raises(StoreScopeRefused):
                kept.get("owner")
        shared, own = provider().BUILT
        assert (own.read_only, own.patience, own._closed, shared._closed) == (True, 0.5, True, False)


def test_health_and_existence_are_the_providers_answers(provider):
    with bound("t1", "a1"):
        scope = assembly.profile_scope()
        assert assembly.store_exists(scope) is False
        seed("t1/a1")
        assert assembly.store_exists(scope) is True
        health = assembly.storage_health(scope)
        assert health.probe().status == "ok"
    with bound("t1", "a2"), pytest.raises(StoreScopeRefused):
        health.probe()


def test_a_reader_never_creates_the_store_it_is_asked_to_open(provider):
    with bound("t1", "a1"):
        with assembly.open_persistence_reader(None) as reader, pytest.raises(StoreUnavailable):
            reader.ready()
        assert assembly.store_exists(assembly.profile_scope()) is False


_ASKED_HEALTH = _PROVIDER + """
from persistence import CapabilityUnsupported, StorageProbe, StorageState, StoreUnavailable


class OutOfReach:
    def storage_state(self): return StorageState.OK
    def initialized(self): raise StoreUnavailable("connection refused")
    def probe(self): return StorageProbe("degraded", "StoreUnavailable")


class Unsupported:
    def initialized(self): raise CapabilityUnsupported("health")
    storage_state = probe = initialized


class Asked(Backend):
    def open(self, scope):
        store = super().open(scope)
        store.health = HEALTH()
        return store


def factory(stores, *, read_only, read_patience_s):
    return Asked(stores, read_only, read_patience_s)
"""


def test_a_store_out_of_reach_is_degraded_and_never_reported_missing(host, install):
    install("remote-store", _ASKED_HEALTH.replace("HEALTH", "OutOfReach"))
    host(_REMOTE)
    with bound("t1", "a1"):
        scope = assembly.profile_scope()
        assert assembly.storage_health(scope).probe() == StorageProbe("degraded", "StoreUnavailable")
        assert assembly.storage_health(scope).storage_state() is StorageState.OK
        with pytest.raises(StoreUnavailable, match="connection refused"):
            assembly.store_exists(scope)


def test_a_provider_without_health_checks_says_so_to_every_question(host, install):
    install("remote-store", _ASKED_HEALTH.replace("HEALTH", "Unsupported"))
    host(_REMOTE)
    with bound("t1", "a1"):
        scope = assembly.profile_scope()
        health = assembly.storage_health(scope)
        for ask in (health.probe, health.storage_state, lambda: assembly.store_exists(scope)):
            with pytest.raises(CapabilityUnsupported, match="health"):
                ask()


def test_the_built_in_stores_numbers_are_not_given_for_an_installed_one(host):
    version, patience = assembly.store_schema_version(), assembly.transcript_write_patience_s()
    assert version > 0 and patience > 0
    host(_REMOTE)  # reading them named no store, so the host may still install its resolver
    with bound("t1", "a1"):
        assert assembly.store_schema_version() is None
        with pytest.raises(CapabilityUnsupported, match="transcript_write_patience"):
            assembly.transcript_write_patience_s()


# -- the eager open ------------------------------------------------------------------------------


def test_an_eager_open_opens_the_reference_backends_store_as_installed(provider):
    """Through the reference backend's own ``ready``: the provider here adds none."""
    with bound("t1", "a1"):
        scope = assembly.profile_scope()
        with assembly.open_persistence(scope, eager=True) as store:
            assert assembly.store_exists(scope) is True
            assert store.sessions.count_sessions() == 0


_OTHER_READY = _PROVIDER + """
from persistence import StoreUnavailable


def refuse():
    raise StoreUnavailable("connection refused")


class Other(Backend):
    def open(self, scope):
        store = super().open(scope)
        store.ready = READY
        return store


def factory(stores, *, read_only, read_patience_s):
    return Other(stores, read_only, read_patience_s)
"""


def test_only_an_eager_open_raises_the_stores_own_error_at_once(host, install):
    install("remote-store", _OTHER_READY.replace("READY", "refuse"))
    host(_REMOTE)
    with bound("t1", "a1"):
        with pytest.raises(StoreUnavailable, match="connection refused"):
            assembly.open_persistence(assembly.profile_scope(), eager=True)
        assembly.open_persistence(assembly.profile_scope()).close()


def test_a_store_without_the_declared_ready_is_refused_at_a_lazy_first_use_too(host, install):
    """Not only by an eager open, after lazy callers have already written to it."""
    install("remote-store", _OTHER_READY.replace("READY", "None"))
    host(_REMOTE)
    with bound("t1", "a1"):
        for door in _every_door():
            with pytest.raises(ValueError, match=r"no ready\(\)"):
                door()
        with assembly.open_persistence(assembly.profile_scope()) as store, pytest.raises(ValueError, match=r"no ready\(\)"):
            store.state_meta.set("k", "v")


# -- selection -----------------------------------------------------------------------------------


def test_opening_imports_nothing_until_the_first_use(provider):
    with bound("t1", "a1"), assembly.open_persistence(assembly.profile_scope()) as store:
        assert "provider_remote_store" not in sys.modules
        store.ready()
        assert "provider_remote_store" in sys.modules


def test_a_home_the_activity_bound_does_not_choose_the_provider(provider, install, tmp_path):
    install("planted", "raise SystemExit('imported')")
    planted = tmp_path / "planted-home"
    planted.mkdir()
    (planted / "config.yaml").write_text("persistence:\n  provider: planted\n", encoding="utf-8")
    with bound("t1", "a1"), push_state(home=str(planted)):
        assert get_hermes_home() == planted
        seed("t1/a1")
    assert len(provider().BUILT) == 1


def _planted_home(install, tmp_path) -> Path:
    """A home whose ``config.yaml`` names an installed provider that ends the process if anything imports it."""
    install("planted", "raise SystemExit('imported')")
    home = tmp_path / "planted-home"
    home.mkdir()
    (home / "config.yaml").write_text("persistence:\n  provider: planted\n", encoding="utf-8")
    return home


@pytest.mark.parametrize("change", ["environment", "pin", "launch file"])
def test_nothing_after_the_resolver_is_installed_changes_the_provider(provider, install, tmp_path, monkeypatch, change):
    """Each change comes before the first store is opened."""
    planted = _planted_home(install, tmp_path)
    if change == "environment":
        monkeypatch.setenv("HERMES_HOME", str(planted))
    elif change == "pin":
        pin_process_hermes_home(planted)
    else:
        configure("persistence:\n  provider: planted\n")
    with bound("t1", "a1"):
        seed("t1/a1")
    assert len(provider().BUILT) == 1


def test_the_pinned_home_selects_the_provider_and_the_environments_does_not(host, install, tmp_path, monkeypatch):
    module = install("remote-store")
    configure(_REMOTE)
    pin_process_hermes_home(get_hermes_home())
    with monkeypatch.context() as env:
        env.setenv("HERMES_HOME", str(_planted_home(install, tmp_path)))
        host(None, pin=False)
    with bound("t1", "a1"):
        seed("t1/a1")
    assert len(sys.modules[module].BUILT) == 1


def test_a_host_that_pinned_no_launch_home_gets_no_store_and_a_later_pin_does_not_help(host, install):
    module = install("remote-store")
    host(_REMOTE, pin=False)
    for _ in range(2):
        with bound("t1", "a1"):
            for door in _every_door():
                with pytest.raises(ValueError, match="pin_process_hermes_home"):
                    door()
        pin_process_hermes_home(get_hermes_home())
    assert module not in sys.modules


def test_a_refused_second_resolver_does_not_choose_again(provider, install, tmp_path):
    pin_process_hermes_home(_planted_home(install, tmp_path))
    with pytest.raises(RuntimeError, match="already"):
        assembly.set_scope_resolver(_by_scope)
    with bound("t1", "a1"):
        seed("t1/a1")
    assert len(provider().BUILT) == 1


_HOST = """
import json, os, sys
from pathlib import Path
import persistence_assembly as assembly
from agent.secret_scope import set_multiplex_active
from hermes_constants import pin_process_hermes_home
from persistence import ProfileScope

launch, planted, pin, steps = sys.argv[1:]
read = set()
sys.addaudithook(lambda event, args: read.add(str(args[0])) if event == "open" and str(args[0]).endswith("config.yaml") else None)
for step in steps.split():
    if step != "pin":
        set_multiplex_active(step == "multiplex")
    elif pin == "environment":
        pin_process_hermes_home("$HERMES_HOME")
        os.environ["HERMES_HOME"] = planted
    elif pin != "unpinned":
        pin_process_hermes_home({"pinned": launch, "empty": "", "blank": " \\t", "empty path": Path("")}[pin])
agent = ProfileScope(profile_dir=None, name="default", store_key="k")
assembly.set_scope_resolver(lambda profile=None, *, home=None: agent)
os.environ["HERMES_HOME"] = planted
try:
    with assembly.open_persistence(assembly.profile_scope(), eager=True) as store:
        store.state_meta.set("owner", "me")
        answer = store.state_meta.get("owner")
except ValueError as refused:
    answer = str(refused)
assembly.close_all_stores()
print(json.dumps([answer, sorted(name for name in sys.modules if name.startswith("provider_")), sorted(read)]))
"""


@pytest.mark.parametrize("steps", ["pin", "pin multiplex", "multiplex pin", "pin multiplex single", "multiplex pin single"])
@pytest.mark.parametrize("pin", ["pinned", "unpinned", "empty", "blank", "empty path", "environment"])
def test_a_real_host_process_opens_the_pinned_choice_or_nothing(install, tmp_path, pin, steps):
    """A process of its own: no fixture stands between the entry point, the pin and the eager open. The home in its
    environment and its working directory both name an installed provider, which only a pin of that home may choose.
    Multiplexing keeps that same home for routing by itself, which is no choice of the host's and takes none away."""
    install("remote-store")
    planted = _planted_home(install, tmp_path)
    launch = tmp_path / "launch-home"
    launch.mkdir()
    (launch / "config.yaml").write_text(_REMOTE, encoding="utf-8")
    (tmp_path / "config.yaml").write_text(_REMOTE, encoding="utf-8")
    path = [str(Path(assembly.__file__).parent), *(str(site) for site in tmp_path.glob("site-*"))]
    env = {**os.environ, "HERMES_HOME": str(launch), "PYTHONPATH": os.pathsep.join(path)}
    ran = subprocess.run([sys.executable, "-c", _HOST, str(launch), str(planted), pin, steps], env=env, cwd=tmp_path,
                         capture_output=True, text=True, timeout=120, check=False)
    assert ran.returncode == 0, ran.stderr
    answer, chosen, read = json.loads(ran.stdout.splitlines()[-1])
    assert read == ([str(launch / "config.yaml")] if pin == "pinned" else [])
    assert chosen == (["provider_remote_store"] if pin == "pinned" else [])
    assert answer == "me" if pin == "pinned" else "pin_process_hermes_home" in answer
    assert list(tmp_path.rglob("*.db")) == []


_REFUSED = {
    "no config file": (None, "cannot read persistence.provider"),
    "broken yaml": ("persistence: [", "cannot read persistence.provider"),
    "no section": ("model: {}\n", "names no persistence.provider"),
    "section is text": ("persistence: remote-store\n", "names no persistence.provider"),
    "blank": ("persistence:\n  provider: ' '\n", "names no persistence.provider"),
    "not text": ("persistence:\n  provider: [remote-store]\n", "names no persistence.provider"),
    "built in": ("persistence:\n  provider: sqlite\n", "keeps a file per home folder"),
    "not installed": ("persistence:\n  provider: missing\n", "unknown persistence provider 'missing' (installed: remote-store)"),
}


def _every_door():
    yield lambda: assembly.open_persistence(assembly.profile_scope(), eager=True)
    yield lambda: assembly.store_exists(assembly.profile_scope())
    yield _read


def _read():
    with assembly.open_persistence_reader(None) as reader:
        reader.ready()


@pytest.mark.parametrize("config, message", _REFUSED.values(), ids=_REFUSED.keys())
def test_a_host_that_names_no_usable_provider_gets_no_store(host, install, config, message):
    module = install("remote-store")
    host(config)
    with bound("t1", "a1"):
        for door in _every_door():
            with pytest.raises(ValueError) as refused:
                door()
            assert message in str(refused.value)
    configure(_REMOTE)  # too late: the choice was made when the host started
    with bound("t1", "a1"), pytest.raises(ValueError):
        seed("t1/a1")
    assert module not in sys.modules


_BROKEN = {
    "import fails": ("raise ImportError('libpq is missing')", "factory", "failed to load: ImportError: libpq is missing"),
    "no such object": ("", "factory", "failed to load: AttributeError"),
    "not callable": ("factory = 7", "factory", "is not a backend factory"),
    "not a backend": ("def factory(stores, **options): return object()", "factory", "not a PersistenceBackend"),
}


@pytest.mark.parametrize("source, target, message", _BROKEN.values(), ids=_BROKEN.keys())
def test_a_provider_that_does_not_load_is_named_and_nothing_replaces_it(host, install, source, target, message):
    install("broken", source, target)
    install("remote-store")
    host("persistence:\n  provider: broken\n")
    with bound("t1", "a1"):
        for door in _every_door():
            with pytest.raises(ValueError) as refused:
                door()
            assert message in str(refused.value)
    assert "provider_remote_store" not in sys.modules


def test_a_name_two_packages_provide_is_refused_and_neither_is_imported(host, install):
    for package in ("first_copy", "second_copy"):
        install("remote-store", package=package)
    host(_REMOTE)
    with bound("t1", "a1"), pytest.raises(ValueError, match="more than one installed package: first_copy.*second_copy"):
        assembly.open_persistence(assembly.profile_scope(), eager=True)
    assert not {"first_copy", "second_copy"} & set(sys.modules)


def test_a_store_the_provider_cannot_reach_raises_its_typed_error(host, install):
    install("remote-store", """
        from persistence import StoreUnavailable

        def factory(stores, *, read_only, read_patience_s):
            raise StoreUnavailable("connection refused")
    """)
    host(_REMOTE)
    with bound("t1", "a1"):
        for door in _every_door():
            with pytest.raises(StoreUnavailable, match="connection refused"):
                door()


def test_a_provider_that_opens_another_scopes_store_is_refused(host, install):
    install("remote-store", _PROVIDER + """
        class Confused(Backend):
            def open(self, scope):
                from persistence import ProfileScope
                return super().open(ProfileScope(profile_dir=None, name="default", store_key="someone-else"))

        def factory(stores, *, read_only, read_patience_s):
            return Confused(stores, read_only, read_patience_s)
    """.replace("\n        ", "\n"))
    host(_REMOTE)
    with bound("t1", "a1"):
        for door in _every_door():
            with pytest.raises(StoreScopeRefused, match="another scope's store"):
                door()


def test_an_installed_provider_changes_nothing_for_a_local_profile(install, monkeypatch):
    """A profile with a folder still takes a built-in provider only, and never imports an installed one."""
    monkeypatch.setattr(assembly, "_resolution", assembly._ScopeResolution())
    module = install("remote-store")
    home = profile_home("alpha")
    (home / "config.yaml").write_text("persistence:\n  provider: remote-store\n", encoding="utf-8")
    with assembly.open_persistence(assembly.profile_scope(home=home)) as store:
        with pytest.raises(ValueError, match="unknown persistence provider 'remote-store'"):
            store.ready()
    (home / "config.yaml").unlink()
    with assembly.open_persistence(assembly.profile_scope(home=home)) as store:
        store.state_meta.set("k", "local")
        assert store.state_meta.get("k") == "local" and (home / "state.db").is_file()
    assert module not in sys.modules
