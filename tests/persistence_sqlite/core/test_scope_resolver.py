"""The host's scope resolver over real SQLite stores: installed once before use, asked again at every use of a handle and
of everything taken from it, and never answered with a local file for an activity that has no home folder."""

from __future__ import annotations

import asyncio
import contextvars
import sqlite3
import threading
from contextlib import closing, suppress
from functools import partial
from pathlib import Path

import pytest

import persistence_assembly as assembly
import session_retention
from persistence import ProfileScope, SessionId, StoreScopeRefused
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.admin import PHYSICAL_ADMIN, AdminUnsupported, StoreAdmin
from persistence.sqlite import SQLiteBackend, _registry
from tests.persistence_sqlite.conftest import profile_home

_ACTIVITY: contextvars.ContextVar[ProfileScope | None] = contextvars.ContextVar("activity", default=None)


class Unbound(RuntimeError):
    """The host's own refusal: no activity is bound."""


def _resolve(profile=None, *, home=None):
    bound = _ACTIVITY.get()
    if bound is None:
        raise Unbound("no activity is bound")
    if profile is not None or home is not None:
        raise PermissionError("an activity cannot name a profile")
    return bound


class activity:
    def __init__(self, scope):
        self._scope = scope

    def __enter__(self):
        self._token = _ACTIVITY.set(self._scope)

    def __exit__(self, *exc):
        _ACTIVITY.reset(self._token)


def folderless(key: str) -> ProfileScope:
    return ProfileScope(profile_dir=None, name="default", store_key=key)


@pytest.fixture
def resolution(monkeypatch):
    """A process that has used no store yet."""
    fresh = assembly._ScopeResolution()
    monkeypatch.setattr(assembly, "_resolution", fresh)
    return fresh


@pytest.fixture
def two_homes(resolution):
    """Two real stores, each holding one session with two messages, and the host's resolver installed."""
    scopes = []
    for name in ("alpha", "beta"):
        home = profile_home(name)
        scopes.append(ProfileScope(profile_dir=home, name=name))
    assembly.set_scope_resolver(_resolve)
    for scope in scopes:
        with activity(scope), assembly.open_persistence(scope) as store:
            store.sessions.create(NewSession(session_id=SessionId("same-id"), source="cli"))
            for number in range(2):
                store.messages.append(SessionId("same-id"), NewMessage(role="tool", content=f"cache/spillover/{number}.txt"))
            store.state_meta.set("owner", scope.name)
    yield tuple(scopes)
    assembly.close_all_stores()


# -- installing ----------------------------------------------------------------------------------


def test_the_resolver_receives_what_the_caller_named_and_its_answer_is_the_scope(resolution):
    asked = []
    answer = folderless("agent-1")
    assembly.set_scope_resolver(lambda profile=None, *, home=None: asked.append((profile, home)) or answer)
    assert assembly.profile_scope() is answer
    assembly.profile_scope("coder")
    assembly.profile_scope(home=Path("/x"))
    assert asked == [(None, None), ("coder", None), (None, Path("/x"))]


def test_a_resolver_is_installed_once(resolution):
    assembly.set_scope_resolver(_resolve)
    with pytest.raises(RuntimeError, match="already"):
        assembly.set_scope_resolver(lambda profile=None, *, home=None: folderless("other"))
    with activity(folderless("agent-1")):
        assert assembly.profile_scope() == folderless("agent-1")


@pytest.mark.parametrize("use", [
    lambda scope: assembly.profile_scope(),
    lambda scope: assembly.open_persistence(scope).close(),
    lambda scope: assembly.store_location(scope),
    lambda scope: assembly.open_store_admin(scope),
], ids=["profile_scope", "open_persistence", "store_location", "open_store_admin"])
def test_a_resolver_cannot_be_installed_once_a_store_was_named(resolution, use):
    use(ProfileScope(profile_dir=profile_home("alpha"), name="alpha"))
    with pytest.raises(RuntimeError, match="before"):
        assembly.set_scope_resolver(_resolve)


@pytest.mark.parametrize("answer", [None, "agent-1", Path("/x")])
def test_an_answer_that_is_not_a_scope_is_refused(resolution, answer):
    assembly.set_scope_resolver(lambda profile=None, *, home=None: answer)
    with pytest.raises(TypeError, match="ProfileScope"):
        assembly.profile_scope()


def test_the_hosts_own_refusal_reaches_the_caller_unchanged(resolution):
    assembly.set_scope_resolver(_resolve)
    with pytest.raises(Unbound):
        assembly.profile_scope()
    with activity(folderless("agent-1")), pytest.raises(PermissionError):
        assembly.profile_scope("coder")


def test_without_a_resolver_a_folderless_scope_opens_nothing(resolution):
    with pytest.raises(StoreScopeRefused):
        assembly.open_persistence(folderless("agent-1"))


# -- retained use --------------------------------------------------------------------------------


def test_an_activity_opens_only_the_store_it_resolves_to(two_homes):
    alpha, beta = two_homes
    with activity(alpha):
        with assembly.open_persistence(alpha) as store:
            assert store.state_meta.get("owner") == "alpha"
        with pytest.raises(StoreScopeRefused):
            assembly.open_persistence(beta)


def test_a_handle_opened_for_one_activity_is_not_bound_by_another(two_homes):
    alpha, beta = two_homes
    with activity(alpha):
        deferred = assembly.open_persistence(alpha)
    with activity(beta), pytest.raises(StoreScopeRefused):
        deferred.ready()
    with activity(alpha):
        assert deferred.state_meta.get("owner") == "alpha"
        deferred.close()


# What an activity can keep from its store, each as the call that uses it later.
_RETAINED = {
    "handle": lambda store: lambda: store.state_meta.get("owner"),
    "repository": lambda store: partial(_use, store.state_meta),
    "bound method": lambda store: partial(store.state_meta.get, "owner"),
    "write": lambda store: partial(store.state_meta.set, "owner", "taken over"),
    "aio view": lambda store: partial(_use_aio_view, store.aio),
    "aio repository": lambda store: partial(_use_aio, store.aio.state_meta),
    "aio step": lambda store: partial(_run, store.aio.call, store.state_meta.get, "owner"),
    "health": lambda store: store.health.probe,
    "comparison": lambda store: partial(store.serves_same_store, store),
    "eager open": lambda store: store.ready,
}


def _use(repository):
    return repository.get("owner")


def _use_aio_view(aio):
    return _run(aio.state_meta.get, "owner")


def _use_aio(repository):
    return _run(repository.get, "owner")


def _run(verb, *args):
    return asyncio.run(_awaited(verb, *args))


async def _awaited(verb, *args):
    return await verb(*args)


@pytest.mark.parametrize("kept", _RETAINED.values(), ids=_RETAINED.keys())
@pytest.mark.parametrize("other", ["another home", "no home", "unbound"])
def test_what_an_activity_kept_refuses_under_any_other(two_homes, kept, other):
    alpha, beta = two_homes
    with activity(alpha):
        store = assembly.open_persistence(alpha)
        use = kept(store)
        use()  # it works where it was taken: the refusal below is the switch's
        store.state_meta.set("owner", "alpha")
    if other == "unbound":
        with pytest.raises(Unbound):
            use()
    else:
        with activity(beta if other == "another home" else folderless(alpha.store_key)), pytest.raises(StoreScopeRefused):
            use()
    with activity(alpha):
        assert store.state_meta.get("owner") == "alpha"
        store.close()


@pytest.mark.parametrize("bound", [False, True], ids=["deferred", "bound"])
def test_a_handles_scope_cannot_be_pointed_at_another_activity(two_homes, bound):
    alpha, beta = two_homes
    with activity(alpha):
        store = assembly.open_persistence(alpha, eager=bound)
        kept = [store.state_meta, store.state_meta.get] if bound else []
    with activity(beta):
        with suppress(AttributeError):
            store.scope = beta
        with pytest.raises(StoreScopeRefused):
            store.state_meta.get("owner")
        for use in kept:
            with pytest.raises(StoreScopeRefused):
                (use if callable(use) else use.get)("owner")
        with pytest.raises(StoreScopeRefused):
            with assembly.open_long_read(store):
                pytest.fail("opened")
    with activity(alpha):
        assert store.scope == alpha and store.state_meta.get("owner") == "alpha"
        assert assembly.store_home_key(store) == alpha.store_key
    store.close()


def test_a_coroutine_made_by_one_activity_refuses_when_another_awaits_it(two_homes):
    alpha, beta = two_homes
    with activity(alpha):
        store = assembly.open_persistence(alpha)
        pending = store.aio.state_meta.get("owner")
    with activity(beta), pytest.raises(StoreScopeRefused):
        asyncio.run(_drive(pending))
    store.close()


async def _drive(pending):
    return await pending


def test_rows_still_streaming_stop_when_the_activity_changes(two_homes):
    alpha, beta = two_homes
    with activity(alpha), assembly.open_persistence(alpha) as store:
        assert len(list(store.messages.spillover_reference_rows())) >= 1
        rows = store.messages.spillover_reference_rows()
        with activity(beta), pytest.raises(StoreScopeRefused):
            next(rows)


def test_a_snapshot_taken_by_one_activity_is_not_entered_by_another(two_homes):
    alpha, beta = two_homes
    with activity(alpha), assembly.open_persistence(alpha) as store:
        snapshot = store.messages.read_snapshot()
        with activity(beta), pytest.raises(StoreScopeRefused):
            with snapshot:
                pytest.fail("entered")
        with store.messages.read_snapshot() as consistent:
            assert store.state_meta.get("owner") == "alpha" and consistent()


# What a caller holds inside an entered snapshot, each as the call that uses it later.
_CHECK_USES = {
    "call": lambda check: lambda: check(),
    "kept call": lambda check: check.__call__,
    "pinned": lambda check: lambda: check.pinned,
}


@pytest.mark.parametrize("kept", _CHECK_USES.values(), ids=_CHECK_USES.keys())
def test_an_entered_snapshots_check_refuses_under_another_activity(two_homes, kept):
    alpha, beta = two_homes
    with activity(alpha), assembly.open_persistence(alpha) as store:
        with store.messages.read_snapshot() as consistent:
            use = kept(consistent)
            assert use() is True
            with activity(beta), pytest.raises(StoreScopeRefused):
                use()
            assert use() is True


def test_a_snapshot_left_under_another_activity_still_ends(two_homes):
    alpha, beta = two_homes
    path = alpha.profile_dir / "state.db"
    with activity(alpha), assembly.open_persistence(alpha) as store:
        # ``refused`` keeps the frames it passed through: only leaving the block ends it, not its collection.
        with activity(alpha), pytest.raises(StoreScopeRefused) as refused:
            with store.messages.read_snapshot() as consistent:
                assert consistent.pinned and store.state_meta.get_many(("owner",)) == ("alpha",)
                _ACTIVITY.set(beta)
                consistent()
        with closing(sqlite3.connect(path)) as other, other:
            other.execute("UPDATE state_meta SET value = 'changed' WHERE key = 'owner'")
        with store.messages.read_snapshot():
            assert store.state_meta.get_many(("owner",)) == ("changed",)  # a new read transaction, not the one left above
        assert refused.tb is not None


def _frames_in_wal(path: Path) -> int:
    """Leave committed frames in the WAL of the closed store at ``path``; returns the store file's size without them."""
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        assert conn.execute("PRAGMA journal_mode=wal").fetchone() == ("wal",)
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, True)
        conn.execute("PRAGMA wal_autocheckpoint=0")
        conn.execute("CREATE TABLE filler (x BLOB)")
        conn.executemany("INSERT INTO filler VALUES (?)", [(b"x" * 4000,) for _ in range(50)])
    return path.stat().st_size


@pytest.mark.parametrize("kept", [
    lambda guard: lambda: guard.wal_checkpoint_passive(),
    lambda guard: guard.wal_checkpoint_passive,
], ids=["guard", "kept method"])
def test_an_entered_repair_guard_changes_nothing_for_another_activity(two_homes, kept):
    alpha, beta = two_homes
    path = alpha.profile_dir / "state.db"
    size = _frames_in_wal(path)
    with activity(alpha), assembly.open_store_admin(alpha, read_only=False).exclusive_repair_guard() as guard:
        checkpoint = kept(guard)
        with activity(beta), pytest.raises(StoreScopeRefused):
            checkpoint()
        assert path.stat().st_size == size
        checkpoint()
        assert path.stat().st_size > size


def test_a_repair_guard_left_under_another_activity_releases_the_file(two_homes):
    alpha, beta = two_homes
    path = alpha.profile_dir / "state.db"
    with activity(alpha), pytest.raises(StoreScopeRefused) as refused:  # kept, so only leaving the block releases it
        with assembly.open_store_admin(alpha, read_only=False).exclusive_repair_guard() as guard:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                _take_write_lock(path)
            _ACTIVITY.set(beta)
            guard.wal_checkpoint_passive()
    _take_write_lock(path)
    assert refused.tb is not None


def _take_write_lock(path: Path) -> None:
    with closing(sqlite3.connect(path, timeout=0.0, isolation_level=None)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("ROLLBACK")


def test_a_repository_refuses_once_its_handle_closed(two_homes):
    alpha, _beta = two_homes
    with activity(alpha):
        store = assembly.open_persistence(alpha)
        repository = store.state_meta
        with assembly.open_persistence(alpha):  # the shared backend stays open
            store.close()
            with pytest.raises(RuntimeError, match="used after close"):
                repository.get("owner")


def test_a_kept_repository_exposes_no_way_around_the_check(two_homes):
    alpha, _beta = two_homes
    with activity(alpha), assembly.open_persistence(alpha) as store:
        for private in ("_store", "_target", "_repository"):
            with pytest.raises(AttributeError):
                getattr(store.state_meta, private)


def test_a_handle_closes_with_no_activity_bound(two_homes):
    alpha, _beta = two_homes
    with activity(alpha):
        store = assembly.open_persistence(alpha)
        store.ready()
    closer = threading.Thread(target=store.close)  # the collected-handle reaper has no activity either
    closer.start()
    closer.join(10)
    assert _registry.stats()["live_generations"] == 0


# -- the other doors -----------------------------------------------------------------------------


@pytest.mark.parametrize("door", [
    lambda scope, path: assembly.open_store_admin(path),
    lambda scope, path: assembly.open_store_admin(path, read_only=False, provider="sqlite"),
    lambda scope, path: assembly.close_stores_under(path.parent),
    lambda scope, path: assembly.open_store_admin(scope),
    lambda scope, path: assembly.open_profile_repair(scope, read_only=True),
    lambda scope, path: assembly.storage_health(scope),
    lambda scope, path: assembly.store_exists(scope),
    lambda scope, path: assembly.store_location(scope),
    lambda scope, path: assembly.open_persistence(scope),
], ids=["admin file", "admin file rw", "close under", "admin scope", "repair scope", "health", "exists", "location", "open"])
def test_an_activity_without_a_home_reaches_no_local_store(two_homes, door):
    alpha, _beta = two_homes
    path = alpha.profile_dir / "state.db"
    before = path.read_bytes()
    with activity(folderless("agent-1")), pytest.raises(StoreScopeRefused):
        door(alpha, path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("target", ["file", "folder", "name"])
def test_an_activity_without_a_home_reads_no_named_target(two_homes, target):
    alpha, _beta = two_homes
    named = {"file": alpha.profile_dir / "state.db", "folder": alpha.profile_dir, "name": "alpha"}[target]
    with activity(folderless("agent-1")), pytest.raises((StoreScopeRefused, PermissionError)):
        with assembly.open_persistence_reader(named):
            pytest.fail("opened")


def test_a_resolver_that_allows_a_named_home_still_gives_a_folderless_activity_no_file(resolution):
    """Core refuses the file itself; it does not rest on the host refusing ``home``."""
    path = profile_home("alpha") / "state.db"
    path.write_bytes(b"")
    assembly.set_scope_resolver(lambda profile=None, *, home=None: folderless("agent-1"))
    with pytest.raises(StoreScopeRefused):
        with assembly.open_persistence_reader(path):
            pytest.fail("opened")
    with pytest.raises(StoreScopeRefused):
        assembly.open_store_admin(path)


def test_a_folderless_store_has_no_file_and_no_physical_admin(two_homes):
    own = folderless("agent-1")
    unsupported = AdminUnsupported(PHYSICAL_ADMIN, "folderless")
    with activity(own):
        assert assembly.store_location(own) is None and assembly.store_home_key(assembly.open_persistence(own)) is None
        assert assembly.open_store_admin(own) == assembly.open_store_admin(own, read_only=False) == unsupported
        assert assembly.open_profile_repair(own, read_only=False) == unsupported


def test_an_admin_handle_refuses_once_its_activity_changed(two_homes):
    alpha, beta = two_homes
    with activity(alpha):
        by_scope = assembly.open_store_admin(alpha)
        repair = assembly.open_profile_repair(alpha, read_only=True)
        assert by_scope.session_row_count() == 1 and by_scope.db_path == alpha.profile_dir / "state.db"
    for other in (beta, folderless("agent-1")):
        with activity(other):
            with pytest.raises(StoreScopeRefused):
                by_scope.session_row_count()
            with pytest.raises(StoreScopeRefused):
                _ = by_scope.db_path
            with pytest.raises(StoreScopeRefused):
                repair.list_gateway_routing_rows()


def test_maintenance_borrows_only_the_activitys_own_store(two_homes):
    alpha, beta = two_homes
    with activity(alpha):
        one = assembly.open_persistence(alpha, eager=True)
    with activity(beta):
        two = assembly.open_persistence(beta, eager=True)
        with assembly.live_stores() as lent:
            assert [store.state_meta.get("owner") for store in lent] == ["beta"]
    with activity(folderless("agent-1")), assembly.live_stores() as lent:
        assert lent == []
    one.close()
    two.close()


def test_a_long_read_stays_on_the_activitys_store(two_homes):
    alpha, beta = two_homes
    with activity(alpha):
        store = assembly.open_persistence(alpha)
    with activity(beta), pytest.raises(StoreScopeRefused):
        with assembly.open_long_read(store):
            pytest.fail("opened")
    store.close()


def test_the_unbound_host_can_shut_every_store(two_homes):
    alpha, _beta = two_homes
    with activity(alpha):
        assembly.open_persistence(alpha, eager=True)
    assert assembly.close_all_stores() == 1


# -- a reader's file -----------------------------------------------------------------------------


@pytest.mark.parametrize("hosted", [False, True], ids=["no resolver", "resolver"])
def test_a_reader_keeps_the_file_its_link_named_when_it_was_acquired(resolution, tmp_path, hosted):
    files = {}
    for name in ("alpha", "beta"):
        scope = ProfileScope(profile_dir=profile_home(name), name=name)
        with closing(SQLiteBackend({scope.hermes_home_key: scope.profile_dir / "state.db"})) as backend:
            backend.open(scope).state_meta.set("owner", name)
        files[name] = scope.profile_dir / "state.db"
    if hosted:
        own = ProfileScope(profile_dir=profile_home("alpha"), name="alpha")
        assembly.set_scope_resolver(lambda profile=None, *, home=None: own)
    link = tmp_path / "state.db"
    link.symlink_to(files["alpha"])
    with assembly.open_persistence_reader(link) as reader:
        link.unlink()
        link.symlink_to(files["beta"])
        assert reader.state_meta.get("owner") == "alpha"
    if hosted:
        with pytest.raises(StoreScopeRefused):
            with assembly.open_persistence_reader(link):
                pytest.fail("opened")
        return
    with assembly.open_persistence_reader(link) as reader:  # the link was really moved
        assert reader.state_meta.get("owner") == "beta"


def test_a_refused_reader_never_resolves_the_path(resolution):
    """The refusal comes first: resolving this path raises its own error."""
    unresolvable = Path("~no-such-user-here/state.db")
    with pytest.raises(RuntimeError, match="home directory"):
        unresolvable.expanduser()
    assembly.set_scope_resolver(lambda profile=None, *, home=None: folderless("agent-1"))
    with pytest.raises(StoreScopeRefused):
        with assembly.open_persistence_reader(unresolvable):
            pytest.fail("opened")


# -- a path is not an authorization --------------------------------------------------------------


@pytest.fixture
def pinned(resolution):
    """Two real stores and a resolver that answers alpha whatever home a caller names."""
    scopes = []
    for name in ("alpha", "beta"):
        scope = ProfileScope(profile_dir=profile_home(name), name=name)
        with closing(SQLiteBackend({scope.hermes_home_key: scope.profile_dir / "state.db"})) as backend:
            store = backend.open(scope)
            store.state_meta.set("owner", name)
            store.sessions.create(NewSession(session_id=SessionId(f"{name}-1"), source="cli"))
            if name == "beta":
                store.sessions.create(NewSession(session_id=SessionId("beta-2"), source="cli"))
        scopes.append(scope)
    assembly.set_scope_resolver(lambda profile=None, *, home=None: scopes[0])
    yield tuple(scopes)
    assembly.close_all_stores()


def _point_at(link: Path, target: Path) -> None:
    link.unlink(missing_ok=True)
    link.symlink_to(target)


def _read_owner(path):
    with assembly.open_persistence_reader(path) as reader:
        return reader.state_meta.get("owner")


_FILE_DOORS = {
    "reader": _read_owner,
    "admin": lambda path: assembly.open_store_admin(path).session_row_count(),
    "admin rw": lambda path: assembly.open_store_admin(path, read_only=False, provider="sqlite").session_row_count(),
}


@pytest.mark.parametrize("named", ["file", "link", "other file"])
@pytest.mark.parametrize("door", _FILE_DOORS.values(), ids=_FILE_DOORS.keys())
def test_a_path_to_another_store_is_refused(pinned, tmp_path, door, named):
    alpha, beta = pinned
    path = beta.profile_dir / "state.db"
    if named == "link":
        _point_at(tmp_path / "state.db", path)
        path = tmp_path / "state.db"
    elif named == "other file":  # in alpha's own folder, but not alpha's store
        path = alpha.profile_dir / "copy.db"
        path.write_bytes((beta.profile_dir / "state.db").read_bytes())
    with pytest.raises(StoreScopeRefused):
        door(path)


def test_a_path_to_the_activitys_own_store_opens_it(pinned, tmp_path):
    alpha, _beta = pinned
    link = tmp_path / "state.db"
    _point_at(link, alpha.profile_dir / "state.db")
    for path in (alpha.profile_dir / "state.db", link):
        assert _read_owner(path) == "alpha"
        assert assembly.open_store_admin(path).session_row_count() == 1


def test_an_admin_opened_by_path_ignores_the_callers_provider(pinned):
    """The store belongs to the profile, so the profile's own configuration names its provider."""
    path = pinned[0].profile_dir / "state.db"
    assert assembly.open_store_admin(path, provider="no-such-provider").session_row_count() == 1
    (pinned[0].profile_dir / "config.yaml").write_text("persistence:\n  provider: configured\n", encoding="utf-8")
    with pytest.raises(ValueError, match="configured"):
        assembly.open_store_admin(path, provider="sqlite")


def test_an_admin_handle_opened_by_path_never_follows_its_link_again(pinned, tmp_path):
    alpha, beta = pinned
    link = tmp_path / "state.db"
    _point_at(link, alpha.profile_dir / "state.db")
    admin = assembly.open_store_admin(link)
    kept = admin.session_row_count
    _point_at(link, beta.profile_dir / "state.db")
    assert admin.session_row_count() == kept() == 1
    assert admin.db_path == alpha.profile_dir / "state.db"


_OWN_DOORS = {
    "store": lambda own: assembly.open_persistence(own).state_meta.get("owner"),
    "reader": lambda own: _read_owner(own.profile_dir),
    "reader file": lambda own: _read_owner(own.profile_dir / "state.db"),
    "admin": lambda own: assembly.open_store_admin(own).session_row_count(),
    "admin file": lambda own: assembly.open_store_admin(own.profile_dir / "state.db").session_row_count(),
    "repair": lambda own: assembly.open_profile_repair(own, read_only=True).list_gateway_routing_rows(),
    "health": lambda own: assembly.storage_health(own).initialized(),
}


@pytest.mark.parametrize("door", _OWN_DOORS.values(), ids=_OWN_DOORS.keys())
def test_a_store_file_that_became_a_link_to_another_store_is_refused(pinned, door):
    alpha, beta = pinned
    _point_at(alpha.profile_dir / "state.db", beta.profile_dir / "state.db")
    with pytest.raises(StoreScopeRefused):
        door(alpha)


@pytest.mark.parametrize("bound", [False, True], ids=["deferred", "bound"])
def test_what_was_opened_before_its_store_file_became_a_link_is_refused(pinned, bound):
    alpha, beta = pinned
    own = alpha.profile_dir / "state.db"
    admin = assembly.open_store_admin(own)
    count = admin.session_row_count
    with assembly.open_persistence_reader(own) as reader:
        uses = [lambda: reader.state_meta.get("owner"), admin.session_row_count, count]
        if bound:
            uses.append(reader.state_meta.get_many)
            uses[-1] = partial(uses[-1], ("owner",))
            assert uses[0]() == "alpha" and count() == 1
        _point_at(own, beta.profile_dir / "state.db")
        for use in uses:
            with pytest.raises(StoreScopeRefused):
                use()


def test_an_admin_handle_takes_no_other_file(pinned, tmp_path):
    """Each verb that is given a path would read or overwrite a store the activity was never asked about."""
    alpha, beta = pinned
    other = beta.profile_dir / "state.db"
    before = other.read_bytes()
    admin = assembly.open_store_admin(alpha, read_only=False)
    uses = {
        "verify_file": lambda: admin.verify_file(other),
        "restore_from": lambda: admin.restore_from(other),
        "backup_to": lambda: admin.backup_to(other),
        "recover_transcripts": lambda: admin.recover_transcripts(other, tmp_path / "out.db"),
        "has_runtime_ledger_rows": lambda: admin.has_runtime_ledger_rows(other),
        "has_runtime_ledger_table": lambda: admin.has_runtime_ledger_table(other),
        "schema_version_of": lambda: admin.schema_version_of(path=other, timeout_s=1),
        "table_names_of": lambda: admin.table_names_of(other, timeout_s=1),
        "state_compat_facts": lambda: admin.state_compat_facts(other),
    }
    takes_a_path = {name for name, verb in vars(StoreAdmin).items() if not name.startswith("_") and any(
        "Path" in str(kind) for part, kind in getattr(verb, "__annotations__", {}).items() if part != "return")}
    assert takes_a_path == set(uses)
    for name, use in uses.items():
        with pytest.raises(StoreScopeRefused, match=name):
            use()
    assert other.read_bytes() == before and not (tmp_path / "out.db").exists()
    assert admin.session_row_count() == 1 and admin.preflight_backup()["path"]


def test_an_activity_closes_only_its_own_store_by_folder(two_homes):
    alpha, beta = two_homes
    with activity(alpha):
        one = assembly.open_persistence(alpha, eager=True)
    with activity(beta):
        two = assembly.open_persistence(beta, eager=True)
        for folder in (alpha.profile_dir, beta.profile_dir.parent):
            with pytest.raises(StoreScopeRefused):
                assembly.close_stores_under(folder)
        assert _registry.stats()["live_generations"] == 2
        assert assembly.close_stores_under(beta.profile_dir) == 1
    one.close()
    two.close()


def test_closing_an_own_store_that_became_a_link_closes_nothing(two_homes):
    alpha, beta = two_homes
    with activity(alpha):
        one = assembly.open_persistence(alpha, eager=True)
    with activity(beta):
        two = assembly.open_persistence(beta, eager=True)
        assert two.state_meta.get("owner") == "beta"
    (held,) = (holder for holder in _registry.live_shared_session_dbs() if holder.db_path == beta.profile_dir / "state.db")
    own = alpha.profile_dir / "state.db"
    own.rename(own.with_name("kept.db"))
    own.symlink_to(beta.profile_dir / "state.db")
    with activity(alpha), suppress(StoreScopeRefused):
        assembly.close_stores_under(alpha.profile_dir)
    assert held._conn is not None, "closing under alpha closed beta's store"
    assert _registry.stats()["live_generations"] == 2
    with activity(alpha), pytest.raises(StoreScopeRefused, match="link"):
        assembly.close_stores_under(alpha.profile_dir)
    with activity(beta):
        assert two.state_meta.get("owner") == "beta"
    own.unlink()
    own.with_name("kept.db").rename(own)
    with activity(alpha):  # the same call closes alpha's store, and only it, once the link is gone
        assert assembly.close_stores_under(alpha.profile_dir) == 1
    assert held._conn is not None and _registry.live_shared_session_dbs() == [held]
    one.close()
    two.close()


@pytest.mark.parametrize("alpha_open", [False, True], ids=["nothing held", "own store held"])
def test_a_link_planted_after_the_check_leads_the_close_nowhere(two_homes, monkeypatch, alpha_open):
    alpha, beta = two_homes
    if alpha_open:
        with activity(alpha):
            assembly.open_persistence(alpha, eager=True)
    with activity(beta):
        assembly.open_persistence(beta, eager=True)
    (held,) = (holder for holder in _registry.live_shared_session_dbs() if holder.db_path == beta.profile_dir / "state.db")
    checked = assembly._ScopeResolution.require

    def then_planted(self, scope):
        checked(self, scope)
        _point_at(alpha.profile_dir / "state.db", beta.profile_dir / "state.db")

    monkeypatch.setattr(assembly._ScopeResolution, "require", then_planted)
    with activity(alpha):
        assert assembly.close_stores_under(alpha.profile_dir) == int(alpha_open)
    assert held._conn is not None and _registry.live_shared_session_dbs() == [held]


def test_the_root_homes_activity_leaves_the_profiles_inside_it_open(two_homes):
    alpha, _beta = two_homes
    root = ProfileScope(profile_dir=alpha.profile_dir.parent.parent, name="default")
    with activity(alpha):
        inner = assembly.open_persistence(alpha, eager=True)
    with activity(root):
        own = assembly.open_persistence(root, eager=True)
        assert _registry.stats()["live_generations"] == 2
        assert assembly.close_stores_under(root.home) == 1
        assert _registry.stats()["live_generations"] == 1
        own.close()
    inner.close()


# -- the maintenance lock ------------------------------------------------------------------------


class _KeepsLock:
    """An admin handle that also keeps the lock it hands out, so only a release frees it, not its collection."""

    def __init__(self, admin):
        self._admin = admin
        self.locks = []

    def __getattr__(self, name):
        return getattr(self._admin, name)

    def try_acquire_auto_maintenance_lock(self):
        self.locks.append(self._admin.try_acquire_auto_maintenance_lock())
        return self.locks[-1]


@pytest.mark.parametrize("switched", [False, True], ids=["same activity", "activity changed"])
def test_a_failed_maintenance_pass_frees_its_lock_and_reports_its_own_error(two_homes, monkeypatch, switched):
    alpha, beta = two_homes

    def fail(*args, **kwargs):
        if switched:
            _ACTIVITY.set(beta)
        raise RuntimeError("the prune failed")

    monkeypatch.setattr(session_retention, "prune_with_cleanup", fail)
    with activity(alpha), assembly.open_persistence(alpha) as store:
        admin = _KeepsLock(assembly.open_store_admin(alpha, read_only=False))
        with activity(alpha):
            result = session_retention.run_auto_prune_and_vacuum(store, admin, store_home=alpha.profile_dir, media_root="")
        assert result["error"] == "the prune failed" and admin.locks[0] is not None
        again = admin.try_acquire_auto_maintenance_lock()
        assert again is not None
        again.release()


def test_a_pass_refused_midway_frees_its_lock_and_reports_the_refusal(two_homes, monkeypatch):
    alpha, beta = two_homes
    monkeypatch.setattr(session_retention, "report_startup_progress", lambda *args, **kwargs: _ACTIVITY.set(beta))
    with activity(alpha), assembly.open_persistence(alpha) as store:
        admin = _KeepsLock(assembly.open_store_admin(alpha, read_only=False))
        with activity(alpha):
            result = session_retention.run_auto_prune_and_vacuum(store, admin, store_home=alpha.profile_dir, media_root="")
        assert "may not use this store" in result["error"]
        assert admin.try_acquire_auto_maintenance_lock() is not None


def test_a_local_admin_still_releases_the_lock_it_is_given_back(resolution):
    """The release older local callers use; under a resolver the admin handle has none."""
    scope = assembly.profile_scope(home=profile_home("alpha"))
    with assembly.open_persistence(scope, eager=True):
        admin = assembly.open_store_admin(scope, read_only=False)
        lock = admin.try_acquire_auto_maintenance_lock()
        assert lock is not None and admin.try_acquire_auto_maintenance_lock() is None
        admin.release_auto_maintenance_lock(lock)
        second = admin.try_acquire_auto_maintenance_lock()
        admin.release_auto_maintenance_lock(lock)  # spent: it frees nothing taken since
        assert second is not None and admin.try_acquire_auto_maintenance_lock() is None
        second.release()


def test_only_the_acquired_lock_can_be_released(two_homes):
    alpha, beta = two_homes
    with activity(alpha):
        admin = assembly.open_store_admin(alpha, read_only=False)
        lock = admin.try_acquire_auto_maintenance_lock()
        assert lock is not None and admin.try_acquire_auto_maintenance_lock() is None
        assert not hasattr(admin, "release_auto_maintenance_lock")
        assert [name for name in dir(lock) if not name.startswith("_")] == ["release"]
    with activity(beta):
        with pytest.raises(StoreScopeRefused):
            admin.try_acquire_auto_maintenance_lock()
        lock.release()
    with activity(alpha):
        second = admin.try_acquire_auto_maintenance_lock()
        lock.release()  # spent: it frees nothing taken since
        assert second is not None and admin.try_acquire_auto_maintenance_lock() is None
        second.release()


# -- local parity --------------------------------------------------------------------------------


def test_without_a_resolver_closing_under_a_folder_closes_every_store_inside_it(resolution):
    homes = [profile_home("alpha"), profile_home("beta")]
    stores = [assembly.open_persistence(assembly.profile_scope(home=home), eager=True) for home in homes]
    assert assembly.close_stores_under(homes[0].parent) == 2
    for store in stores:
        store.close()


def test_without_a_resolver_file_doors_follow_links_and_admin_verbs_take_paths(resolution, tmp_path):
    files = {}
    for name in ("alpha", "beta"):
        with assembly.open_persistence(assembly.profile_scope(home=profile_home(name))) as store:
            store.state_meta.set("owner", name)
        files[name] = store.scope.home / "state.db"
    link = tmp_path / "state.db"
    _point_at(link, files["alpha"])
    admin = assembly.open_store_admin(link)
    assert _read_owner(link) == "alpha" and admin.verify_file(files["beta"])["valid"]
    _point_at(files["alpha"], files["beta"])  # a store file kept elsewhere through a link
    assert _read_owner(files["alpha"]) == _read_owner(link) == _read_owner(files["alpha"].parent) == "beta"
    assert admin.session_row_count() == 0


def test_without_a_resolver_handles_on_several_homes_work_side_by_side_and_are_not_wrapped(resolution):
    one = assembly.open_persistence(assembly.profile_scope(home=profile_home("alpha")))
    two = assembly.open_persistence(assembly.profile_scope(home=profile_home("beta")))
    one.state_meta.set("owner", "alpha")
    two.state_meta.set("owner", "beta")
    kept = one.state_meta
    assert (kept.get("owner"), two.state_meta.get("owner")) == ("alpha", "beta")
    assert one.state_meta is kept is one._bound_store().state_meta
    assert one.scope.store_key == one.scope.hermes_home_key == assembly.store_home_key(one)
    one.close()
    two.close()
