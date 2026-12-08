"""The observed reader over real persistence: assembly, SQLite holder and connection, end to end.

Stores are created by the real writer outside the measured windows. Spies observe and delegate; they
never replace the assembly, the holder or the connection.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

import persistence_assembly
import sqlite_support
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.reader_options import ReaderDatabaseOptions
from persistence.sqlite import _backend as sqlite_backend
from persistence.sqlite import _holder as sqlite_holder
from persistence_assembly import open_persistence, profile_scope


@pytest.fixture
def written_home(tmp_path, monkeypatch):
    """A profile home whose state.db the real writer created and closed, with one session and message."""
    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(NewSession("session-root", "desktop"))
        store.messages.append("session-root", NewMessage("user", "public question"))
    persistence_assembly.close_all_stores()
    return home


def _trace_reader_pragmas(monkeypatch):
    """Delegating spy on the reader helper: records the options and every SQL statement it runs."""
    seen: list[tuple[ReaderDatabaseOptions, list[str]]] = []
    real = sqlite_support.apply_reader_database_pragmas

    def spy(conn, options):
        statements: list[str] = []
        conn.set_trace_callback(statements.append)
        try:
            return real(conn, options)
        finally:
            conn.set_trace_callback(None)
            seen.append((options, statements))

    monkeypatch.setattr(sqlite_holder, "apply_reader_database_pragmas", spy)
    return seen


def _reader_backend(home, options, **kwargs):
    scope = profile_scope(home=home)
    return scope, persistence_assembly._assemble("sqlite", {scope.hermes_home_key: home / "state.db"}, read_only=True,
                                                 reader_options=options, **kwargs)


@pytest.mark.parametrize("journal", ["wal", "delete"])
def test_reader_options_reach_the_real_connection(written_home, monkeypatch, journal):
    if journal == "delete":
        with closing(sqlite3.connect(written_home / "state.db")) as conn:
            conn.execute("PRAGMA journal_mode=DELETE")
    seen = _trace_reader_pragmas(monkeypatch)
    options = ReaderDatabaseOptions(cache_size=-1234, mmap_size=4096, temp_store=2)
    scope, backend = _reader_backend(written_home, options)
    try:
        store = backend.open(scope)
        assert store.sessions.get("session-root") is not None
        conn = backend._holders[scope.hermes_home_key]._conn
        assert conn.execute("PRAGMA cache_size").fetchone()[0] == -1234
        assert conn.execute("PRAGMA temp_store").fetchone()[0] == 2
        assert conn.execute("PRAGMA mmap_size").fetchone()[0] in (0, 4096)  # platform may not map
    finally:
        backend.close()
    (got, statements), = seen
    assert got is options
    assert statements and all(s.split("=")[0] in ("PRAGMA cache_size", "PRAGMA mmap_size", "PRAGMA temp_store")
                              for s in statements)


def test_observer_without_tuning_runs_no_pragma(written_home, monkeypatch):
    seen = _trace_reader_pragmas(monkeypatch)
    scope, backend = _reader_backend(written_home, ReaderDatabaseOptions(None, None, None))
    try:
        assert backend.open(scope).sessions.get("session-root") is not None
    finally:
        backend.close()
    (_, statements), = seen
    assert statements == []


def test_observed_holder_never_calls_home_bound_or_legacy_loader(written_home, monkeypatch):
    """A05 (holder level): with reader options the holder neither binds the home nor reads process config."""
    (written_home / "config.yaml").write_text("database:\n  cache_size: -999\n", encoding="utf-8")
    calls: list[str] = []

    def trap(name):
        def forbidden(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"observed reader called {name}")
        return forbidden

    import hermes_cli.config
    import hermes_cli.config_effective

    monkeypatch.setattr(sqlite_backend, "_home_bound", trap("_home_bound"))
    monkeypatch.setattr(sqlite_holder, "apply_database_pragmas", trap("apply_database_pragmas"))
    monkeypatch.setattr(persistence_assembly, "_provider_for_home", trap("_provider_for_home"))
    monkeypatch.setattr(hermes_cli.config, "load_config_readonly", trap("load_config_readonly"))
    monkeypatch.setattr(hermes_cli.config_effective, "load_user_config_effective", trap("load_user_config_effective"))
    scope, backend = _reader_backend(written_home, ReaderDatabaseOptions(-2345, None, None))
    try:
        assert backend.open(scope).messages.read_activity("session-root")[0].content == "public question"
        assert backend._holders[scope.hermes_home_key]._conn.execute("PRAGMA cache_size").fetchone()[0] == -2345
    finally:
        backend.close()
    assert calls == []


def test_legacy_reader_keeps_home_bound_and_legacy_pragmas(written_home, monkeypatch):
    calls: list[str] = []
    real_bound, real_pragmas = sqlite_backend._home_bound, sqlite_holder.apply_database_pragmas
    monkeypatch.setattr(sqlite_backend, "_home_bound", lambda home: calls.append("_home_bound") or real_bound(home))
    monkeypatch.setattr(sqlite_holder, "apply_database_pragmas",
                        lambda conn, **kw: calls.append("apply_database_pragmas") or real_pragmas(conn, **kw))
    monkeypatch.setattr(sqlite_holder, "apply_reader_database_pragmas",
                        lambda *a, **k: calls.append("reader") or None)
    scope, backend = _reader_backend(written_home, None)
    try:
        assert backend.open(scope).sessions.get("session-root") is not None
    finally:
        backend.close()
    assert calls == ["_home_bound", "apply_database_pragmas"]


def test_writer_and_writer_pool_keep_cutoff_database_tuning(written_home, monkeypatch):
    """A06: the writer and its WAL reader pool still take every legacy setting from the process config."""
    import hermes_cli.config

    cfg = {"database": {"cache_size": -4321, "wal_autocheckpoint": 250, "journal_size_limit": 1048576,
                        "synchronous": "FULL"}}
    monkeypatch.setattr(hermes_cli.config, "load_config_readonly", lambda *a, **k: cfg)
    import hermes_cli.config_effective
    monkeypatch.setattr(hermes_cli.config_effective, "load_user_config_effective", lambda *a, **k: cfg)
    reader_calls: list = []
    monkeypatch.setattr(sqlite_holder, "apply_reader_database_pragmas", lambda *a, **k: reader_calls.append(a))
    with open_persistence(profile_scope(home=written_home)) as store:
        assert store.sessions.get("session-root") is not None
        holder = persistence_assembly._shared[profile_scope(home=written_home).hermes_home_key][0]._holders[
            profile_scope(home=written_home).hermes_home_key]
        conn = holder._conn
        assert conn.execute("PRAGMA cache_size").fetchone()[0] == -4321
        assert conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0] == 250
        assert conn.execute("PRAGMA journal_size_limit").fetchone()[0] == 1048576
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2
        assert store.messages.read_activity("session-root")[0].content == "public question"
    persistence_assembly.close_all_stores()
    assert reader_calls == []


def test_options_are_refused_on_a_writable_store(written_home):
    scope = profile_scope(home=written_home)
    with pytest.raises(ValueError):
        persistence_assembly._assemble("sqlite", {scope.hermes_home_key: written_home / "state.db"}, read_only=False,
                                       reader_options=ReaderDatabaseOptions(1, None, None))
    with pytest.raises(ValueError):
        sqlite_holder.StoreHolder(written_home / "state.db", read_only=False,
                                  reader_options=ReaderDatabaseOptions(1, None, None))


@pytest.mark.parametrize("options", [ReaderDatabaseOptions(10 ** 9, None, None), ReaderDatabaseOptions(None, -1, None),
                                     ReaderDatabaseOptions(None, None, 3), ReaderDatabaseOptions(True, None, None),
                                     ReaderDatabaseOptions("1", None, None)])
def test_reader_helper_admits_only_validated_integers(options):
    with closing(sqlite3.connect(":memory:")) as conn:
        statements: list[str] = []
        conn.set_trace_callback(statements.append)
        with pytest.raises(ValueError):
            sqlite_support.apply_reader_database_pragmas(conn, options)
        assert statements == []


def test_reader_helper_reads_no_config_and_logs_nothing(monkeypatch, caplog):
    import hermes_cli.config

    monkeypatch.setattr(hermes_cli.config, "load_config_readonly",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("config read")))
    caplog.set_level("DEBUG")
    with closing(sqlite3.connect(":memory:")) as conn:
        sqlite_support.apply_reader_database_pragmas(conn, ReaderDatabaseOptions(-64, 0, 1))
        assert conn.execute("PRAGMA cache_size").fetchone()[0] == -64
        assert conn.execute("PRAGMA temp_store").fetchone()[0] == 1
    assert not caplog.records


@pytest.mark.parametrize("state", ["missing", "empty", "corrupt", "old-schema"])
def test_observed_holder_never_creates_heals_or_migrates(tmp_path, state):
    home = tmp_path / "profile"
    home.mkdir()
    path = home / "state.db"
    if state == "empty":
        path.write_bytes(b"")
    elif state == "corrupt":
        path.write_bytes(b"not a sqlite database")
    elif state == "old-schema":
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY)")

    def database_files():
        # The store and its sidecars. (The drift probe's parsed-schema cache under <home>/cache is the holder's
        # baseline, independent of config, and the activity route refuses a zero-size store before any open.)
        return sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes())
                      for p in home.iterdir() if p.name.startswith("state.db"))

    before = database_files()
    scope, backend = _reader_backend(home, ReaderDatabaseOptions(-100, None, None), check_drift=True)
    try:
        with pytest.raises(Exception):
            backend.open(scope).ready()
    finally:
        backend.close()
    assert database_files() == before


# --- the observed entrypoint over a host registration (T4) ------------------------------------

@pytest.fixture
def registered(written_home, monkeypatch):
    from hermes_cli.config_observer import host
    monkeypatch.delenv("HERMES_CONFIG_BACKEND", raising=False)
    monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
    host.stop_observer_host()
    (written_home / "config.yaml").write_text("database:\n  cache_size: -1234\n", encoding="utf-8")
    host.refresh_observer_profile(written_home)
    yield written_home
    host.stop_observer_host()


def test_actual_assembly_pins_provider_and_reader_pragmas_from_one_snapshot(registered, monkeypatch):
    """A04: one bind_reader call gives the backend its provider and the holder its PRAGMAs; a config edit
    after that bind does not reach the handle, and the next handle sees it."""
    from hermes_cli.config_observer import reader as reader_mod
    from persistence_assembly import open_observed_persistence_reader
    bindings = []
    real_bind = reader_mod.bind_reader

    def spy_bind(outcome):
        binding = real_bind(outcome)
        bindings.append(binding)
        return binding

    monkeypatch.setattr(reader_mod, "bind_reader", spy_bind)
    seen = _trace_reader_pragmas(monkeypatch)
    with open_observed_persistence_reader(registered / "state.db") as reader:
        assert reader.sessions.get("session-root") is not None
        (registered / "config.yaml").write_text("database:\n  cache_size: -2345\n", encoding="utf-8")
        assert reader.messages.read_activity("session-root")[0].content == "public question"
        assert reader._bound_store().holder()._conn.execute("PRAGMA cache_size").fetchone()[0] == -1234
    with open_observed_persistence_reader(registered / "state.db") as other:
        assert other._bound_store().holder()._conn.execute("PRAGMA cache_size").fetchone()[0] == -2345
    assert [b.options.cache_size for b in bindings] == [-1234, -2345]
    assert [options for options, _ in seen] == [b.options for b in bindings]
    assert bindings[0].token != bindings[1].token


def test_observed_entrypoint_never_calls_home_bound_or_legacy_loader(registered, monkeypatch):
    """A05 (entrypoint level)."""
    from persistence_assembly import open_observed_persistence_reader
    calls: list[str] = []

    def trap(name):
        def forbidden(*args, **kwargs):
            calls.append(name)
            raise AssertionError(name)
        return forbidden

    import hermes_cli.config
    import hermes_cli.config_effective
    monkeypatch.setattr(sqlite_backend, "_home_bound", trap("_home_bound"))
    monkeypatch.setattr(sqlite_holder, "apply_database_pragmas", trap("apply_database_pragmas"))
    monkeypatch.setattr(persistence_assembly, "_provider_for_home", trap("_provider_for_home"))
    monkeypatch.setattr(hermes_cli.config, "load_config_readonly", trap("load_config_readonly"))
    monkeypatch.setattr(hermes_cli.config_effective, "load_user_config_effective", trap("load_user_config_effective"))
    with open_observed_persistence_reader(registered / "state.db") as reader:
        assert reader.messages.read_activity("session-root")[0].content == "public question"
    assert calls == []


def test_observed_handle_is_lazy_and_close_without_use_binds_nothing(registered, monkeypatch):
    from persistence_assembly import open_observed_persistence_reader
    observed = []
    from hermes_cli.config_observer import host
    real = host.observe_profile
    monkeypatch.setattr(host, "observe_profile", lambda scope: observed.append(scope) or real(scope))
    with open_observed_persistence_reader(registered / "state.db"):
        pass
    assert observed == []


def test_unavailable_config_raises_the_canonical_error_before_any_store_open(registered, monkeypatch):
    from hermes_cli.config_observer.errors import ObserverConfigUnavailable
    from hermes_cli.config_observer.model import Reason
    from persistence_assembly import open_observed_persistence_reader
    (registered / "config.yaml").write_text("database: [broken\n", encoding="utf-8")
    opened = []
    monkeypatch.setattr(sqlite_holder.StoreHolder, "_open_read_only", lambda self: opened.append(1))
    with pytest.raises(ObserverConfigUnavailable) as caught:
        with open_observed_persistence_reader(registered / "state.db") as reader:
            reader.sessions.get("session-root")
    assert caught.value.reason is Reason.USER_INVALID and opened == []


def test_legacy_reader_callers_remain_on_legacy_entrypoint(written_home, monkeypatch):
    """A21: the legacy reader never consults the observer; only the opt-in entrypoint does."""
    from hermes_cli.config_observer import host
    from hermes_cli.config_observer.errors import ObserverConfigUnavailable
    from hermes_cli.config_observer.model import Reason
    from persistence_assembly import open_observed_persistence_reader, open_persistence_reader
    host.stop_observer_host()
    observed = []
    real = host.observe_profile
    monkeypatch.setattr(host, "observe_profile", lambda scope: observed.append(scope) or real(scope))
    with open_persistence_reader(written_home / "state.db") as reader:
        assert reader.sessions.get("session-root") is not None
    assert observed == []
    with pytest.raises(ObserverConfigUnavailable) as caught:
        with open_observed_persistence_reader(written_home / "state.db") as reader:
            reader.sessions.get("session-root")
    assert caught.value.reason is Reason.HOST_UNREGISTERED and len(observed) == 1
