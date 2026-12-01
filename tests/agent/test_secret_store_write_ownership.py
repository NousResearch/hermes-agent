"""A store owns a value it published only while its load is still the name's last dotenv writer.

A routed profile load records the store's values it put in ``os.environ`` so a later reload can
retire the ones the store revoked. The record compared bytes only: a managed or project layer that
wrote the same bytes afterwards lost its value when the store revoked the name. And two loads of one
home could record out of order: a load that wrote a key and recorded after a newer load (whose view no
longer had the key) changed nothing, leaving the key in ``os.environ`` owned by no record, where a
scoped miss still read it. Every dotenv write now stamps its load's order on the name, and ownership,
retirement and a stale load's cleanup are judged against it under one lock order (publication lock,
then the dotenv lock).
"""

import os
import threading

import pytest

from agent import secret_scope
from hermes_cli import env_loader
from hermes_secret_port import routing
from tests.conformance.secrets.reference_view import MemoryViewProvider

KEY = "ROTATED_API_KEY"
OTHER = "LATER_API_KEY"


@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    for name in (KEY, OTHER):
        monkeypatch.setenv(name, "unset-by-the-fixture")
        monkeypatch.delenv(name)
    provider = MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    yield provider, home
    routing.reset_for_tests()


def _serve(provider, home, env):
    provider._remote(home)["env"] = dict(env)
    provider._remote(home)["version"] += 1
    provider.refresh(home)


def _direct_load(home):
    env_loader._load_dotenv_with_fallback(home / ".env", override=True)


def _layer(path, text, **kind):
    path.write_text(text, encoding="utf-8")
    env_loader._load_dotenv_with_fallback(path, override=True, **kind)


def _hold_sanitizer_for(monkeypatch, thread_box):
    """The sanitizer runs after a load's writes and before its record: hold it for one thread."""
    sanitize = env_loader._sanitize_loaded_credentials
    wrote, release = threading.Event(), threading.Event()

    def held():
        if threading.current_thread() is thread_box[0]:
            wrote.set()
            assert release.wait(10)
        sanitize()

    monkeypatch.setattr(env_loader, "_sanitize_loaded_credentials", held)
    return wrote, release


def _run_held(monkeypatch, load, meanwhile):
    box = [None]
    wrote, release = _hold_sanitizer_for(monkeypatch, box)
    errors = []

    def run():
        try:
            load()
        except BaseException as exc:  # reported below
            errors.append(exc)

    box[0] = threading.Thread(target=run, daemon=True)
    box[0].start()
    try:
        assert wrote.wait(10)
        meanwhile()
    finally:
        release.set()
        box[0].join(10)
    assert not errors and not box[0].is_alive()


def test_a_managed_value_written_after_the_stores_survives_its_revocation(store, tmp_path):
    provider, home = store
    _serve(provider, home, {KEY: "same"})
    _direct_load(home)
    _layer(tmp_path / "managed.env", f"{KEY}=same\n", managed=True)
    _serve(provider, home, {})
    _direct_load(home)
    assert os.environ.get(KEY) == "same"


@pytest.mark.platforms("windows")
def test_a_managed_value_in_another_letter_case_is_the_same_variable_on_windows(store, tmp_path):
    """On Windows ``rotated_api_key`` and ``ROTATED_API_KEY`` are one variable: the managed write in
    another letter case is still the name's last writer."""
    provider, home = store
    _serve(provider, home, {KEY: "same"})
    _direct_load(home)
    _layer(tmp_path / "managed.env", f"{KEY.lower()}=same\n", managed=True)
    _serve(provider, home, {})
    _direct_load(home)
    assert os.environ.get(KEY) == "same"


def test_a_managed_write_during_a_store_reload_is_never_the_stores(store, tmp_path, monkeypatch):
    """The managed layer writes the same bytes between a store reload's writes and its record."""
    provider, home = store
    _serve(provider, home, {KEY: "same"})
    _direct_load(home)
    _serve(provider, home, {})  # revoked: the reload below writes nothing for KEY and retires it
    _run_held(monkeypatch, lambda: _direct_load(home),
              lambda: _layer(tmp_path / "managed.env", f"{KEY}=same\n", managed=True))
    assert os.environ.get(KEY) == "same"


def test_a_store_reload_that_a_managed_write_overtook_never_owns_the_name(store, tmp_path, monkeypatch):
    provider, home = store
    _serve(provider, home, {KEY: "same"})
    _run_held(monkeypatch, lambda: _direct_load(home),
              lambda: _layer(tmp_path / "managed.env", f"{KEY}=same\n", managed=True))
    assert routing.published_env_value(home, KEY) is None
    _serve(provider, home, {})
    _direct_load(home)
    assert os.environ.get(KEY) == "same"


def test_a_stale_load_recorded_after_a_newer_one_leaves_no_unowned_key(store, monkeypatch):
    provider, home = store
    _serve(provider, home, {KEY: "from-the-older-view"})

    def newer_load():
        _serve(provider, home, {OTHER: "from-the-newer-view"})
        _direct_load(home)

    _run_held(monkeypatch, lambda: _direct_load(home), newer_load)
    assert os.environ.get(OTHER) == "from-the-newer-view"
    assert KEY not in os.environ
    with secret_scope.set_secret_scope(secret_scope.build_profile_secret_scope(home), profile_home=home):
        assert secret_scope.get_secret(KEY) is None


@pytest.mark.parametrize("layer", ["project", "managed"])
def test_a_layer_value_written_after_the_stores_survives_publish_revoking_it(store, tmp_path, monkeypatch, layer):
    """publish() retires a revoked mirror before its loader runs: never a value another layer wrote
    since, even with the same bytes (a managed value is also in the layers it resolves; a project
    value is not)."""
    provider, home = store
    _serve(provider, home, {KEY: "same"})
    routing.load_profile_dotenv(lambda **_kwargs: _direct_load(home), hermes_home=home)
    if layer == "managed":
        from hermes_cli import managed_scope
        managed_dir = tmp_path / "managed"
        managed_dir.mkdir()
        monkeypatch.setattr(managed_scope, "get_managed_dir", lambda: managed_dir)
        _layer(managed_dir / ".env", f"{KEY}=same\n", managed=True)
    else:
        _layer(tmp_path / "project.env", f"{KEY}=same\n", project=True)
    _serve(provider, home, {})
    routing.publish(provider.current_snapshot(home), home=home, loader=lambda: _direct_load(home))
    assert os.environ.get(KEY) == "same"


def test_publications_reloads_and_lock_holders_never_deadlock(store, tmp_path):
    """publish() (publication lock, then the dotenv lock through its loader), direct reloads (the
    dotenv lock, then the publication lock and the dotenv lock again to record), layer loads and a
    holder of the dotenv lock reading the record (launch_profile_policy's capture) all finish."""
    provider, home = store
    managed = tmp_path / "managed.env"
    managed.write_text(f"{KEY}=managed\n", encoding="utf-8")
    rounds = 40

    def publications():
        for index in range(rounds):
            _serve(provider, home, {KEY: f"store-{index}"} if index % 2 else {OTHER: f"store-{index}"})
            routing.load_profile_dotenv(lambda **_kwargs: _direct_load(home), hermes_home=home)

    def reloads():
        for _ in range(rounds):
            _direct_load(home)

    def layers():
        for _ in range(rounds):
            env_loader._load_dotenv_with_fallback(managed, override=True, managed=True)

    def holders():
        for _ in range(rounds):
            with env_loader.dotenv_publication_lock():
                routing.published_env_names(home)

    threads = [threading.Thread(target=work, daemon=True) for work in (publications, reloads, layers, holders)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert not any(thread.is_alive() for thread in threads)


def test_a_name_a_layer_overtook_is_still_never_a_frozen_launch_fallback(store, tmp_path, monkeypatch):
    """The launch env is captured while a store reload holds before recording, and a managed load then
    writes the same bytes: the frozen copy is the store's value all the same, so once the managed line
    is gone and the store revokes the name, the launch scope must not serve it."""
    from tui_gateway import launch_profile_policy
    provider, home = store
    _serve(provider, home, {KEY: "same"})
    managed = tmp_path / "managed.env"

    def capture_then_managed():
        launch_profile_policy.capture_launch_env()
        _layer(managed, f"{KEY}=same\n", managed=True)

    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    _run_held(monkeypatch, lambda: _direct_load(home), capture_then_managed)
    managed.write_text("", encoding="utf-8")
    _serve(provider, home, {})
    _direct_load(home)
    assert KEY not in launch_profile_policy._build_launch_secret_scope(home)


def test_the_sanitizer_never_writes_a_cleaned_store_value_over_a_newer_write(store, tmp_path, monkeypatch):
    """The store published a credential with a non-ASCII character; its load's sanitizer read it,
    and a managed load wrote its own value before the cleaned copy went back."""
    provider, home = store
    _serve(provider, home, {KEY: "t\u00f6ken"})
    managed = tmp_path / "managed.env"
    managed.write_text(f"{KEY}=managed-value\n", encoding="utf-8")
    suffixes = env_loader._CREDENTIAL_SUFFIXES
    held, reading, release = [None], threading.Event(), threading.Event()

    class HoldWhileSanitizing(tuple):
        def __iter__(self):  # first consulted for a name the sanitizer is about to clean
            if threading.current_thread() is held[0] and not reading.is_set():
                reading.set()
                assert release.wait(10)
            return super().__iter__()

    monkeypatch.setattr(env_loader, "_CREDENTIAL_SUFFIXES", HoldWhileSanitizing(suffixes))
    held[0] = threading.Thread(target=lambda: _direct_load(home), daemon=True)
    held[0].start()
    writer = threading.Thread(target=lambda: env_loader._load_dotenv_with_fallback(
        managed, override=True, managed=True), daemon=True)
    try:
        assert reading.wait(10)
        writer.start()
        writer.join(0.5)  # lets an unfenced write land while the sanitizer holds the value it read
    finally:
        release.set()
        held[0].join(10)
        writer.join(10)
    assert not held[0].is_alive() and not writer.is_alive()
    assert os.environ.get(KEY) == "managed-value"
    _serve(provider, home, {})
    _direct_load(home)
    assert os.environ.get(KEY) == "managed-value"
