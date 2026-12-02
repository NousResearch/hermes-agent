"""One secret store per process: a selector change applies when Hermes next starts.

``HERMES_SECRET_STORE`` is fixed the first time the process selects its store after the deployment
bootstrap published the ``.env`` layers. A later change (a ``.env`` edit a reload publishes,
``save_env_value``, the process env) never moves a running process to another store: its loads,
publications and ``auth.json`` saves all stay with the store it started with, and the new selection
is the next process's.
"""

import logging
import os

import pytest

from hermes_cli import config_backend
from hermes_secret_port import routing
from tests.conformance.secrets.reference_view import MemoryViewProvider

KEY = "ROTATED_API_KEY"


@pytest.fixture
def stores(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    monkeypatch.delenv(KEY, raising=False)
    first, second = MemoryViewProvider(), MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", first)
    monkeypatch.setitem(routing._PROVIDERS, "memview2", second)
    yield first, second, home
    routing.reset_for_tests()


def _serve(provider, home, env):
    provider._remote(home)["env"] = dict(env)
    provider._remote(home)["version"] += 1
    provider.refresh(home)


def _load(home):
    from hermes_cli.env_loader import load_hermes_dotenv
    return load_hermes_dotenv(hermes_home=home, load_external_secrets=False)


def _before_the_bootstrap(monkeypatch):
    """This process has not published its deployment yet (its first bootstrap is still to run)."""
    monkeypatch.setattr(config_backend, "_BOOTSTRAPPED", False)
    monkeypatch.setattr(config_backend, "_PUBLISHED", False)


def _restart(monkeypatch, **providers):
    """What the next process starts from: no selection, publication or launch value of the old one."""
    routing.reset_for_tests()
    for name, provider in providers.items():
        monkeypatch.setitem(routing._PROVIDERS, name, provider)
    monkeypatch.delenv(KEY, raising=False)


def test_a_selector_saved_mid_process_applies_at_the_next_start(stores, monkeypatch):
    from hermes_cli.config import save_env_value
    first, second, home = stores
    _serve(first, home, {KEY: "from-first"})
    _serve(second, home, {KEY: "from-second"})
    _load(home)
    assert routing.selected_store_name() == "memview" and os.environ[KEY] == "from-first"

    save_env_value("HERMES_SECRET_STORE", "memview2")
    assert "HERMES_SECRET_STORE=memview2" in (home / ".env").read_text(encoding="utf-8")
    assert "HERMES_SECRET_STORE" not in first.env_view(home) | second.env_view(home)

    _load(home)  # the reload publishes the new selector from .env
    assert routing.selected_store_name() == "memview" and routing.routed_provider() is first
    assert os.environ[KEY] == "from-first"
    save_env_value("LATER_API_KEY", "later")
    assert first.env_view(home)["LATER_API_KEY"] == "later" and "LATER_API_KEY" not in second.env_view(home)

    _restart(monkeypatch, memview=first, memview2=second)
    _load(home)
    assert routing.selected_store_name() == "memview2" and os.environ[KEY] == "from-second"


def test_a_selection_read_before_the_deployment_is_published_fixes_nothing(stores, monkeypatch):
    first, _second, home = stores
    monkeypatch.delenv("HERMES_SECRET_STORE")
    (home / ".env").write_text("HERMES_SECRET_STORE=memview\n", encoding="utf-8")
    _before_the_bootstrap(monkeypatch)
    _serve(first, home, {KEY: "from-first"})
    assert routing.selected_store_name() == "local"  # an import-time read, before any bootstrap

    _load(home)
    assert routing.selected_store_name() == "memview" and os.environ[KEY] == "from-first"
    monkeypatch.setenv("HERMES_SECRET_STORE", "local")
    assert routing.routed_provider() is first


def test_the_first_reader_selects_what_a_bootstrap_finishing_meanwhile_published(stores, monkeypatch):
    """Another thread's bootstrap can finish while the first reader is selecting: the reader learns the
    deployment is published, and the selector it then fixes is the one that bootstrap published."""
    first, _second, _home = stores
    monkeypatch.delenv("HERMES_SECRET_STORE")

    def published_meanwhile():
        os.environ["HERMES_SECRET_STORE"] = "memview"  # the other thread's bootstrap, finishing now
        return True

    monkeypatch.setattr(config_backend, "deployment_published", published_meanwhile)
    assert routing.selected_store_name() == "memview"
    assert routing.routed_provider() is first


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("spelling", ["HERMES_SECRET_STORE", "hermes_secret_store"])
def test_the_launch_homes_selector_selects_the_store_in_any_spelling_windows_reads(spelling, stores, monkeypatch):
    """Windows matches environment names case-insensitively, so a lowercase selector in the launch
    home's ``.env`` is the selector there: the bootstrap publishes it before the store is fixed."""
    first, _second, home = stores
    monkeypatch.delenv("HERMES_SECRET_STORE")
    (home / ".env").write_text(f"{spelling}=memview\n", encoding="utf-8")
    _before_the_bootstrap(monkeypatch)
    _load(home)
    assert routing.selected_store_name() == "memview" and routing.routed_provider() is first


def test_a_bootstrap_reference_matches_names_as_the_environment_does():
    """The early bootstrap resolves ``${VAR}`` with the environment's own name matching, passed as data
    so the contract holds on every host. Folded (Windows), a reference finds a name an earlier layer
    defined in another spelling, with the usual precedence; exact (elsewhere), it does not."""
    from hermes_cli.env_loader import _resolve_dotenv_assignments
    selector = [("HERMES_SECRET_STORE", "${store_kind}")]
    earlier = {"STORE_KIND": "memview"}
    assert _resolve_dotenv_assignments(selector, earlier, override=False, fold=str.upper) == {
        "HERMES_SECRET_STORE": "memview"}
    assert _resolve_dotenv_assignments(selector, earlier, override=False) == {"HERMES_SECRET_STORE": ""}
    lines = [("store_kind", "file"), ("HERMES_SECRET_STORE", "${STORE_KIND}")]
    assert _resolve_dotenv_assignments(lines, earlier, override=True, fold=str.upper)["HERMES_SECRET_STORE"] == "file"
    assert _resolve_dotenv_assignments(lines, earlier, override=False, fold=str.upper)["HERMES_SECRET_STORE"] == "memview"
    # One variable in two spellings: the later assignment wins, whatever the environment held first.
    duplicates = [("store_kind", "memview"), ("STORE_KIND", "memview2"), ("HERMES_SECRET_STORE", "${store_kind}")]
    inherited = {"STORE_KIND": "local"}
    assert _resolve_dotenv_assignments(duplicates, inherited, override=True, fold=str.upper)[
        "HERMES_SECRET_STORE"] == "memview2"
    # A bare key cancels only the line it spells exactly, as the regular load does: never another spelling.
    bare = [("HERMES_SECRET_STORE", "memview"), ("hermes_secret_store", None)]
    assert _resolve_dotenv_assignments(bare, {}, override=True, fold=str.upper) == {"HERMES_SECRET_STORE": "memview"}
    same = [("HERMES_SECRET_STORE", "memview"), ("HERMES_SECRET_STORE", None)]
    assert _resolve_dotenv_assignments(same, {}, override=True, fold=str.upper) == {"HERMES_SECRET_STORE": None}


def _unset(monkeypatch, *names):
    for name in names:  # set first, so the delete is undone after the test whatever the load leaves
        monkeypatch.setenv(name, "unset")
        monkeypatch.delenv(name)


@pytest.mark.platforms("windows")
def test_a_selector_referencing_an_earlier_layers_name_in_any_spelling_selects_its_store(stores, monkeypatch, tmp_path):
    first, _second, home = stores
    _unset(monkeypatch, "HERMES_SECRET_STORE", "STORE_KIND")
    project = tmp_path / "project.env"
    (home / ".env").write_text("store_kind=memview\n", encoding="utf-8")
    project.write_text("HERMES_SECRET_STORE=${store_kind}\n", encoding="utf-8")
    _before_the_bootstrap(monkeypatch)
    from hermes_cli.env_loader import load_hermes_dotenv
    load_hermes_dotenv(hermes_home=home, project_env=project, load_external_secrets=False)
    assert routing.selected_store_name() == "memview" and routing.routed_provider() is first


class _LowercaseBootstrapStore(MemoryViewProvider):
    def bootstrap_env_names(self):
        return frozenset({"view_store_url"})


@pytest.mark.platforms("windows")
def test_a_bootstrap_name_a_store_declares_in_any_spelling_reaches_it_before_the_first_read(stores, monkeypatch):
    _first, _second, home = stores
    _unset(monkeypatch, "HERMES_SECRET_STORE", "VIEW_STORE_URL")
    monkeypatch.setitem(routing._PROVIDERS, "memview", _LowercaseBootstrapStore())
    (home / ".env").write_text("HERMES_SECRET_STORE=memview\nview_store_url=https://store.invalid/v\n",
                               encoding="utf-8")
    _before_the_bootstrap(monkeypatch)
    config_backend._ensure_bootstrap_env()  # the first config read's bootstrap, before any dotenv load
    assert os.environ.get("view_store_url") == "https://store.invalid/v"


class _UnloadableBootstrapStore(MemoryViewProvider):
    def bootstrap_env_names(self):
        raise ImportError("the store plugin's optional dependency is missing")


def test_a_bootstrap_that_could_not_publish_fixes_no_selection(stores, monkeypatch):
    """The deployment bootstrap tolerates an ImportError (a bare interpreter without python-dotenv), so
    a store whose bootstrap hook raises one leaves the .env selector unpublished. Nothing is fixed
    then: the store the .env selects is still the one the process reads once the dotenv load
    publishes it, never the local files a selection fixed meanwhile would serve."""
    _first, _second, home = stores
    monkeypatch.delenv("HERMES_SECRET_STORE")
    monkeypatch.setitem(routing._PROVIDERS, "memview", _UnloadableBootstrapStore())
    (home / ".env").write_text("HERMES_SECRET_STORE=memview\n", encoding="utf-8")
    _before_the_bootstrap(monkeypatch)
    config_backend._ensure_bootstrap_env()
    assert routing.selected_store_name() == "local"  # the environment's own value, fixed by nothing
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")  # what the dotenv load publishes from the .env
    assert routing.selected_store_name() == "memview"


@pytest.mark.platforms("windows")
def test_the_later_of_two_spellings_selects_the_store_at_start(stores, monkeypatch):
    _first, second, home = stores
    _unset(monkeypatch, "HERMES_SECRET_STORE")
    monkeypatch.setenv("STORE_KIND", "local")
    (home / ".env").write_text("store_kind=memview\nSTORE_KIND=memview2\nHERMES_SECRET_STORE=${store_kind}\n",
                               encoding="utf-8")
    _before_the_bootstrap(monkeypatch)
    _load(home)
    assert routing.selected_store_name() == "memview2" and routing.routed_provider() is second


@pytest.mark.platforms("windows")
def test_a_bare_line_in_another_spelling_keeps_the_selector(stores, monkeypatch):
    first, _second, home = stores
    _unset(monkeypatch, "HERMES_SECRET_STORE")
    (home / ".env").write_text("HERMES_SECRET_STORE=memview\nhermes_secret_store\n", encoding="utf-8")
    _before_the_bootstrap(monkeypatch)
    _load(home)
    assert routing.selected_store_name() == "memview" and routing.routed_provider() is first


def test_a_selector_change_is_logged_once_with_when_it_applies(stores, monkeypatch, caplog):
    _first, _second, home = stores
    _load(home)
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview2")
    with caplog.at_level(logging.WARNING, logger=routing.__name__):
        assert routing.selected_store_name() == "memview"
        assert routing.selected_store_name() == "memview"
    notices = [r.getMessage() for r in caplog.records if r.name == routing.__name__]
    assert len(notices) == 1 and "'memview2'" in notices[0] and "restarts" in notices[0]


@pytest.mark.parametrize("store", ["memview", "memview2"])
def test_each_test_selects_its_store_afresh(store, tmp_path, monkeypatch):
    """The test suite's own isolation: a test is a fresh start, so no earlier test's selection holds."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SECRET_STORE", store)
    monkeypatch.setitem(routing._PROVIDERS, store, MemoryViewProvider())
    _load(home)
    assert routing.selected_store_name() == store
