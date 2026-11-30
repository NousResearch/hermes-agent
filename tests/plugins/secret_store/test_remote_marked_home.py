"""The remote store and a home a plugin runs elsewhere (``hermes_cli.profiles_run_elsewhere``).

This host does not serve such a home (``hermes_secret_routing.store_serves_home``): main reads its
``auth.json`` file and no ``.env`` layer for it, and its ``.env`` writes still reach the store. So
an auth read, auth lock or auth view version asks the plane nothing and changes no file, and a
``.env`` write or removal changes exactly the named entry on the plane: no one-time import of the
backend-owned files, no rewrite of them, no refusal over unrelated kept-local lines, no cached
view for the poller to restart on.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import hermes_secret_routing as routing
from hermes_secret_port import SecretWriteFailed

pytest_plugins = ["tests.plugins.secret_store.test_remote_secret_store"]

VALUE = "backend-owned-7f3"
BACKEND_ENV = f"OPENAI_API_KEY={VALUE}\nTERMINAL_ENV=local\n"
NONLIT_ENV = f"TERMINAL_RV_K=${{RV_X}}\nOPENAI_API_KEY={VALUE}\n"   # a kept-local line holding ${...}
AUTH = {"version": 1, "providers": {"openai-codex": {"tokens": {"access_token": "backend-auth-7f3"}}}}


@pytest.fixture(autouse=True)
def _no_ref(monkeypatch):
    monkeypatch.delenv("RV_X", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("WRITTEN_KEY", raising=False)


def _sibling(plane, name, env_text, *, marked):
    root = plane.home.parent.parent          # <root>/profiles/default is the fixture's home
    home = plane.home.parent / name
    home.mkdir()
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    (home / ".env").write_text(env_text, encoding="utf-8")
    (home / "auth.json").write_text(json.dumps(AUTH), encoding="utf-8")
    if marked:
        from hermes_cli.profiles_run_elsewhere import mark_profile_run_elsewhere
        mark_profile_run_elsewhere(name, "sandbox-plugin", root=root)
        assert not routing.store_serves_home(home)
    return home


def _unmark(plane, name):
    from hermes_cli.profiles_run_elsewhere import clear_profile_run_elsewhere
    assert clear_profile_run_elsewhere(name, "sandbox-plugin", root=plane.home.parent.parent)


def _files(home):
    """The home's secret files and every file an import would leave beside them (backups, set-aside
    entries, staging), by name; a profile seed such as SOUL.md is not one."""
    return {p.name: p.read_bytes() for p in sorted(Path(home).iterdir())
            if p.is_file() and p.name.startswith((".env", "auth", ".secrets")) and not p.name.endswith(".lock")}


def _calls(plane, name):
    return [(r["method"], r["profile"]) for r in plane.requests if r["profile"] == name]


def _untouched(plane, home, before, name):
    assert _calls(plane, name) == []
    assert _files(home) == before


def _boot_launch(plane):
    from hermes_cli.env_loader import load_hermes_dotenv
    load_hermes_dotenv(hermes_home=plane.home)


def _store():
    return routing.get_secret_store_provider()


class _As:
    def __init__(self, home):
        self.home = home

    def __enter__(self):
        from hermes_constants import set_hermes_home_override
        self.token = set_hermes_home_override(self.home)

    def __exit__(self, *exc):
        from hermes_constants import reset_hermes_home_override
        reset_hermes_home_override(self.token)


def test_an_unmarked_sibling_auth_read_boots_and_imports(plane):
    """Control: the same layout without the marker is booted and imported by an auth read."""
    home = _sibling(plane, "work2", BACKEND_ENV, marked=False)
    _boot_launch(plane)
    from hermes_cli import auth
    auth._load_auth_store(home / "auth.json")
    assert ("GET", "work2") in _calls(plane, "work2")
    assert VALUE not in (home / ".env").read_text(encoding="utf-8")


# --- auth.json: main's file -------------------------------------------------------------------

@pytest.mark.parametrize("env_text", [BACKEND_ENV, NONLIT_ENV], ids=["literal", "non_literal_kept_line"])
def test_a_marked_home_auth_read_is_its_file_and_asks_the_plane_nothing(plane, env_text):
    home = _sibling(plane, "ops", env_text, marked=True)
    _boot_launch(plane)
    before = _files(home)
    from hermes_cli import auth
    store = auth._load_auth_store(home / "auth.json")
    assert store["providers"]["openai-codex"] == AUTH["providers"]["openai-codex"]
    _untouched(plane, home, before, "ops")


def test_a_marked_home_auth_lock_asks_the_plane_nothing(plane):
    home = _sibling(plane, "ops", BACKEND_ENV, marked=True)
    _boot_launch(plane)
    before = _files(home)
    from hermes_cli import auth
    with auth._auth_store_lock(target_path=home / "auth.json"):
        pass
    _untouched(plane, home, before, "ops")


def test_a_marked_home_auth_view_version_asks_the_plane_nothing(plane):
    home = _sibling(plane, "ops", BACKEND_ENV, marked=True)
    _boot_launch(plane)
    before = _files(home)
    assert routing.auth_view_version(home / "auth.json") is None
    _untouched(plane, home, before, "ops")


# --- .env writes: the named entry only ----------------------------------------------------------

@pytest.mark.parametrize("env_text", [BACKEND_ENV, NONLIT_ENV], ids=["literal", "non_literal_kept_line"])
def test_a_marked_home_write_sends_only_the_named_value(plane, env_text):
    home = _sibling(plane, "ops", env_text, marked=True)
    _boot_launch(plane)
    before = _files(home)
    from hermes_cli.config import save_env_value
    with _As(home):
        save_env_value("WRITTEN_KEY", "w-7f3")
    bodies = [r["body"] for r in plane.patches() if r["profile"] == "ops"]
    assert [sorted(b.get("set", {})) for b in bodies] == [["WRITTEN_KEY"]]
    assert all("auth" not in b and "unset" not in b for b in bodies)
    assert plane.view("ops")["env"]["WRITTEN_KEY"]["value"] == "w-7f3"
    assert _files(home) == before            # no import, strip or backup of the backend's files


@pytest.mark.parametrize("env_text", [BACKEND_ENV, NONLIT_ENV], ids=["literal", "non_literal_kept_line"])
def test_a_marked_home_removal_unsets_only_the_named_value(plane, env_text):
    home = _sibling(plane, "ops", env_text, marked=True)
    plane.set_level(plane.profile("ops"), env={"OPENAI_API_KEY": "on-plane", "OTHER_KEY": "keep"})
    _boot_launch(plane)
    before = _files(home)
    from hermes_cli.config import remove_env_value
    with _As(home):
        remove_env_value("OPENAI_API_KEY")
    bodies = [r["body"] for r in plane.patches() if r["profile"] == "ops"]
    assert bodies == [{"expectedProfileVersion": 1, "unset": ["OPENAI_API_KEY"]}]
    assert set(plane.view("ops")["env"]) == {"OTHER_KEY"}
    assert _files(home) == before


def test_a_marked_home_is_never_cached_polled_or_restarted_for(plane):
    """Nothing of a marked home is held here, so a change made elsewhere restarts nothing."""
    home = _sibling(plane, "ops", BACKEND_ENV, marked=True)
    _boot_launch(plane)
    from hermes_cli.config import save_env_value
    with _As(home):
        save_env_value("WRITTEN_KEY", "w-7f3")
    plane.set_level(plane.profile("ops"), env={"ELSEWHERE": "x"})
    store = _store()
    assert [st.profile for st in store._roster()] == ["default"]
    store.poll_all()
    assert plane.restarts == []


def test_a_marked_home_write_conflict_fails_without_a_restart(plane):
    home = _sibling(plane, "ops", BACKEND_ENV, marked=True)
    _boot_launch(plane)
    plane.conflict_next_patch = 1
    from hermes_cli.config import save_env_value
    with _As(home), pytest.raises(SecretWriteFailed, match="secret_version_conflict"):
        save_env_value("WRITTEN_KEY", "w-7f3")
    assert plane.restarts == []


def test_a_marked_home_write_is_served_once_the_home_is_unmarked(plane, monkeypatch):
    """The write is hidden, not lost: unmarked, the home boots with it (the plane already has the
    profile, so the local entries are set aside, never sent)."""
    home = _sibling(plane, "ops", BACKEND_ENV, marked=True)
    _boot_launch(plane)
    from hermes_cli.config import save_env_value
    with _As(home):
        save_env_value("WRITTEN_KEY", "w-7f3")
    assert routing.read_profile_env(home / ".env") == {}
    _unmark(plane, "ops")
    assert routing.read_profile_env(home / ".env")["WRITTEN_KEY"] == "w-7f3"
    sent = [r["body"] for r in plane.patches() if r["profile"] == "ops"]
    assert not any("OPENAI_API_KEY" in b.get("set", {}) for b in sent)
