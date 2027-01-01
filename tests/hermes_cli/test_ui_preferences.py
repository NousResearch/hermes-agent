"""The machine's UI preferences store (#145213): one file beside the ROOT Hermes home, shared by
native Desktop and every browser that opens this machine's Webapp.

Contracts: a profile's HERMES_HOME resolves the same file as the root; the one-time localStorage
import never overwrites an existing store; writes merge per key (concurrent writers keep each
other's keys); only Desktop-prefixed string keys are stored; the route exists only on the Webapp
and only past the session-token gate.
"""
from __future__ import annotations

import json
import multiprocessing
import os
import time

import pytest
from fastapi.testclient import TestClient

from hermes_cli import ui_preferences, web_server


def test_a_profile_home_and_the_root_home_resolve_the_same_store(monkeypatch, tmp_path):
    root = tmp_path / "custom-root"
    (root / "profiles" / "coder").mkdir(parents=True)

    monkeypatch.setenv("HERMES_HOME", str(root))
    from_root = ui_preferences.store_path()
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "coder"))
    from_profile = ui_preferences.store_path()

    assert from_root == from_profile == root / "ui-preferences.json"


def test_a_custom_home_under_the_native_home_is_its_own_root(monkeypatch, tmp_path):
    """Native Desktop keeps an explicit ``HERMES_HOME`` that is not a profile as the root; the
    Webapp's server must resolve the same file, not collapse it to the native home."""
    sandbox = tmp_path / ".hermes" / "sandbox"
    sandbox.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(sandbox))

    assert ui_preferences.store_path() == sandbox.resolve() / "ui-preferences.json"


def test_the_seed_import_only_adds_keys_and_never_creates_an_empty_store(tmp_path):
    """A client's first contact fills what the store lacks: the client that has data fills a
    store an empty client reached first, and nothing already stored is overwritten."""
    path = tmp_path / "ui-preferences.json"
    empty = ui_preferences.write_preferences({}, seed=True, path=path)
    first = ui_preferences.write_preferences({"hermes.desktop.sessionListDensity": "detailed"},
                                             seed=True, path=path)
    second = ui_preferences.write_preferences({"hermes.desktop.sessionListDensity": "compact",
                                               "hermes-desktop-mode-v1": "dark"}, seed=True, path=path)

    assert empty == {"exists": False, "revision": 0, "values": {}}
    assert first["values"] == {"hermes.desktop.sessionListDensity": "detailed"}
    assert second["values"] == {"hermes.desktop.sessionListDensity": "detailed", "hermes-desktop-mode-v1": "dark"}
    assert second["generation"] == first["generation"]
    assert json.loads(path.read_text())["values"] == second["values"]


@pytest.mark.platforms("linux", "macos")
def test_an_unreadable_or_corrupt_store_is_never_merged_over(tmp_path):
    """Only a missing file is no store. An unreadable one refuses the write (the client retries)
    and stays intact; a corrupt one is kept aside and replaced by a NEW generation, which every
    open window follows whatever revision it had seen."""
    path = tmp_path / "ui-preferences.json"
    kept = ui_preferences.write_preferences({"hermes-desktop-theme-v2": "nous", "hermes.desktop.keybinds": "{}"},
                                            path=path)
    before = path.read_bytes()
    path.chmod(0)
    try:
        if os.access(path, os.R_OK):
            pytest.skip("running as a user that reads mode-000 files (root)")
        with pytest.raises(ui_preferences.PreferencesBusy):
            ui_preferences.write_preferences({"hermes-desktop-mode-v1": "dark"}, path=path)
    finally:
        path.chmod(0o600)
    assert path.read_bytes() == before

    torn = before[:-5]
    path.write_bytes(torn)
    assert ui_preferences.read_preferences(path)["exists"] is False
    after = ui_preferences.write_preferences({"hermes-desktop-mode-v1": "dark"}, path=path)

    backups = list(tmp_path.glob("ui-preferences.json.corrupt-*"))
    assert [backup.read_bytes() for backup in backups] == [torn]
    assert after["values"] == {"hermes-desktop-mode-v1": "dark"}
    assert after["generation"] != kept["generation"]


def test_writes_merge_per_key_and_concurrent_writers_keep_each_others_keys(tmp_path):
    path = tmp_path / "ui-preferences.json"
    ui_preferences.write_preferences({"hermes-desktop-mode-v1": "dark", "hermes.desktop.panesFlipped": "true"},
                                     path=path)

    # Separate processes, like native Desktop and the Webapp's server: only the directory lock
    # stands between their read-merge-replace cycles.
    keys = [f"hermes.desktop.k{n}" for n in range(8)]
    spawn = multiprocessing.get_context("spawn")
    writers = [spawn.Process(target=ui_preferences.write_preferences, args=({key: "1"},),
                             kwargs={"path": path}) for key in keys]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join(60)
    assert [writer.exitcode for writer in writers] == [0] * len(keys)
    after = ui_preferences.write_preferences({"hermes.desktop.panesFlipped": None}, path=path)

    assert after["values"] == {"hermes-desktop-mode-v1": "dark", **{key: "1" for key in keys}}
    assert after["revision"] == 2 + len(keys)
    assert not path.with_name(path.name + ".lock").exists()


@pytest.mark.parametrize("changes", [{"hermes.agent.secret": "x"}, {"hermes.desktop.n": 3}, {"": "x"}])
def test_only_desktop_string_keys_are_stored(tmp_path, changes):
    path = tmp_path / "ui-preferences.json"

    with pytest.raises(ui_preferences.PreferencesError):
        ui_preferences.write_preferences(changes, path=path)
    assert not path.exists()


@pytest.fixture
def webapp_state(monkeypatch):
    for key in ("ui_surface", "gateway_runner", "listener_public_url", "webapp_home"):
        if hasattr(web_server.app.state, key):
            monkeypatch.delattr(web_server.app.state, key)
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)


def _client(token: bool) -> TestClient:
    client = TestClient(web_server.app, raise_server_exceptions=False)
    if token:
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return client


def test_the_webapp_reads_and_writes_the_machine_store_behind_the_session_gate(webapp_state):
    from hermes_constants import get_default_hermes_root

    store = get_default_hermes_root() / "ui-preferences.json"
    anonymous = _client(token=False)

    assert anonymous.get("/api/ui-preferences").status_code == 401
    assert anonymous.patch("/api/ui-preferences", json={"values": {"hermes-desktop-mode-v1": "dark"}}).status_code == 401
    assert not store.exists()

    tab = _client(token=True)
    assert tab.get("/api/ui-preferences").json() == {
        "exists": False, "revision": 0, "values": {}, "orderAccount": "owner"}
    written = tab.patch("/api/ui-preferences", json={"values": {"hermes-desktop-mode-v1": "dark"}})
    assert written.status_code == 200
    assert json.loads(store.read_text())["values"] == {"hermes-desktop-mode-v1": "dark"}
    assert tab.patch("/api/ui-preferences", json={"values": {"hermes.other": "x"}}).status_code == 400


@pytest.mark.parametrize("surface", [None, "serve", "dashboard"])
def test_the_route_exists_only_on_the_webapp(monkeypatch, webapp_state, surface):
    if surface is None:
        monkeypatch.delattr(web_server.app.state, "ui_surface")
    else:
        monkeypatch.setattr(web_server.app.state, "ui_surface", surface, raising=False)

    assert _client(token=True).get("/api/ui-preferences").status_code == 404


def test_patch_with_bases_rebases_concurrent_json_edits_under_the_lock(webapp_state):
    tab = _client(token=True)
    guidance_key = "hermes.desktop.guidance.v1"
    favorites_key = "hermes.desktop.favorite-models"

    first = tab.patch(
        "/api/ui-preferences",
        json={
            "values": {
                guidance_key: json.dumps({"firstTimeSplash": "not_applicable", "renameSplash": "seen"}),
                favorites_key: json.dumps(["host::A", "peer::B"]),
            }
        },
    )
    assert first.status_code == 200

    # A stale client writes from before `first` landed; lock-atomic 3-way rebase preserves peer fields/entries.
    second = tab.patch(
        "/api/ui-preferences",
        json={
            "bases": {
                guidance_key: None,
                favorites_key: json.dumps(["host::A"]),
            },
            "values": {
                guidance_key: json.dumps({"firstTimeSplash": "not_applicable"}),
                favorites_key: json.dumps(["host::A", "mine::C"]),
            },
        },
    )
    assert second.status_code == 200
    body = second.json()
    assert json.loads(body["values"][guidance_key]) == {
        "firstTimeSplash": "not_applicable",
        "renameSplash": "seen",
    }
    assert sorted(json.loads(body["values"][favorites_key])) == ["host::A", "mine::C", "peer::B"]

    # Invalid keys in `bases` are refused with 400 just like `values`.
    bad = tab.patch(
        "/api/ui-preferences",
        json={"bases": {"hermes.other": "{}"}, "values": {guidance_key: "{}"}},
    )
    assert bad.status_code == 400


def test_explicit_null_delete_with_bases_resets_even_after_peer_edit(webapp_state):
    tab = _client(token=True)
    visible_key = "hermes.desktop.visible-models"

    assert tab.patch(
        "/api/ui-preferences",
        json={"values": {visible_key: json.dumps(["openai::gpt-5", "anthropic::"])}},
    ).status_code == 200

    # Reset sends null with the stale base; deletion must win rather than merging back the peer sentinel.
    reset = tab.patch(
        "/api/ui-preferences",
        json={
            "bases": {visible_key: json.dumps(["openai::gpt-5"])},
            "values": {visible_key: None},
        },
    )
    assert reset.status_code == 200
    assert visible_key not in reset.json()["values"]
    assert visible_key not in ui_preferences.read_preferences()["values"]


def test_list_rebase_scales_linearly_on_large_catalog_lists(tmp_path):
    path = tmp_path / ui_preferences.STORE_NAME
    key = "hermes.desktop.known-models"
    n = 2000
    base = [f"p::m{i}" for i in range(n)]
    theirs = [*base, "p::peer-added"]
    mine = [*base[1:], "p::mine-added"]  # removed m0, added mine-added

    ui_preferences.write_preferences({key: json.dumps(theirs)}, path=path)

    started = time.monotonic()
    merged = ui_preferences.write_preferences(
        {key: json.dumps(mine)},
        bases={key: json.dumps(base)},
        path=path,
    )
    elapsed = time.monotonic() - started

    result = json.loads(merged["values"][key])
    assert "p::m0" not in result
    assert "p::peer-added" in result
    assert "p::mine-added" in result
    assert len(result) == n + 1
    assert elapsed < 3.0, f"expected linear list rebase (<3s for n={n}), took {elapsed:.2f}s"


def test_rebase_preserves_utf8_without_ascii_escape_expansion(tmp_path):
    path = tmp_path / ui_preferences.STORE_NAME
    key = "hermes.desktop.guidance.v1"
    label = "漢" * 45_000  # 45k chars UTF-8 (<256 KiB), but >270k chars if ASCII-escaped (\u6f22)

    ui_preferences.write_preferences(
        {key: json.dumps({"label": label, "peer": "seen"}, ensure_ascii=False)},
        path=path,
    )

    merged = ui_preferences.write_preferences(
        {key: json.dumps({"label": label, "mine": "seen"}, ensure_ascii=False)},
        bases={key: json.dumps({"label": label}, ensure_ascii=False)},
        path=path,
    )
    raw = merged["values"][key]
    assert len(raw) < ui_preferences.MAX_VALUE_CHARS
    assert json.loads(raw) == {"label": label, "peer": "seen", "mine": "seen"}


def test_rebase_round_trips_lone_surrogates_through_patch_and_get(webapp_state):
    tab = _client(token=True)
    key = "hermes.desktop.guidance.v1"

    assert tab.patch(
        "/api/ui-preferences",
        json={"values": {key: '{"label":"hi\\ud83d😀","peer":"seen"}'}},
    ).status_code == 200

    merged = tab.patch(
        "/api/ui-preferences",
        json={
            "bases": {key: '{"label":"hi\\ud83d😀"}'},
            "values": {key: '{"label":"hi\\ud83d😀","mine":"seen"}'},
        },
    )
    assert merged.status_code == 200
    assert json.loads(merged.json()["values"][key]) == {"label": "hi\ud83d😀", "peer": "seen", "mine": "seen"}

    fetched = tab.get("/api/ui-preferences")
    assert fetched.status_code == 200
    assert fetched.json()["values"][key] == merged.json()["values"][key]


ORDER = "hermes.desktop.portalSidebar.agentOrderByMachine.v1"


@pytest.fixture
def signed_in(monkeypatch, tmp_path):
    """``as_account(provider, user)``: a client whose requests carry that verified session."""
    from types import SimpleNamespace

    from fastapi import FastAPI, Request

    from hermes_cli.dashboard_auth import registry
    from hermes_cli.web_routers import ui_preferences as route

    providers = {"oidc": SimpleNamespace(single_account=False), "password": SimpleNamespace(single_account=True)}
    monkeypatch.setattr(registry, "get_provider", lambda name, **_: providers.get(name))
    monkeypatch.setattr(ui_preferences, "store_path", lambda root=None: tmp_path / "ui-preferences.json")

    def as_account(provider: str | None, user: str = "") -> TestClient:
        app = FastAPI()
        app.include_router(route.router)

        @app.middleware("http")
        async def _session(request: Request, call_next):
            if provider:
                request.state.session = SimpleNamespace(provider=provider, issuer="https://idp", user_id=user)
            return await call_next(request)

        return TestClient(app)

    return as_account


def _get(client: TestClient) -> dict:
    return client.get("/api/ui-preferences").json()


def _set(client: TestClient, values: dict, **more) -> dict:
    response = client.patch("/api/ui-preferences", json={"values": values, **more})
    assert response.status_code == 200, response.text
    return response.json()


def test_each_account_has_its_own_sidebar_order_and_sees_no_other(signed_in, tmp_path):
    ada, bo, owner = signed_in("oidc", "ada"), signed_in("oidc", "bo"), signed_in(None)
    _set(owner, {ORDER: '{"local":["o"]}', "hermes-desktop-mode-v1": "dark"})
    _set(ada, {ORDER: '{"local":["a"]}'})

    assert _get(ada)["values"][ORDER] == '{"local":["a"]}'
    # Stated as empty: a browser that changes accounts must not keep or upload the last one's.
    assert _get(bo)["values"][ORDER] == "{}"
    assert _get(owner)["values"] == {ORDER: '{"local":["o"]}', "hermes-desktop-mode-v1": "dark"}
    # Everything else still belongs to the machine.
    assert _get(ada)["values"]["hermes-desktop-mode-v1"] == "dark"
    assert not [key for key in _get(ada)["values"] if ".account." in key]
    assert len({_get(client)["orderAccount"] for client in (ada, bo, owner)}) == 3
    assert "ada" not in (tmp_path / "ui-preferences.json").read_text()


def test_token_password_and_no_session_are_one_owner_an_unknown_provider_is_not(signed_in):
    _set(signed_in(None), {ORDER: '{"local":["o"]}'})

    assert _get(signed_in("password", "admin"))["values"][ORDER] == '{"local":["o"]}'
    assert _get(signed_in("password", "admin"))["orderAccount"] == "owner"
    assert _get(signed_in("gone", "admin"))["values"][ORDER] == "{}"


def test_an_accounts_order_is_seeded_rebased_and_reset_on_its_own(signed_in):
    ada, owner = signed_in("oidc", "ada"), signed_in(None)
    _set(owner, {ORDER: '{"local":["o"]}'})
    _set(ada, {ORDER: '{"local":["a"]}'}, seed=True)
    merged = _set(ada, {ORDER: '{"local":["a"],"two":["b"]}'}, bases={ORDER: "{}"})
    assert json.loads(merged["values"][ORDER]) == {"local": ["a"], "two": ["b"]}

    assert _set(ada, {ORDER: None})["values"][ORDER] == "{}"
    assert _get(owner)["values"][ORDER] == '{"local":["o"]}'


def test_an_account_cannot_name_anothers_key(signed_in):
    response = signed_in("oidc", "ada").patch(
        "/api/ui-preferences", json={"values": {ORDER + ".account." + "0" * 24: "{}"}})
    assert response.status_code == 400
