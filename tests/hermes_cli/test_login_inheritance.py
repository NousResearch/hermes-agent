"""``auth.inherit_default_logins: false``: a named profile signs in with its own logins only."""
from __future__ import annotations

import base64
import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import hermes_cli.auth as auth_mod
from agent.credential_pool import CredentialPool, load_pool
from hermes_cli import auth_nous

OPT_OUT = "auth:\n  inherit_default_logins: false\n"


def _codex_row(tag: str) -> dict:
    return {"id": f"row-{tag}", "label": tag, "auth_type": "oauth", "priority": 0, "source": "manual:device_code",
            "access_token": f"tok-{tag}", "refresh_token": f"ref-{tag}"}


def _key_row(tag: str) -> dict:
    return {"id": f"key-{tag}", "label": tag, "auth_type": "api_key", "priority": 0, "source": "manual",
            "access_token": f"sk-{tag}"}


def _nous(refresh_token: str, *, sid: str, sub: str = "root-account", issued: int = 0) -> dict:
    def b64(value: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()

    now = int(time.time())
    claims = {"sub": sub, "sid": sid, "iat": now + issued, "exp": now + issued + 3600, "scope": auth_mod.DEFAULT_NOUS_SCOPE}
    stamp = datetime.now(UTC) + timedelta(seconds=issued)
    return {"access_token": ".".join([b64({"alg": "none"}), b64(claims), "sig"]), "refresh_token": refresh_token,
            "portal_base_url": auth_mod.DEFAULT_NOUS_PORTAL_URL, "client_id": "hermes-cli", "token_type": "Bearer",
            "scope": auth_mod.DEFAULT_NOUS_SCOPE, "obtained_at": stamp.isoformat(),
            "expires_at": (stamp + timedelta(seconds=3600)).isoformat()}


def _write_store(home: Path, *, pool: dict | None = None, providers: dict | None = None) -> None:
    (home / "auth.json").write_text(json.dumps(
        {"version": 1, "credential_pool": pool or {}, "providers": providers or {}}), encoding="utf-8")


def _store(home: Path) -> dict:
    path = home / "auth.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@pytest.fixture
def root(tmp_path, monkeypatch):
    """The default profile, signed in to Codex and Nous and holding an OpenRouter key; ``work`` is active."""
    home = tmp_path / ".hermes"
    profile = home / "profiles" / "work"
    profile.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
    _write_store(home, pool={"openai-codex": [_codex_row("root")], "openrouter": [_key_row("root")]},
                 providers={"nous": _nous("ref-nous", sid="root-grant")})
    return home


@pytest.fixture
def work(root):
    return root / "profiles" / "work"


def _shared_file(root: Path) -> dict:
    return json.loads((root.parent / "shared" / "nous_auth.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("config, inherits", [
    ("", True), ("auth:\n  inherit_default_logins: true\n", True), (OPT_OUT, False)], ids=["unset", "true", "false"])
def test_the_key_decides_whether_a_profile_reads_the_default_profiles_logins(root, work, config, inherits):
    (work / "config.yaml").write_text(config, encoding="utf-8")

    assert bool(load_pool("openai-codex").entries()) is inherits
    assert bool(auth_mod.read_credential_pool("openrouter")) is inherits
    assert ("openrouter" in auth_mod.read_credential_pool()) is inherits
    assert bool(auth_mod.get_provider_auth_state("nous")) is inherits


def test_an_opted_out_profile_uses_its_own_login_and_never_touches_the_default_profiles(root, work):
    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")
    _write_store(work, pool={"openai-codex": [_codex_row("work")]})
    before = (root / "auth.json").read_bytes()

    entry = load_pool("openai-codex").select()

    assert entry is not None and entry.access_token == "tok-work"
    assert (root / "auth.json").read_bytes() == before


def test_the_key_does_nothing_in_the_default_profile(root, tmp_path, monkeypatch):
    (root / "config.yaml").write_text(OPT_OUT, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "account")  # the store seat belt guards ~/.hermes
    auth_nous._write_shared_nous_state(_nous("ref-nous", sid="root-grant"), renewal=False)

    assert [e.access_token for e in load_pool("openai-codex").entries()] == ["tok-root"]
    assert (auth_nous._read_shared_nous_state() or {})["refresh_token"] == "ref-nous"


def test_an_opted_out_profile_neither_takes_nor_changes_the_shared_nous_login(root, work):
    auth_nous._write_shared_nous_state(_nous("ref-nous", sid="root-grant"), renewal=False)
    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")
    signed_out: dict = {}

    assert auth_nous._read_shared_nous_state() is None
    assert auth_nous._merge_shared_nous_oauth_state(signed_out) is False and signed_out == {}
    own = _nous("ref-own", sid="own-grant", sub="work-account")
    auth_nous._write_shared_nous_state(own, renewal=False)
    auth_nous._write_shared_nous_state(own, renewal=True)
    auth_nous._clear_shared_nous_state("logout")

    assert _shared_file(root)["refresh_token"] == "ref-nous" and "renewal" not in _shared_file(root)


@pytest.mark.parametrize("setting", ["", OPT_OUT], ids=["inherits", "opted-out"])
def test_auth_logout_removes_the_shared_nous_login_only_for_a_profile_that_shares_it(
        root, work, monkeypatch, capsys, setting):
    """A profile on its own logins leaves the other profiles' login where it is, and that is a finished logout."""
    from hermes_cli.config import read_raw_config
    from hermes_cli.main import main

    auth_nous._write_shared_nous_state(_nous("ref-nous", sid="root-grant"), renewal=False)
    shared = root.parent / "shared" / "nous_auth.json"
    before = shared.read_bytes()
    (work / "config.yaml").write_text(setting + "model:\n  provider: nous\n", encoding="utf-8")
    _write_store(work, providers={"nous": _nous("ref-own", sid="own-grant", sub="work-account")})
    monkeypatch.setattr(sys, "argv", ["hermes", "auth", "logout", "nous"])

    main()

    out, err = capsys.readouterr()
    assert "Logged out of Nous Portal." in out and str(shared) not in out + err
    assert "nous" not in _store(work)["providers"] and read_raw_config()["model"]["provider"] == "auto"
    assert (shared.read_bytes() if shared.exists() else None) == (before if setting else None)


def _disconnect_in_app() -> str | None:
    """Providers & Keys > Disconnect (Desktop, Webapp); the error it shows, None when it reports success."""
    from fastapi.testclient import TestClient
    from hermes_cli.web_server import _SESSION_TOKEN, app

    resp = TestClient(app).delete("/api/providers/oauth/nous", headers={"X-Hermes-Session-Token": _SESSION_TOKEN})
    return None if resp.status_code == 200 else resp.json()["detail"]


def _disconnect_in_model_picker() -> str | None:
    from tui_gateway import server

    resp = server._methods["model.disconnect"](1, {"slug": "nous"})
    return resp["error"]["message"] if "error" in resp else None


@pytest.mark.parametrize("disconnect", [_disconnect_in_app, _disconnect_in_model_picker])
@pytest.mark.parametrize("setting", ["", OPT_OUT], ids=["inherits", "opted-out"])
def test_disconnect_removes_the_shared_nous_login_as_auth_logout_does(root, work, setting, disconnect):
    """Left in place, connecting an app signs the profile in from it again."""
    auth_nous._write_shared_nous_state(_nous("ref-nous", sid="root-grant"), renewal=False)
    shared = root.parent / "shared" / "nous_auth.json"
    before = shared.read_bytes()
    (work / "config.yaml").write_text(setting, encoding="utf-8")
    _write_store(work, providers={"nous": _nous("ref-own", sid="own-grant", sub="work-account")})

    assert disconnect() is None

    assert "nous" not in _store(work)["providers"]
    assert (shared.read_bytes() if shared.exists() else None) == (before if setting else None)


@pytest.mark.parametrize("disconnect", [_disconnect_in_app, _disconnect_in_model_picker])
def test_disconnect_names_a_shared_nous_login_it_could_not_remove(root, work, monkeypatch, disconnect):
    auth_nous._write_shared_nous_state(_nous("ref-nous", sid="root-grant"), renewal=False)
    _write_store(work, providers={"nous": _nous("ref-own", sid="own-grant", sub="work-account")})

    def _locked_by_another_process(*_args, **_kwargs):
        raise TimeoutError("lock busy")

    monkeypatch.setattr(auth_nous, "_nous_shared_store_lock", _locked_by_another_process)

    assert str(root.parent / "shared" / "nous_auth.json") in (disconnect() or "")
    assert "nous" not in _store(work)["providers"]  # this profile is signed out all the same


@pytest.mark.parametrize("disconnect", [_disconnect_in_app, _disconnect_in_model_picker])
def test_disconnecting_a_free_tier_guest_keeps_the_shared_nous_login(root, work, disconnect):
    """A guest is not a sign-in: ``hermes auth logout nous`` leaves the shared store alone for one too."""
    from hermes_cli.anon_auth import WELCOME_CLAIM_FLAG

    auth_nous._write_shared_nous_state(_nous("ref-nous", sid="root-grant"), renewal=False)
    guest = {**_nous("", sid="guest"), "auth_method": "anonymous", "anon_token": "anon_work", WELCOME_CLAIM_FLAG: True}
    _write_store(work, providers={"nous": guest})

    assert disconnect() is None

    assert _shared_file(root)["refresh_token"] == "ref-nous"


def test_an_imported_nous_grant_keeps_rotating_with_the_shared_copy(root, work):
    """Both hold one single-use refresh token: rotating it apart would sign the default profile out."""
    auth_nous._write_shared_nous_state(_nous("ref-1", sid="root-grant", issued=-100), renewal=False)
    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")

    auth_nous._write_shared_nous_state(_nous("ref-2", sid="root-grant"), renewal=True)
    assert _shared_file(root)["refresh_token"] == "ref-2"

    stale = _nous("ref-1", sid="root-grant", issued=-100)
    assert auth_nous._merge_shared_nous_oauth_state(stale) is True
    assert stale["refresh_token"] == "ref-2"


def test_an_imported_nous_grant_kept_beside_another_account_rotates_there(root, work):
    """The store holds another account and this grant under ``renewal``: only that copy changes."""
    auth_nous._write_shared_nous_state(_nous("ref-other", sid="other-grant", sub="other-account"), renewal=False)
    auth_nous._write_shared_nous_state(_nous("ref-1", sid="root-grant", issued=-100), renewal=True)
    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")

    auth_nous._write_shared_nous_state(_nous("ref-2", sid="root-grant"), renewal=True)

    shared = _shared_file(root)
    assert (shared["refresh_token"], shared["renewal"]["refresh_token"]) == ("ref-other", "ref-2")


def test_a_login_added_to_a_borrowing_pool_is_the_profiles_own_after_the_opt_out(root, work):
    from agent.credential_pool import PooledCredential

    pool = load_pool("openai-codex")
    pool.add_entry(PooledCredential.from_dict("openai-codex", _codex_row("work")))
    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")

    entry = pool.select()
    assert entry is not None and entry.access_token == "tok-work"


def test_a_pool_loaded_before_the_opt_out_stops_using_the_default_profiles_login(root, work, monkeypatch):
    """A running chat must not refresh the borrowed login, or save a copy of it in the profile."""
    pool = load_pool("openai-codex")
    borrowed = pool.select()
    assert borrowed is not None and borrowed.access_token == "tok-root"
    before = (root / "auth.json").read_bytes()
    posts: list[str] = []
    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", lambda _access, refresh, **_kw: posts.append(refresh))

    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")

    assert pool.current() is None and pool.peek() is None and pool.entries() == []
    assert not pool.has_credentials() and pool.acquire_lease(borrowed.id) is None
    assert pool.entry_id_for_api_key("tok-root") is None
    assert pool.select() is None
    assert pool._refresh_entry(borrowed, force=True) is None
    pool._persist()
    assert posts == []
    assert not _store(work).get("credential_pool")
    assert (root / "auth.json").read_bytes() == before


def test_a_running_pool_keeps_the_profiles_own_keys_after_the_opt_out(root, work, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-own")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-own")
    mixed, own = load_pool("openrouter"), load_pool("deepseek")
    _write_store(work)  # what loading saved: this profile holds no rows, as with a read-only store
    _write_store(root, pool={"openai-codex": [_codex_row("root")]})
    _write_store(work, providers={"openai-codex": {"tokens": {"access_token": "tok-work", "refresh_token": "ref-work"}}})
    signed_in = load_pool("openai-codex")

    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")

    assert [e.runtime_api_key for e in mixed.entries()] == ["sk-or-own"]
    assert own.select() is not None
    assert [e.access_token for e in signed_in.entries()] == ["tok-work"]


def test_a_running_pool_saves_the_state_of_the_profiles_own_key_only(root, work, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-own")
    later = time.time() + 5000
    _write_store(root, pool={"deepseek": [
        {**_key_row("root"), "last_status": "exhausted", "last_status_at": time.time(), "last_error_code": 429,
         "last_error_reset_at": later}]})
    pool = load_pool("deepseek")
    own = next(e for e in pool.entries() if e.source == "env:DEEPSEEK_API_KEY")
    assert pool.next_available_at() is None and not pool._is_sole_credential()
    _write_store(work)
    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")

    assert pool._is_sole_credential()
    pool.mark_exhausted_and_rotate(status_code=402, api_key_hint="sk-ds-own")

    (row,) = _store(work)["credential_pool"]["deepseek"]
    assert row["id"] == own.id and row["last_status"] == "exhausted"
    borrowed = CredentialPool("deepseek", [e for e in pool._entries if e.id in pool._lent_ids])
    borrowed._lent_ids = pool._lent_ids
    assert borrowed.next_available_at() is None and borrowed._is_sole_credential()


def test_removing_the_last_own_key_from_a_running_pool_is_saved_after_the_opt_out(root, work, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-own")
    _write_store(root, pool={"deepseek": [_key_row("root")]})
    pool = load_pool("deepseek")
    own = next(e for e in pool.entries() if e.source == "env:DEEPSEEK_API_KEY")
    saved = [row["id"] for row in _store(work)["credential_pool"]["deepseek"]]
    assert own.id in saved
    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")

    index, _entry, _error = pool.resolve_target(own.id)
    assert index is not None and pool.remove_index(index) is not None

    left = [row["id"] for row in _store(work)["credential_pool"]["deepseek"]]
    assert left == [row_id for row_id in saved if row_id != own.id]


def test_an_own_login_seeded_over_a_borrowed_row_is_not_saved_under_its_id(root, work):
    """Saved so, turning the key on again would take it for a copy of the default profile's login."""
    _write_store(root, pool={"openai-codex": [{**_codex_row("root"), "source": "device_code"}]})
    _write_store(work, providers={"openai-codex": {"tokens": {"access_token": "tok-work", "refresh_token": "ref-work"}}})
    pool = load_pool("openai-codex")
    assert [(e.id, e.access_token) for e in pool.entries()] == [("row-root", "tok-work")]
    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")

    pool.mark_exhausted_and_rotate(status_code=429, api_key_hint="tok-work")

    assert not _store(work).get("credential_pool")


def test_an_own_login_written_into_the_default_profiles_row_stays_the_profiles_own(root, work):
    """With the key on, loading saves this profile's token in the default profile's ``device_code`` row."""
    from hermes_cli.login_inheritance import reads_default_profile_login

    _write_store(root, pool={"openai-codex": [{**_codex_row("root"), "source": "device_code"}]})
    _write_store(work, providers={"openai-codex": {"tokens": {"access_token": "tok-work", "refresh_token": "ref-work"}}})
    load_pool("openai-codex")
    assert _store(root)["credential_pool"]["openai-codex"][0]["access_token"] == "tok-work"

    pool = load_pool("openai-codex")
    assert not reads_default_profile_login("openai-codex")
    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")
    entry = pool.select()
    assert entry is not None and entry.access_token == "tok-work"


def test_an_own_nous_login_without_an_access_token_is_not_lent(root, work):
    _write_store(root)
    _write_store(work, providers={"nous": {"access_token": None, "agent_key": "ak-TEST"}})

    assert not load_pool("nous")._lent_ids


def test_a_login_seeded_from_the_default_profiles_state_is_lent_too(root, work):
    """The default profile's Nous login has no pool row: the pool builds one from its provider state."""
    pool = load_pool("nous")
    assert [e.refresh_token for e in pool.entries()] == ["ref-nous"]

    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")

    assert pool.entries() == [] and pool.select() is None


@pytest.mark.parametrize("lock", [lambda: auth_mod._auth_store_lock(), lambda: auth_nous._nous_shared_store_lock()],
                         ids=["auth-store", "shared-nous"])
def test_the_setting_is_read_before_a_login_store_lock_and_kept_until_its_release(root, work, monkeypatch, lock):
    """Reading config under the lock could wait for a config save that is itself waiting for the lock."""
    import hermes_cli.config as config_mod
    from hermes_cli.login_inheritance import inherits_default_logins

    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")
    with monkeypatch.context() as patch, lock():
        patch.setattr(config_mod, "load_config_readonly", lambda: pytest.fail("config read under a login-store lock"))
        with auth_mod._auth_store_lock(target_path=root / "auth.json"):
            assert inherits_default_logins() is False
        assert auth_mod._global_auth_file_path() is None

    (work / "config.yaml").write_text("", encoding="utf-8")
    assert inherits_default_logins() is True


def test_the_setting_held_under_a_lock_is_that_homes_only(root, work):
    from hermes_cli.login_inheritance import inherits_default_logins
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")
    other = root / "profiles" / "other"
    other.mkdir()
    with auth_mod._auth_store_lock():
        token = set_hermes_home_override(str(other))
        try:
            assert inherits_default_logins() is True
            with auth_mod._auth_store_lock():
                assert inherits_default_logins() is True
        finally:
            reset_hermes_home_override(token)
        assert inherits_default_logins() is False


def test_an_unreadable_remote_config_is_not_taken_for_consent(root, work, monkeypatch):
    """Only the login that fetches the config may go ahead without the setting."""
    import hermes_cli.config as config_mod
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.login_inheritance import inherits_default_logins

    refused = ConfigBackendUnavailable("plane down")

    def unavailable():
        raise refused

    monkeypatch.setattr(config_mod, "load_config_readonly", unavailable)
    with pytest.raises(ConfigBackendUnavailable):
        inherits_default_logins()
    refused.reentered = True
    assert inherits_default_logins() is True


@pytest.mark.parametrize("text, inherits", [
    ("auth: [\n  inherit_default_logins: false\n", False),
    ("- auth:\n    inherit_default_logins: no\n", False),
    ("auth: [\n  inherit_default_logins: true\n", True),
    ("auth: [\n  # inherit_default_logins: false\n", True),
    ("model: [\n", True)], ids=["off", "off-not-a-mapping", "on", "only-a-comment", "never-set"])
def test_a_broken_config_does_not_turn_sharing_back_on(root, work, text, inherits):
    """The defaults stand in for a file that cannot be parsed; a profile that never set the key is unaffected."""
    (work / "config.yaml").write_text(text, encoding="utf-8")

    assert bool(load_pool("openai-codex").entries()) is inherits


@pytest.mark.parametrize("restarted", [False, True], ids=["same-process", "backup-after-restart"])
def test_an_opt_out_saved_with_a_typo_counts_over_the_last_good_config(root, work, restarted):
    """The last good config stands in for the broken file, but it is older than the opt-out."""
    import hermes_cli.config as config_mod
    from hermes_cli.config_read_errors import FailedConfigRead
    from hermes_cli.login_inheritance import inherits_default_logins

    path = work / "config.yaml"

    def replaced_by(text: str | None) -> bool:
        if path.is_dir():
            path.rmdir()
        path.write_text("display:\n  skin: mono\n", encoding="utf-8")
        assert inherits_default_logins() is True
        path.unlink()
        if text is None:
            path.mkdir()  # cannot be read as a file
        else:
            path.write_text(text, encoding="utf-8")
        if restarted:
            config_mod._LAST_EXPANDED_CONFIG_BY_PATH.clear()
            config_mod._LOAD_CONFIG_CACHE.clear()
        served = config_mod.load_config_readonly()
        assert isinstance(served, FailedConfigRead) and served["display"]["skin"] == "mono"
        first = inherits_default_logins()
        assert inherits_default_logins() is first
        return first

    assert replaced_by("model: [\n" + OPT_OUT) is False
    assert replaced_by("model: [\n") is True
    assert replaced_by(None) is True


@pytest.mark.parametrize("text, encoding, inherits", [
    (OPT_OUT, "utf-16", False),
    ("auth:\n  inherit_default_logins: true\n", "utf-16", True),
    ("model: [\r# mine\rauth:\r  inherit_default_logins: false\r", "utf-8", False),
], ids=["utf-16", "utf-16-true", "cr-only"])
def test_an_opt_out_is_found_in_a_broken_config_however_it_was_saved(root, work, text, encoding, inherits):
    """Windows editors save UTF-16, which the config loader cannot read."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.config_read_errors import FailedConfigRead
    from hermes_cli.login_inheritance import inherits_default_logins

    (work / "config.yaml").write_text("display:\n  skin: mono\n", encoding="utf-8")
    assert inherits_default_logins() is True
    (work / "config.yaml").write_bytes(text.encode(encoding))

    assert isinstance(load_config_readonly(), FailedConfigRead)
    assert inherits_default_logins() is inherits


def test_an_own_login_is_not_moved_into_the_default_profile(root, work):
    """With the key on, the default profile's pool row can carry this profile's tokens for a while, so equal
    tokens do not prove a copy: consolidating would sign this profile out and the default one in to its account."""
    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")
    _write_store(root, pool={"openai-codex": [{**_codex_row("work"), "id": "row-root"}]})
    _write_store(work, pool={"openai-codex": [_codex_row("work")]})
    before = (root / "auth.json").read_bytes()

    assert [e.access_token for e in load_pool("openai-codex").entries()] == ["tok-work"]
    assert (root / "auth.json").read_bytes() == before


def test_a_grant_the_default_profile_still_holds_is_published_beside_another_account(root, work):
    """The store holds another account only: the default profile must still get the rotated token."""
    auth_nous._write_shared_nous_state(_nous("ref-other", sid="other-grant", sub="other-account"), renewal=False)
    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")

    auth_nous._write_shared_nous_state(_nous("ref-2", sid="root-grant"), renewal=True)

    shared = _shared_file(root)
    assert (shared["refresh_token"], shared["renewal"]["refresh_token"]) == ("ref-other", "ref-2")


def test_a_profile_sharing_a_grant_does_not_take_a_newer_sign_in_to_the_account(root, work):
    auth_nous._write_shared_nous_state(_nous("ref-new-sign-in", sid="new-grant", issued=50), renewal=False)
    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")
    own = _nous("ref-nous", sid="root-grant")

    assert auth_nous._merge_shared_nous_oauth_state(own) is False
    assert own["refresh_token"] == "ref-nous"


def _reject(state: dict) -> None:
    error = auth_mod.AuthError("revoked", provider="nous", code="invalid_grant", relogin_required=True)
    auth_nous._quarantine_nous_oauth_state(state, error, reason="test")


def test_a_rejected_nous_grant_leaves_the_shared_store_without_other_logins(root, work):
    dead, other = _nous("ref-1", sid="root-grant"), _nous("ref-other", sid="other-grant", sub="other-account")
    path = root.parent / "shared" / "nous_auth.json"

    def shared_after(rejected: dict, first: dict, *renewals: dict) -> dict | None:
        path.unlink(missing_ok=True)
        (work / "config.yaml").write_text("", encoding="utf-8")
        auth_nous._write_shared_nous_state(first, renewal=False)
        for state in renewals:
            auth_nous._write_shared_nous_state(state, renewal=True)
        (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")
        _reject(dict(rejected))
        return _shared_file(root) if path.exists() else None

    assert shared_after(dead, dead) is None
    alone = shared_after(dead, dead, other)
    assert alone and alone["refresh_token"] == "ref-other" and "renewal" not in alone
    kept = shared_after(dead, other, dead)
    assert kept and kept["refresh_token"] == "ref-other" and "renewal" not in kept
    newer = shared_after(_nous("ref-0", sid="root-grant", issued=-100), dead)
    assert newer and newer["refresh_token"] == "ref-1"
    unrelated = shared_after(dead, other)
    assert unrelated and unrelated["refresh_token"] == "ref-other"


def test_setting_up_the_portal_identity_keeps_a_newer_shared_token(root, work):
    from hermes_cli.anon_auth import _reconcile_and_provision

    auth_nous._write_shared_nous_state(_nous("ref-new", sid="root-grant"), renewal=False)
    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")
    _write_store(work, providers={"nous": _nous("ref-old", sid="root-grant", issued=-100)})

    state = _reconcile_and_provision(timeout_seconds=1.0)

    assert state is not None and state["refresh_token"] == "ref-old"
    assert _shared_file(root)["refresh_token"] == "ref-new"


def test_the_sign_in_command_names_the_profile_once_it_is_on_its_own(root, work):
    from hermes_cli.web_server_oauth import _profile_cli_command

    assert _profile_cli_command("openai-codex", "hermes auth add openai-codex") == "hermes auth add openai-codex"
    (work / "config.yaml").write_text(OPT_OUT, encoding="utf-8")
    assert _profile_cli_command("openai-codex", "hermes auth add openai-codex") == "hermes -p work auth add openai-codex"
