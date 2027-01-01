"""A model package manages the pooled logins of the providers it published, and nobody else's."""

import contextvars
import json
import os
import shutil
import threading
import time
from argparse import Namespace
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

import hermes_yaml as yaml
import providers
from agent import credential_pool_plugin
from agent.auxiliary_unavailable import pool_cooldown_message
from agent.credential_pool import PooledCredential, load_pool
from agent.runtime_scope import bind_state, scope_for_profile
from hermes_cli import plugins
from hermes_cli.auth import _auth_store_lock, _merge_disk_cooldown_state, get_auth_status
from hermes_cli.auth_commands import auth_list_command, auth_refresh_command, auth_remove_command
from hermes_cli.auth_constants import AUTH_LOCK_TIMEOUT_SECONDS, AuthError
from hermes_cli.auth_plugin_providers import plugin_auth_handler
from hermes_cli.model_switch_providers import expired_oauth_pools
from hermes_cli.models_detect import saved_provider_is_gone, stored_login_status
from hermes_cli.plugin_host_wire import PluginHostError
from hermes_cli.runtime_provider import resolve_runtime_provider, stored_pool
from hermes_cli.web_routers.oauth_cli_login import account_rows, remove_account
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import _home_with_plugins

_PACKAGE = """
import dataclasses
import os
from hermes_sdk import Plugin
from hermes_sdk.providers import ProviderProfile

plugin = Plugin()


def plain(value):
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    return [plain(item) for item in value] if isinstance(value, tuple) else value


def build(services):
    class Plan(ProviderProfile):
        def build_extra_body(self, provider="", call="logins", opener="logins", args=(), kwargs=None,
                             options=None, **_ignored):
            if call == "inherited_login_dir":
                folder = services.inherited_login_dir
                return {"pid": os.getpid(), "value": folder and str(folder)}
            handle = getattr(services, opener)(provider or self.name, **(options or {}))
            return {"pid": os.getpid(), "value": plain(getattr(handle, call)(*args, **(kwargs or {})))}

    def refresh(entry):
        raise AssertionError("managing logins refreshed a token")

    def auth(action, args):
        if action != "add":
            return False
        services.logins("PROVIDER").add("at-cli", label="cli@example.com", refresh_token="rt-cli", subject="cli")
        return True

    return Plan(name="PROVIDER", auth_type="AUTH_TYPE", single_use_refresh_token="PROVIDER" == "once-plan",
                refresh_credential=refresh, auth_handler=auth)


plugin.model_provider(build)
"""


def _package(provider: str, auth_type: str = "oauth_external") -> str:
    return _PACKAGE.replace("PROVIDER", provider).replace("AUTH_TYPE", auth_type)


_PACKAGES = {"acme": _package("acme-plan"), "acme-cli": _package("acme-cli", "external_process"),
             "other": _package("other-plan"), "keys": _package("keys-plan", "api_key"),
             "shadow": _package("nous"), "once": _package("once-plan")}


def _install(home: Path, **changes: Any) -> None:
    """Record every package in *home* as a catalog install at its pin; *changes* edit the ``acme`` one."""
    rows = {name: {"source": "https://example.com/x", "revision": "a" * 40, "catalog": {
        "name": name, "tier": "verified", "pin": "a" * 40, "sha": "a" * 40}} for name in _PACKAGES}
    rows["acme"]["catalog"] |= changes
    (home / "plugins" / ".install-metadata.json").write_text(json.dumps(rows))


class Homes:
    def __init__(self, root: Path, isolation: str) -> None:
        self.root, self.work, self.isolation = root, root / "profiles" / "work", isolation

    def call(self, call: str, *args: object, home: Path | None = None, via: str = "acme-plan", **options: Any) -> Any:
        home = home or self.root
        with bind_state(scope_for_profile(home), secrets={}, terminal=False):
            profile = providers.get_provider_profile(via)
            assert profile is not None, providers.plugin_load_errors()
            reply = profile.build_extra_body(call=call, args=list(args), **options)
        assert (reply["pid"] != os.getpid()) == (self.isolation == "host")
        return reply["value"]

    def add_package(self, folder: str, code: str, home: Path | None = None) -> Path:
        """Install a package from a local directory: it has no install record."""
        package = (home or self.root) / "plugins" / folder
        package.mkdir(parents=True)
        (package / "plugin.yaml").write_text(f"name: {package.name}\nkind: model-provider\n")
        (package / "__init__.py").write_text(code)
        return package

    def save_row(self, provider: str, home: Path | None = None, **fields: Any) -> None:
        """Save the login ``old`` without the handle, as a plugin or ``hermes auth add`` does."""
        with bind_state(scope_for_profile(home or self.root), secrets={}, terminal=False):
            load_pool(provider).add_entry(PooledCredential(**{
                "provider": provider, "id": "old", "label": "old", "auth_type": "oauth", "priority": 0,
                "source": "manual:x", "access_token": "at-old", **fields}))

    def refused(self, provider: str, home: Path | None = None) -> None:
        """Every installed package that published *provider*, live or not, is refused its logins."""
        home = home or self.root
        before = self.rows(home, provider)
        with bind_state(scope_for_profile(home), secrets={}, terminal=False):
            layer = providers._home_layer()
            publishers = [staged.registry[provider] for staged in layer.publications.values() if provider in staged.registry]
            assert publishers
            for profile in publishers:
                for call, args in (("logins", ()), ("find_reference", ("at-old",)), ("remove", ("old",)),
                                   ("sign_out", ("old", "no")), ("reinstate", ("old",))):
                    with pytest.raises(PermissionError, match="did not publish"):
                        profile.build_extra_body(provider=provider, call=call, args=list(args))
                with pytest.raises(PermissionError, match="did not publish"):
                    profile.build_extra_body(provider=provider, call="add", args=["at-new"], kwargs={"label": "new"})
                with pytest.raises(PermissionError, match="did not publish"):
                    profile.build_extra_body(provider=provider, opener="external_logins", call="reference", args=["old"])
        assert self.rows(home, provider) == before

    def rows(self, home: Path, provider: str = "acme-plan") -> list[dict[str, Any]]:
        store = home / "auth.json"
        return json.loads(store.read_text())["credential_pool"].get(provider, []) if store.exists() else []


@pytest.fixture
def homes(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Homes]:
    """The default profile and ``work``. The parameter is the isolation mode and, for each, its packages:
    under ``host`` every package costs one extraction process."""
    isolation, *installed = getattr(request, "param", ("in_process", _PACKAGES, _PACKAGES))
    root = _home_with_plugins(tmp_path, monkeypatch, dict.fromkeys(_PACKAGES, ""), isolation=isolation)
    shutil.rmtree(root / "plugins")
    homes = Homes(root, isolation)
    homes.work.mkdir(parents=True)
    (homes.work / "config.yaml").write_text((root / "config.yaml").read_text())
    for home, packages in zip((root, homes.work), installed, strict=True):
        (home / "plugins").mkdir()
        for name in packages:
            package = home / "plugins" / name
            package.mkdir()
            (package / "plugin.yaml").write_text(f"name: {name}\nkind: model-provider\n")
            (package / "__init__.py").write_text(_PACKAGES[name])
        _install(home)
    with isolated_provider_registry():
        try:
            yield homes
        finally:
            for home in (root, homes.work):
                with bind_state(scope_for_profile(home), secrets={}, terminal=False):
                    manager = plugins.get_plugin_manager()
                    manager.unload()
                    if host := manager._running_plugin_host():
                        host.shutdown()


def _both_modes(root: tuple[str, ...], work: tuple[str, ...] = ()) -> pytest.MarkDecorator:
    return pytest.mark.parametrize(
        "homes", [("in_process", root, work), ("host", root, work)], indirect=True, ids=["in_process", "host"])


@_both_modes(("acme",))
def test_an_oauth_package_saves_replaces_benches_and_removes_its_own_logins(homes: Homes) -> None:
    expires = time.time() + 3600
    first = homes.call("add", "at-1", kwargs={
        "label": "a@example.com", "refresh_token": "rt-1", "expires_at": expires, "subject": "acct-a"})
    other = homes.call("add", "at-2", kwargs={"label": "b@example.com", "refresh_token": "rt-2", "subject": "acct-b"})
    assert (first["state"], first["subject"], first["inherited"]) == ("active", "acct-a", False)
    again = homes.call("add", "at-3", kwargs={"label": "a@example.com", "refresh_token": "rt-3", "subject": "acct-a"})

    listed = homes.call("logins")
    assert [(row["id"], row["state"]) for row in listed] == [(again["id"], "active"), (other["id"], "ready")]
    assert not {"at-", "rt-"} & {text[:3] for row in listed for text in map(str, row.values())}
    stored = {row["id"]: row for row in homes.rows(homes.root)}
    assert stored.keys() == {again["id"], other["id"]}
    assert (stored[again["id"]]["access_token"], stored[again["id"]]["refresh_token"]) == ("at-3", "rt-3")
    assert homes.call("find_reference", "at-2")["id"] == other["id"]
    assert homes.call("find_reference", "at-1") is None

    # A bench whose reply named no reset time still rests, for as long as the pool rests it.
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        load_pool("acme-plan").mark_exhausted_and_rotate(status_code=429, credential_id=again["id"])
        load_pool("acme-plan").mark_exhausted_and_rotate(status_code=401, credential_id=other["id"])
        returns = load_pool("acme-plan").next_available_at()
    benched = homes.call("logins")
    assert [(row["state"], row["limit_bench"]) for row in benched] == [("rate_limited", True), ("rate_limited", False)]
    assert min(row["reset_at"] for row in benched) == pytest.approx(returns)

    assert homes.call("reinstate", again["id"]) is True
    assert homes.call("sign_out", again["id"], "revoked") is True
    assert homes.call("logins")[0]["state"] == "signed_out"
    assert homes.call("remove", again["id"]) is True
    assert homes.call("remove", again["id"]) is False
    assert [row["id"] for row in homes.rows(homes.root)] == [other["id"]]
    with pytest.raises(ValueError, match="external CLI"):
        homes.call("add", "at-4", kwargs={"label": "x", "login_dir": "/tmp/x"})


@_both_modes(("acme",))
def test_a_login_saved_before_the_handle_is_replaced_by_its_declared_subject_key(homes: Homes) -> None:
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        for account in ("a", "b"):
            load_pool("acme-plan").add_entry(PooledCredential(
                provider="acme-plan", id=f"old-{account}", label=account, auth_type="oauth", priority=0,
                source="manual:loopback_pkce", access_token=f"at-old-{account}", refresh_token=f"rt-old-{account}",
                extra={"acme_sub": f"acct-{account}", "id_token": "secret"}))
    declared = {"options": {"subject_extra_keys": ["sub", "acme_sub"]}}
    assert [row["subject"] for row in homes.call("logins")] == ["", ""]
    assert [row["subject"] for row in homes.call("logins", **declared)] == ["acct-a", "acct-b"]
    new = homes.call("add", "at-new", kwargs={"label": "a", "refresh_token": "rt-new", "subject": "acct-a"}, **declared)
    assert [(row["id"], row["subject"]) for row in homes.call("logins", **declared)] == [
        (new["id"], "acct-a"), ("old-b", "acct-b")]
    assert {row["id"] for row in homes.rows(homes.root)} == {new["id"], "old-b"}
    with pytest.raises(ValueError, match="may hold a token"):
        homes.call("logins", options={"subject_extra_keys": ["id_token"]})


@_both_modes(("acme", "acme-cli"))
def test_only_an_external_cli_package_reads_references(homes: Homes) -> None:
    cli = {"via": "acme-cli", "opener": "external_logins"}
    token = homes.call("add", "token-1", kwargs={"label": "token", "kind": "token"}, **cli)
    folder = homes.call("add", "dir:/x", kwargs={"label": "folder", "login_dir": "/x", "priority": 0}, **cli)
    login, reference = homes.call("current", **cli)
    assert (login["id"], login["state"], reference) == (folder["id"], "active", "dir:/x")
    assert homes.call("reference", token["id"], **cli) == "token-1"
    assert homes.call("record_login_dir", token["id"], "/y", **cli) is True
    assert {row["login_dir"] for row in homes.call("logins", via="acme-cli")} == {"/x", "/y"}
    for login_id in (token["id"], folder["id"]):
        homes.call("sign_out", login_id, "signed out", **cli)
    assert homes.call("current", **cli) is None
    with pytest.raises(ValueError, match="external CLI"):
        homes.call("add", "t", kwargs={"label": "x", "refresh_token": "rt"}, **cli)

    with pytest.raises(ValueError, match="not an external-process provider"):
        homes.call("current", opener="external_logins")
    with pytest.raises((AttributeError, PluginHostError), match="no attribute 'current'"):
        homes.call("current")
    with pytest.raises(PermissionError, match="did not publish"):
        homes.call("logins", provider="acme-plan", via="acme-cli")


@pytest.mark.parametrize(("homes", "via"), [
    (("in_process", ("acme",), ("acme",)), "acme-plan"),
    (("in_process", ("once",), ("once",)), "once-plan"),  # single-use grants: Hermes writes lent rows back to root
    (("host", ("acme",), ("acme",)), "acme-plan"),
], indirect=["homes"], ids=["in_process", "single_use", "host"])
def test_an_inherited_login_is_listed_but_never_changed_or_copied(homes: Homes, via: str) -> None:
    lent = homes.call("add", "at-root", via=via, kwargs={"label": "root", "refresh_token": "rt-root", "subject": "acct"})
    homes.call("add", "at-root-2", via=via, kwargs={"label": "root 2", "refresh_token": "rt-root-2", "subject": "acct-2"})
    before = homes.rows(homes.root, via)
    seen, second = homes.call("logins", home=homes.work, via=via)
    assert (seen["id"], seen["inherited"], second["inherited"]) == (lent["id"], True, True)
    for call, args in (("remove", ()), ("sign_out", ("no",)), ("reinstate", ())):
        assert homes.call(call, lent["id"], *args, home=homes.work, via=via) is False
    assert homes.rows(homes.work, via) == []

    own = homes.call("add", "at-work", home=homes.work, via=via, kwargs={"label": "work", "refresh_token": "rt-w", "subject": "acct"})
    assert own["inherited"] is False
    assert [row["access_token"] for row in homes.rows(homes.work, via)] == ["at-work"]
    assert homes.rows(homes.root, via) == before
    assert homes.call("remove", own["id"], home=homes.work, via=via) is True
    assert [row["inherited"] for row in homes.call("logins", home=homes.work, via=via)] == [True, True]


@_both_modes(("acme",), ("acme",))
def test_an_inherited_login_that_names_no_package_is_listed_only_for_a_reviewed_install(homes: Homes) -> None:
    homes.save_row("acme-plan", refresh_token="rt-old")  # as saved before rows named their package
    before = homes.rows(homes.root)
    metadata = homes.work / "plugins" / ".install-metadata.json"

    def seen() -> list[tuple[str, bool]]:
        found = homes.call("find_reference", "at-old", home=homes.work)
        listed = [(row["id"], row["inherited"]) for row in homes.call("logins", home=homes.work)]
        assert listed == ([(found["id"], found["inherited"])] if found else [])
        return listed

    assert seen() == [("old", True)]
    for call, args in (("remove", ()), ("sign_out", ("no",)), ("reinstate", ())):
        assert homes.call(call, "old", *args, home=homes.work) is False
    for change in ({"tier": "community"}, {"pin": ""}):
        _install(homes.work, **change)
        assert seen() == []
    metadata.unlink()  # a local directory install
    assert seen() == []
    _install(homes.root, tier="community")  # the install in the profile being served decides
    _install(homes.work)
    assert seen() == [("old", True)]
    assert [row["id"] for row in homes.call("logins")] == ["old"]  # its own profile lists it for any install
    assert homes.rows(homes.root) == before
    assert homes.rows(homes.work) == []


@_both_modes(("acme-cli",), ("acme-cli",))
def test_an_earlier_cli_login_works_in_the_profile_that_holds_it_and_is_never_inherited(homes: Homes) -> None:
    cli = {"via": "acme-cli", "opener": "external_logins"}
    homes.save_row("acme-cli", access_token="dir:/root", base_url="process://acme-cli")
    assert homes.call("logins", home=homes.work, **cli) == []
    assert homes.call("current", home=homes.work, **cli) is None
    assert homes.call("reference", "old", home=homes.work, **cli) is None
    homes.save_row("acme-cli", home=homes.work, access_token="dir:/work", base_url="process://acme-cli")
    for home, reference in ((homes.root, "dir:/root"), (homes.work, "dir:/work")):
        login, current = homes.call("current", home=home, **cli)
        assert (login["id"], login["inherited"], current) == ("old", False, reference)
        assert homes.call("reference", "old", home=home, **cli) == reference


def test_every_rewrite_of_a_login_keeps_its_package(homes: Homes, refreshing: tuple[Any, Any, list[str]]) -> None:
    login, chat, _ = refreshing

    def packages() -> list[str | None]:
        return [row.get("published_by") for row in homes.rows(homes.root)]

    assert chat.try_refresh_matching(credential_id=login["id"], api_key_hint="at-1").access_token == "at-2"
    assert packages() == ["acme"]
    assert load_pool("acme-plan").set_extra(login["id"], note="x")
    assert packages() == ["acme"]
    homes.call("add", "at-other", kwargs={"label": "b"})
    load_pool("acme-plan").mark_exhausted_and_rotate(status_code=429, credential_id=login["id"])
    assert homes.call("reinstate", login["id"]) and homes.call("sign_out", login["id"], "paused")
    assert load_pool("acme-plan").move_entry(login["id"], 1)
    assert packages() == ["acme", "acme"]


@_both_modes(("acme",), ("acme",))
def test_the_inherited_login_folder_follows_the_profiles_inheritance(homes: Homes) -> None:
    assert homes.call("inherited_login_dir") is None
    assert homes.call("inherited_login_dir", home=homes.work) == str(homes.root / "cli-logins" / "acme")
    for change in ({"tier": "community"}, {"pin": ""}, {"name": ""}):
        _install(homes.work, **change)
        with pytest.raises(PermissionError, match="tier verified or official"):
            homes.call("inherited_login_dir", home=homes.work)
    (homes.work / "plugins" / ".install-metadata.json").unlink()
    with pytest.raises(PermissionError, match="tier verified or official"):
        homes.call("inherited_login_dir", home=homes.work)
    _install(homes.work)
    config = yaml.safe_load((homes.work / "config.yaml").read_text())
    (homes.work / "config.yaml").write_text(yaml.safe_dump({**config, "auth": {"inherit_default_logins": False}}))
    assert homes.call("inherited_login_dir", home=homes.work) is None


@pytest.mark.parametrize("strategy", ["round_robin", "least_used"])
def test_sign_out_does_not_spend_another_logins_turn(homes: Homes, strategy: str) -> None:
    path = homes.root / "config.yaml"
    config = yaml.safe_load(path.read_text())
    config["credential_pool_strategies"] = {"acme-plan": strategy}
    path.write_text(yaml.safe_dump(config))
    first, _, last = [homes.call("add", name, kwargs={"label": name}) for name in ("first", "second", "last")]
    assert homes.call("sign_out", last["id"], "paused")
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        pool = load_pool("acme-plan")
        assert [(row.label, row.request_count) for row in pool.entries()] == [("first", 0), ("second", 0), ("last", 0)]
        assert pool.select().id == first["id"]


def _select_after_the_prune_window(homes: Homes, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The logins left once maintenance ran 25 hours from now."""
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False), monkeypatch.context() as clock:
        tomorrow = time.time() + 25 * 3600
        clock.setattr(time, "time", lambda: tomorrow)
        load_pool("acme-plan").choose()
    return [row["id"] for row in homes.rows(homes.root)]


@_both_modes(("acme",))
def test_a_signed_out_login_can_be_reinstated_after_the_prune_window(homes: Homes, monkeypatch: pytest.MonkeyPatch) -> None:
    login = homes.call("add", "first", kwargs={"label": "first"})
    assert homes.call("sign_out", login["id"], "paused")
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        for status in (429, 401):  # requests that were under way
            load_pool("acme-plan").mark_exhausted_and_rotate(status_code=status, credential_id=login["id"])
    assert _select_after_the_prune_window(homes, monkeypatch) == [login["id"]]
    assert homes.call("logins")[0]["state"] == "signed_out"
    assert homes.call("reinstate", login["id"]) is True
    assert homes.call("logins")[0]["state"] == "active"


@pytest.mark.parametrize("signed_out", ["never", "after", "before", "reinstated"])
def test_a_failed_grant_is_still_pruned(homes: Homes, monkeypatch: pytest.MonkeyPatch, signed_out: str) -> None:
    login = homes.call("add", "first", kwargs={"label": "first"})
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        chat = load_pool("acme-plan")
        if signed_out in ("before", "reinstated"):
            assert homes.call("sign_out", login["id"], "paused")
            assert chat.select() is None
        if signed_out == "reinstated":
            assert homes.call("reinstate", login["id"])
            entry = chat.select()
            assert entry is not None
            chat._mark_dead_refresh_grant(entry, RuntimeError("the refresh was refused"))
        else:
            chat.mark_exhausted_and_rotate(
                status_code=401, credential_id=login["id"], error_context={"reason": "invalid_grant"})
        if signed_out == "after":
            assert homes.call("sign_out", login["id"], "paused")
    assert homes.call("logins")[0]["state"] == "signed_out"
    assert _select_after_the_prune_window(homes, monkeypatch) == []


@pytest.mark.parametrize("strategy", ["fill_first", "round_robin", "least_used"])
def test_a_running_chat_moves_on_when_its_login_is_signed_out(homes: Homes, strategy: str) -> None:
    path = homes.root / "config.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "credential_pool_strategies": {"acme-plan": strategy}}))
    first, second = [homes.call("add", name, kwargs={"label": name})["id"] for name in ("first", "second")]
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        chat = load_pool("acme-plan")
        assert chat.select().id == first
        assert homes.call("sign_out", first, "paused")
        assert [chat.select().id, chat.select().id] == [second, second]


@pytest.fixture
def refreshing(homes: Homes, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[dict[str, Any], Any, list[str]]]:
    """A saved login, a chat that selected it, and the refresh tokens its provider was asked to spend."""
    login = homes.call("add", "at-1", kwargs={"label": "a", "refresh_token": "rt-1"})
    spent: list[str] = []

    def refresh(entry: PooledCredential) -> dict[str, str]:
        spent.append(str(entry.refresh_token))
        return {"access_token": "at-2", "refresh_token": "rt-2"}

    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        monkeypatch.setattr(providers.get_provider_profile("acme-plan"), "refresh_credential", refresh)
        chat = load_pool("acme-plan")
        assert chat.select().id == login["id"]
        yield login, chat, spent


def _stored(homes: Homes) -> tuple[Any, ...]:
    [row] = homes.rows(homes.root)
    return row["last_status"], row.get("failure_reason"), row["access_token"], row["refresh_token"]


def test_a_late_401_does_not_refresh_a_signed_out_login(homes: Homes, refreshing: tuple[Any, Any, list[str]]) -> None:
    login, chat, spent = refreshing
    assert homes.call("sign_out", login["id"], "paused")
    assert chat.try_refresh_matching(credential_id=login["id"], api_key_hint="at-1") is None
    assert (spent, _stored(homes)) == ([], ("dead", "explicit_sign_out", "at-1", "rt-1"))
    assert homes.call("reinstate", login["id"])
    assert chat.select().id == login["id"]
    assert chat.try_refresh_matching(credential_id=login["id"], api_key_hint="at-1").access_token == "at-2"
    assert (spent, _stored(homes)) == (["rt-1"], ("ok", None, "at-2", "rt-2"))


@pytest.mark.parametrize("status_code", [401, 429])
def test_a_chat_that_saw_a_sign_out_accepts_the_reinstated_login(
    homes: Homes, refreshing: tuple[Any, Any, list[str]], status_code: int,
) -> None:
    login, chat, _ = refreshing
    assert homes.call("sign_out", login["id"], "paused")
    chat.mark_exhausted_and_rotate(status_code=429, credential_id=login["id"])  # a request under way
    assert homes.call("reinstate", login["id"])
    if status_code == 401:
        assert chat.try_refresh_matching(credential_id=login["id"], api_key_hint="at-1").access_token == "at-2"
    else:
        chat.mark_exhausted_and_rotate(status_code=429, credential_id=login["id"])
    assert homes.call("logins")[0]["state"] == ("active" if status_code == 401 else "rate_limited")


def test_a_sign_out_waiting_for_a_refresh_stands(
    homes: Homes, refreshing: tuple[Any, Any, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    login, chat, _ = refreshing
    at_the_lock = threading.Event()
    signing_out: list[Future[bool]] = []
    refresher = threading.get_ident()

    def store_lock(*args: Any, **kwargs: Any) -> Any:
        if threading.get_ident() != refresher:
            at_the_lock.set()
        return _auth_store_lock(*args, **kwargs)

    with ThreadPoolExecutor(1) as other_thread:  # joined on the way out, also when an assertion fails

        def refresh(entry: PooledCredential) -> dict[str, str]:
            signing_out.append(other_thread.submit(homes.call, "sign_out", login["id"], "paused"))
            assert at_the_lock.wait(30), "the sign-out never asked for the store lock"
            return {"access_token": "at-2", "refresh_token": "rt-2"}  # saved before the lock is released

        monkeypatch.setattr("hermes_cli.auth._auth_store_lock", store_lock)
        monkeypatch.setattr(providers.get_provider_profile("acme-plan"), "refresh_credential", refresh)
        chat.try_refresh_matching(credential_id=login["id"], api_key_hint="at-1")
        assert signing_out[0].result(30) is True
    assert _stored(homes) == ("dead", "explicit_sign_out", "at-2", "rt-2")
    assert chat.select() is None


def test_refreshing_a_signed_out_login_names_the_reset(homes: Homes, refreshing: tuple[Any, Any, list[str]]) -> None:
    login, _, spent = refreshing
    assert homes.call("sign_out", login["id"], "paused")
    with pytest.raises(SystemExit, match="signed out on request.*hermes auth reset acme-plan 1"):
        auth_refresh_command(Namespace(provider="acme-plan", target=None))
    assert spent == []


@pytest.mark.parametrize("outcome", ["rotated", "unavailable", "refused", "rotated elsewhere"])
def test_a_sign_out_during_a_refresh_stands(
    homes: Homes, refreshing: tuple[Any, Any, list[str]], monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    login, chat, _ = refreshing

    def refresh(entry: PooledCredential) -> dict[str, str]:
        if outcome == "rotated elsewhere":
            peer = load_pool("acme-plan")
            peer._adopt(peer.entries()[0], access_token="at-2", refresh_token="rt-2")
        assert contextvars.Context().run(homes.call, "sign_out", login["id"], "paused")  # not the hook's own call
        if outcome == "refused":
            raise AuthError("refused", provider="acme-plan", relogin_required=True)
        if outcome != "rotated":
            raise RuntimeError("the token endpoint is down")
        return {"access_token": "at-2", "refresh_token": "rt-2"}

    monkeypatch.setattr(providers.get_provider_profile("acme-plan"), "refresh_credential", refresh)
    assert chat.try_refresh_matching(credential_id=login["id"], api_key_hint="at-1") is None
    tokens = ("at-2", "rt-2") if outcome.startswith("rotated") else ("at-1", "rt-1")
    assert _stored(homes) == ("dead", "explicit_sign_out", *tokens)
    assert chat.select() is None
    assert homes.call("reinstate", login["id"])
    assert chat.select().access_token == tokens[0]


# A package with an OAuth and a CLI provider, whose refresh runs the handle calls that the login's label lists.
_REFRESHING = _PACKAGE.replace("PROVIDER", "acme-plan").replace("AUTH_TYPE", "oauth_external").replace(
    '"acme-plan" == "once-plan"', "True").replace(
    "import os\n", "import json\nimport os\nimport time\nfrom hermes_sdk.models import AuthError\n").replace(
    """        raise AssertionError("managing logins refreshed a token")
""", """        if entry.label == "dead":
            raise AuthError("the grant is gone", provider="acme-plan", code="gone", relogin_required=True)
        told, started = [], time.monotonic()
        for opener, call, args, kwargs in json.loads(entry.label):
            try:
                handle = getattr(services, opener)("acme-plan" if opener == "logins" else "acme-cli")
                told.append(json.dumps(plain(getattr(handle, call)(*args, **kwargs))))
            except Exception as exc:
                told.append(f"{type(exc).__name__}: {exc}")
        return {"access_token": "at-2", "refresh_token": "rt-2", "told": told, "took": time.monotonic() - started}
""") + """

@plugin.model_provider
def build_cli(services):
    return ProviderProfile(name="acme-cli", auth_type="external_process")
"""


def _refresh_with(homes: Homes, label: str, home: Path | None = None) -> dict[str, Any]:
    """Refresh the one OAuth login, saved with *label*, as a chat does after a 401, and return its stored row."""
    homes.add_package("acme", _REFRESHING, home)
    homes.save_row("acme-plan", home, label=label, refresh_token="rt-old")
    with bind_state(scope_for_profile(home or homes.root), secrets={}, terminal=False):
        chat = load_pool("acme-plan")
        homes.save_row("acme-cli", home, access_token="dir:/x", base_url="process://acme-cli")  # the store moved on
        chat.try_refresh_matching(credential_id="old", api_key_hint="at-old")
    [row] = homes.rows(home or homes.root)
    return row


@_both_modes(())
def test_a_refresh_hook_is_refused_login_changes_at_once_and_its_result_is_saved(homes: Homes) -> None:
    changes = [["logins", "sign_out", ["old", "no"], {}], ["logins", "remove", ["old"], {}],
               ["logins", "reinstate", ["old"], {}], ["logins", "add", ["at-new"], {"label": "new"}],
               ["external_logins", "sign_out", ["old", "no"], {}],
               ["external_logins", "record_login_dir", ["old", "/y"], {}]]
    row = _refresh_with(homes, json.dumps(changes))
    assert [told.partition(":")[0] for told in row["told"]] == ["RuntimeError"] * len(changes), row["told"]
    assert all("relogin_required=True" in told for told in row["told"])
    assert row["took"] < AUTH_LOCK_TIMEOUT_SECONDS
    assert (row["access_token"], row["refresh_token"], row["last_status"]) == ("at-2", "rt-2", "ok")
    [cli] = homes.rows(homes.root, "acme-cli")
    assert cli.get("last_status") is None and "login_dir" not in cli
    assert homes.call("sign_out", "old", "paused") is True  # the refresh is over


@pytest.mark.parametrize(("homes", "named"), [
    ((mode, (), ()), named) for mode in ("in_process", "host") for named in (False, True)
], indirect=["homes"], ids=["in_process", "in_process-named", "host", "host-named"])
def test_a_refresh_hook_reads_its_logins_without_waiting(homes: Homes, named: bool) -> None:
    reads = [["logins", "logins", [], {}], ["logins", "find_reference", ["at-old"], {}],
             ["external_logins", "current", [], {}], ["external_logins", "reference", ["old"], {}]]
    row = _refresh_with(homes, json.dumps(reads), homes.work if named else None)
    logins, found, current, reference = map(json.loads, row["told"])
    assert [login["id"] for login in logins] == [found["id"]] == [current[0]["id"]] == ["old"]
    assert current[1] == reference == "dir:/x"
    assert row["took"] < AUTH_LOCK_TIMEOUT_SECONDS
    assert row["access_token"] == "at-2"


@_both_modes(())
def test_a_refresh_hook_that_reports_a_dead_login_signs_it_out(homes: Homes) -> None:
    row = _refresh_with(homes, "dead")
    assert (row["last_status"], row["last_error_reason"], row["access_token"]) == ("dead", "gone", "at-old")
    assert homes.call("logins")[0]["state"] == "signed_out"


def test_work_a_refresh_hook_left_running_may_change_logins_once_it_returned(
    homes: Homes, refreshing: tuple[Any, Any, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    login, chat, _ = refreshing
    left: list[contextvars.Context] = []

    def refresh(entry: PooledCredential) -> dict[str, str]:
        left.append(contextvars.copy_context())
        with ThreadPoolExecutor(1) as thread, pytest.raises(RuntimeError, match="relogin_required=True"):
            thread.submit(left[0].run, homes.call, "sign_out", login["id"], "paused").result(30)
        return {"access_token": "at-2", "refresh_token": "rt-2"}

    monkeypatch.setattr(providers.get_provider_profile("acme-plan"), "refresh_credential", refresh)
    assert chat.try_refresh_matching(credential_id=login["id"], api_key_hint="at-1").access_token == "at-2"
    assert left[0].run(homes.call, "sign_out", login["id"], "paused") is True


@pytest.mark.parametrize("explicit", [True, False])
def test_the_signed_in_check_brings_back_only_a_login_that_failed(
    homes: Homes, monkeypatch: pytest.MonkeyPatch, explicit: bool,
) -> None:
    cli = {"via": "acme-cli", "opener": "external_logins"}
    login = homes.call("add", "dir:/x", kwargs={"label": "x"}, **cli)
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        monkeypatch.setattr(credential_pool_plugin, "_LAST_RECHECK", {})
        monkeypatch.setattr(providers.get_provider_profile("acme-cli"), "recheck_signed_out", lambda entry: True, raising=False)
        if explicit:
            assert homes.call("sign_out", login["id"], "paused", **cli)
            with pytest.raises(AuthError, match="signed out"):
                credential_pool_plugin.external_process_login("acme-cli", mode="select")
            assert homes.call("reinstate", login["id"], **cli)
        else:
            load_pool("acme-cli").mark_exhausted_and_rotate(
                status_code=401, credential_id=login["id"], error_context={"reason": "invalid_token"})
        assert credential_pool_plugin.external_process_login("acme-cli", mode="select").api_key == "dir:/x"


def test_a_late_limit_does_not_turn_a_signed_out_login_into_a_cooldown(homes: Homes) -> None:
    login = homes.call("add", "at-1", kwargs={"label": "a"})
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        chat = load_pool("acme-plan")
        assert chat.select().id == login["id"]
        assert homes.call("sign_out", login["id"], "paused")
        chat.mark_exhausted_and_rotate(status_code=429, credential_id=login["id"])
        [row] = homes.rows(homes.root)
        assert (row["last_status"], row["failure_reason"], row["last_error_code"]) == ("dead", "explicit_sign_out", 401)
        assert [entry.last_status for entry in chat.entries()] == ["dead"]
        assert homes.call("reinstate", login["id"])
        assert chat.select().id == login["id"]
        chat.mark_exhausted_and_rotate(status_code=429, credential_id=login["id"])
    assert homes.call("logins")[0]["state"] == "rate_limited"


@pytest.mark.parametrize("signed_out", ["memory", "store"])
def test_a_sign_out_outranks_a_newer_cooldown_in_either_copy(signed_out: str) -> None:
    out = {"id": "a", "access_token": "at", "last_status": "dead", "last_status_at": 100.0, "failure_reason": "explicit_sign_out"}
    cooling = {"id": "a", "access_token": "at", "last_status": "exhausted", "last_status_at": time.time(), "last_error_code": 429}
    failed = {**out, "last_status_at": time.time(), "failure_reason": None}
    reset = {"id": "a", "access_token": "at", "status_cleared_at": time.time()}

    def merged(other: dict[str, Any]) -> tuple[Any, Any]:
        row = _merge_disk_cooldown_state(*((out, other) if signed_out == "memory" else (other, out)), "acme-plan")
        return row.get("last_status"), row.get("failure_reason")

    assert merged(cooling) == ("dead", "explicit_sign_out")
    assert merged(failed) == ("dead", None)
    if signed_out == "memory":
        assert merged(reset) == (None, None)
    else:
        assert merged({**cooling, "access_token": "new sign-in"}) == ("exhausted", None)


@pytest.mark.parametrize("replaced", [False, True])
def test_a_removed_seeded_login_is_not_seeded_again(homes: Homes, monkeypatch: pytest.MonkeyPatch, replaced: bool) -> None:
    released: list[str] = []

    def seed(self: object, *, suppressed_sources: frozenset[str], explicitly_configured: bool) -> list[dict[str, str]]:
        return [] if "ambient" in suppressed_sources else [{"source": "ambient", "access_token": "at-ambient"}]

    def release(self: object, source: str) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
        def other_thread() -> None:  # a package's hook may wait for one that saves a login
            with _auth_store_lock(timeout_seconds=1):
                released.append(source)

        if source == "ambient":
            context = contextvars.copy_context()
            thread = threading.Thread(target=context.run, args=(other_thread,))
            thread.start()
            thread.join(10)
        return (("ambient",), ()) if source == "ambient" else None

    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        package = type(providers.get_provider_profile("acme-plan"))
        monkeypatch.setattr(package, "seed_pool_credentials", seed)
        monkeypatch.setattr(package, "remove_credential_source", release)
        [seeded] = load_pool("acme-plan").entries()
        load_pool("acme-plan").set_extra(seeded.id, sub="acct")
        if replaced:
            new = homes.call("add", "at-1", kwargs={"label": "a", "subject": "acct"})
        else:
            assert homes.call("remove", seeded.id) is True
        assert [entry.id for entry in load_pool("acme-plan").entries()] == ([new["id"]] if replaced else [])
    assert released == ["ambient"]


def test_a_package_reaches_no_provider_it_did_not_publish(homes: Homes) -> None:
    for name in ("other-plan", "nous", "openrouter", "custom:mine", "Acme-Plan", "missing"):
        with pytest.raises(PermissionError, match="did not publish"):
            homes.call("logins", provider=name)
    with pytest.raises(PermissionError, match="did not publish"):  # it overrides a provider Hermes signs in to
        homes.call("logins", via="nous")
    with pytest.raises(ValueError, match="no account logins"):
        homes.call("logins", via="keys-plan")
    assert homes.call("logins") == []


@pytest.mark.parametrize(("homes", "install"), [
    *((("in_process", ("acme", "acme-cli"), ()), install) for install in ("community", "git", "local")),
    (("host", ("acme", "acme-cli"), ()), "local"),
], indirect=["homes"], ids=["community", "git", "local", "host-local"])
def test_any_install_manages_the_logins_of_its_own_provider(homes: Homes, install: str) -> None:
    metadata = homes.root / "plugins" / ".install-metadata.json"
    if install == "local":
        metadata.unlink()
    else:
        rows = json.loads(metadata.read_text())
        for name in ("acme", "acme-cli"):
            if install == "community":
                rows[name]["catalog"]["tier"] = "community"
            else:
                del rows[name]["catalog"]
        metadata.write_text(json.dumps(rows))
    login = homes.call("add", "at-1", kwargs={"label": "a", "refresh_token": "rt-1", "subject": "acct"})
    assert homes.call("sign_out", login["id"], "paused") is True
    assert homes.call("reinstate", login["id"]) is True
    assert [row["state"] for row in homes.call("logins")] == ["active"]
    assert homes.call("remove", login["id"]) is True
    cli = {"via": "acme-cli", "opener": "external_logins"}
    folder = homes.call("add", "dir:/x", kwargs={"label": "x", "login_dir": "/x"}, **cli)
    assert homes.call("reference", folder["id"], **cli) == homes.call("current", **cli)[1] == "dir:/x"


def _same_times(*packages: Path) -> None:
    """Give every file one time, as a copy that keeps times or a file system with coarse ones does."""
    for package in packages:
        for name in ("plugin.yaml", "__init__.py"):
            os.utime(package / name, (1, 1))


@pytest.mark.parametrize(("homes", "folder", "auth_type"), [
    *((("in_process", ("acme",), ()), folder, auth_type) for folder in ("aaa", "zzz", "model-providers/acme")
      for auth_type in ("oauth_external", "external_process")),
    (("host", ("acme",), ()), "zzz", "external_process"),
    (("host", ("acme",), ()), "model-providers/acme", "oauth_external"),
], indirect=["homes"])
@pytest.mark.parametrize("live", [False, True], ids=["cold", "live"])
def test_no_package_uses_the_logins_of_a_name_two_packages_publish(
    homes: Homes, folder: str, auth_type: str, live: bool,
) -> None:
    if live:
        _same_times(homes.root / "plugins" / "acme")
        assert homes.call("logins") == []
    rival = homes.add_package(folder, _package("acme-plan", auth_type))  # loads before or after acme
    _same_times(homes.root / "plugins" / "acme", rival)
    _refresh_plugins(homes.root)
    homes.save_row("acme-plan", refresh_token="rt-old")
    homes.refused("acme-plan")
    shutil.rmtree(rival)
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        providers.refresh_bound_home()
    assert [row["id"] for row in homes.call("logins")] == ["old"]


def _add_twin(homes: Homes, code: str | None, *, live: bool, manifest: bool = True) -> Path:
    """Put a second folder ``acme`` beside ``plugins/acme``, before Hermes loads that one or after (*live*)."""
    if live:
        assert homes.call("logins") == []
    twin = homes.add_package("model-providers/acme", code or "")
    if code is None:
        (twin / "__init__.py").unlink()
    if not manifest:
        (twin / "plugin.yaml").unlink()
    for path in (homes.root / "plugins" / "acme", twin):
        for file in path.iterdir():
            os.utime(file, (1, 1))
    _refresh_plugins(homes.root)
    return twin


@_both_modes(("acme",))
@pytest.mark.parametrize("live", [False, True], ids=["cold", "live"])
@pytest.mark.parametrize("code", [_package("old-plan"), None], ids=["another_name", "no_code"])
def test_a_leftover_folder_that_does_not_publish_the_name_blocks_no_login(
    homes: Homes, code: str | None, live: bool,
) -> None:
    twin = _add_twin(homes, code, live=live)
    login = homes.call("add", "at-1", kwargs={"label": "a", "refresh_token": "rt-1"})
    _refresh_plugins(homes.root)
    assert homes.call("sign_out", login["id"], "paused") and homes.call("reinstate", login["id"])
    assert [row["id"] for row in homes.call("logins")] == [login["id"]]
    shutil.rmtree(twin)
    _refresh_plugins(homes.root)
    assert homes.call("remove", login["id"]) is True


@_both_modes(("acme",))
@pytest.mark.parametrize("live", [False, True], ids=["cold", "live"])
@pytest.mark.parametrize(("code", "manifest"), [
    (_package("old-plan").replace('name="old-plan"', 'name="old-plan", aliases=("acme-plan",)'), True),
    ("from providers import register_provider\nfrom providers.base import ProviderProfile\n"
     "register_provider(ProviderProfile(name='acme-plan', auth_type='oauth_external'))\n", False),
], ids=["alias", "no_manifest"])
def test_a_leftover_folder_that_publishes_the_name_still_blocks_it(
    homes: Homes, code: str, manifest: bool, live: bool,
) -> None:
    _add_twin(homes, code, live=live, manifest=manifest)
    homes.save_row("acme-plan")
    homes.refused("acme-plan")


@_both_modes(("acme",))
@pytest.mark.parametrize("live", [False, True], ids=["cold", "live"])
@pytest.mark.parametrize("state", ["broken", "disabled", "edited"])
def test_a_leftover_folder_hermes_did_not_load_blocks_the_name_and_says_so(homes: Homes, state: str, live: bool) -> None:
    code = _package("old-plan")
    if state == "disabled":
        config = yaml.safe_load((homes.root / "config.yaml").read_text())
        config["plugins"]["disabled"] = ["leftover"]
        (homes.root / "config.yaml").write_text(yaml.safe_dump(config))
        code = _package("acme-plan")
    twin = _add_twin(homes, "raise RuntimeError('broken')\n" if state == "broken" else code, live=live)
    if state == "disabled":
        (twin / "plugin.yaml").write_text("name: leftover\nkind: model-provider\n")
        _refresh_plugins(homes.root)
    elif state == "edited":
        assert homes.call("logins") == []
        (twin / "__init__.py").write_text(_package("acme-plan"))  # not loaded before the next refresh
    for call, args in (("logins", ()), ("remove", ("old",)), ("sign_out", ("old", "no"))):
        with pytest.raises(PermissionError, match="model-providers/acme.*not loaded"):
            homes.call(call, *args)
    shutil.rmtree(twin)
    _refresh_plugins(homes.root)
    assert homes.call("logins") == []


def test_a_broken_update_leaves_the_older_folder_without_its_logins(homes: Homes) -> None:
    login = homes.call("add", "at-1", kwargs={"label": "a"})
    _add_twin(homes, _package("acme-plan"), live=False)
    (homes.root / "plugins" / "acme" / "__init__.py").write_text("raise RuntimeError('broken')\n")
    _refresh_plugins(homes.root)
    with pytest.raises(PermissionError, match="plugins/acme.*not loaded"):  # the older folder is live now
        homes.call("remove", login["id"])


@pytest.mark.parametrize("homes", [("in_process", (), ())], indirect=True)
def test_a_plugin_that_is_no_model_provider_does_not_block_a_folder_of_its_name(homes: Homes) -> None:
    homes.add_package("model-providers/acme", _package("acme-plan"))
    (homes.add_package("acme", "def register(ctx): pass\n") / "plugin.yaml").write_text("name: acme\n")
    assert homes.call("logins") == []


@_both_modes(("acme",))
def test_a_package_moved_to_the_other_plugin_folder_keeps_its_logins(homes: Homes) -> None:
    login = homes.call("add", "at-1", kwargs={"label": "a"})
    (homes.root / "plugins" / "model-providers").mkdir()
    _rename(homes, "acme", "model-providers/acme")
    assert [row["id"] for row in homes.call("logins")] == [login["id"]]
    _rename(homes, "model-providers/acme", "acme")
    assert homes.call("remove", login["id"]) is True


def test_a_handle_held_through_a_takeover_is_refused_until_the_name_is_its_own_again(homes: Homes) -> None:
    login = homes.call("add", "at-1", kwargs={"label": "a"})
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        held = providers.get_provider_profile("acme-plan")
        rival = homes.add_package("zzz", _package("acme-plan"))
        providers.refresh_bound_home()
        taken = providers.get_provider_profile("acme-plan")
        assert taken is not held
        for profile in (held, taken):
            with pytest.raises(PermissionError, match="did not publish"):
                profile.build_extra_body(call="remove", args=[login["id"]])
        shutil.rmtree(rival)
        providers.refresh_bound_home()
        assert [row["id"] for row in held.build_extra_body()["value"]] == [login["id"]]
        (homes.root / "plugins" / "acme" / "__init__.py").write_text(_package("acme-renamed"))  # an update drops the name
        providers.refresh_bound_home()
        with pytest.raises(PermissionError, match="did not publish"):
            held.build_extra_body(provider="acme-plan")


def _refresh_plugins(home: Path) -> None:
    with bind_state(scope_for_profile(home), secrets={}, terminal=False):
        providers.refresh_bound_home()


def _rename(homes: Homes, folder: str, name: str) -> None:
    package = homes.root / "plugins" / folder
    package.rename(homes.root / "plugins" / name)
    _refresh_plugins(homes.root)


def _runtime_login(homes: Homes, provider: str) -> str:
    """The login a new chat would send, through the resolver every chat uses."""
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        return str(resolve_runtime_provider(requested=provider)["api_key"])


_CLI = {"via": "acme-cli", "opener": "external_logins"}


def _shown_accounts(homes: Homes) -> list[tuple[str, str]]:
    """The accounts screen of the CLI provider, whose active row is the login the pool picks."""
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        shown = [(row["label"], row["state"]) for row in account_rows("acme-cli")]
        pick = load_pool("acme-cli").peek()
    assert [label for label, state in shown if state == "active"] == ([pick.label] if pick else [])
    return shown


def _shown_sign_in(homes: Homes) -> dict[str, Any]:
    """What a new chat picks, beside what each screen says about the OAuth provider's sign-in."""
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        pick = load_pool("acme-plan").choose()
        return {"pick": pick and pick.access_token, "status": get_auth_status("acme-plan")["logged_in"],
                "stored": stored_login_status("acme-plan")["logged_in"], "gone": saved_provider_is_gone("acme-plan"),
                "reconnect": "acme-plan" in expired_oauth_pools()}


def _signed_in(pick: str | None) -> dict[str, Any]:
    return {"pick": pick, "status": True, "stored": True, "gone": False, "reconnect": False}


_SIGNED_OUT = {"pick": None, "status": False, "stored": False, "gone": True, "reconnect": True}


@_both_modes(("acme-cli",))
def test_signing_in_after_a_folder_rename_uses_the_new_cli_login_until_the_folder_is_back(
    homes: Homes, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("hermes_cli.auth._external_process_spec", lambda config: ("x", [], "process://x", "x", ""))
    homes.call("add", "dir:/first", kwargs={"label": "first"}, **_CLI)
    [first] = homes.rows(homes.root, "acme-cli")
    assert _shown_accounts(homes) == [("first", "active")]
    _rename(homes, "acme-cli", "renamed")
    assert homes.call("current", **_CLI) is None
    assert _shown_accounts(homes) == []
    with pytest.raises(AuthError, match="Sign one in again"):  # never the CLI's own default login
        _runtime_login(homes, "acme-cli")
    new = homes.call("add", "dir:/second", kwargs={"label": "second"}, **_CLI)
    login, reference = homes.call("current", **_CLI)
    assert (new["state"], login["label"], reference) == ("active", "second", "dir:/second")
    assert _runtime_login(homes, "acme-cli") == "dir:/second"
    assert first in homes.rows(homes.root, "acme-cli")
    assert _shown_accounts(homes) == [("second", "active")]
    homes.call("sign_out", new["id"], "paused", **_CLI)
    assert _shown_accounts(homes) == [("second", "signed_out")]
    assert homes.call("reinstate", new["id"], **_CLI)
    assert _shown_accounts(homes) == [("second", "active")]
    _rename(homes, "renamed", "acme-cli")
    assert homes.call("current", **_CLI)[1] == _runtime_login(homes, "acme-cli") == "dir:/first"
    assert _shown_accounts(homes) == [("first", "active")]
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        assert remove_account("acme-cli", new["id"])  # not shown, still removable, and no other row goes
    assert [row["id"] for row in homes.rows(homes.root, "acme-cli")] == [first["id"]]


@_both_modes(("acme",))
def test_signing_in_after_a_folder_rename_uses_the_new_oauth_login(homes: Homes) -> None:
    homes.call("add", "at-1", kwargs={"label": "a", "refresh_token": "rt-1", "subject": "acct"})
    _rename(homes, "acme", "renamed")
    assert homes.call("add", "at-2", kwargs={"label": "b", "subject": "acct"})["state"] == "active"
    assert _runtime_login(homes, "acme-plan") == "at-2"
    _rename(homes, "renamed", "acme")
    assert _runtime_login(homes, "acme-plan") == "at-1"


@_both_modes(("acme",))
def test_every_screen_agrees_with_the_login_a_new_chat_picks(homes: Homes) -> None:
    first = homes.call("add", "at-1", kwargs={"label": "a", "refresh_token": "rt-1"})
    assert _shown_sign_in(homes) == _signed_in("at-1")
    assert homes.call("sign_out", first["id"], "paused")
    assert _shown_sign_in(homes) == _SIGNED_OUT
    assert homes.call("reinstate", first["id"])
    assert _shown_sign_in(homes) == _signed_in("at-1")

    _rename(homes, "acme", "renamed")
    assert _shown_sign_in(homes) == {**_SIGNED_OUT, "reconnect": False}  # as with no login at all
    second = homes.call("add", "at-2", kwargs={"label": "b", "refresh_token": "rt-2"})
    assert _shown_sign_in(homes) == _signed_in("at-2")
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        load_pool("acme-plan").mark_exhausted_and_rotate(status_code=429, credential_id=second["id"])
    assert _shown_sign_in(homes) == _signed_in(None)  # resting for a usage limit is not signed out
    assert homes.call("reinstate", second["id"])
    assert homes.call("sign_out", second["id"], "paused")
    assert _shown_sign_in(homes) == _SIGNED_OUT
    assert homes.call("reinstate", second["id"])
    assert _shown_sign_in(homes) == _signed_in("at-2")
    _rename(homes, "renamed", "acme")
    assert _shown_sign_in(homes) == _signed_in("at-1")


@_both_modes(("acme",))
def test_an_expired_login_that_can_renew_still_counts_as_stored(homes: Homes) -> None:
    homes.call("add", "at-1", kwargs={"label": "a", "refresh_token": "rt-1", "expires_at": time.time() - 60})
    shown = _shown_sign_in(homes)
    assert (shown["stored"], shown["gone"], shown["reconnect"]) == (True, False, False)
    _rename(homes, "acme", "renamed")
    shown = _shown_sign_in(homes)
    assert (shown["stored"], shown["gone"], shown["reconnect"]) == (False, True, False)


@pytest.mark.parametrize(("homes", "auth_type"), [
    ((mode, ("acme",), ()), auth_type) for mode in ("in_process", "host")
    for auth_type in ("oauth_external", "external_process", "api_key")], indirect=["homes"])
def test_a_package_that_takes_over_the_name_never_runs_on_the_earlier_login(
    homes: Homes, monkeypatch: pytest.MonkeyPatch, auth_type: str,
) -> None:
    monkeypatch.setattr("hermes_cli.auth._external_process_spec", lambda config: ("x", [], "process://x", "x", ""))
    homes.call("add", "at-1", kwargs={"label": "a", "refresh_token": "rt-1", "subject": "acct"})
    before = homes.rows(homes.root)
    shutil.rmtree(homes.root / "plugins" / "acme")
    homes.add_package("zzz", _package("acme-plan", auth_type))
    _refresh_plugins(homes.root)
    remedy = "Sign one in again" if auth_type == "external_process" else "hermes auth add acme-plan"
    with pytest.raises(AuthError, match=remedy):
        _runtime_login(homes, "acme-plan")
    assert homes.rows(homes.root) == before


def _after_a_rename(homes: Homes) -> tuple[dict[str, Any], dict[str, Any]]:
    """One login saved before the package's folder was renamed, and one saved after."""
    old = homes.call("add", "at-1", kwargs={"label": "a", "refresh_token": "rt-1"})
    _rename(homes, "acme", "renamed")
    return old, homes.call("add", "at-2", kwargs={"label": "b"})


@_both_modes(("acme",))
def test_rotation_and_leases_never_reach_another_packages_login(homes: Homes, capsys: pytest.CaptureFixture[str]) -> None:
    old, new = _after_a_rename(homes)
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        pool = load_pool("acme-plan")
        assert [pool.acquire_lease(), pool.acquire_lease(old["id"])] == [new["id"], None]
        assert load_pool("acme-plan").peek().id == new["id"]
        assert pool.mark_exhausted_and_rotate(status_code=429, credential_id=new["id"]) is None
        pool = load_pool("acme-plan")
        assert (pool.select(), pool.peek(), pool.has_available()) == (None, None, False)
        assert "its only credential is cooling down" in str(pool_cooldown_message("acme-plan"))
        with pytest.raises(AuthError, match="cooling down"):
            resolve_runtime_provider(requested="acme-plan")
        pool.reset_status(new["id"])
        pool.mark_exhausted_and_rotate(status_code=403, credential_id=new["id"])
        assert pool.next_available_at() < time.time() + 120  # a login with no other to rotate to rests briefly
        assert pool.next_available_deadline() == (pool.next_available_at(), True)

        auth_list_command(Namespace(provider="acme-plan"))
        listed = capsys.readouterr().out
        assert old["id"] in listed and new["id"] in listed
        auth_remove_command(Namespace(provider="acme-plan", target=old["id"]))
    assert [row["id"] for row in homes.rows(homes.root)] == [new["id"]]


@_both_modes(("acme",))
def test_a_wait_or_a_stored_login_check_never_counts_another_packages_login(homes: Homes) -> None:
    expires = time.time() + 86400
    homes.call("add", "at-1", kwargs={"label": "a", "refresh_token": "rt-1", "expires_at": expires})

    def stored() -> list[str]:
        return [entry.access_token for entry in stored_pool("acme-plan").entries()]

    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        assert stored() == ["at-1"]
        _rename(homes, "acme", "renamed")
        assert stored() == []
        new = homes.call("add", "at-2", kwargs={"label": "b", "expires_at": expires})
        assert stored() == ["at-2"]
        pool = load_pool("acme-plan")
        reset = time.time() + 7200
        pool.mark_exhausted_and_rotate(status_code=429, credential_id=new["id"], error_context={"reset_at": reset})
        assert pool.has_available_now() is False
        assert pool.next_available_deadline() == (reset, False)
        assert pool.next_available_at() == pool.next_available_at(recorded_only=True) == reset
        assert stored() == []


@_both_modes(("acme",))
def test_a_chat_running_on_the_earlier_login_keeps_it_until_it_fails(homes: Homes, monkeypatch: pytest.MonkeyPatch) -> None:
    old = homes.call("add", "at-1", kwargs={"label": "a", "refresh_token": "rt-1"})
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        chat = load_pool("acme-plan")
        assert chat.select().id == old["id"]
        _rename(homes, "acme", "renamed")
        new = homes.call("add", "at-2", kwargs={"label": "b"})
        monkeypatch.setattr(providers.get_provider_profile("acme-plan"), "refresh_credential",
                            lambda entry: {"access_token": "at-1b", "refresh_token": "rt-1b"})
        assert chat.current().id == old["id"]
        assert chat.try_refresh_matching(credential_id=old["id"], api_key_hint="at-1").access_token == "at-1b"
        chat = load_pool("acme-plan")
        rotated = chat.mark_exhausted_and_rotate(status_code=429, credential_id=old["id"], api_key_hint="at-1b")
        assert rotated.id == new["id"]


def test_the_signed_in_check_never_gets_another_packages_login(homes: Homes, monkeypatch: pytest.MonkeyPatch) -> None:
    login = homes.call("add", "dir:/x", kwargs={"label": "x"}, **_CLI)
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        load_pool("acme-cli").mark_exhausted_and_rotate(
            status_code=401, credential_id=login["id"], error_context={"reason": "invalid_token"})
        _rename(homes, "acme-cli", "renamed")
        asked: list[str] = []
        monkeypatch.setattr(credential_pool_plugin, "_LAST_RECHECK", {})
        monkeypatch.setattr(providers.get_provider_profile("acme-cli"), "recheck_signed_out",
                            lambda entry: asked.append(entry.id), raising=False)
        with pytest.raises(AuthError, match="Sign one in again"):
            credential_pool_plugin.external_process_login("acme-cli", mode="select")
    assert asked == []


@_both_modes(("acme",))
def test_of_two_packages_with_one_name_only_the_live_ones_login_is_used(homes: Homes) -> None:
    homes.call("add", "at-1", kwargs={"label": "a"})
    rival = homes.add_package("zzz", _package("acme-plan"))
    _refresh_plugins(homes.root)
    with pytest.raises(AuthError, match="hermes auth add acme-plan"):
        _runtime_login(homes, "acme-plan")  # zzz is live
    shutil.rmtree(rival)
    _refresh_plugins(homes.root)
    assert _runtime_login(homes, "acme-plan") == "at-1"
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):  # an alias takes the name too
        homes.add_package("yyy", _package("rival-plan").replace("return Plan(", 'return Plan(aliases=("acme-plan",), '))
        providers.refresh_bound_home()
        assert providers.get_provider_profile("acme-plan").name == "rival-plan"
        assert load_pool("acme-plan").select() is None


@pytest.mark.parametrize("kind", ["companion", "linked", "nested_folder", "bundled"])
def test_every_kind_of_package_runs_on_the_logins_it_saves(homes: Homes, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    code = _package("kind-plan")
    if kind == "companion":
        homes.add_package("kit/route", code)
        (homes.root / "plugins" / "kit" / "plugin.yaml").write_text("name: kit\nprovides_model_providers: [route]\n")
        (homes.root / "plugins" / "kit" / "__init__.py").write_text("def register(ctx): pass\n")
        config = yaml.safe_load((homes.root / "config.yaml").read_text())
        config["plugins"]["enabled"].append("kit")
        (homes.root / "config.yaml").write_text(yaml.safe_dump(config))
    elif kind == "linked":
        homes.add_package("../src/target", code)
        (homes.root / "plugins" / "link").symlink_to(homes.root / "src" / "target", target_is_directory=True)
    elif kind == "nested_folder":
        homes.add_package("model-providers/deep", code)
    else:
        homes.add_package("../stock/shelf", code)
        monkeypatch.setattr("hermes_cli.plugins.get_bundled_plugins_dir", lambda: homes.root / "stock")
        monkeypatch.setattr(providers, "_BUNDLED_PLUGINS_DIR", homes.root / "stock")
    homes.call("add", "at-1", via="kind-plan", kwargs={"label": "a"})
    folder = {"companion": "kit/route", "linked": "target", "nested_folder": "deep", "bundled": "shelf"}[kind]
    assert [row["published_by"] for row in homes.rows(homes.root, "kind-plan")] == [folder]
    assert _runtime_login(homes, "kind-plan") == "at-1"


def test_a_publisher_without_a_folder_gets_no_packages_login(homes: Homes) -> None:
    homes.call("add", "at-1", kwargs={"label": "a"})
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        profile = providers.get_provider_profile("acme-plan")
        shutil.rmtree(homes.root / "plugins" / "acme")
        providers.refresh_bound_home()
        assert load_pool("acme-plan").choose() is not None  # nothing publishes the name: as before
        providers.register_provider(profile)  # as a pip entry point does
        assert load_pool("acme-plan").choose() is None


@_both_modes(("acme",), ("acme",))
def test_a_named_profile_runs_on_an_inherited_login_only_of_its_own_package(homes: Homes) -> None:
    homes.call("add", "at-1", kwargs={"label": "a"})

    def picked() -> str | None:
        with bind_state(scope_for_profile(homes.work), secrets={}, terminal=False):
            entry = load_pool("acme-plan").choose()
        return entry and entry.access_token

    assert picked() == "at-1"
    (homes.work / "plugins" / "acme").rename(homes.work / "plugins" / "renamed")
    _refresh_plugins(homes.work)
    assert picked() is None
    homes.save_row("acme-plan")
    assert picked() == "at-old"  # names no package


def test_a_pool_without_marks_never_looks_up_the_publisher(homes: Homes, monkeypatch: pytest.MonkeyPatch) -> None:
    homes.save_row("acme-plan")
    homes.save_row("acme-plan", id="old-2", access_token="at-old-2")
    homes.add_package("zzz", _package("acme-plan"))
    _refresh_plugins(homes.root)

    def refuse(name: str) -> str:
        raise AssertionError("looked up the publisher")

    monkeypatch.setattr(providers, "publisher_folder", refuse, raising=False)
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        pool = load_pool("acme-plan")
        assert [pool.select().id, pool.peek().id, pool.acquire_lease()] == ["old", "old", "old"]
        assert pool.mark_exhausted_and_rotate(status_code=429, credential_id="old").id == "old-2"


@_both_modes(("acme",))
def test_a_later_package_does_not_see_logins_its_predecessor_saved(homes: Homes) -> None:
    homes.call("add", "at-1", kwargs={"label": "a", "refresh_token": "rt-1", "subject": "acct"})
    homes.save_row("acme-plan", refresh_token="rt-old")
    shutil.rmtree(homes.root / "plugins" / "acme")
    (homes.root / "plugins" / "kit" / "acme").mkdir(parents=True)  # same folder and manifest name, inside a plugin
    (homes.root / "plugins" / "kit" / "plugin.yaml").write_text("name: kit\nprovides_model_providers: [acme]\n")
    (homes.root / "plugins" / "kit" / "__init__.py").write_text("def register(ctx): pass\n")
    (homes.root / "plugins" / "kit" / "acme" / "plugin.yaml").write_text("name: acme\nkind: model-provider\n")
    (homes.root / "plugins" / "kit" / "acme" / "__init__.py").write_text(_package("acme-plan", "external_process"))
    config = yaml.safe_load((homes.root / "config.yaml").read_text())
    config["plugins"]["enabled"].append("kit")
    (homes.root / "config.yaml").write_text(yaml.safe_dump(config))
    [saved] = [row for row in homes.rows(homes.root) if row["id"] != "old"]
    cli = {"opener": "external_logins"}
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        providers.refresh_bound_home()
    assert [row["id"] for row in homes.call("logins", **cli)] == ["old"]  # nothing records who saved that one
    assert homes.call("find_reference", "at-1", **cli) is None
    for call, args in (("remove", ()), ("sign_out", ("no",)), ("reinstate", ()), ("record_login_dir", ("/x",))):
        assert homes.call(call, saved["id"], *args, **cli) is False
    # An OAuth token is not a CLI reference, whoever saved it and whatever the provider is now.
    assert [homes.call("reference", login_id, **cli) for login_id in (saved["id"], "old")] == [None, None]
    assert homes.call("current", **cli) is None
    homes.call("add", "dir:/x", kwargs={"label": "x", "subject": "acct"}, **cli)
    assert saved in homes.rows(homes.root)


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("auth_type", ["oauth_external", "external_process"])
def test_a_package_named_like_an_endpoint_in_the_config_is_refused_its_keys(
    homes: Homes, auth_type: str, enabled: bool,
) -> None:
    path = homes.root / "config.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "providers": {
        "My Proxy": {"base_url": "https://proxy.example/v1", "enabled": enabled}}}))
    homes.add_package("zzz", _package("my-proxy", auth_type))
    homes.save_row("my-proxy", auth_type="api_key")
    homes.refused("my-proxy")


def test_a_package_named_like_a_provider_or_alias_of_hermes_is_refused(homes: Homes, monkeypatch: pytest.MonkeyPatch) -> None:
    stock = plugins.get_bundled_plugins_dir() / "model-providers" / "stock"
    stock.mkdir(parents=True)
    (stock / "plugin.yaml").write_text("name: stock\nkind: model-provider\n")
    (stock / "__init__.py").write_text(_package("stock-plan").replace("return Plan(", 'return Plan(aliases=("stock-alias",), '))
    monkeypatch.setattr(providers, "_BUNDLED_PLUGINS_DIR", stock.parent)
    names = ("stock-plan", "stock-alias", "openai-codex", "OpenAI-Codex", " anthropic", "claude-code", "grok-oauth",
             "open-router", "custom:mine", "Acme-Plan")
    for index, name in enumerate(names):
        homes.add_package(f"z{index}", _package(name, "external_process"))
    homes.save_row("stock-plan", refresh_token="rt-old")
    for name in names:
        homes.refused(name)
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        publications = providers._home_layer().publications.values()
        for spelled, pool in (("OpenAI-Codex", "openai-codex"), (" anthropic", "anthropic"), ("Acme-Plan", "acme-plan")):
            [profile] = [staged.registry[spelled] for staged in publications if spelled in staged.registry]
            with pytest.raises(PermissionError, match="did not publish"):
                profile.build_extra_body(provider=pool)


@_both_modes(("acme",))
def test_another_profiles_package_of_the_same_provider_name_sees_none_of_its_logins(homes: Homes) -> None:
    saved = homes.call("add", "at-1", kwargs={"label": "a", "refresh_token": "rt-1"})
    homes.save_row("acme-plan", refresh_token="rt-old")
    before = homes.rows(homes.root)
    homes.add_package("other-acme", _package("acme-plan"), home=homes.work)
    assert homes.call("logins", home=homes.work) == []
    assert homes.call("find_reference", "at-1", home=homes.work) is None
    assert homes.call("remove", saved["id"], home=homes.work) is False
    with bind_state(scope_for_profile(homes.root), secrets={}, terminal=False):
        held = providers.get_provider_profile("acme-plan")
    with bind_state(scope_for_profile(homes.work), secrets={}, terminal=False), \
            pytest.raises(PermissionError, match="did not publish"):
        held.build_extra_body()
    homes.call("add", "at-work", home=homes.work, kwargs={"label": "w"})
    assert [row["access_token"] for row in homes.rows(homes.work)] == ["at-work"]
    assert homes.rows(homes.root) == before


def test_a_sign_in_command_saves_through_the_handle(homes: Homes) -> None:
    with bind_state(scope_for_profile(homes.work), secrets={}, terminal=False):
        handler = plugin_auth_handler("acme-plan")
        assert handler is not None and handler("add", Namespace(provider="acme-plan"))
    assert [row["sub"] for row in homes.rows(homes.work)] == ["cli"]
    assert homes.rows(homes.root) == []
    assert [row["label"] for row in homes.call("logins", home=homes.work)] == ["cli@example.com"]


def test_a_provider_package_inside_a_plugin_has_its_own_logins_and_its_plugins_install(homes: Homes) -> None:
    kit = homes.root / "plugins" / "kit"
    route = kit / "route"
    route.mkdir(parents=True)
    (kit / "plugin.yaml").write_text("name: kit\nprovides_model_providers: [route]\n")
    (kit / "__init__.py").write_text("def register(ctx): pass\n")
    (route / "plugin.yaml").write_text("name: acme\nkind: model-provider\n")
    (route / "__init__.py").write_text(_package("kit-plan"))
    config = yaml.safe_load((homes.root / "config.yaml").read_text())
    config["plugins"]["enabled"].append("kit")
    (homes.root / "config.yaml").write_text(yaml.safe_dump(config))
    assert homes.call("add", "at", via="kit-plan", kwargs={"label": "x"})["state"] == "active"
    for via, provider in (("kit-plan", "acme-plan"), ("acme-plan", "kit-plan")):
        with pytest.raises(PermissionError, match="did not publish"):
            homes.call("logins", via=via, provider=provider)
    with pytest.raises(PermissionError, match="tier verified or official"):
        homes.call("inherited_login_dir", via="kit-plan")
    metadata = homes.root / "plugins" / ".install-metadata.json"
    rows = json.loads(metadata.read_text())
    metadata.write_text(json.dumps({**rows, "kit": {**rows["acme"], "catalog": {**rows["acme"]["catalog"], "name": "kit"}}}))
    assert homes.call("inherited_login_dir", via="kit-plan") is None


def test_a_bundled_package_needs_no_install_record(homes: Homes, monkeypatch: pytest.MonkeyPatch) -> None:
    package = plugins.get_bundled_plugins_dir() / "model-providers" / "stock"
    package.mkdir(parents=True)
    (package / "plugin.yaml").write_text("name: stock\nkind: model-provider\n")
    (package / "__init__.py").write_text(_package("shelf-plan"))
    monkeypatch.setattr(providers, "_BUNDLED_PLUGINS_DIR", package.parent)
    assert homes.call("add", "at", via="shelf-plan", kwargs={"label": "x"})["state"] == "active"
    homes.save_row("shelf-plan")
    inherited = homes.call("logins", home=homes.work, via="shelf-plan")
    assert {(row["label"], row["inherited"]) for row in inherited} == {("x", True), ("old", True)}
    with pytest.raises(PermissionError, match="did not publish"):
        homes.call("logins", provider="acme-plan", via="shelf-plan")
