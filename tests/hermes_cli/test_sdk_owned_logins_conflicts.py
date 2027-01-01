"""A model package's logins while another folder of its name exists, and while its own refresh hook runs."""

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import pytest

import hermes_yaml as yaml
import providers
from agent.credential_pool import load_pool
from agent.runtime_scope import bind_state, scope_for_profile
from hermes_cli.auth_constants import AUTH_LOCK_TIMEOUT_SECONDS
from tests.hermes_cli import test_sdk_owned_logins as owned
from tests.hermes_cli.test_sdk_owned_logins import _PACKAGE, Homes, _both_modes, _package, _refresh_plugins

homes = owned.homes  # the fixture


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
def test_a_leftover_folder_hermes_did_not_load_blocks_the_name_and_says_so(
    homes: Homes, monkeypatch: pytest.MonkeyPatch, state: str, live: bool,
) -> None:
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
    refusals = ["model-providers/acme.*not loaded"]
    if state == "edited":
        assert homes.call("logins") == []
        # No periodic check of the folders: the edit is loaded by the refresh below, however slow the calls are.
        monkeypatch.setattr(providers, "_PLUGIN_DIR_STAMP_TTL_SECONDS", float("inf"))
        (twin / "__init__.py").write_text(_package("acme-plan"))
        refusals.append("also used by another package")
    for refusal in refusals:
        for call, args in (("logins", ()), ("remove", ("old",)), ("sign_out", ("old", "no"))):
            with pytest.raises(PermissionError, match=refusal):
                homes.call(call, *args)
        _refresh_plugins(homes.root)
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
