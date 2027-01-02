"""Photon 2.0 setup client (v2/auth.py) against an in-process Photon API (see conftest.py)."""
from __future__ import annotations

import functools
import json

import httpx
import pytest

from hermes_cli.config import get_env_value, remove_env_value
from plugins.platforms.photon import auth as spectrum_auth
from plugins.platforms.photon.v2 import auth as photon_auth

PROJECT_ID = "pho_prj_00000000000000000000000001"
PHONE = "+15551234567"
_ASSIGNMENTS = f"/v1/projects/{PROJECT_ID}/platforms/imessage/assignments"
_TOKEN = "/v1/auth/device/token"


def _auth_json() -> dict:
    return json.loads(spectrum_auth._auth_json_path().read_text(encoding="utf-8"))


def _pool(key: str) -> list:
    return _auth_json().get("credential_pool", {}).get(key)


def _device_code_reply() -> dict:
    return {"device_code": "dev-code", "expires_in": 300, "interval": 5, "user_code": "ABCD-EFGH",
            "verification_uri": "https://auth.photon.codes/device",
            "verification_uri_complete": "https://auth.photon.codes/device?user_code=ABCD-EFGH"}


# -- Device login -----------------------------------------------------------------

def test_device_login_waits_for_approval_and_stores_the_session(photon_api, monkeypatch) -> None:
    photon_api.on("POST", "/v1/auth/device/code", _device_code_reply())
    photon_api.on("POST", _TOKEN, (400, {"error": "authorization_pending"}), (400, {"error": "slow_down"}),
                  photon_api.token_grant(access="acc-1", refresh="ref-1"))
    sleeps: list[float] = []
    monkeypatch.setattr(photon_auth, "poll_for_token",
                        functools.partial(photon_auth.poll_for_token, sleep_fn=sleeps.append))
    shown: list = []

    token = photon_auth.login_device_flow(open_browser=False, on_user_code=shown.append)

    assert token == "acc-1"
    assert shown[0].user_code == "ABCD-EFGH"
    assert sleeps == [5, 5, 10]  # pending keeps the interval, slow_down adds 5 s (RFC 8628)
    assert {photon_api.body(r)["grant_type"] for r in photon_api.calls("POST", _TOKEN)} == {
        photon_auth.DEVICE_CODE_GRANT}
    assert _pool("photon_v2")[0]["refresh_token"] == "ref-1"
    assert photon_auth.signed_in_email() == "ops@example.com"


def test_denied_device_login_aborts(photon_api) -> None:
    photon_api.on("POST", _TOKEN, (400, {"error": "access_denied"}))
    code = photon_auth.DeviceCode("dev-code", "ABCD-EFGH", "https://auth.photon.codes/device", None, 300, 5)

    with pytest.raises(RuntimeError, match="access_denied"):
        photon_auth.poll_for_token(code, sleep_fn=lambda _s: None)
    assert len(photon_api.calls("POST", _TOKEN)) == 1


def test_expired_session_refreshes_and_keeps_the_rotated_refresh_token(photon_api) -> None:
    photon_auth._store_pool_record("photon_v2", {"access_token": "acc-0", "refresh_token": "ref-0", "expires_at": 0})
    photon_api.on("POST", _TOKEN, photon_api.token_grant(access="acc-2", refresh="ref-2"))

    assert photon_auth.load_account_token() == "acc-2"
    assert photon_api.body(photon_api.calls("POST", _TOKEN)[0]) == {
        "grant_type": "refresh_token", "refresh_token": "ref-0"}
    assert _pool("photon_v2")[0]["refresh_token"] == "ref-2"


def test_refused_refresh_forgets_the_session(photon_api) -> None:
    photon_auth._store_pool_record("photon_v2", {"access_token": "acc-0", "refresh_token": "ref-0", "expires_at": 0})
    photon_api.on("POST", _TOKEN, (400, {"error": "invalid_grant"}))

    assert photon_auth.load_account_token() is None
    assert _pool("photon_v2") is None


# -- Runtime credentials ------------------------------------------------------------

def test_project_key_goes_to_env_and_only_ids_to_auth_json(photon_home) -> None:
    photon_auth.store_project_record(project_id=PROJECT_ID, organization_id="pho_org_1", api_key_id="pho_key_1")
    photon_auth.save_runtime_credentials(PROJECT_ID, "pho_sk_live")

    assert get_env_value("PHOTON_PROJECT_ID") == PROJECT_ID
    assert get_env_value("PHOTON_API_KEY") == "pho_sk_live"
    assert photon_auth.load_runtime_credentials() == (PROJECT_ID, "pho_sk_live")
    assert _pool("photon_v2_project")[0]["api_key_id"] == "pho_key_1"
    assert "pho_sk_live" not in spectrum_auth._auth_json_path().read_text(encoding="utf-8")


def test_spectrum_project_id_is_not_a_photon_2_project(photon_home, monkeypatch) -> None:
    monkeypatch.setenv("PHOTON_PROJECT_ID", "8f3c-spectrum")
    monkeypatch.setenv("PHOTON_API_KEY", "pho_sk_live")

    assert photon_auth.load_runtime_credentials() == (None, "pho_sk_live")


def test_saving_beside_spectrum_leaves_its_credentials_whole(photon_home) -> None:
    """Spectrum and Photon 2.0 both read PHOTON_PROJECT_ID: Spectrum's stays, ours comes from auth.json."""
    spectrum_auth.store_photon_token("spectrum-token")
    spectrum_auth.store_project_credentials(spectrum_project_id="8f3c-spectrum", project_secret="spectrum-secret")
    spectrum_auth.store_user_numbers(phone_number=PHONE, assigned_phone_number="+14150000000")

    photon_auth._store_session({"access_token": "acc", "refresh_token": "ref", "expires_in": 3600})
    photon_auth.store_project_record(project_id=PROJECT_ID)
    photon_auth.save_runtime_credentials(PROJECT_ID, "pho_sk_live")
    photon_auth.store_user_numbers(phone_number=PHONE, assigned_phone_number="+16282679185")

    assert photon_auth.load_runtime_credentials() == (PROJECT_ID, "pho_sk_live")
    assert spectrum_auth.load_project_credentials() == ("8f3c-spectrum", "spectrum-secret")
    assert spectrum_auth.load_photon_token() == "spectrum-token"
    assert spectrum_auth.load_user_numbers() == (PHONE, "+14150000000")
    assert photon_auth.load_user_numbers() == (PHONE, "+16282679185")


def test_a_spectrum_project_id_kept_only_in_auth_json_is_not_covered_by_ours(photon_home) -> None:
    """``.env`` wins over auth.json, so our id there would take Spectrum's place when the 2.0 key is removed."""
    spectrum_auth.store_project_credentials(spectrum_project_id="8f3c-spectrum", project_secret="spectrum-secret")
    for key in ("PHOTON_PROJECT_ID", "PHOTON_PROJECT_SECRET"):
        remove_env_value(key)
    spectrum_auth._store_pool_record(
        "photon_project", {"spectrum_project_id": "8f3c-spectrum", "project_secret": "spectrum-secret"})

    photon_auth.store_project_record(project_id=PROJECT_ID)
    photon_auth.save_runtime_credentials(PROJECT_ID, "pho_sk_live")

    assert photon_auth.load_runtime_credentials() == (PROJECT_ID, "pho_sk_live")
    assert spectrum_auth.load_project_credentials() == ("8f3c-spectrum", "spectrum-secret")


def test_config_yaml_can_hold_the_credentials(photon_home) -> None:
    extra = {"project_id": PROJECT_ID, "project_api_key": "pho_sk_yaml"}

    assert photon_auth.load_runtime_credentials(extra) == (PROJECT_ID, "pho_sk_yaml")
    assert photon_auth.load_runtime_credentials({**extra, "project_id": "8f3c-spectrum"}) == (None, "pho_sk_yaml")


def test_the_spectrum_number_is_offered_but_its_line_is_not(photon_home) -> None:
    spectrum_auth.store_user_numbers(phone_number=PHONE, assigned_phone_number="+14150000000")

    assert photon_auth.load_user_numbers() == (PHONE, None)


# -- Projects and keys ----------------------------------------------------------------

def test_projects_of_a_name_come_from_every_page_and_organization(photon_api) -> None:
    """The last used comes first, and one whose activity cannot be read is still listed."""
    path = f"/v1/organizations/{photon_api.ORG_ID}/projects"
    used, second = f"/v1/projects/{PROJECT_ID}", "pho_org_00000000000000000000000002"
    photon_api.on("GET", path,
                  {"projects": [photon_api.project("pho_prj_other", "Other")], "nextPageToken": "p2"},
                  {"projects": [photon_api.project(PROJECT_ID, "hermes agent")]})
    photon_api.on("GET", f"/v1/organizations/{second}/projects", {"projects": [photon_api.project("pho_prj_unread")]})
    photon_api.on("GET", f"{used}/messages", {"items": [photon_api.message()]})
    photon_api.on("GET", f"{used}/platforms/imessage", photon_api.shared_mode())
    photon_api.on("GET", f"{used}/platforms/imessage/assignments", {"assignments": [photon_api.assignment(PHONE)]})
    organizations = [{"organization_id": photon_api.ORG_ID, "name": "Acme"}, {"organization_id": second, "name": "Home"}]

    last_used, unread = photon_auth.find_projects_by_name("acc", organizations, "Hermes Agent")

    assert last_used == {
        "project_id": PROJECT_ID, "name": "hermes agent", "created_at": photon_api.NOW,
        "organization_id": photon_api.ORG_ID, "organization": "Acme",
        "numbers": [("+16282679185", PHONE)], "last_message_at": photon_api.NOW}
    assert (unread["project_id"], unread["organization"], "numbers" in unread) == ("pho_prj_unread", "Home", False)
    assert photon_api.calls("GET", path)[1].url.params["pageToken"] == "p2"


def test_a_dedicated_line_is_named_by_its_last_message(photon_api) -> None:
    project = f"/v1/projects/{PROJECT_ID}"
    photon_api.on("GET", f"/v1/organizations/{photon_api.ORG_ID}/projects", {"projects": [photon_api.project()]})
    photon_api.on("GET", f"{project}/messages", {"items": [photon_api.message(status="dispatched")]})
    photon_api.on("GET", f"{project}/platforms/imessage", {"dedicatedLineAvailableNow": True, "mode": "dedicated"})

    [found] = photon_auth.find_projects_by_name(
        "acc", [{"organization_id": photon_api.ORG_ID, "name": "Acme"}], "Hermes Agent")

    assert found["numbers"] == [(photon_api.LINE, None)]


def test_key_limit_names_the_fix(photon_api) -> None:
    photon_api.on("POST", f"/v1/projects/{PROJECT_ID}/api-keys", photon_api.problem(409, "API_KEY_LIMIT_REACHED"))

    with pytest.raises(photon_auth.PhotonAuthError, match="revoke an unused key"):
        photon_auth.mint_project_key("acc", PROJECT_ID)


def test_minted_key_is_returned_once_with_its_id(photon_api) -> None:
    path = f"/v1/projects/{PROJECT_ID}/api-keys"
    photon_api.on("POST", path, (201, photon_api.api_key("pho_key_9", secret="pho_sk_new")))

    assert photon_auth.mint_project_key("acc", PROJECT_ID) == ("pho_key_9", "pho_sk_new")
    request = photon_api.calls("POST", path)[0]
    assert request.headers["Authorization"] == "Bearer acc" and request.headers["Idempotency-Key"]


def test_key_whose_secret_was_lost_is_revoked(photon_api) -> None:
    """A retried create is answered with the key but not its secret, which Photon shows once."""
    path = f"/v1/projects/{PROJECT_ID}/api-keys"
    photon_api.on("POST", path, (201, photon_api.api_key("pho_key_9", secret=None)))
    photon_api.on("DELETE", f"{path}/pho_key_9", photon_api.api_key("pho_key_9"))

    with pytest.raises(photon_auth.PhotonAuthError, match="run the command again"):
        photon_auth.mint_project_key("acc", PROJECT_ID)
    assert len(photon_api.calls("DELETE", f"{path}/pho_key_9")) == 1


def test_rejected_project_key_is_reported(photon_api) -> None:
    photon_api.on("GET", f"/v1/projects/{PROJECT_ID}", photon_api.problem(401, "NOT_AUTHENTICATED"))

    assert photon_auth.project_key_rejected(PROJECT_ID, "pho_sk_old") is True


# -- Shared iMessage line ---------------------------------------------------------------

def test_a_project_still_setting_up_is_waited_for(photon_api, monkeypatch) -> None:
    initializing = httpx.Response(409, headers={"Retry-After": "2"}, json=photon_api.problem(409, "PROJECT_INITIALIZING")[1])
    photon_api.on("GET", f"/v1/projects/{PROJECT_ID}/platforms/imessage", lambda _r: initializing, photon_api.shared_mode())
    sleeps: list[float] = []
    monkeypatch.setattr(photon_auth, "_once_initialized",
                        functools.partial(photon_auth._once_initialized, sleep_fn=sleeps.append))

    assert photon_auth.get_imessage_mode("pho_sk", PROJECT_ID) == "shared"
    assert sleeps == [2]


def test_existing_assignment_is_reused(photon_api) -> None:
    photon_api.on("GET", _ASSIGNMENTS, {"assignments": [photon_api.assignment(PHONE)]})

    found, created = photon_auth.ensure_line_assignment("pho_sk", PROJECT_ID, phone=PHONE)

    assert (found["assigned_phone_number"], created) == ("+16282679185", False)
    assert photon_api.calls("POST", _ASSIGNMENTS) == []


def test_new_assignment_is_created_once(photon_api) -> None:
    photon_api.on("GET", _ASSIGNMENTS, {"assignments": []})
    photon_api.on("POST", _ASSIGNMENTS, (201, photon_api.assignment(PHONE)))

    found, created = photon_auth.ensure_line_assignment("acc", PROJECT_ID, phone=PHONE, email="ops@example.com")

    assert created and found["handle"] == PHONE
    request = photon_api.calls("POST", _ASSIGNMENTS)[0]
    assert photon_api.body(request) == {"handle": PHONE, "email": "ops@example.com"}
    assert request.headers["Idempotency-Key"]


def test_concurrent_assignment_resolves_to_the_existing_one(photon_api) -> None:
    photon_api.on("GET", _ASSIGNMENTS, {"assignments": []}, {"assignments": [photon_api.assignment(PHONE)]})
    photon_api.on("POST", _ASSIGNMENTS, photon_api.problem(409, "ASSIGNMENT_EXISTS"))

    found, created = photon_auth.ensure_line_assignment("acc", PROJECT_ID, phone=PHONE)

    assert (found["handle"], created) == (PHONE, False)


def test_assignment_needs_an_e164_number(photon_api) -> None:
    with pytest.raises(ValueError, match="E.164"):
        photon_auth.ensure_line_assignment("acc", PROJECT_ID, phone="555-123-4567")
    assert photon_api.requests == []


@pytest.mark.parametrize("state, texted", [("received", True), ("pending", False), ("paused", False)])
def test_first_text_is_the_assignments_opt_in(photon_api, state, texted) -> None:
    """Photon's ``optIn`` on the operator's own assignment decides; a state it adds later is not opted in."""
    mine = photon_api.assignment(PHONE)
    mine["optIn"] = {"state": state, "receivedAt": photon_api.NOW} if state == "received" else {"state": state}
    photon_api.on("GET", _ASSIGNMENTS, {"assignments": [photon_api.assignment("+15550000000", opted_in=True)],
                                        "nextPageToken": "p2"}, {"assignments": [mine]})

    assert photon_auth.has_texted_line("pho_sk", PROJECT_ID, PHONE) is texted
    assert photon_api.calls("GET", f"/v1/projects/{PROJECT_ID}/messages") == []


def test_no_assignment_means_no_first_text(photon_api) -> None:
    photon_api.on("GET", _ASSIGNMENTS, {"assignments": []})

    assert photon_auth.has_texted_line("pho_sk", PROJECT_ID, PHONE) is False


def test_waiting_for_the_first_text_polls_until_the_opt_in_lands(photon_api) -> None:
    photon_api.on("GET", _ASSIGNMENTS, {"assignments": [photon_api.assignment(PHONE)]},
                  {"assignments": [photon_api.assignment(PHONE, opted_in=True)]})
    sleeps: list[float] = []

    assert photon_auth.wait_for_first_text("pho_sk", PROJECT_ID, PHONE, sleep_fn=sleeps.append,
                                           clock=lambda: 0.0) is True
    assert sleeps == [5.0]
    assert len(photon_api.calls("GET", _ASSIGNMENTS)) == 2
