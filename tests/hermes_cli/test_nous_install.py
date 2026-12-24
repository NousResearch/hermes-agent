"""A Hermes that signs in to the Portal again is the same agent, so it keeps the access it was given.

The stand-in follows the Portal's rules (``resolveInstall`` in the account service): a sign-in or refresh that
names itself without the key its install holds gets a new key; a key from an earlier sign-in resumes that install.
"""

import base64
import json
import stat
from contextlib import nullcontext

import pytest

from hermes_cli import nous_install
from hermes_cli.auth_device_flow import _poll_for_token
from hermes_cli.auth_nous import refresh_nous_oauth_from_state

PORTAL = "https://portal.test"


def _jwt(**claims):
    part = lambda value: base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()
    return f"{part({'alg': 'none'})}.{part({'exp': 4102444800, 'scope': 'inference:invoke', **claims})}.sig"


class Reply:
    status_code, headers = 200, {}

    def __init__(self, body):
        self._body = body

    def json(self):
        return self._body

    def raise_for_status(self):
        pass


class Portal:
    """Names the agent each token speaks for in ``agent_id``. ``knows_installs=False`` is a Portal from before."""

    def __init__(self, *, knows_installs=True):
        self.knows_installs, self.approver = knows_installs, "sid"
        self.sessions, self.keys, self.agents, self.names = {}, {}, 0, []

    def post(self, _url, *, data, headers=None):
        if data["grant_type"] == "refresh_token":
            session = headers["x-nous-refresh-token"]
            user = session.split("-")[0]
        else:
            user, session = self.approver, f"{self.approver}-{len(self.sessions)}"
        self.names.append(data.get("install_name"))
        body = {"refresh_token": session, "expires_in": 900, "token_type": "Bearer"}
        key = (user, data.get("install_resume_key"))
        agent = self.sessions.get(session) or self.keys.get(key)
        if agent is None:
            self.agents += 1
            agent = f"inst_{self.agents}"
        self.sessions[session] = agent
        if self.knows_installs and self.keys.get(key) != agent:
            body["install_resume_key"] = f"irk_{len(self.keys)}"
            self.keys = {k: v for k, v in self.keys.items() if v != agent} | {(user, body["install_resume_key"]): agent}
        return Reply({**body, "access_token": _jwt(sub=user, org_id="org_1", agent_id=agent)})

    def sign_in(self, user):
        self.approver = user
        return _poll_for_token(self, PORTAL, "hermes-cli", "device", 30, 1)


@pytest.fixture
def portal(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
    portal = Portal()
    monkeypatch.setattr("hermes_cli.auth_nous._nous_http_client", lambda *_: nullcontext(portal))
    return portal


def _agent(token_data):
    return nous_install._decode_jwt_claims(token_data["access_token"])["agent_id"]


def _refresh(login):
    return refresh_nous_oauth_from_state({**login, "portal_base_url": PORTAL, "client_id": "hermes-cli"}, force_refresh=True)


def test_signing_in_again_is_the_same_agent(portal):
    first = portal.sign_in("sid")
    assert _agent(portal.sign_in("sid")) == _agent(first)


def test_the_key_issued_on_a_refresh_counts_too(portal, tmp_path):
    """The flag came on after this Hermes signed in, so its first key arrives with a refresh."""
    portal.knows_installs = False
    login = portal.sign_in("sid")
    portal.knows_installs = True
    _refresh(login)
    assert _agent(portal.sign_in("sid")) == _agent(login)


def test_two_accounts_on_one_machine_keep_their_own_keys(portal):
    """A key is only good for its account: sent for another one it would be answered with a new key each time."""
    sid, guest = portal.sign_in("sid"), portal.sign_in("guest")
    held = dict(portal.keys)
    assert [_agent(_refresh(login)) for login in (sid, guest, sid)] == [_agent(sid), _agent(guest), _agent(sid)]
    assert portal.keys == held


def test_a_key_that_cannot_be_saved_never_costs_the_login(portal, monkeypatch):
    def full(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("hermes_cli.auth._save_private_json", full)
    assert portal.sign_in("sid")["refresh_token"]


def test_an_older_portal_works_as_before_and_leaves_no_file(portal, tmp_path):
    portal.knows_installs = False
    assert _refresh(portal.sign_in("sid"))["access_token"]
    assert not (tmp_path / "shared" / "nous_install.json").exists()


def test_the_key_file_is_for_its_owner_only(portal, tmp_path):
    portal.sign_in("sid")
    assert stat.S_IMODE((tmp_path / "shared" / "nous_install.json").stat().st_mode) == 0o600


@pytest.mark.parametrize("hostname, name", [
    ("Sids-MacBook-Pro.local", "Sids-MacBook-Pro"), ("a" * 200, "a" * 64), (" .local", "Hermes"), ("", "Hermes")])
def test_the_name_is_one_the_portal_accepts(portal, monkeypatch, hostname, name):
    """The Portal refuses the whole request when the name is blank or longer than 64 characters."""
    monkeypatch.setattr(nous_install.socket, "gethostname", lambda: hostname)
    portal.sign_in("sid")
    assert portal.names[-1] == name
