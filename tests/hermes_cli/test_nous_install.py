"""A Hermes that signs in to the Portal again is the same agent, so it keeps the access it was given.

The stand-in follows the Portal's rules (``resolveInstall`` in the account service): a sign-in or refresh that
names itself without the key its install holds gets a new key; a key from an earlier sign-in resumes that install
and ends its earlier session; a name or key of a wrong length refuses the whole request.
"""

import base64
import json
import stat
from contextlib import nullcontext
from datetime import UTC, datetime

import pytest

from hermes_cli import nous_install
from hermes_cli.auth_device_flow import _poll_for_token
from hermes_cli.auth_nous import (
    _merge_shared_nous_oauth_state, _read_shared_nous_state, _write_shared_nous_state, refresh_nous_oauth_from_state)

PORTAL = "https://portal.test"


def _jwt(**claims):
    part = lambda value: base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()
    return f"{part({'alg': 'none'})}.{part({'exp': 4102444800, 'scope': 'inference:invoke', **claims})}.sig"


class Reply:
    headers: dict = {}

    def __init__(self, body, status_code=200):
        self._body, self.status_code = body, status_code

    def json(self):
        return self._body

    def raise_for_status(self):
        pass


class Portal:
    """Names the agent each token speaks for in ``agent_id``. ``knows_installs=False`` is a Portal from before."""

    def __init__(self):
        self.knows_installs, self.approver, self.waits = True, "sid", []
        self.sessions, self.live, self.keys, self.agents, self.names, self.clock = {}, set(), {}, 0, [], 1_800_000_000

    def post(self, _url, *, data, headers=None):
        fits = [0 < len(data[f].strip()) <= most for f, most in (("install_name", 64), ("install_resume_key", 128)) if f in data]
        if self.knows_installs and not all(fits):
            return Reply({"error": "invalid_request"}, 400)
        if data["grant_type"] == "refresh_token":
            session = headers["x-nous-refresh-token"]
            if session not in self.live:
                return Reply({"error": "invalid_grant"}, 400)
            user = session.split("-")[0]
        elif self.waits:
            self.waits.pop()()
            return Reply({"error": "authorization_pending"}, 400)
        else:
            user, session = self.approver, f"{self.approver}-{len(self.sessions)}"
        self.names.append(data.get("install_name"))
        body = {"refresh_token": session, "expires_in": 900, "token_type": "Bearer"}
        key = (user, data.get("install_resume_key"))
        agent = self.sessions.get(session) or self.keys.get(key)
        if agent is None:
            self.agents += 1
            agent = f"inst_{self.agents}"
        self.live -= {s for s, held in self.sessions.items() if held == agent}
        self.live.add(session)
        self.sessions[session] = agent
        if self.knows_installs and self.keys.get(key) != agent:
            body["install_resume_key"] = f"irk_{len(self.sessions)}_{len(self.names)}"
            self.keys = {k: v for k, v in self.keys.items() if v != agent} | {(user, body["install_resume_key"]): agent}
        self.clock += 1
        return Reply({**body, "access_token": _jwt(sub=user, org_id="org_1", agent_id=agent, sid=session, iat=self.clock)})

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


def _saved(token_data):
    """The login as a profile saves it when its sign-in completes, mirrored to the shared store."""
    login = {**token_data, "portal_base_url": PORTAL, "client_id": "hermes-cli", "obtained_at": datetime.now(UTC).isoformat()}
    _write_shared_nous_state(login, renewal=False)
    return login


def _next_use(login):
    """What a profile holding *login* does when it next needs a token."""
    login = dict(login)
    _merge_shared_nous_oauth_state(login)
    return _refresh(login)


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


def test_a_sign_in_dropped_after_approval_leaves_the_login_working(portal):
    """Approving it ended the saved session, so cancelling must not leave that dead one as the only copy."""
    login = _saved(portal.sign_in("sid"))
    portal.sign_in("sid")
    assert _agent(_next_use(login)) == _agent(login)


def test_a_dropped_sign_in_keeps_the_shared_login_on_its_account(portal):
    """The shared login is the guest's; sid's profile still finds the session that replaced its own."""
    portal.knows_installs = False
    sid, guest = _saved(portal.sign_in("sid")), _saved(portal.sign_in("guest"))
    portal.knows_installs = True
    _refresh(sid)
    portal.sign_in("sid")
    assert _read_shared_nous_state()["refresh_token"] == guest["refresh_token"]
    assert _agent(_next_use(sid)) == _agent(sid)


def test_a_dropped_sign_in_that_took_nothing_over_is_forgotten(portal):
    """The key sent was the guest's, so sid's own session lives on and the dropped one is another agent."""
    sid, _guest = _saved(portal.sign_in("sid")), _saved(portal.sign_in("guest"))
    portal.sign_in("sid")
    assert _agent(_next_use(sid)) == _agent(sid)


def test_nothing_is_saved_for_a_dropped_sign_in_after_signing_out(portal, tmp_path):
    _saved(portal.sign_in("sid"))
    (tmp_path / "shared" / "nous_auth.json").unlink()
    portal.sign_in("sid")
    assert not (tmp_path / "shared" / "nous_auth.json").exists()


def test_of_two_sign_ins_at_once_the_one_the_portal_kept_wins(portal):
    """The first one's answer is slow, so it is saved after the second one's."""
    first, second = portal.sign_in("sid"), portal.sign_in("sid")
    _saved(second)
    assert _agent(_next_use(_saved(first))) == _agent(second)


def test_a_key_that_arrives_while_waiting_for_approval_is_used(portal, monkeypatch):
    monkeypatch.setattr("hermes_cli.auth_device_flow._cancellable_sleep", lambda *_: None)
    portal.knows_installs = False
    login = portal.sign_in("sid")
    portal.knows_installs = True
    portal.waits.append(lambda: _refresh(login))
    assert _agent(portal.sign_in("sid")) == _agent(login)


@pytest.mark.parametrize("damage", ["k" * 129, "   ", "", 7, None])
def test_a_damaged_key_never_blocks_a_sign_in_or_a_refresh(portal, tmp_path, damage):
    login = portal.sign_in("sid")
    path = tmp_path / "shared" / "nous_install.json"
    path.write_text(json.dumps({PORTAL: {"latest": "org_1/sid", "keys": {"org_1/sid": damage}}}))
    assert _refresh(login)["access_token"]
    path.write_text(json.dumps({PORTAL: {"latest": ["org_1/sid"], "keys": {"org_1/sid": damage}}}))
    assert portal.sign_in("sid")["access_token"]


def test_a_key_file_that_cannot_be_read_is_not_replaced(portal, tmp_path, monkeypatch):
    portal.sign_in("sid")
    before = (tmp_path / "shared" / "nous_install.json").read_text()

    def busy(_path):
        raise PermissionError("in use")

    monkeypatch.setattr(nous_install, "read_store_text", busy)
    assert portal.sign_in("guest")["access_token"]
    assert (tmp_path / "shared" / "nous_install.json").read_text() == before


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
