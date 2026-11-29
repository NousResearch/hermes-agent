"""A pre-canonical client names a bot chat's session id and omits the ``profile`` it lives in.

``prompt.submit``, ``session.title`` and ``session.archive`` resolved that id against the
connection's own home profile, which has never heard of the session, and answered ``not_found`` —
what the client showed as ``permission_denied (4001)``. The verbs now resolve the OWNING profile's
authority first (``AuthorityConnection._owner_for``), and still only a host-scoped grant may reach a
sibling: a profile-bound ticket naming another profile's session is refused as before.

Real: two profile homes, each with its own store, session authority and admission ledger, behind one
``SessionAuthorities`` registry, driven through the real ``AuthorityConnection.dispatch`` path
(contract validation, auto-resume, admission commit, canonical mutations). Only the agent build
(``_schedule``) is stubbed: the test drives the FIFO.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_read import session_row
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _store(authority):
    """The authority's OWN storage handle (never the process-home one an unscoped read resolves)."""
    from gateway.session_persistence import authority_persistence
    return authority_persistence(authority)


def _profile_home(hermes_home, name=None):
    home = hermes_home if name is None else hermes_home / "profiles" / name
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(json.dumps({"model": {"default": "probe-model"}}), encoding="utf-8")
    return home


def _authority(runner, home):
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import SessionAuthority
    store = SessionStore(home / "sessions", GatewayConfig())
    # Each authority gets its OWN store handle: an unscoped ``store.persistence`` resolves to the
    # process home, so it would put both profiles' rows in one state.db (the #88532 failure mode).
    persistence = storage_handle(home)
    authority = SessionAuthority(runner, profile_id=str(home), instance_id="gateway",
                                 epoch=persistence.runtime.begin_epoch(instance_id="gateway"),
                                 persistence=persistence)
    authority._schedule = lambda ref: None  # the test drives the FIFO; nothing builds an agent
    return store, authority


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    """The launch profile plus a ``planner`` secondary, both served by this process."""
    import hermes_constants
    import pm.environments
    from gateway.session_authorities import SessionAuthorities

    # This checkout sits beside a sealed payload's manifest.json in the REAL home; selecting that
    # payload is a boot concern, and `gateway.run`'s import would read the real home for it. The
    # runner already boots the prepared test interpreter, so there is no payload to select here.
    monkeypatch.setattr(pm.environments, "payload_venv", lambda project_root: None)

    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)  # profiles/ is anchored to ~/.hermes
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    launch_home, planner_home = _profile_home(hermes_home), _profile_home(hermes_home, "planner")

    runner = SimpleNamespace(adapters={}, _draining=False, _handle_message=None,
                             _cached_agent_for=lambda route: None, _evict_cached_agent=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    launch_store, launch = _authority(runner, launch_home)
    planner_store, planner = _authority(runner, planner_home)
    registry = SessionAuthorities(launch_home, multiplexed=True)
    registry.add(launch_home, launch)
    registry.add(planner_home, planner, name="planner")
    runner.session_authorities, runner.session_authority = registry, launch
    runner.session_store, runner._session_db = launch_store, _store(launch)
    yield SimpleNamespace(runner=runner, launch=launch, planner=planner, launch_store=launch_store,
                          planner_store=planner_store, launch_home=launch_home, planner_home=planner_home)
    launch_store.close_all_db_handles()
    planner_store.close_all_db_handles()


def _connection(authority, *, host_scoped=True):
    """The Desktop's shared-primary socket (host-scoped) or a ticket bound to one profile."""
    from gateway.session_controls import AuthorityConnection
    identity = {"user_id": "desktop", "provider": "local", "profile_id": authority.profile_id,
                "instance_id": authority.instance_id,
                "capabilities": ["session:create", "session:read", "session:submit", "session:control"]}
    if host_scoped:
        identity["profile_scope"] = "host"
    return AuthorityConnection(authority, object(), identity)


async def _rpc(connection, method, **params):
    return await connection.dispatch({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})


async def _planner_bot_chat(profiles):
    """The bot chat as its owning profile makes it: a real row in the planner's own store.

    ``source="gui"`` is the label 0.22-era Desktop (and Redde's pre-canonical branch) sends; it is
    admitted by the base contract too, so a routing test fails on base for the routing reason only.
    """
    created = await _rpc(_connection(profiles.planner), "session.create", request_id="bot-chat",
                         source="gui", cwd=str(profiles.planner_home), toolsets=[], title="Bot Chat")
    assert "result" in created, created
    session_id = created["result"]["session_id"]
    stored = created["result"]["stored_session_id"]
    return session_id, stored, session_row(_store(profiles.planner), stored)["session_key"]


@pytest.mark.asyncio
async def test_create_admits_the_keys_a_pre_canonical_desktop_client_sends(profiles):
    reply = await _rpc(_connection(profiles.planner), "session.create", request_id="redde-create",
                       source="desktop", cwd=str(profiles.planner_home), toolsets=[], title="Bot Chat",
                       reasoning_effort="high", close_on_disconnect=True, idempotency_key="redde-1")

    assert "result" in reply, reply  # before: 4001 invalid_params fields=['source']
    row = session_row(_store(profiles.planner), reply["result"]["stored_session_id"])
    assert row["source"] == "desktop", "the wire label is stored as the agent surface it names"



def _admissions(authority, *ids):
    """The ledger rows this session's admissions could be under: its key, its stored id."""
    rows, store = [], _store(authority)
    for session_id in ids:
        rows += [row for row in store.admissions.list(session_id=session_id) if row not in rows]
    return rows


@pytest.mark.asyncio
async def test_a_submit_naming_no_profile_lands_on_the_owning_profile_and_mints_an_id(profiles):
    session_id, stored, key = await _planner_bot_chat(profiles)
    redde = _connection(profiles.launch)  # Redde's socket lives on the launch profile's home

    reply = await _rpc(redde, "prompt.submit", session_id=session_id, text="hello from Redde")

    assert "error" not in reply, reply  # before: 4001 not_found ("permission_denied (4001)")
    receipt = reply["result"]
    assert receipt["status"] == "queued" and receipt["admission_id"]
    assert receipt["ref"]["profile_id"] == profiles.planner.profile_id, "admitted into the owner's ledger"
    rows = _admissions(profiles.planner, key, stored)
    assert [row.payload["text"] for row in rows] == ["hello from Redde"]
    assert rows[0].request_id.startswith("legacy-"), "a pre-canonical submit mints its dedupe id"
    assert _admissions(profiles.launch, key, stored) == []


@pytest.mark.asyncio
async def test_title_and_archive_naming_no_profile_reach_the_owning_profile(profiles):
    session_id, stored, _key = await _planner_bot_chat(profiles)
    redde = _connection(profiles.launch)

    titled = await _rpc(redde, "session.title", session_id=session_id, title="Renamed by Redde")
    assert "error" not in titled, titled
    assert titled["result"]["title"] == "Renamed by Redde"
    assert session_row(_store(profiles.planner), stored)["title"] == "Renamed by Redde"
    assert session_row(_store(profiles.launch), stored) is None, "the launch profile has no such row"

    read = await _rpc(redde, "session.title", session_id=session_id)
    assert "error" not in read, read
    assert read["result"]["title"] == "Renamed by Redde"

    archived = await _rpc(redde, "session.archive", session_id=session_id)
    assert "error" not in archived, archived
    assert archived["result"]["archived"] is True
    assert session_row(_store(profiles.planner), stored)["archived"]


@pytest.mark.asyncio
async def test_a_profile_bound_ticket_is_never_routed_into_another_profile(profiles):
    session_id, stored, key = await _planner_bot_chat(profiles)
    bound = _connection(profiles.launch, host_scoped=False)  # a ticket minted for the launch profile only

    reply = await _rpc(bound, "prompt.submit", session_id=session_id, text="must not land")

    assert reply["error"]["code"] == 4001, reply
    assert reply["error"]["data"]["reason"] == "not_found", reply
    assert _admissions(profiles.planner, key, stored) == []
    assert _admissions(profiles.launch, key, stored) == []
