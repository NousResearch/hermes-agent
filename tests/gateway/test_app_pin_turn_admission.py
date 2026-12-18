"""A gateway turn's ``@app:`` account choice is only staged by expansion: a turn refused after it
never switches the session's account, the run commits it to the session it runs in, and an
expansion that fails while naming an ``@app:`` account refuses the turn instead of running it unpinned."""
from types import SimpleNamespace

import pytest

from gateway import session_context_refs as refs
from gateway import session_policy
from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_context import scoped_current_session_id
from tools.connectors import account_pin

SID, ROTATED = "sess-gw-pin", "sess-gw-pin-rotated"


@pytest.fixture
def directory(monkeypatch, tmp_path):
    rows = [{"connectionId": f"ca_{alias}", "connector": "googledrive", "alias": alias, "status": "active",
             "updatedAt": f"2026-12-0{n}T00:00:00Z"} for n, alias in enumerate(("work", "home"), 1)]
    monkeypatch.setattr(account_pin, "_default_accounts", lambda: [dict(r) for r in rows])
    monkeypatch.setattr("tools.connectors.gateway.client.agent_off", lambda: frozenset())
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setattr(session_policy, "policy_for_source", lambda runner, source: (
        SimpleNamespace(cwd=str(tmp_path), source="gui") if source.platform == Platform.LOCAL else None))
    for name in ("big", "more"):
        (tmp_path / name).write_text("content " * 700)
    for sid in (SID, ROTATED):
        account_pin.clear(sid)
    account_pin.commit(account_pin.propose(SID, ["googledrive/work"])[0])
    yield
    for sid in (SID, ROTATED):
        account_pin.clear(sid)


def _alias(sid=SID):
    pin = account_pin.pins_for(sid).get("googledrive")
    return pin and pin.alias


def _runner(length=100_000):
    runner = object.__new__(GatewayRunner)

    async def context_length(source, session_key):
        if isinstance(length, Exception):
            raise length
        return length
    runner._inbound_model_context_length = context_length
    runner._delivery_adapter_for = lambda source: None
    return runner


@pytest.mark.asyncio
async def test_proxy_never_forwards_a_new_or_carried_account_choice_as_plain_text(directory):
    runner = _runner()
    runner._get_proxy_url = lambda: "http://127.0.0.1"
    forwarded = []

    async def remote(**kwargs):
        forwarded.append(kwargs["message"])
        return {"final_response": "done"}

    runner._run_agent_via_proxy = remote
    source = SessionSource(platform=Platform.WHATSAPP, chat_id="c1")
    text, event = await _turn(runner, source.platform, "use @app:googledrive/home")
    for message, sid, proposal in [(text, ROTATED, event._gateway_app_pins), ("continue", SID, None)]:
        result = await runner._run_agent_inner(message, "", [], source, sid, app_pins=proposal)
        assert not forwarded and "@app:" in result["final_response"]
    assert _alias() == "work" and _alias(ROTATED) is None
    await runner._run_agent_inner("ordinary", "", [], source, ROTATED)
    assert forwarded == ["ordinary"]


@pytest.mark.asyncio
@pytest.mark.parametrize("flags", [{"internal": True}, {"allow_gateway_control": False}, {"inherit_channel_pin": True}])
async def test_generated_notices_cannot_expand_context_or_clear_a_pin(directory, flags):
    source = SessionSource(platform=Platform.WHATSAPP, chat_id="c1")
    event = SimpleNamespace(message_id=None, text="Example: @app:googledrive/* @file:big", **flags)
    with scoped_current_session_id(SID):
        attached = await refs.authored_reference_context(_runner(), event, source, "key")
    assert event._gateway_app_pins is None
    assert attached == ""
    assert _alias() == "work"


async def _turn(runner, platform, text):
    event = SimpleNamespace(message_id=None, text=text)
    source = SessionSource(platform=platform, chat_id="c1")
    with scoped_current_session_id(SID):
        return await refs.turn_references(runner, event, source, "key", text), event


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", [Platform.WHATSAPP, Platform.LOCAL], ids=["messaging", "local"])
async def test_inbound_turn_stages_its_choice_and_the_run_commits_it_to_its_session(directory, platform):
    text, accepted = await _turn(_runner(), platform, "use @app:googledrive/home")
    assert text is not None and "account 'home'" in text
    assert _alias() == "work"  # accepted by expansion, but not yet run: nothing switched

    # Refused after the choice resolved (over the hard limit), or the expansion itself failed.
    for runner, refused_text in ((_runner(4096), "@app:googledrive/* @file:big @file:more"),
                                 (_runner(RuntimeError("model lookup down")), "use @app:googledrive/home")):
        text, refused = await _turn(runner, platform, refused_text)
        assert text is None and refused._gateway_app_pins is None and _alias() == "work"
    # A failed expansion without an @app: reference still runs as typed.
    text, plain = await _turn(_runner(RuntimeError("model lookup down")), platform, "mail a@b.c")
    assert text == "mail a@b.c" and plain._gateway_app_pins is None

    # The run commits to the session it runs in (compression may have rotated it since).
    refs.commit_app_pins(accepted._gateway_app_pins, ROTATED)
    assert _alias(ROTATED) == "home" and _alias() == "work"


@pytest.mark.asyncio
async def test_managed_turn_stages_for_its_own_session_and_fails_closed(directory, tmp_path):
    authority = SimpleNamespace(profile_id=str(tmp_path / "home"))
    policy = SimpleNamespace(source="oneshot", cwd=str(tmp_path), ignore_user_config=True, base_url="", provider="",
                             config=lambda _a=None: {"model": {"context_length": 100_000}},
                             current_model=lambda _a=None: "test-model")
    row = {"payload": {"text": "use @app:googledrive/home"}}
    with scoped_current_session_id(SID):
        (text, refusal), proposal = await refs._staged(refs.managed_turn_text(authority, row, policy))
    assert refusal is None and "account 'home'" in text and proposal.session_id == SID
    assert _alias() == "work"

    broken = SimpleNamespace(**{**vars(policy), "config": lambda _a=None: 1 / 0})
    with scoped_current_session_id(SID):
        (text, refusal), staged = await refs._staged(refs.managed_turn_text(authority, row, broken))
    assert refusal and "@app:" in refusal and staged is None and _alias() == "work"
