"""A turn's ``@app:`` choices change the session's pins only when the turn is accepted, all together."""

import pytest

from agent.context_references import preprocess_context_references_async
from tools.connectors import account_pin

SID = "sess-pin-turn"


@pytest.fixture
def directory(monkeypatch):
    rows = [
        {"connectionId": f"ca_{alias}", "connector": "googledrive", "alias": alias, "status": "active",
         "updatedAt": f"2026-12-0{n}T00:00:00Z"} for n, alias in enumerate(("work", "home"), 1)
    ]
    monkeypatch.setattr(account_pin, "_default_accounts", lambda: [dict(r) for r in rows])
    monkeypatch.setattr("tools.connectors.gateway.client.agent_off", lambda: frozenset())
    account_pin.clear(SID)
    yield rows
    account_pin.clear(SID)


async def _turn(text, tmp_path, length=100000, **kw):
    return await preprocess_context_references_async(text, cwd=tmp_path, context_length=length, session_id=SID, **kw)


def _alias():
    pin = account_pin.pins_for(SID).get("googledrive")
    return pin and pin.alias


@pytest.mark.asyncio
async def test_refused_or_unadmitted_turn_leaves_pins_as_they_were(directory, tmp_path):
    await _turn("@app:googledrive/work", tmp_path)
    assert _alias() == "work"
    for name in ("big", "more"):
        (tmp_path / name).write_text("content " * 700)
    for choice in ("@app:googledrive/home", "@app:googledrive/*"):
        result = await _turn(f"{choice} @file:big @file:more", tmp_path, length=4096)  # over the hard limit
        assert result.blocked and _alias() == "work"

    # A caller that admits the turn later gets the choice staged, applied only when it commits.
    staged = await _turn("@app:googledrive/home", tmp_path, commit_app_pins=False)
    assert not staged.blocked and _alias() == "work"
    account_pin.commit(staged.app_pins)
    assert _alias() == "home"


@pytest.mark.asyncio
@pytest.mark.parametrize("picks", [
    "@app:googledrive/work @app:googledrive/home",
    "@app:googledrive/home @app:googledrive/*",
    "@app:googledrive/* @app:googledrive/work",
])
async def test_conflicting_picks_for_one_app_refuse_the_whole_turn(directory, tmp_path, picks):
    await _turn("@app:googledrive/work", tmp_path)
    result = await _turn(f"compare {picks}", tmp_path)
    assert result.blocked and "different googledrive account choices" in result.warnings[0].lower()
    assert _alias() == "work"
    # Naming the same account twice is not a conflict.
    assert not (await _turn("@app:googledrive/home and again @app:googledrive/home", tmp_path)).blocked
    assert _alias() == "home"
