"""The standalone TUI is a canonical client: its header version comes from the owner's
``session.create`` / ``session.info`` answers, so those carry what ``hermes --version`` prints."""
from __future__ import annotations

from types import SimpleNamespace

import pytest


@pytest.mark.asyncio
async def test_canonical_session_answers_carry_the_derived_version(tmp_path, monkeypatch):
    from tests.gateway.test_session_create_tier_cwd import _owner

    monkeypatch.setattr(
        "hermes_cli.version_info.get_version_info",
        lambda: SimpleNamespace(base_version="1.2.3", derived_version="1.2.3+4.gabcdef0"),
    )
    monkeypatch.chdir(tmp_path)
    store, _runner, _authority, owner = _owner(
        tmp_path / "owner", monkeypatch, {"model": {"default": "m", "provider": "auto"}})
    try:
        created = await owner.dispatch({"id": "c1", "method": "session.create", "params": {
            "request_id": "c1", "source": "tui", "cwd": str(tmp_path), "toolsets": [],
        }})
        sid = created["result"]["session_id"]
        assert created["result"]["info"]["version"] == "1.2.3+4.gabcdef0"
        answered = await owner.dispatch({"id": "i1", "method": "session.info", "params": {"session_id": sid}})
        assert answered["result"]["version"] == "1.2.3+4.gabcdef0"
    finally:
        await owner.close()
        store.close_all_db_handles()
