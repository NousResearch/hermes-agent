"""A NULL Telegram origin needs independent durable ownership proof."""

import dataclasses
from pathlib import Path

import pytest

from gateway.session import build_session_key
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tests.gateway.test_resume_authorization import origin, runner_for


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["valid", "key", "owner", "shared", "multiplex", "thread", "alt"])
async def test_legacy_telegram_requires_complete_matching_default_store(case, tmp_path, monkeypatch):
    import hermes_constants
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    caller = origin(chat_type="group" if case == "shared" else "dm")
    if case == "alt":
        caller = dataclasses.replace(caller, user_id_alt="alias")
    home = tmp_path / "profiles" / "other" if case == "owner" else tmp_path
    home.mkdir(parents=True, exist_ok=True)
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "legacy", "telegram", user_id="123", chat_id="123", chat_type=caller.chat_type,
                     thread_id="thread" if case == "thread" else None, profile_name="default",
                     session_key="wrong-key" if case == "key" else build_session_key(caller))
        runner = runner_for(db, caller)
        runner.config.multiplex_profiles = case == "multiplex"
        if case == "shared":
            runner.config.group_sessions_per_user = False
        before = db.sessions.get("legacy")
        assert await runner._resume_target_allowed(caller, "legacy") is (case == "valid")
        assert db.sessions.get("legacy") == before
