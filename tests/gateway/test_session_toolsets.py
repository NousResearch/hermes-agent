"""``select_session_toolsets``: a plugin narrows a messaging conversation's toolsets once, before its
first agent, and every later turn replays the stored choice.

Real SessionStore, config.yaml, plugin dispatch and toolset resolution; no agent is built.
"""

from __future__ import annotations

import pytest

import hermes_yaml as yaml
from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore
from gateway.session_toolsets import SELECT_TOOLSETS_HOOK, read_turn_settings, stored_toolsets
from hermes_constants import get_hermes_home
from tests.fixtures.storage_seed import seed_messages

DM = SessionSource(platform=Platform.TELEGRAM, chat_id="5", chat_type="dm", user_id="5")
EVERYTHING = {"file", "terminal", "web"}


def _config(*toolsets: str) -> None:
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump({"platform_toolsets": {"telegram": list(toolsets)}}))


def _register(callback) -> None:
    from hermes_cli.plugins import get_plugin_manager

    manager = get_plugin_manager()
    manager._discovered = True  # no on-disk plugins in the test home; skip discovery
    manager._hooks[SELECT_TOOLSETS_HOOK] = [callback]


@pytest.fixture()
def open_runner(tmp_path, monkeypatch):
    """Builds a runner over the same store files, as a restarted gateway would."""
    monkeypatch.setattr("gateway.run._hermes_home", get_hermes_home())
    stores = []

    def build():
        store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
        stores.append(store)
        runner = object.__new__(GatewayRunner)
        runner.config, runner.adapters, runner._profile_adapters = GatewayConfig(), {}, {}
        runner._background_tasks, runner._running_agents = set(), {}
        runner._agent_cache_lock, runner._pending_skills_reload_notes = None, {}
        runner.session_store = store
        return runner

    _config(*EVERYTHING)
    yield build
    for store in stores:
        store.close_all_db_handles()


async def _toolsets(runner, session_id, opening=None, message_id="m1"):
    settings = await read_turn_settings(runner, DM, session_id, "key", opening=opening, message_id=message_id)
    return set(settings.enabled_toolsets)


@pytest.mark.asyncio
async def test_the_choice_is_made_once_and_replayed_after_a_restart(open_runner):
    asked = []

    def choose(**kwargs):
        asked.append(kwargs)
        return {"toolsets": ["web", "not-enabled-here"]}

    _register(choose)
    runner = open_runner()
    sid = runner.session_store.get_or_create_session(DM).session_id

    assert await _toolsets(runner, sid, "synthetic", message_id=None) == EVERYTHING and not asked
    assert await _toolsets(runner, sid, "what is the weather") == {"web"}
    assert asked[0]["text"] == "what is the weather" and set(asked[0]["enabled_toolsets"]) == EVERYTHING
    assert await _toolsets(runner, sid) == {"web"}
    restarted = open_runner()
    # A first turn that died before it was written still replays: the opening is not asked twice.
    assert await _toolsets(restarted, sid, "again") == {"web"}
    assert stored_toolsets(restarted, DM, sid, ["file", "web"]) == ["web"]
    assert len(asked) == 1

    fresh = restarted.session_store.reset_session(restarted.session_store._generate_session_key(DM))
    assert fresh.session_id != sid
    _register(lambda **_kw: {"toolsets": ["file"]})
    assert await _toolsets(restarted, fresh.session_id, "tidy my notes") == {"file"}


@pytest.mark.asyncio
async def test_config_wins_over_a_stored_choice(open_runner):
    _register(lambda **_kw: {"toolsets": ["terminal", "web"]})
    runner = open_runner()
    sid = runner.session_store.get_or_create_session(DM).session_id
    assert await _toolsets(runner, sid, "hello") == {"terminal", "web"}
    _config("file", "web")
    assert await _toolsets(runner, sid) == {"web"}
    _config("file")  # nothing of the choice is left: what remains, not an empty tool list
    assert await _toolsets(runner, sid) == {"file"}


def _raises(**_kwargs):
    raise RuntimeError("plugin bug")


@pytest.mark.asyncio
@pytest.mark.parametrize("callback", [
    _raises, lambda **_kw: None, lambda **_kw: {"toolsets": []}, lambda **_kw: {"toolsets": "web"},
    lambda **_kw: {"toolsets": ["not-enabled-here"]}, lambda **_kw: {"toolsets": [["web"]]},
])
async def test_an_unusable_answer_keeps_the_platform_toolsets(open_runner, callback):
    _register(callback)
    runner = open_runner()
    sid = runner.session_store.get_or_create_session(DM).session_id
    assert EVERYTHING == await _toolsets(runner, sid, "hello")
    # A conversation that began without a choice never changes its tools later.
    _register(lambda **_kw: {"toolsets": ["web"]})
    assert EVERYTHING == await _toolsets(runner, sid)


@pytest.mark.asyncio
async def test_a_branch_keeps_the_choice_its_copied_transcript_was_cached_with(open_runner):
    _register(lambda **_kw: {"toolsets": ["web"]})
    runner = open_runner()
    parent = runner.session_store.get_or_create_session(DM).session_id
    assert await _toolsets(runner, parent, "hello") == {"web"}
    seed_messages(runner.persistence, parent, {"role": "user", "content": "hello"},
                  {"role": "assistant", "content": "hi"})

    await runner._handle_branch_command(MessageEvent(text="/branch --here aside", source=DM))

    branch = runner.session_store.get_or_create_session(DM).session_id
    assert branch != parent
    assert await _toolsets(runner, branch) == {"web"}
