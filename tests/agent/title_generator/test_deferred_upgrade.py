"""A same-endpoint title worker must not pin a failed turn's store (#181709)."""

import threading

import pytest

from agent import title_generator as titles
from agent.title_generator import start_title_upgrade, wait_for_title_upgrades
from agent.turn_context import _maybe_title_session_at_turn_start, start_deferred_title_upgrade
from persistence.sqlite import _registry
from persistence_assembly import _shared, open_persistence, profile_scope
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import Error, Text
from tests.fixtures.storage_seed import seed_messages, seed_session

_ASK = "Review the database migration plan and identify rollback risks."
_REJECT = Error(400, "Invalid value for 'temperature': unsupported")


@pytest.fixture
def chat(tmp_path, fake_llm, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    before = _registry.stats()
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "chat", "cli")
        agent = AIAgent(
            base_url=fake_llm.base_url, api_key="sk-fake-test", provider="custom", model="fake-model",
            quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
            session_id="chat", persistence=store,
        )
        try:
            yield agent, store
        finally:
            wait_for_title_upgrades()
            agent.close()
    # Keep the agent alive. Windows refuses even a rename while SQLite owns the file.
    db = tmp_path / "state.db"
    db.rename(tmp_path / "released.db").rename(db)
    assert _registry.stats() == before


@pytest.mark.parametrize(("case", "outcomes"), [
    ("rejected", ["failed"]),
    ("interrupted", ["interrupted"]),
    ("retry", ["failed", "failed", "completed"]),
    ("success", ["completed"]),
    ("disabled", ["failed"]),
    ("named", ["failed"]),
])
def test_turn_releases_deferred_title(chat, fake_llm, hermes_home, case, outcomes):
    agent, store = chat
    history = []
    if case == "disabled":
        hermes_home.write_config({"auxiliary": {"title_generation": {"model_upgrade_enabled": False}}})
    if case == "named":
        store.sessions.set_title("chat", "My title")
        history = [{"role": "user", "content": "Earlier"}, {"role": "assistant", "content": "Done"}]
        seed_messages(store, "chat", *history)

    # Hold the thread itself past cleanup: dropping the agent's reference cannot pass this test.
    workers = []

    def respond(_request):
        workers.append(getattr(agent, "_deferred_title_upgrade", None))
        if case == "interrupted":
            agent.interrupt()
        if outcomes[len(workers) - 1] == "failed":
            return _REJECT
        return Text("The migration is ready.")

    fake_llm.reset(script=respond, aux=lambda _: Text('{"title": "Migration risks"}'))
    for attempt, outcome in enumerate(outcomes, start=1):
        result = agent.run_conversation(_ASK, conversation_history=history)
        wait_for_title_upgrades()
        assert result.get(outcome) is True
        assert len(fake_llm.main_requests()) == attempt
        assert len(fake_llm.aux_requests()) == int(outcome == "completed")
        assert getattr(agent, "_deferred_title_upgrade", None) is None
        assert _shared[store.scope.hermes_home_key][1] == 1
        if case in ("disabled", "named"):
            assert workers[-1] is None
        else:
            assert workers[-1] is not None
            assert (workers[-1].ident is not None) == (outcome == "completed")
        if outcome == "completed":
            assert store.sessions.get_title("chat") == "Migration risks"
        history = result["messages"]

    if case == "named":
        assert store.sessions.get_title("chat") == "My title"


@pytest.mark.parametrize("started", [False, True])
def test_close_cancels_only_unstarted_titles(chat, fake_llm, started):
    agent, store = chat
    entered = threading.Event()
    release = threading.Event()

    def title(_request):
        entered.set()
        release.wait(10)
        return Text('{"title": "Migration risks"}')

    fake_llm.set_aux_responder(title)
    _maybe_title_session_at_turn_start(agent, [{"role": "user", "content": _ASK}])
    worker = agent._deferred_title_upgrade
    try:
        if started:
            start_deferred_title_upgrade(agent)
            assert entered.wait(10)
        agent.close()
        agent.close()
        assert store.sessions.get_title("chat")  # the caller's handle still works
        assert _shared[store.scope.hermes_home_key][1] == 1 + int(started)
        start_title_upgrade(worker)  # a late starter cannot revive a cancelled worker
    finally:
        release.set()
        wait_for_title_upgrades()
    assert (worker.ident is not None) == started
    assert len(fake_llm.aux_requests()) == int(started)
    if started:
        assert store.sessions.get_title("chat") == "Migration risks"


def test_release_error_does_not_mask_provider_failure(chat, fake_llm, caplog):
    agent, store = chat

    def respond(_request):
        worker = agent._deferred_title_upgrade
        with titles._UPGRADE_LOCK:
            release = titles._PENDING_UPGRADES[worker]
            assert callable(release)

            def release_with_fault():
                release()
                raise OSError("simulated deferred title release failure")

            titles._PENDING_UPGRADES[worker] = release_with_fault
        return _REJECT

    fake_llm.reset(script=respond, aux=lambda _: Text('{"title": "Unused"}'))
    with caplog.at_level("DEBUG", logger=titles.__name__):
        result = agent.run_conversation(_ASK)
    assert result.get("failed") is True
    assert agent._deferred_title_upgrade is None
    assert _shared[store.scope.hermes_home_key][1] == 1
    assert len(fake_llm.main_requests()) == 1
    assert not fake_llm.aux_requests()
    assert any("Releasing a cancelled title store handle failed" in rec.message and rec.exc_info
               for rec in caplog.records)
