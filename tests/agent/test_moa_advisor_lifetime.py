"""Late advisor spend belongs to its dispatch route, but never outlives the agent."""
import threading
from concurrent.futures import ThreadPoolExecutor, wait

import pytest

from agent.moa_loop import MoAClient, _RefAccounting
from agent.turn_usage import settle_moa_reference_spend
from agent.usage_pricing import CanonicalUsage
from agent.where_ran import begin_dispatch
from persistence_assembly import open_persistence, profile_scope
from tests.agent.test_moa_loop_mode import _moa_review_home, _moa_settle_agent
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_session


def _voice_advisor(tmp_path, monkeypatch, db):
    _moa_review_home(tmp_path, monkeypatch)
    seed_session(db, "voice", "cli", model="main-model")
    agent = _moa_settle_agent("voice")
    agent._session_db = agent.persistence = db
    agent._turn_route_task = "voice_chat"
    client = agent.client = MoAClient("review", agent=agent)
    begin_dispatch(agent)
    agent.client, agent.provider, agent.model = object(), "custom", "main-model"
    agent._turn_route_task = ""
    settle_moa_reference_spend(agent)
    return agent, client


def test_close_waits_for_a_retired_source_that_already_popped_its_charge(tmp_path, monkeypatch):
    with open_persistence(profile_scope(home=tmp_path / "store")) as db:
        agent, client = _voice_advisor(tmp_path, monkeypatch, db)
        agent._turn_advisor_sources = {id(client): (client, ("moa", "moa://local", "review", "voice_chat"))}
        popped, release, closing = threading.Event(), threading.Event(), threading.Event()
        facade = client.chat.completions
        facade._pending_reference = {"voice": (CanonicalUsage(input_tokens=37), 0.27)}
        drain = facade.drain_reference_usage

        def pause_after_pop(settler):
            batch = drain(settler)
            popped.set()
            assert release.wait(5)
            return batch

        def close():
            closing.set()
            settle_moa_reference_spend(agent, closing=True)

        monkeypatch.setattr(facade, "drain_reference_usage", pause_after_pop)
        with ThreadPoolExecutor(max_workers=2) as pool:
            turn = pool.submit(settle_moa_reference_spend, agent)
            try:
                assert popped.wait(5)
                shutdown = pool.submit(close)
                assert closing.wait(5)
                assert not wait([shutdown], timeout=0.1).done
            finally:
                release.set()
            turn.result(timeout=5)
            shutdown.result(timeout=5)
        assert session_row(db, "voice")["input_tokens"] == 37
        assert agent.session_estimated_cost_usd == pytest.approx(0.27)


def test_session_switch_before_the_totals_lock_does_not_credit_the_new_chat(tmp_path, monkeypatch):
    from agent import prompt_cache_lifecycle
    with open_persistence(profile_scope(home=tmp_path / "store")) as db:
        agent, client = _voice_advisor(tmp_path, monkeypatch, db)
        lock = prompt_cache_lifecycle.session_totals_lock(agent)
        assert lock is agent._advisor_lifetime.totals_lock

        def switched(current):
            current.session_id = "new-chat"
            return lock

        monkeypatch.setattr(prompt_cache_lifecycle, "session_totals_lock", switched)
        client.chat.completions._late_settler({"voice": (CanonicalUsage(input_tokens=37), 0.27)})
        assert agent.session_input_tokens == 0 and agent.session_estimated_cost_usd == 0
        assert session_row(db, "voice")["input_tokens"] == 37


def test_late_voice_charge_after_new_keeps_original_model_and_task(tmp_path, monkeypatch):
    with open_persistence(profile_scope(home=tmp_path / "store")) as db:
        agent, client = _voice_advisor(tmp_path, monkeypatch, db)
        agent.session_id = "new-chat"
        client.chat.completions._record_late_reference_accounting(
            "advisor", _RefAccounting(CanonicalUsage(input_tokens=33), 0.42), "voice")
        row = session_row(db, "voice")
        assert row["model"] == "main-model"
        assert row["estimated_cost_usd"] == pytest.approx(0.42)
        assert db.usage.auxiliary_usage_by_task("voice")["voice_chat"].tokens.input_tokens == 33
        assert agent.session_input_tokens == 0


@pytest.mark.parametrize("retired", [True, False])
def test_callback_already_captured_before_close_cannot_write(tmp_path, monkeypatch, retired):
    with open_persistence(profile_scope(home=tmp_path / "store")) as db:
        agent, client = _voice_advisor(tmp_path, monkeypatch, db)
        if not retired:
            agent.client = client
        facade = client.chat.completions
        # The future read its callback under _accounting_lock before close, then acquired
        # _late_settling only after close. Replacing the callback cannot recall this copy.
        captured = facade._late_settler
        settle_moa_reference_spend(agent, closing=True)
        with facade._late_settling:
            captured({"voice": (CanonicalUsage(input_tokens=33), 0.42)})
        assert agent.session_input_tokens == 0 and agent.session_estimated_cost_usd == 0
        assert session_row(db, "voice")["input_tokens"] == 0
