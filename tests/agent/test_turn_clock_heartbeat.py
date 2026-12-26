"""``AIAgent.run_conversation`` times its turn on the session row for as long as the turn runs."""

import time

from persistence_assembly import open_persistence, profile_scope
from tests.agent.test_cross_process_turn_lease import _agent_with_db
from tests.fixtures.storage_seed import seed_session


def test_the_row_carries_one_start_per_turn(monkeypatch, tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "s", "desktop")
        agent = _agent_with_db(None, session_id="s")
        del agent._reset_activity_labels_after_turn
        agent._session_db, agent.persistence = object(), store
        seen = []

        def turn(agent, *_args, **_kwargs):
            for step in ("starting API call #1", "executing tool"):
                agent._touch_activity(step, force_persist=step == "executing tool")
                seen.append(store.sessions.get("s").turn_started_at)
            return {"final_response": "ok", "messages": [], "failed": False}

        monkeypatch.setattr("agent.conversation_loop.run_conversation", turn)
        monkeypatch.setattr("agent.relay_cwd.resolve_relay_scope_cwds", lambda *_a: ("", ""))
        before = time.time()
        for _ in range(2):  # the second starts inside the first's 60 s heartbeat window
            agent.run_conversation("hi")
            assert store.sessions.get("s").turn_started_at is None
        first, first_again, second, second_again = seen
        assert before <= first == first_again < second == second_again
