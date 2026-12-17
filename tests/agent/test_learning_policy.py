"""A /nolearn chat reads what Hermes knows but adds nothing: no learning writes, no background
learning, and no recall of it from other chats. Other chats keep learning."""

import json
from types import SimpleNamespace

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search


def _agent(store, session_id):
    return SimpleNamespace(session_id=session_id, persistence=store, _session_db=store,
                           _session_init_model_config={}, skip_background_review=False,
                           spawned=[], synced=[],
                           _spawn_background_review=lambda **kw: None,
                           _sync_external_memory_for_turn=lambda **kw: None)


def test_no_learn_chat_skips_learning_and_refuses_writes_while_other_chats_learn(tmp_path):
    from agent.turn_finalizer import _mirror_turn_to_memory

    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        seed_session(store, "private-chat", "cli")
        seed_session(store, "normal-chat", "cli")
        store.sessions.patch_model_config("private-chat", {"no_learn": True})  # what /nolearn stores
        private, normal = _agent(store, "private-chat"), _agent(store, "normal-chat")
        for agent in (private, normal):
            agent._spawn_background_review = lambda agent=agent, **kw: agent.spawned.append(kw)
            agent._sync_external_memory_for_turn = lambda agent=agent, **kw: agent.synced.append(kw)
            _mirror_turn_to_memory(agent, original_user_message="remember I like tea", final_response="ok",
                                   interrupted=False, messages=[], review_memory=True, review_skills=True,
                                   vetoed=False)
        assert private.spawned == [] and private.synced == []
        assert len(normal.spawned) == 1 and len(normal.synced) == 1

        # A fresh process (resume) reads the flag back from the row.
        from agent.learning_policy import set_no_learn, tool_refusal
        resumed = _agent(store, "private-chat")
        assert tool_refusal(resumed, "memory") and tool_refusal(resumed, "skill_manage")
        assert tool_refusal(resumed, "skill_view") is None  # reads stay available
        assert tool_refusal(_agent(store, "normal-chat"), "memory") is None

        set_no_learn(resumed, False)
        assert tool_refusal(_agent(store, "private-chat"), "memory") is None


def test_other_chats_never_recall_a_no_learn_chat(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as store:
        for sid in ("private-chat", "normal-chat", "asking-chat"):
            seed_session(store, sid, "cli", end_reason="user_exit" if sid != "asking-chat" else None)
        seed_messages(store, "private-chat", {"role": "user", "content": "my zanzibar passport number"})
        seed_messages(store, "normal-chat", {"role": "user", "content": "zanzibar trip packing list"})
        store.sessions.patch_model_config("private-chat", {"no_learn": True})  # what /nolearn stores

        def search(**kw):
            return json.loads(session_search(persistence=store, current_session_id="asking-chat", **kw))

        found = {r["session_id"] for r in search(query="zanzibar")["results"]}
        assert found == {"normal-chat"}
        listed = {r["session_id"] for r in search()["results"]}
        assert "private-chat" not in listed and "normal-chat" in listed
        assert search(session_id="private-chat")["success"] is False
        # The chat itself still reads its own history.
        own = json.loads(session_search(persistence=store, current_session_id="private-chat",
                                        session_id="private-chat"))
        assert own["success"] is True
