"""``session_search`` names the model that wrote a reply, not the one the chat uses now (#174350)."""
import json
from types import SimpleNamespace

from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search


def test_a_reply_keeps_the_model_that_wrote_it_after_a_switch(tmp_path):
    """The session row names only its CURRENT model, so every older reply was reported as written by it."""
    from run_agent import AIAgent

    agent = AIAgent(provider="custom", model="model-a", base_url="http://127.0.0.1:1/v1", api_key="unused",
                    enabled_toolsets=[], quiet_mode=True, skip_memory=True)

    def reply(model, text):
        agent.model = model
        return agent._build_assistant_message(SimpleNamespace(content=text, tool_calls=None), "stop")

    try:
        with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
            seed_session(db, "switched", "cli", model="model-b")  # now on model-b
            first, _ask, _second = seed_messages(
                db, "switched", reply("model-a", "the zebra ledger is due"), {"role": "user", "content": "thanks"},
                reply("model-b", "the walrus ledger is late"))
    finally:
        agent.close()

    def search(**kw):
        with open_persistence_reader(tmp_path) as persistence:
            return json.loads(session_search(persistence=persistence, **kw))
    assert [search(query=q)["results"][0]["model"] for q in ("zebra", "walrus")] == ["model-a", "model-b"]
    for page in (search(session_id="switched"), search(session_id="switched", around_message_id=first)):
        assert page["session_meta"]["model"] == "model-b"
        assert {m["id"]: m["model"] for m in page["messages"] if "model" in m} == {first: "model-a"}


def test_a_preset_reply_names_the_model_that_answered():
    """Under Mixture of Agents ``agent.model`` is the preset's name, which wrote nothing."""
    from agent.wire_projection import acting_model

    client = SimpleNamespace(last_aggregator_slot={"model": "claude-x"})
    assert acting_model(SimpleNamespace(provider="moa", model="default", client=client)) == "claude-x"
    client.last_aggregator_slot = None  # nothing answered yet
    assert acting_model(SimpleNamespace(provider="moa", model="default", client=client)) == "default"


def test_an_unlabelled_older_reply_is_not_credited_to_the_matched_replys_model(tmp_path):
    """A hit names its own writer; a neighbour stored before the record existed must still read as the chat's model."""
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        seed_session(db, "mixed", "cli", model="model-b")
        old, _ask, _new = seed_messages(
            db, "mixed", {"role": "assistant", "content": "an older answer"}, {"role": "user", "content": "go on"},
            {"role": "assistant", "content": "the zebra ledger", "display_metadata": {"model": "model-a"}})
    with open_persistence_reader(tmp_path) as persistence:
        hit = json.loads(session_search(query="zebra", detail="full", persistence=persistence))["results"][0]
    assert hit["model"] == "model-a"
    assert {m["id"]: m.get("model") for m in hit["messages"] if m["role"] == "assistant"}[old] == "model-b"


def test_a_branched_chat_keeps_who_wrote_each_reply():
    from gateway.slash_commands_session import _branch_message

    row = {"role": "assistant", "content": "x", "display_metadata": {"model": "model-a", "other": 1}}
    assert _branch_message(row).display_metadata == {"model": "model-a"}
    assert _branch_message({"role": "user", "content": "x"}).display_metadata is None
