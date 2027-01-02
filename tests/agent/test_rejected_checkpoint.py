"""Provider rejection through the real Responses client and a reopened transcript."""
from contextlib import closing
from copy import deepcopy
import json

import httpx
import pytest

from agent.compaction.persistence.store import held_message
from persistence.conversation.messages import ConversationRequest, NewMessage, PrunedRowChange
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.agent.test_astra_oauth_native_compaction import _checkpoint_history, _CODEX
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.mark.parametrize("case", [
    "resume", "resume_cli", "resume_prefix", "resume_early", "resume_display", "resume_copy", "resume_foreign", "resume_reader",
    "early", "preflight", "detached", "explicit", "contradict",
    "rejected", "replacement", "aba", "parameter", "ambiguous", "route", "absent", "nested", "conflicting", "timeout",
])
def test_checkpoint_after_reopen(tmp_path, monkeypatch, case):
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("compression:\n  codex_responses_native: true\n")
    scope = profile_scope(home=tmp_path)
    model = "gpt-6.3-astra"
    sent = []

    def make(store):
        return AIAgent(model=model, provider="openai-codex", api_mode="codex_responses", base_url=_CODEX,
                       api_key="test-key", quiet_mode=True, skip_context_files=True, skip_memory=True,
                       enabled_toolsets=[], session_id="S", persistence=store)

    def resume(store):
        if case == "resume_cli":
            from hermes_cli.gateway_session_store import SurfaceLabelReader

            return SurfaceLabelReader(store).get_resume_conversations("S")[0]
        read = store.messages.read_resume_with_prefix if case == "resume_prefix" else store.messages.read_resume_conversations
        result = read("S")
        rows = result.display if case == "resume_display" else result.model
        return [row.as_openai_message() for row in rows]

    def replace(other, value):
        before = conversation(other, "S", ConversationRequest(include_row_ids=True))[3]
        after = deepcopy(before)
        after["codex_reasoning_items"][0]["encrypted_content"] = value
        change = PrunedRowChange(held_message(before), NewMessage.from_live(after), NewMessage.from_live(before))
        assert other.messages.rewrite_pruned_rows("S", [change]).rewritten == 1

    def send(self, request, **kwargs):
        body = json.loads(request.content)
        sent.append(body["input"])
        if len(sent) == 1:
            if case == "timeout":
                raise httpx.ReadTimeout("invalid_encrypted_content", request=request)
            if case in ("replacement", "aba"):
                with closing(open_persistence(scope)) as other:
                    replace(other, "new")
                    if case == "aba":
                        replace(other, "sealed")
            if case == "route":
                agent._route_visit = getattr(agent, "_route_visit", 0) + 1
            error = dict(code="invalid_encrypted_content", type="invalid_request_error",
                         message="The encrypted content could not be verified.")
            if case == "explicit":
                error.update(message="Invalid encrypted content in input[1].encrypted_content")
            if case == "contradict":
                error.update(type="server_error", message="Internal server error")
            if case == "parameter":
                error.update(code="invalid_request_error", message="Unknown parameter: 'context_management'")
            if case == "conflicting":
                error["param"] = "context_management"
            if case in ("absent", "nested"):
                # The rejecting HTTP exchange differs from the planned request.
                if case == "absent":
                    body["input"] = body["input"][1:]
                else:
                    body["input"] = [*body["input"], {"type": "message", "content": [{"encrypted_content": "X"}]}]
                request = httpx.Request("POST", request.url, json=body)
            return httpx.Response(400, request=request, json={"error": error})
        item = dict(type="message", role="assistant", id="msg_Q", status="completed",
                    content=[dict(type="output_text", text="DONE", annotations=[])])
        response = dict(id="resp_Q", object="response", created_at=1, status="completed", model=model, output=[item])
        frames = [dict(type="response.output_text.delta", item_id="msg_Q", delta="DONE", output_index=0, content_index=0),
                  dict(type="response.output_item.done", output_index=0, item=item),
                  dict(type="response.completed", response=response)]
        return httpx.Response(200, request=request, headers={"Content-Type": "text/event-stream"}, content="".join(
            "data: " + json.dumps(dict(frame, sequence_number=i)) + "\n\n" for i, frame in enumerate(frames)))

    monkeypatch.setattr(httpx.Client, "send", send)
    history = _checkpoint_history(model)
    if case == "ambiguous":
        history[-1]["codex_reasoning_items"].append(dict(type="reasoning", encrypted_content="other", summary=[],
                                                       _issuer_kind="codex_backend", _issuer_model=model))
    with closing(open_persistence(scope)) as db:
        seed_session(db, "S", "cli")
        seed_messages(db, "S", *history)
        seed_session(db, "other", "cli")
        seed_messages(db, "other", *_checkpoint_history(model))
        other_history = conversation(db, "other")
        with closing(make(db)) as agent:
            loaded = resume(db) if case.startswith("resume") else conversation(db, "S")
            if case == "resume_copy":
                loaded = deepcopy(loaded)
            if case == "resume_foreign":
                with closing(open_persistence(scope)) as other:
                    loaded = resume(other)
            if case == "resume_reader":
                with open_persistence_reader(tmp_path) as reader:
                    loaded = resume(reader)
                    row = loaded[-1]
                    assert not reader.messages.checkpoint_read_matches(
                        "S", row["message_uid"], reader.messages.conversation_revision("S").transcript_revision,
                        row["codex_reasoning_items"],
                    )
            if case == "detached":
                loaded = json.loads(json.dumps(loaded))
            if case in ("early", "resume_early"):
                with closing(open_persistence(scope)) as other:
                    replace(other, "new")
                    replace(other, "sealed")
                assert loaded == (resume(db) if case == "resume_early" else conversation(db, "S"))
            if case == "preflight":
                from agent import checkpoint_rejection

                capture = checkpoint_rejection.capture_replay

                def rewrite_before_pin(*args):
                    if not sent:
                        with closing(open_persistence(scope)) as other:
                            replace(other, "new")
                            replace(other, "sealed")
                    return capture(*args)

                monkeypatch.setattr(checkpoint_rejection, "capture_replay", rewrite_before_pin)
            assert agent.run_conversation("first", conversation_history=loaded)["final_response"] == "DONE"
        assert len(sent) == 2 and sent[0][0] == {"type": "compaction", "encrypted_content": "sealed"}
        if case == "ambiguous":
            assert any(i.get("encrypted_content") == "other" for i in sent[0])
        if case != "timeout":
            assert "sealed" not in str(sent[1]) and "old reply" in str(sent[1])
    with closing(open_persistence(scope)) as db, closing(make(db)) as agent:
        assert conversation(db, "other") == other_history
        restored = resume(db) if case.startswith("resume") else conversation(db, "S")
        assert [m["content"] for m in restored[:4]] == [m["content"] for m in history]
        assert agent.run_conversation("next", conversation_history=restored)["final_response"] == "DONE"
    assert len(sent) == 3
    if case in ("rejected", "resume", "resume_cli", "resume_prefix"):
        assert "sealed" not in str(sent[2]) and "old reply" in str(sent[2])
    else:
        assert sent[2][0]["encrypted_content"] == ("new" if case == "replacement" else "sealed")
