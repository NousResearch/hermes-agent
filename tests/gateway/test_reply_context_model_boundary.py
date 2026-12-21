"""The quote is framed onto the model input only (HADESK-838).

``with_reply_context`` used to run before ``api_text`` and native multimodal construction,
which clobbered the quote on CLI turns and persisted the note as user text on image turns.
"""
import contextlib
from types import SimpleNamespace

from gateway.run_turn_runner import TurnRunner

REPLY = {"author": "assistant", "excerpt": "the earlier answer", "message_id": "a1"}
NOTE = ("[Reply context] The user is replying to your earlier reply. Quoted excerpt:\n"
        "> the earlier answer\n[End reply context]")


def _ctx(*, message: str, reply_to=None):
    return SimpleNamespace(
        session_key="s", session_id="s",
        source=SimpleNamespace(chat_id="c", user_id="u", user_name="U", is_bot=False),
        _loop_for_step=None, _status_chat_id=None, _status_thread_metadata={},
        _status_adapter_pinned=None, _status_adapter_resolver=None,
        title_user_message=None, persist_user_display_kind=None,
        persist_user_display_metadata={"reply_to": reply_to} if reply_to else None,
        moa_config=None, inbound_message_id=None, mute_notification_reply=False,
        reply_expected=None, message=message,
    )


def _runner(monkeypatch, ctx, run_message):
    monkeypatch.setattr("approval.gate.register_gateway_notify", lambda *args: None)
    monkeypatch.setattr("approval.gate.unregister_gateway_notify", lambda *args: None)
    monkeypatch.setattr("approval.clarify_gateway.clear_session", lambda *args: None)
    monkeypatch.setattr("gateway.session_onboarding.arm_onboarding_turn", lambda *args, **kwargs: None)
    monkeypatch.setattr("agent.notification_presentation.notification_turn",
                        lambda *args, **kwargs: contextlib.nullcontext())
    runner = object.__new__(TurnRunner)
    runner._ctx = ctx
    runner._runner = SimpleNamespace()
    runner._approval_owner = None
    runner._native_image_run_message = lambda: run_message
    return runner


def _run(runner, agent, persist_override=None):
    return TurnRunner._run_conversation_with_approval(
        runner, agent, [], None, persist_override, None)


class _Agent:
    session_prompt_tokens = 0
    session_completion_tokens = 0

    def __init__(self):
        self.seen = {}

    def run_conversation(self, message, **kwargs):
        self.seen["message"] = message
        self.seen["kwargs"] = kwargs
        return {}


def test_native_image_turn_keeps_the_note_off_the_persisted_parts(monkeypatch):
    parts = [{"type": "text", "text": "what is this?"},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
    runner = _runner(monkeypatch, _ctx(message="what is this?", reply_to=REPLY), parts)
    agent = _Agent()

    assert _run(runner, agent) == {}
    assert agent.seen["message"] == [{"type": "text", "text": NOTE}, *parts]
    # The clean parts list is what the row keeps; the model_message is a distinct wrapped copy.
    assert agent.seen["kwargs"]["persist_user_message"] == parts
    assert agent.seen["kwargs"]["persist_user_message"] is not agent.seen["message"]


def test_native_image_reply_with_a_text_override_persists_a_list_twin(monkeypatch):
    """A str override cannot replace list content; the persisted twin must be the clean parts list."""
    from types import SimpleNamespace

    from agent.session_persistence import durable_user_row_content

    parts = [{"type": "text", "text": "what is this?"},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
    runner = _runner(monkeypatch, _ctx(message="what is this?", reply_to=REPLY), parts)
    agent = _Agent()

    _run(runner, agent, persist_override="what is this?")

    wrapped = agent.seen["message"]
    persisted = agent.seen["kwargs"]["persist_user_message"]
    assert wrapped == [{"type": "text", "text": NOTE}, *parts]
    assert persisted == parts
    assert persisted is not parts
    # The production durable-row resolution accepts the list twin; a str twin would not replace
    # list content and the framed note would land in SQLite.
    stored, _ = durable_user_row_content(
        SimpleNamespace(_persist_user_message_override=persisted), {"role": "user"}, wrapped, None)
    assert stored == parts
    assert NOTE not in str(stored)



def test_api_text_turn_frames_the_quote_after_the_override(monkeypatch):
    runner = _runner(monkeypatch, _ctx(message="api-facing text", reply_to=REPLY), "api-facing text")
    agent = _Agent()

    _run(runner, agent, persist_override="clean text")

    assert agent.seen["message"] == f"{NOTE}\n\napi-facing text"
    assert agent.seen["kwargs"]["persist_user_message"] == "clean text"


def test_queued_follow_up_uses_the_same_boundary(monkeypatch):
    """A drained queued prompt reaches the runner with the admission's display metadata."""
    runner = _runner(monkeypatch, _ctx(message="queued text", reply_to=REPLY), "queued text")
    agent = _Agent()

    _run(runner, agent, persist_override="queued text")

    assert agent.seen["message"] == f"{NOTE}\n\nqueued text"
    assert agent.seen["kwargs"]["persist_user_message"] == "queued text"


def test_no_quote_leaves_the_persist_default_alone(monkeypatch):
    runner = _runner(monkeypatch, _ctx(message="plain"), "plain")
    agent = _Agent()

    _run(runner, agent)

    assert agent.seen["message"] == "plain"
    assert "persist_user_message" not in agent.seen["kwargs"]
