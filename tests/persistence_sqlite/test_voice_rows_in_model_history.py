"""Saved spoken rows remain available to both model and display histories."""

from copy import deepcopy
from itertools import pairwise, product
from types import SimpleNamespace

import pytest

from agent.agent_runtime_helpers import repair_message_sequence_with_cursor
from agent.replay_cleanup import canonicalize_replay_history
from agent.session_persistence import SessionPersistenceMixin
from agent.turn_context import build_api_messages
from persistence.conversation.live_voice import VoiceFragment, VoiceTurn
from persistence.conversation.messages import ConversationRequest
from persistence.sqlite.conversation._store.messages import (
    append_message,
    get_messages_as_conversation,
    get_resume_conversations,
)
from persistence.sqlite.conversation._store.sessions import create_session
from session_rules.turns import repair_message_sequence


def test_spoken_readback_reaches_model_and_display_history(backend, scope_a):
    holder = backend.open(scope_a).holder()
    create_session(holder, "voice", "system prompt")
    append_message(holder, "voice", "user", "Explain El Niño.")
    append_message(holder, "voice", "assistant", "El Niño warms the Pacific.")
    append_message(holder, "voice", "assistant", "Checking. The Pacific gets warmer.",
                   display_metadata={"voice_live": {}})

    expected = ["Explain El Niño.", "El Niño warms the Pacific.",
                "Checking. The Pacific gets warmer."]
    assert [m["content"] for m in get_messages_as_conversation(holder, "voice")] == expected
    replay, display = get_resume_conversations(holder, "voice")
    model = _wire(replay)
    assert [m["content"] for m in model] == [expected[0], "\n".join(expected[1:])]
    assert [m["content"] for m in replay] == expected
    assert [m["content"] for m in display] == expected


def test_next_turn_flush_preserves_the_hermes_answer_and_voice_row(backend, scope_a):
    store = backend.open(scope_a)
    holder = store.holder()
    session = "voice"
    create_session(holder, session, "desktop")
    append_message(holder, session, "user", "Explain El Niño.")
    append_message(holder, session, "assistant", "El Niño warms the Pacific.")
    call = store.messages.start_voice_capture(session, "call")
    voice = VoiceFragment("readback", "assistant", "Checking. The Pacific gets warmer.", 0, 1000)
    assert store.messages.ingest_voice_fragment(call, voice)
    assert store.messages.publish_voice_turns(call, (VoiceTurn((voice.event_id,)),)) == 1

    before = get_messages_as_conversation(holder, session, include_row_ids=True)
    assert "voice_live" in before[2]["display_metadata"]

    # Gateway live replay requests alternation repair without physical row IDs.
    history = store.messages.read_conversation(session, ConversationRequest(repair_alternation=True))
    messages = [row.as_openai_message() for row in history]
    messages.append({"role": "user", "content": "What about La Niña?"})
    agent = SessionPersistenceMixin()
    agent.persistence = agent._session_db = store
    agent._session_db_created = True
    agent.session_id = session
    repair_message_sequence_with_cursor(agent, messages)
    # Incremental tool progress flushes the live list without a history identity boundary.
    assert agent._flush_messages_to_session_db(messages) is True

    durable = get_messages_as_conversation(holder, session, include_row_ids=True)
    assert durable[-1]["content"] == "What about La Niña?"
    assert durable[:-1] == before


def _call_and_result(result="42", *, name="calculator"):
    call = {"id": "x", "type": "function", "function": {"name": name, "arguments": "{}"}}
    return (
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": result, "tool_call_id": "x"},
    )


def _voice(role="assistant", content="Spoken transcript."):
    return {"role": role, "content": content, "display_metadata": {"voice_live": {}}}


def _wire(messages, *, current=None):
    agent = SimpleNamespace(
        _current_turn_timestamp=0.0, ephemeral_system_prompt=None,
        _copy_reasoning_content_for_api=lambda _source, _target: None,
        _should_sanitize_tool_calls=lambda: False,
    )
    model, _ = build_api_messages(
        agent, messages, current_turn_user_idx=current, ext_prefetch_cache="",
        plugin_user_context="", active_system_prompt="",
    )
    return model


@pytest.mark.parametrize(
    "history,spoken_request",
    [
        pytest.param(
            [
                {"role": "assistant", "content": "Earlier answer.", "finish_reason": "stop"},
                _voice("assistant", "It's about 43 degrees..."),
                {"role": "user", "content": "What model is this."},
                {"role": "assistant", "content": "This is Claude Opus 5.5..."},
            ],
            " Was the temperature in Charlotte, North Carolina",
            id="chat-test-008-213050",
        ),
        pytest.param(
            [_voice("user", "Okay, testing"), _voice("assistant", "Go ahead, I'm listening.")],
            "what's the current temperature",
            id="chat-test-008-212949",
        ),
    ],
)
def test_current_spoken_request_stays_a_user_message(history, spoken_request):
    messages = [*deepcopy(history), _voice("user", spoken_request)]
    # The turn loop repairs the durable working list before building the request.
    repair_message_sequence(None, messages)
    current = max(i for i, row in enumerate(messages) if row["role"] == "user")
    wire = _wire(messages, current=current)
    assert wire[-1]["role"] == "user"
    assert wire[-1]["content"] == spoken_request


def test_mixed_history_ending_in_user_projects_to_user_without_adjacent_assistants():
    call, result = _call_and_result()
    replies = {
        "voice": [_voice()],
        "plain": [{"role": "assistant", "content": "Plain answer."}],
        "tool": [call, _voice(), result],
        "interim": [{"role": "assistant", "content": "Interim text.", "finish_reason": "incomplete"}],
    }
    def user(spoken, content):
        return _voice("user", content) if spoken else {"role": "user", "content": content}

    for first_spoken, last_spoken, reply, readback in product((False, True), (False, True), replies, (False, True)):
        messages = [user(first_spoken, "Initial request."), *deepcopy(replies[reply])]
        if readback:
            messages.append(_voice())
        messages.append(user(last_spoken, "Follow-up request."))
        repair_message_sequence(None, messages)
        wire = _wire(messages, current=len(messages) - 1)
        roles = [row["role"] for row in wire]
        case = (first_spoken, last_spoken, reply, readback, roles)
        assert roles[-1] == "user", case
        assert ("assistant", "assistant") not in pairwise(roles), case


def test_durable_repair_merges_consecutive_spoken_users_like_a4():
    messages = [
        {**_voice("user", "Initial request."), "_row_id": 10, "api_content": "Old wire content."},
        {**_voice("user", "Follow-up request."), "_row_id": 11},
    ]
    assert repair_message_sequence(None, messages) == 1
    (merged,) = messages
    assert merged["role"] == "user"
    assert merged["content"] == "Initial request.\n\nFollow-up request."
    assert merged["_row_id"] == 10
    assert merged["_absorbed_row_ids"] == [11]
    assert "api_content" not in merged


@pytest.mark.parametrize("finish_reason", [None, "incomplete"])
def test_spoken_assistant_is_transparent_to_tool_pair_repair(finish_reason):
    call, result = _call_and_result()
    interim = {**call, "finish_reason": finish_reason} if finish_reason else call
    messages = [interim, _voice(), result]
    before = deepcopy(messages)
    assert repair_message_sequence(None, messages) == 0
    assert messages == before
    wire = _wire(messages)
    assert wire[:2] == [call, result]
    assert "Spoken transcript." in wire[2]["content"]

    answer = {"role": "assistant", "content": "The answer is 42."}
    next_user = {"role": "user", "content": "Thanks."}
    wire = _wire([*messages, answer, next_user], current=4)
    assert [row["role"] for row in wire] == ["assistant", "tool", "assistant", "user"]
    assert wire[2]["content"].endswith("Spoken transcript.\nThe answer is 42.")
    assert messages == before
    assert answer["content"] == "The answer is 42."


def test_voice_row_is_transparent_to_replay_cleanup():
    call, result = _call_and_result("[Command interrupted]", name="terminal")
    messages = [call, _voice(), result]
    before = deepcopy(messages)
    expected = canonicalize_replay_history([call, result])
    assert expected[-1]["content"] != result["content"]
    cleaned = canonicalize_replay_history(messages)
    assert [msg for msg in cleaned if "display_metadata" not in msg] == expected
    assert _voice() in cleaned
    assert messages == before


@pytest.mark.parametrize("content,extra,expected", [
    ("Interim text.", {"finish_reason": "incomplete"}, "Interim text.\nSpoken transcript."),
    ([{"type": "text", "text": "Answer."}], {}, [
        {"type": "text", "text": "Answer."}, {"type": "text", "text": "Spoken transcript."},
    ]),
])
def test_voice_text_folds_into_one_model_position_without_mutating_input(content, extra, expected):
    messages = [{"role": "user", "content": "Question."},
                {"role": "assistant", "content": content, **extra}, _voice()]
    before = deepcopy(messages)
    wire = _wire(messages)
    assert [msg["role"] for msg in wire] == ["user", "assistant"]
    assert wire[-1]["content"] == expected
    assert messages == before


def test_non_voice_repair_is_identical_with_voice_interleaved():
    original = [{"role": "user", "content": "Question."},
                {"role": "assistant", "content": "First.", "_row_id": 10},
                {"role": "assistant", "content": "Second.", "_row_id": 12}]
    with_voice = deepcopy(original)
    voice = _voice()
    with_voice.insert(2, voice)
    assert repair_message_sequence(None, original) == 1
    assert repair_message_sequence(None, with_voice) == 1
    assert [msg for msg in with_voice if msg is not voice] == original
    assert voice == _voice()
    assert _wire(original) == [{"role": "user", "content": "Question."},
                               {"role": "assistant", "content": "First.\nSecond.", "_absorbed_row_ids": [12]}]


@pytest.mark.parametrize("role", ["assistant", "user"])
def test_legacy_tool_uid_tracking_stops_at_spoken_user_turns(backend, scope_a, role):
    holder = backend.open(scope_a).holder()
    create_session(holder, "voice", "desktop")
    call, result = _call_and_result()
    append_message(holder, "voice", "assistant", "", tool_calls=call["tool_calls"])
    append_message(holder, "voice", role, "Spoken transcript.", display_metadata={"voice_live": {}})
    append_message(holder, "voice", "tool", result["content"], tool_call_id="x")
    raw = get_messages_as_conversation(holder, "voice")
    assert [msg["role"] for msg in raw] == ["assistant", role, "tool"]
    if role == "assistant":
        assert raw[0]["_tool_call_uids"]["x"] == raw[2]["_tool_call_uid"]
    else:
        assert "_tool_call_uid" not in raw[2]
        # Durable repair cannot leave the result paired across a user request either.
        model, _ = get_resume_conversations(holder, "voice")
        assert [msg["role"] for msg in model] == ["user"]
        assert _wire(model, current=0)[-1]["content"] == "Spoken transcript."
