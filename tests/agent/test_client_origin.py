"""Tests for per-message client origin normalization, delta markers, and turn state."""

import copy
import pytest

from agent.client_origin import (
    CLIENT_ORIGIN_KEY,
    COMPACTION_LAST_ORIGIN_KEY,
    apply_client_origin_markers,
    format_origin_marker,
    get_current_turn_origin,
    last_known_origin,
    normalize_wire_origin,
    reset_current_turn_origin,
    resolve_current_turn_origin,
    set_current_turn_origin,
)
from agent.conversation_loop import _clone_message_for_send


def _u(text, origin=None, *, display_kind=None, extra_meta=None):
    meta = dict(extra_meta or {})
    if origin is not None:
        meta[CLIENT_ORIGIN_KEY] = origin
    msg = {"role": "user", "content": text}
    if display_kind is not None:
        msg["display_kind"] = display_kind
    if meta:
        msg["display_metadata"] = meta
    return msg


def test_normalize_wire_origin_aliases_and_validation():
    assert normalize_wire_origin(None) is None
    assert normalize_wire_origin({"client_id": "Desktop"}) == {
        "client_id": "desktop",
        "input_kind": "text",
    }
    assert normalize_wire_origin({"client_id": "kyllene", "input_kind": "keyboard"}) == {
        "client_id": "kyllene",
        "input_kind": "text",
    }
    assert normalize_wire_origin({"client_id": "kyllene", "input_kind": "mic"}) == {
        "client_id": "kyllene",
        "input_kind": "voice",
    }
    assert normalize_wire_origin({"client_id": "desktop"}, voice_hint=True) == {
        "client_id": "desktop",
        "input_kind": "voice",
    }
    assert format_origin_marker(("desktop", "voice")) == "[client: desktop | voice]"
    with pytest.raises(ValueError):
        normalize_wire_origin({"client_id": "bad\ninjection"})
    with pytest.raises(ValueError):
        normalize_wire_origin({"client_id": "bad\n"})
    with pytest.raises(ValueError):
        normalize_wire_origin({"client_id": "desktop", "input_kind": "telepathy"})
    with pytest.raises(ValueError):
        normalize_wire_origin({"client_id": "desktop", "extra": "nope"})


def test_delta_only_on_change_and_zero_tokens_same_surface():
    src = [
        _u("first", {"client_id": "desktop", "input_kind": "text"}),
        {"role": "assistant", "content": "a1"},
        _u("second", {"client_id": "desktop", "input_kind": "text"}),
        {"role": "assistant", "content": "a2"},
        _u("from phone", {"client_id": "kyllene", "input_kind": "text"}),
    ]
    before = copy.deepcopy(src)
    wire = [_clone_message_for_send(m) for m in src]

    apply_client_origin_markers(src, wire)

    assert src == before  # never mutate persisted dicts
    assert wire[0]["content"] == "[client: desktop | text]\nfirst"
    assert wire[2]["content"] == "second"  # same surface = zero tokens
    assert wire[4]["content"] == "[client: kyllene | text]\nfrom phone"


def test_untagged_client_counts_as_transition_not_unchanged():
    src = [
        _u("from phone", {"client_id": "kyllene", "input_kind": "text"}),
        {"role": "assistant", "content": "a1"},
        _u("from old untagged client"),
        {"role": "assistant", "content": "a2"},
        _u("back on phone", {"client_id": "kyllene", "input_kind": "text"}),
    ]
    wire = [{"role": m["role"], "content": m["content"]} for m in src]
    apply_client_origin_markers(src, wire)
    assert wire[0]["content"] == "[client: kyllene | text]\nfrom phone"
    assert wire[2]["content"] == "[client: unknown | text]\nfrom old untagged client"
    assert wire[4]["content"] == "[client: kyllene | text]\nback on phone"


def test_voice_input_kind_does_not_stick():
    src = [
        _u("dictated", {"client_id": "kyllene", "input_kind": "voice"}),
        {"role": "assistant", "content": "a1"},
        _u("typed", {"client_id": "kyllene"}),  # missing input_kind -> text
    ]
    wire = [{"role": m["role"], "content": m["content"]} for m in src]
    apply_client_origin_markers(src, wire)
    assert wire[0]["content"] == "[client: kyllene | voice]\ndictated"
    assert wire[2]["content"] == "[client: kyllene | text]\ntyped"


def test_fully_untagged_legacy_conversation_is_noop():
    src = [_u("hi"), {"role": "assistant", "content": "ok"}, _u("bye")]
    wire = [{"role": m["role"], "content": m["content"]} for m in src]
    apply_client_origin_markers(src, wire)
    assert wire[0]["content"] == "hi"
    assert wire[2]["content"] == "bye"
    assert last_known_origin(src) is None


def test_machinery_rows_do_not_trigger_false_unknown_transition():
    src = [
        _u("one", {"client_id": "desktop", "input_kind": "text"}),
        _u("bg job done", display_kind="process_complete"),
        _u("hidden prompt", display_kind="hidden"),
        _u("restated", extra_meta={"compaction_inflight_task_restatement": True}),
        _u("two", {"client_id": "desktop", "input_kind": "text"}),
    ]
    wire = [{"role": m["role"], "content": m["content"]} for m in src]
    apply_client_origin_markers(src, wire)
    assert wire[0]["content"] == "[client: desktop | text]\none"
    assert wire[1]["content"] == "bg job done"
    assert wire[2]["content"] == "hidden prompt"
    assert wire[3]["content"] == "restated"
    assert wire[4]["content"] == "two"
    assert last_known_origin(src[:-1]) == {"client_id": "desktop", "input_kind": "text"}


def test_zero_user_post_compaction_window_carries_origin_and_stays_prefix_stable():
    summary = {
        "role": "user",
        "content": "[CONTEXT COMPACTION]\nSummary...",
        "_compressed_summary": True,
        "display_metadata": {
            COMPACTION_LAST_ORIGIN_KEY: {"client_id": "kyllene", "input_kind": "voice"}
        },
    }
    src_mid_loop = [
        summary,
        {"role": "assistant", "content": "calling tool"},
        {"role": "tool", "content": "ok"},
    ]
    wire_mid_loop = [{"role": m["role"], "content": m["content"]} for m in src_mid_loop]
    apply_client_origin_markers(src_mid_loop, wire_mid_loop)
    assert wire_mid_loop[0]["content"].startswith("[client: kyllene | voice]\n")
    assert resolve_current_turn_origin(src_mid_loop) == {
        "client_id": "kyllene",
        "input_kind": "voice",
    }

    # Next turn arrives from same surface: summary prefix MUST stay byte-identical (prompt cache hit)
    src_next = [
        *src_mid_loop,
        {"role": "assistant", "content": "done"},
        _u("next", {"client_id": "kyllene", "input_kind": "voice"}),
    ]
    wire_next = [{"role": m["role"], "content": m["content"]} for m in src_next]
    apply_client_origin_markers(src_next, wire_next)
    assert wire_next[0]["content"] == wire_mid_loop[0]["content"]
    assert wire_next[-1]["content"] == "next"


def test_multimodal_list_content_prepends_marker_without_mutating_source():
    parts = [
        {"type": "text", "text": "look at this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
    ]
    src = [_u(parts, {"client_id": "desktop", "input_kind": "text"})]
    before = copy.deepcopy(src)
    wire = [{"role": "user", "content": copy.deepcopy(parts)}]
    apply_client_origin_markers(src, wire)
    assert src == before
    assert wire[0]["content"][0]["text"] == "[client: desktop | text]\nlook at this"


def test_current_turn_origin_contextvar_roundtrip():
    assert get_current_turn_origin() is None
    tok = set_current_turn_origin({"client_id": "desktop", "input_kind": "voice"})
    try:
        assert get_current_turn_origin() == {"client_id": "desktop", "input_kind": "voice"}
    finally:
        reset_current_turn_origin(tok)
    assert get_current_turn_origin() is None


def test_compressor_stamps_compaction_last_origin_on_summary_and_zero_user_tail():
    from agent.context_compressor import ContextCompressor, _HandoffScan

    compressor = ContextCompressor.__new__(ContextCompressor)
    compressor._summary_has_user_turn = True
    compressor.quiet_mode = True
    compressor._protect_head = 0
    compressor._protect_tail_min = 1

    messages = [
        _u("u1", {"client_id": "desktop", "input_kind": "text"}),
        {"role": "assistant", "content": "a1"},
        _u("u2", {"client_id": "kyllene", "input_kind": "voice"}),
        {
            "role": "assistant",
            "content": "calling",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "res"},
    ]
    scan = _HandoffScan(
        tail_start=3,
        summary_indices=set(),
        turns_to_summarize=messages[:3],
        previous_summary_before=None,
        has_user_turn_before=None,
    )
    compressed = compressor._assemble_compressed(messages, 0, 3, scan, "Summary text")
    summary_msg = next(m for m in compressed if m.get("_compressed_summary"))
    assert (summary_msg.get("display_metadata") or {}).get(COMPACTION_LAST_ORIGIN_KEY) == {
        "client_id": "kyllene",
        "input_kind": "voice",
    }


def test_compressor_carries_origin_when_summary_merged_into_tail_row():
    from agent.context_compressor import ContextCompressor, _HandoffScan
    from session_rules.turns import split_user_originated_turn

    compressor = ContextCompressor.__new__(ContextCompressor)
    compressor._summary_has_user_turn = True
    compressor.quiet_mode = True
    compressor._protect_head = 0
    compressor._protect_tail_min = 1

    # compress_start=0 forces summary_role="user"; tail starts with "user" -> merge_into_tail=True.
    messages = [
        _u("mid", {"client_id": "kyllene", "input_kind": "voice"}),
        {"role": "assistant", "content": "a2"},
        _u("tail-user", {"client_id": "desktop", "input_kind": "text"}),
        {"role": "assistant", "content": "a3"},
    ]
    scan = _HandoffScan(
        tail_start=2,
        summary_indices=set(),
        turns_to_summarize=messages[:2],
        previous_summary_before=None,
        has_user_turn_before=None,
    )
    compressed = compressor._assemble_compressed(messages, 0, 2, scan, "Summary text")
    carrier = next(m for m in compressed if m.get("_compressed_summary"))
    assert (carrier.get("display_metadata") or {}).get(COMPACTION_LAST_ORIGIN_KEY) == {
        "client_id": "kyllene",
        "input_kind": "voice",
    }
    assert (carrier.get("display_metadata") or {}).get(CLIENT_ORIGIN_KEY) == {
        "client_id": "desktop",
        "input_kind": "text",
    }
    _, live_view = split_user_originated_turn(carrier)
    assert live_view is not None
    assert live_view["display_metadata"][CLIENT_ORIGIN_KEY] == {
        "client_id": "desktop",
        "input_kind": "text",
    }


def test_build_api_messages_injects_delta_markers_without_mutating_stored_content():
    from types import SimpleNamespace
    from agent.turn_context import build_api_messages

    agent = SimpleNamespace(
        _current_turn_timestamp=1700000000.0,
        ephemeral_system_prompt="",
        model="gpt-5",
        provider="openai",
        base_url=None,
        _copy_reasoning_content_for_api=lambda src, dst: None,
        _should_sanitize_tool_calls=lambda: False,
        _sanitize_tool_calls_for_strict_api=lambda *a, **kw: None,
    )
    messages = [
        _u("from mac", {"client_id": "desktop", "input_kind": "text"}),
        {"role": "assistant", "content": "ok"},
        _u("still mac", {"client_id": "desktop", "input_kind": "text"}),
        {"role": "assistant", "content": "ok2"},
        _u("now phone", {"client_id": "kyllene", "input_kind": "voice"}),
    ]
    before = copy.deepcopy(messages)

    api_messages, _ = build_api_messages(
        agent,
        messages,
        current_turn_user_idx=4,
        ext_prefetch_cache="",
        plugin_user_context="",
        moa_config=None,
        active_system_prompt="SYS",
    )

    assert messages == before  # stored history untouched
    assert api_messages[0] == {"role": "system", "content": "SYS"}
    assert api_messages[1]["content"] == "[client: desktop | text]\nfrom mac"
    assert api_messages[3]["content"] == "still mac"
    assert api_messages[5]["content"] == "[client: kyllene | voice]\nnow phone"
    assert all("display_metadata" not in m for m in api_messages)


def test_build_api_messages_with_api_content_sidecar_keeps_sidecar_unmodified():
    from types import SimpleNamespace
    from agent.turn_context import build_api_messages

    agent = SimpleNamespace(
        _current_turn_timestamp=1700000000.0,
        ephemeral_system_prompt="",
        model="gpt-5",
        provider="openai",
        base_url=None,
        _copy_reasoning_content_for_api=lambda src, dst: None,
        _should_sanitize_tool_calls=lambda: False,
        _sanitize_tool_calls_for_strict_api=lambda *a, **kw: None,
    )
    messages = [
        {
            **_u("hello", {"client_id": "desktop", "input_kind": "text"}),
            "api_content": "hello\n\n[Memory context: remembered]",
        }
    ]
    before = copy.deepcopy(messages)

    api_messages, _ = build_api_messages(
        agent,
        messages,
        current_turn_user_idx=0,
        ext_prefetch_cache="",
        plugin_user_context="",
        moa_config=None,
        active_system_prompt="",
    )

    assert messages == before
    assert messages[0]["api_content"] == "hello\n\n[Memory context: remembered]"
    assert api_messages[0]["content"] == "[client: desktop | text]\nhello\n\n[Memory context: remembered]"


def test_reset_and_bind_current_turn_origin_does_not_collide_with_turn_origin():
    from types import SimpleNamespace
    from agent.turn_context import _bind_current_turn_origin, _reset_per_turn_agent_state

    agent = SimpleNamespace(
        _turn_origin="fork:review",
        _tool_guardrails=SimpleNamespace(reset_for_turn=lambda: None),
        _memory_store=None,
        api_mode="anthropic_messages",
        _compression_warning=None,
        _pending_startup_notices=None,
        _pending_startup_prints=None,
        max_iterations=10,
        run_budget_seconds=None,
        platform="local",
    )
    _reset_per_turn_agent_state(agent)
    assert agent._turn_origin == "fork:review"
    assert agent._current_turn_origin is None

    msgs = [_u("hi", {"client_id": "kyllene", "input_kind": "voice"})]
    _bind_current_turn_origin(agent, msgs, 0)
    try:
        assert agent._turn_origin == "fork:review"
        assert agent._current_turn_origin == {"client_id": "kyllene", "input_kind": "voice"}
        assert get_current_turn_origin() == {"client_id": "kyllene", "input_kind": "voice"}
    finally:
        if getattr(agent, "_current_turn_origin_token", None) is not None:
            reset_current_turn_origin(agent._current_turn_origin_token)




def test_device_label_is_optional_normalized_and_part_of_the_delta():
    """Two installs of one app (phone vs tablet) are different surfaces: the label rides the tuple,
    so switching device re-announces even when client_id and input_kind are identical."""
    assert normalize_wire_origin({"client_id": "kyllene"}) == {"client_id": "kyllene", "input_kind": "text"}
    assert normalize_wire_origin({"client_id": "kyllene", "device_label": "  Pixel   8 "}) == {
        "client_id": "kyllene",
        "input_kind": "text",
        "device_label": "pixel 8",
    }
    assert "device_label" not in normalize_wire_origin({"client_id": "kyllene", "device_label": "   "})

    # Newlines are refused outright (marker injection); other whitespace collapses into one space.
    assert normalize_wire_origin({"client_id": "kyllene", "device_label": "tab\tlet"})["device_label"] == "tab let"
    for bad in ("tab\nlet", "x" * 40, "-leading"):
        with pytest.raises(ValueError):
            normalize_wire_origin({"client_id": "kyllene", "device_label": bad})


def test_marker_names_the_device_and_only_fires_when_it_changes():
    phone = {"client_id": "kyllene", "device_label": "phone"}
    tablet = {"client_id": "kyllene", "device_label": "tablet"}
    src = [
        _u("from the tablet", tablet),
        _u("still the tablet", tablet),
        _u("now the phone", phone),
        _u("phone again", phone),
    ]
    wire = [{"role": "user", "content": m["content"]} for m in src]
    apply_client_origin_markers(src, wire)
    assert wire[0]["content"] == "[client: kyllene \u00b7 tablet | text]\nfrom the tablet"
    assert wire[1]["content"] == "still the tablet"
    assert wire[2]["content"] == "[client: kyllene \u00b7 phone | text]\nnow the phone"
    assert wire[3]["content"] == "phone again"

    assert format_origin_marker(("kyllene", "voice", "phone")) == "[client: kyllene \u00b7 phone | voice]"
    assert format_origin_marker(("desktop", "text", "")) == "[client: desktop | text]"
