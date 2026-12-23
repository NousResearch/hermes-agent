"""Tests for per-message client origin normalization, delta markers, and turn state."""

import copy
import pytest

from agent.client_origin import (
    CLIENT_ORIGIN_KEY,
    COMPACTION_LAST_ORIGIN_KEY,
    apply_client_origin_markers,
    format_origin_marker,
    last_known_origin,
    normalize_wire_origin,
    resolve_current_turn_origin,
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


def test_generated_contract_carries_client_origin_wire_spec():
    """The TypeScript client shares these rules with Python instead of duplicating them."""
    import importlib.util
    from pathlib import Path
    from agent.client_origin import (
        CLIENT_ID_PATTERN,
        CLIENT_ORIGIN_WIRE_KEYS,
        DEVICE_LABEL_PATTERN,
        INPUT_KIND_ALIASES,
    )

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "gen_gateway_contracts", root / "scripts" / "gen_gateway_contracts.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    text = gen.render_all()[gen.TS_OUT]
    assert "export const CLIENT_ORIGIN_WIRE_SPEC = {" in text
    assert CLIENT_ID_PATTERN in text
    assert DEVICE_LABEL_PATTERN in text
    for key in CLIENT_ORIGIN_WIRE_KEYS:
        assert f"'{key}'" in text
    for raw, normalized in INPUT_KIND_ALIASES.items():
        assert f"'{raw}': '{normalized}'" in text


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


def test_originless_micro_compaction_summary_does_not_reset_marker_chain():
    """Micro-compaction inserts an origin-less assistant summary row; it must neither emit
    a marker nor reset the chain, so the next same-origin human message stays marker-free."""
    desktop = {"client_id": "desktop", "input_kind": "text"}
    src = [
        _u("first", desktop),
        {
            "role": "assistant",
            "content": "[CONTEXT COMPACTION]\nSummary...",
            "_compressed_summary": True,
            "_micro_compact_marker": True,
        },
        _u("second", desktop),
    ]
    wire = [{"role": m["role"], "content": m["content"]} for m in src]
    apply_client_origin_markers(src, wire)
    assert wire[0]["content"] == "[client: desktop | text]\nfirst"
    assert wire[1]["content"] == "[CONTEXT COMPACTION]\nSummary..."
    assert wire[2]["content"] == "second"


def test_untagged_row_emits_no_unknown_marker_and_breaks_the_chain():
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
    assert wire[2]["content"] == "from old untagged client"
    assert wire[4]["content"] == "[client: kyllene | text]\nback on phone"
    assert "[client: unknown" not in "".join(w["content"] for w in wire)


def test_untagged_texts_and_same_surface_stay_marker_free():
    desktop = {"client_id": "desktop", "input_kind": "text"}
    src = [
        _u("first", desktop),
        _u("untagged interjection"),
        _u("second", desktop),
    ]
    wire = [{"role": m["role"], "content": m["content"]} for m in src]
    apply_client_origin_markers(src, wire)
    assert wire[0]["content"] == "[client: desktop | text]\nfirst"
    assert wire[1]["content"] == "untagged interjection"
    assert wire[2]["content"] == "[client: desktop | text]\nsecond"


def test_appending_the_first_tagged_row_leaves_earlier_wire_bytes_unchanged():
    src = [_u("one"), {"role": "assistant", "content": "a1"}, _u("two")]
    old_wire = [{"role": m["role"], "content": m["content"]} for m in src]
    apply_client_origin_markers(src, old_wire)

    extended = [*src, {"role": "assistant", "content": "a2"}, _u("three", {"client_id": "kyllene"})]
    new_wire = [{"role": m["role"], "content": m["content"]} for m in extended]
    apply_client_origin_markers(extended, new_wire)

    for i in range(len(old_wire)):
        assert new_wire[i]["content"] == old_wire[i]["content"]
    assert "[client:" not in "".join(w["content"] for w in new_wire[:-1])
    assert new_wire[-1]["content"] == "[client: kyllene | text]\nthree"


def test_last_known_origin_skips_untagged_rows_and_fabricates_nothing():
    assert last_known_origin([
        _u("desktop turn", {"client_id": "desktop", "input_kind": "text"}),
        _u("untagged"),
    ]) == {"client_id": "desktop", "input_kind": "text"}
    assert last_known_origin([_u("a"), _u("b")]) is None
    assert last_known_origin([]) is None


def test_resolve_current_turn_origin_is_none_for_an_untagged_current_turn():
    src = [
        _u("from phone", {"client_id": "kyllene", "input_kind": "text"}),
        {"role": "assistant", "content": "a1"},
        _u("untagged now"),
    ]
    assert resolve_current_turn_origin(src, 2) is None
    assert resolve_current_turn_origin(src, None) == {"client_id": "kyllene", "input_kind": "text"}
    assert resolve_current_turn_origin([], None) is None


def test_resolve_current_turn_origin_is_row_local_for_hidden_and_untagged_rows():
    desktop = {"client_id": "desktop", "input_kind": "text"}
    kyllene = {"client_id": "kyllene", "input_kind": "voice"}
    # A hidden machinery row that declares its own origin reports that origin, not the previous human's.
    src = [
        _u("from phone", kyllene),
        {"role": "assistant", "content": "a1"},
        _u("hidden desktop prompt", desktop, display_kind="hidden"),
    ]
    assert resolve_current_turn_origin(src, 2) == desktop
    # An untagged hidden row after a tagged human row reports no origin at all.
    untagged_hidden = [
        _u("from phone", kyllene),
        {"role": "assistant", "content": "a1"},
        _u("hidden machinery", display_kind="hidden"),
    ]
    assert resolve_current_turn_origin(untagged_hidden, 2) is None
    # A hidden row with no index falls back to the history scan for explicit origins.
    assert resolve_current_turn_origin(untagged_hidden, None) == kyllene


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


def test_merged_carrier_emits_one_marker_and_prefers_its_own_origin():
    carrier = {
        "role": "user",
        "content": "[PRIOR CONTEXT]\nprior\n[END OF PRIOR CONTEXT — COMPACTION SUMMARY BELOW]\nsummary",
        "_compressed_summary": True,
        "display_metadata": {
            COMPACTION_LAST_ORIGIN_KEY: {"client_id": "kyllene", "input_kind": "voice"},
            CLIENT_ORIGIN_KEY: {"client_id": "desktop", "input_kind": "text"},
        },
    }
    wire = [{"role": "user", "content": carrier["content"]}]
    apply_client_origin_markers([carrier], wire)
    assert wire[0]["content"].count("[client:") == 1
    assert wire[0]["content"].startswith("[client: desktop | text]\n")
    assert "[client: kyllene" not in wire[0]["content"]


def test_merged_carrier_with_untagged_human_tail_emits_no_carried_marker_and_resets_chain():
    """A merged summary+tail carrier is the untagged human tail row when it has no own
    ``client_origin``; the carried ``compaction_last_origin`` belongs only to a standalone summary."""
    from session_rules.turns import (
        _MERGED_PRIOR_CONTEXT_HEADER,
        _MERGED_SUMMARY_DELIMITER,
        _SUMMARY_END_MARKER,
    )

    merged = (
        f"{_MERGED_PRIOR_CONTEXT_HEADER}\nuntagged tail\n\n"
        f"{_MERGED_SUMMARY_DELIMITER}\n\nSummary text\n\n{_SUMMARY_END_MARKER}"
    )
    carrier = {
        "role": "user",
        "content": merged,
        "_compressed_summary": True,
        "display_metadata": {
            COMPACTION_LAST_ORIGIN_KEY: {"client_id": "kyllene", "input_kind": "voice"}
        },
    }
    phone = {"client_id": "kyllene", "input_kind": "voice"}
    desktop = {"client_id": "desktop", "input_kind": "text"}
    src = [_u("from desktop", desktop), carrier, _u("back on phone", phone)]
    wire = [{"role": m["role"], "content": m["content"]} for m in src]
    apply_client_origin_markers(src, wire)

    assert wire[0]["content"] == "[client: desktop | text]\nfrom desktop"
    assert wire[1]["content"] == merged
    assert "[client:" not in wire[1]["content"]
    # Untagged human tail resets the delta chain: the next tagged row re-announces.
    assert wire[2]["content"] == "[client: kyllene | voice]\nback on phone"
    assert last_known_origin([carrier]) is None


def test_standalone_summary_still_announces_the_carried_origin():
    carrier = {
        "role": "user",
        "content": "[CONTEXT COMPACTION]\nSummary...",
        "_compressed_summary": True,
        "display_metadata": {
            COMPACTION_LAST_ORIGIN_KEY: {"client_id": "kyllene", "input_kind": "voice"},
        },
    }
    wire = [{"role": "user", "content": carrier["content"]}]
    apply_client_origin_markers([carrier], wire)
    assert wire[0]["content"].count("[client:") == 1
    assert wire[0]["content"].startswith("[client: kyllene | voice]\n")


def test_last_known_origin_on_merged_carrier_prefers_row_origin():
    both = {
        "role": "user",
        "content": "carrier",
        "_compressed_summary": True,
        "display_metadata": {
            COMPACTION_LAST_ORIGIN_KEY: {"client_id": "kyllene", "input_kind": "voice"},
            CLIENT_ORIGIN_KEY: {"client_id": "desktop", "input_kind": "text"},
        },
    }
    assert last_known_origin([both]) == {"client_id": "desktop", "input_kind": "text"}
    carried_only = {
        "role": "user",
        "content": "carrier",
        "_compressed_summary": True,
        "display_metadata": {
            COMPACTION_LAST_ORIGIN_KEY: {"client_id": "kyllene", "input_kind": "voice"},
        },
    }
    assert last_known_origin([carried_only]) == {"client_id": "kyllene", "input_kind": "voice"}


def test_standalone_summary_handoff_keeps_the_compaction_carry():
    from session_rules.turns import split_user_originated_turn

    standalone = {
        "role": "user",
        "content": "[CONTEXT COMPACTION]\nSummary of earlier work.",
        "_compressed_summary": True,
        "display_kind": "hidden",
        "display_metadata": {
            COMPACTION_LAST_ORIGIN_KEY: {"client_id": "kyllene", "input_kind": "voice"},
            CLIENT_ORIGIN_KEY: {"client_id": "desktop", "input_kind": "text"},
        },
    }
    handoff, live = split_user_originated_turn(standalone)
    assert handoff is not None and live is None
    assert handoff["display_metadata"] == {
        COMPACTION_LAST_ORIGIN_KEY: {"client_id": "kyllene", "input_kind": "voice"}
    }
    assert "display_metadata" not in live if live is not None else True


def test_split_keeps_the_compaction_carry_on_the_handoff_and_origin_on_the_live_view():
    from session_rules.turns import (
        _MERGED_PRIOR_CONTEXT_HEADER,
        _MERGED_SUMMARY_DELIMITER,
        _SUMMARY_END_MARKER,
        split_user_originated_turn,
    )

    content = (
        f"{_MERGED_PRIOR_CONTEXT_HEADER}\ntail-user\n\n"
        f"{_MERGED_SUMMARY_DELIMITER}\n\nSummary text\n\n{_SUMMARY_END_MARKER}"
    )
    carrier = {
        "role": "user",
        "content": content,
        "_compressed_summary": True,
        "display_metadata": {
            COMPACTION_LAST_ORIGIN_KEY: {"client_id": "kyllene", "input_kind": "voice"},
            CLIENT_ORIGIN_KEY: {"client_id": "desktop", "input_kind": "text"},
        },
    }
    handoff, live = split_user_originated_turn(carrier)
    assert handoff is not None and live is not None
    assert handoff["display_metadata"] == {
        COMPACTION_LAST_ORIGIN_KEY: {"client_id": "kyllene", "input_kind": "voice"}
    }
    assert live["display_metadata"] == {
        CLIENT_ORIGIN_KEY: {"client_id": "desktop", "input_kind": "text"}
    }

    carried_only = {
        **carrier,
        "display_metadata": {
            COMPACTION_LAST_ORIGIN_KEY: {"client_id": "kyllene", "input_kind": "voice"},
        },
    }
    handoff2, live2 = split_user_originated_turn(carried_only)
    assert handoff2 is not None and live2 is not None
    assert handoff2["display_metadata"] == {
        COMPACTION_LAST_ORIGIN_KEY: {"client_id": "kyllene", "input_kind": "voice"}
    }
    assert "display_metadata" not in live2


def test_marker_injection_supports_all_text_part_types_and_dict_envelopes():
    desktop = {"client_id": "desktop", "input_kind": "text"}
    inbox_parts = [
        {"type": "input_text", "text": "typed input"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
    ]
    outbox_parts = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        {"type": "output_text", "text": "transcribed output"},
    ]
    envelope = {"_multimodal": True, "content": [{"type": "output_text", "text": "inside envelope"}]}
    src = [
        _u(inbox_parts, desktop),
        {"role": "assistant", "content": "ok"},
        _u(outbox_parts, {"client_id": "kyllene", "input_kind": "voice"}),
        _u(envelope, {"client_id": "desktop", "input_kind": "text"}),
    ]
    before = copy.deepcopy(src)
    wire = [{"role": m["role"], "content": copy.deepcopy(m["content"])} for m in src]
    apply_client_origin_markers(src, wire)
    assert src == before
    assert wire[0]["content"][0]["text"] == "[client: desktop | text]\ntyped input"
    assert wire[0]["content"][0]["type"] == "input_text"
    assert wire[2]["content"][1]["text"] == "[client: kyllene | voice]\ntranscribed output"
    assert wire[2]["content"][1]["type"] == "output_text"
    assert wire[3]["content"]["_multimodal"] is True
    assert wire[3]["content"]["content"][0]["text"] == "[client: desktop | text]\ninside envelope"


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
        active_system_prompt="SYS",
    )

    assert messages == before  # stored history untouched
    assert api_messages[0] == {"role": "system", "content": "SYS"}
    assert api_messages[1]["content"] == "[client: desktop | text]\nfrom mac"
    assert api_messages[3]["content"] == "still mac"
    assert api_messages[5]["content"] == "[client: kyllene | voice]\nnow phone"
    assert all("display_metadata" not in m for m in api_messages)


def test_marker_injection_preserves_unknown_dict_content_payload():
    """A provider content block dict (e.g. an Anthropic image block) with no known text or
    envelope key must keep its payload instead of being replaced by the marker string."""
    desktop = {"client_id": "desktop", "input_kind": "text"}
    image_block = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "AA=="},
    }
    src = [_u(image_block, desktop)]
    wire = [{"role": "user", "content": copy.deepcopy(image_block)}]
    apply_client_origin_markers(src, wire)
    content = wire[0]["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "[client: desktop | text]"}
    assert content[1] == image_block
    assert src[0]["content"] == image_block


def test_build_api_messages_with_api_content_sidecar_keeps_sidecar_equals_wire():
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
            "api_content": "[client: desktop | text]\nhello\n\n[Memory context: remembered]",
        }
    ]
    before = copy.deepcopy(messages)

    api_messages, _ = build_api_messages(
        agent,
        messages,
        current_turn_user_idx=0,
        ext_prefetch_cache="",
        plugin_user_context="",
        active_system_prompt="",
    )

    assert messages == before
    assert api_messages[0]["content"] == messages[0]["api_content"]
    assert api_messages[0]["content"].count("[client:") == 1


def test_historical_tagged_sidecar_matches_wire_without_durable_row_left_untouched():
    """Without a durable row address the read path never mutates the in-memory sidecar;
    the wire copy still carries the canonical marker."""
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
            **_u("earlier", {"client_id": "desktop", "input_kind": "text"}),
            "api_content": "earlier\n\n[Memory context: remembered]",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "[Command interrupted by user]"},
        _u("now", {"client_id": "kyllene", "input_kind": "voice"}),
    ]

    api_messages, _ = build_api_messages(
        agent,
        messages,
        current_turn_user_idx=3,
        ext_prefetch_cache="",
        plugin_user_context="",
        active_system_prompt="",
    )

    assert api_messages[0]["content"] == (
        "[client: desktop | text]\nearlier\n\n[Memory context: remembered]"
    )
    assert messages[0]["api_content"] == "earlier\n\n[Memory context: remembered]"
    assert api_messages[-1]["content"] == "[client: kyllene | voice]\nnow"


def test_historical_tagged_sidecar_never_writes_store_and_wire_parity_holds(tmp_path):
    """A read/build path must not rewrite durable rows (ADR-002 §6): loading a real
    tagged historical row with its durable row id and building the request keeps the stored
    sidecar untouched while the emitted wire bytes carry the canonical marker exactly once."""
    from types import SimpleNamespace
    from agent.turn_context import build_api_messages
    from persistence_assembly import open_persistence, profile_scope
    from persistence.conversation.messages import ConversationRequest
    from tests.fixtures.storage_read import transcript_rows
    from tests.fixtures.storage_seed import seed_messages, seed_session

    stale = "earlier\n\n[Memory context: remembered]"
    expected = "[client: desktop | text]\nearlier\n\n[Memory context: remembered]"
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "s1", "cli")
    try:
        seed_messages(
            db,
            "s1",
            {
                "role": "user",
                "content": "earlier",
                "display_metadata": {
                    "client_origin": {"client_id": "desktop", "input_kind": "text"}
                },
                "api_content": stale,
            },
            {"role": "assistant", "content": "ok"},
        )
        messages = [
            m.as_openai_message()
            for m in db.messages.read_conversation("s1", ConversationRequest(include_row_ids=True))
        ]
        assert isinstance(messages[0].get("_row_id"), int)
        messages.append(_u("now", {"client_id": "kyllene", "input_kind": "voice"}))
        agent = SimpleNamespace(
            _current_turn_timestamp=1700000000.0,
            ephemeral_system_prompt="",
            model="gpt-5",
            provider="openai",
            base_url=None,
            session_id="s1",
            _session_db=db,
            persistence=db,
            _copy_reasoning_content_for_api=lambda src, dst: None,
            _should_sanitize_tool_calls=lambda: False,
            _sanitize_tool_calls_for_strict_api=lambda *a, **kw: None,
        )

        api_messages, _ = build_api_messages(
            agent,
            messages,
            current_turn_user_idx=2,
            ext_prefetch_cache="",
            plugin_user_context="",
            active_system_prompt="",
        )

        assert api_messages[0]["content"] == expected
        assert api_messages[0]["content"].count("[client:") == 1
        assert messages[0]["api_content"] == stale
        assert transcript_rows(db, "s1")[0]["api_content"] == stale
    finally:
        db.close()


def test_real_loader_without_row_ids_emits_marker_and_never_writes_store(tmp_path):
    """History reload paths load rows without ``_row_id``; marker parity must not depend on
    a durable address. A default real loader replay emits the marker ahead of the stale
    sidecar without touching the store."""
    from types import SimpleNamespace
    from agent.turn_context import build_api_messages
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import conversation, transcript_rows
    from tests.fixtures.storage_seed import seed_messages, seed_session

    stale = "earlier\n\n[Memory context: remembered]"
    expected = "[client: desktop | text]\nearlier\n\n[Memory context: remembered]"
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "s1", "cli")
    try:
        seed_messages(
            db,
            "s1",
            {
                "role": "user",
                "content": "earlier",
                "display_metadata": {
                    "client_origin": {"client_id": "desktop", "input_kind": "text"}
                },
                "api_content": stale,
            },
            {"role": "assistant", "content": "ok"},
        )
        messages = conversation(db, "s1")
        assert "_row_id" not in messages[0]
        messages.append(_u("now", {"client_id": "kyllene", "input_kind": "voice"}))
        agent = SimpleNamespace(
            _current_turn_timestamp=1700000000.0,
            ephemeral_system_prompt="",
            model="gpt-5",
            provider="openai",
            base_url=None,
            session_id="s1",
            _session_db=db,
            persistence=db,
            _copy_reasoning_content_for_api=lambda src, dst: None,
            _should_sanitize_tool_calls=lambda: False,
            _sanitize_tool_calls_for_strict_api=lambda *a, **kw: None,
        )

        api_messages, _ = build_api_messages(
            agent,
            messages,
            current_turn_user_idx=2,
            ext_prefetch_cache="",
            plugin_user_context="",
            active_system_prompt="",
        )

        assert api_messages[0]["content"] == expected
        assert api_messages[0]["content"].count("[client:") == 1
        assert messages[0]["api_content"] == stale
        assert transcript_rows(db, "s1")[0]["api_content"] == stale
    finally:
        db.close()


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
