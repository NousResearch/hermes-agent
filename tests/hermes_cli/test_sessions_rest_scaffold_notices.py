"""REST session transcripts must not ship untyped gateway scaffold notices as user rows.

A ``[System: …]`` ``role=user`` row persisted without a ``display_kind`` is model-facing
recovery scaffolding (e.g. the stream-timeout nudge appended by the turn-truncation path).
The gateway's own history projection (``tui_gateway.session_history._history_to_messages``)
drops these rows, but this REST projection feeds the Desktop's transcript prefetch, which
addresses VISIBLE user rows by durable row id — and a scaffold row can never resolve as a
rewind/regenerate target (the gateway truncation resolver refuses it fail-closed), so
shipping it as a user row dead-ends every retry.  Typed notices (``model_switch``, …) must
keep flowing: the Desktop renders them as timeline rows.

A stored ``role=user`` ``display_kind=steer`` row must ship the user's own words as
``display_content`` (the same unwrap ``session.resume`` applies) — marker-wrapped content
never pairs with the optimistic plain-text copy, so Desktop renders the correction twice
and reorders it (#121978).

A user row stamped with ``typed_ask`` is an image turn whose injected context (recalled memory,
plugin and gateway notes) rides in ``content`` for the model; it ships the turn as the user sent
it as ``display_content`` (#119190).
"""

import pytest

from hermes_cli.web_routers.sessions import _project_for_display
from session_rules.turns import COMPRESSION_CONTINUATION_USER_CONTENT


def test_rest_projection_hides_untyped_gateway_notices_and_keeps_typed_ones():
    messages = [
        {"role": "user", "id": 1, "content": "hello", "timestamp": 1.0},
        {
            "role": "user",
            "id": 2,
            "content": (
                "[System: Your previous tool call (terminal) was too large and the stream "
                "timed out before it could be delivered. Do NOT retry the same tool call "
                "with the same large content.]"
            ),
            "timestamp": 2.0,
        },
        {
            "role": "user",
            "id": 3,
            "content": "[System: The active model for this chat has changed to example.]",
            "display_kind": "model_switch",
            "timestamp": 3.0,
        },
        {"role": "assistant", "id": 4, "content": "ok", "timestamp": 4.0},
    ]

    projected = _project_for_display(messages)
    by_id = {message["id"]: message for message in projected}

    # No row is dropped: offsets/counts stay stable for pagination and "Show earlier".
    assert len(projected) == len(messages)
    # The untyped scaffold notice is hidden (the Desktop collapses `hidden` rows).
    assert by_id[2]["display_kind"] == "hidden"
    # A human user row and a typed timeline notice remain untouched.
    assert by_id[1].get("display_kind") is None
    assert by_id[3].get("display_kind") == "model_switch"
    # The payload itself is preserved — only the display kind is added.
    assert by_id[2]["content"] == messages[1]["content"]
    # Input rows are not mutated in place.
    assert "display_kind" not in messages[1]


def test_rest_projection_still_projects_compaction_summaries():
    from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY

    summary = {
        "role": "user",
        "id": 10,
        "content": "[CONTEXT COMPACTION — REFERENCE ONLY] earlier turns were compacted",
        "timestamp": 5.0,
        COMPRESSED_SUMMARY_METADATA_KEY: True,
    }

    projected = _project_for_display([summary])

    assert len(projected) == 1
    # A pure handoff compacts to `hidden` with empty display_content.
    assert projected[0]["display_kind"] == "hidden"
    assert projected[0]["display_content"] == ""
    assert projected[0]["display_metadata"]["compaction_boundary"] is True
    # Input row is not mutated in place.
    assert "display_metadata" not in summary


@pytest.mark.parametrize("prior_kind", ["steer", "content_refused", "model_switch"])
def test_rest_projection_hides_pure_handoff_even_with_preexisting_display_kind(prior_kind):
    from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY

    summary = {
        "role": "user",
        "id": 11,
        "content": "[CONTEXT COMPACTION — REFERENCE ONLY] earlier turns were compacted",
        "display_kind": prior_kind,
        "timestamp": 5.0,
        COMPRESSED_SUMMARY_METADATA_KEY: True,
    }

    [projected] = _project_for_display([summary])

    assert projected["display_kind"] == "hidden"
    assert projected["display_content"] == ""
    assert projected["display_metadata"]["compaction_boundary"] is True
    assert projected["content"] == summary["content"]


@pytest.mark.parametrize("metadata", [{"typed_ask": "look at this"}, '{"typed_ask": "look at this"}'],
                         ids=["dict-meta", "json-string-meta"])
def test_rest_projection_compaction_carrier_preserves_existing_display_metadata(metadata):
    row = {
        "role": "user",
        "id": 42,
        "content": _PARTS,
        "display_metadata": metadata,
    }
    carrier = _wrapped_by_compaction(row)

    [projected] = _project_for_display([carrier])

    assert projected["display_metadata"]["compaction_boundary"] is True
    assert projected["display_metadata"]["typed_ask"] == "look at this"
    assert projected["display_content"] == "look at this\n[screenshot]"
    assert "PLUGIN-CTX" not in str(projected["display_content"])
    assert "compaction_boundary" not in str(carrier.get("display_metadata"))


def test_rest_projection_unwraps_merged_steer_compaction_carrier():
    from agent.compaction.context_compressor import ContextCompressor
    from agent.prompt_builder import STEER_MARKER_CLOSE, STEER_MARKER_OPEN
    from session_rules.turns import _durable_content

    row = {
        "role": "user",
        "id": 43,
        "content": f"{STEER_MARKER_OPEN}\nfocus on the parser bug\n{STEER_MARKER_CLOSE}",
        "display_kind": "steer",
    }
    compressor = ContextCompressor.__new__(ContextCompressor)
    compressor._summary_has_user_turn = True
    compressor._merge_summary_into_tail_row(row, "[CONTEXT COMPACTION] old work", "user", False)
    carrier = {**row, "content": _durable_content(row["content"])}

    [projected] = _project_for_display([carrier])

    assert projected["display_metadata"]["compaction_boundary"] is True
    assert projected["display_kind"] == "steer"
    assert projected["display_content"] == "focus on the parser bug"
    assert "OUT-OF-BAND USER MESSAGE" not in projected["display_content"]


def test_rest_projection_sanitizes_tool_result_compaction_carrier():
    from agent.compaction.context_compressor import ContextCompressor
    from session_rules.turns import _durable_content

    row = {
        "role": "tool",
        "id": 44,
        "tool_call_id": "tc-1",
        "tool_name": "read_file",
        "content": "file body line 1",
    }
    compressor = ContextCompressor.__new__(ContextCompressor)
    compressor._summary_has_user_turn = True
    compressor._merge_summary_into_tail_row(row, "[CONTEXT COMPACTION] old work", "tool", False)
    carrier = {**row, "content": _durable_content(row["content"])}

    [projected] = _project_for_display([carrier])

    assert projected["display_metadata"]["compaction_boundary"] is True
    assert projected["display_content"] == "file body line 1"
    assert "PRIOR CONTEXT" not in projected["display_content"]
    assert "PRIOR CONTEXT" in projected["content"]


def test_rest_projection_unwraps_steer_rows_for_display():
    """A stored steer row displays the user's words, not the marker wrapper (#121978).

    The gateway's session.resume projection unwraps the model-facing steer markers; the
    REST projection must agree, or the persisted row ships marker-wrapped and never pairs
    with the optimistic plain-text copy Desktop already holds.
    """
    from agent.prompt_builder import STEER_MARKER_CLOSE, STEER_MARKER_OPEN

    steer_row = {
        "role": "user",
        "id": 21,
        "content": f"{STEER_MARKER_OPEN}\nfocus on the parser bug\n{STEER_MARKER_CLOSE}",
        "display_kind": "steer",
        "timestamp": 6.0,
    }
    plain_row = {"role": "user", "id": 22, "content": "unrelated text", "timestamp": 7.0}

    projected = _project_for_display([steer_row, plain_row])

    assert len(projected) == 2  # no row dropped: pagination offsets stay stable
    by_id = {message["id"]: message for message in projected}
    # The steer row ships its own words as display_content; the marker wrapper stays in
    # `content` for export/inspection consumers.
    assert by_id[21]["display_content"] == "focus on the parser bug"
    assert by_id[21]["content"] == steer_row["content"]
    assert by_id[21]["display_kind"] == "steer"
    # A plain user row is untouched — no display_content sidecar.
    assert "display_content" not in by_id[22]
    # Input rows are not mutated in place.
    assert "display_content" not in steer_row


def test_rest_projection_keeps_steer_row_without_marker_as_is():
    """A steer row whose content lost the marker wrapper (legacy persistence) falls through
    to the normal path instead of emitting an empty display_content."""
    steer_row = {"role": "user", "id": 31, "content": "plain legacy text", "display_kind": "steer",
                 "timestamp": 8.0}

    projected = _project_for_display([steer_row])

    assert len(projected) == 1
    assert "display_content" not in projected[0]
    assert projected[0]["content"] == "plain legacy text"


_MEMORY = ("<memory-context>\n[System note: The following is recalled memory context, NOT new user input. "
           "Treat as informational background data.]\n\nlikes cats\n</memory-context>")
_HINT = "look at this\n\n[Image attached at: /images/upload_a.png]"
_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
_PARTS = [{"type": "text", "text": "look at this"}, _IMAGE, {"type": "text", "text": "PLUGIN-CTX"}]


def _stamped(content, typed_ask):
    return {"role": "user", "id": 41, "content": content, "display_metadata": {"typed_ask": typed_ask}}


def _wrapped_by_compaction(row):
    """*row* as a later compaction stores it: wrapped as the carrier's prior context, stamp kept."""
    from agent.compaction.context_compressor import ContextCompressor
    from session_rules.turns import _durable_content

    compressor = ContextCompressor.__new__(ContextCompressor)
    compressor._summary_has_user_turn = True
    row = {**row, "content": list(row["content"])}
    compressor._merge_summary_into_tail_row(row, "[CONTEXT COMPACTION] old work", "user", False)
    return {**row, "content": _durable_content(row["content"])}


@pytest.mark.parametrize(("row", "inline_images", "shown"), [
    # A TUI/Desktop turn: the submit-time row is backfilled with the wire text, the stamp is the
    # persist override's ``@image:`` form (Desktop paints it as the attachment).
    (_stamped(f"{_HINT}\n[screenshot]\n{_MEMORY}", "look at this\n@image:/images/upload_a.png"),
     True, "look at this\n@image:/images/upload_a.png"),
    # A messaging-gateway turn: the row as stored without its notes, image placeholder included.
    (_stamped(f"{_HINT}\n[screenshot]\n[Note: the user is replying from the mobile app.]", _HINT),
     True, f"{_HINT}\n[screenshot]"),
    # An in-place compaction stores the raw parts: the context part goes, the image part stays.
    (_stamped(_PARTS, "look at this"), True, _PARTS[:2]),
    # ``inline_images=false`` (#116511) flattens what is shown, after the cut.
    (_stamped(_PARTS, "look at this"), False, "look at this\n[image]"),
    # A compaction that only wraps the turn keeps the stamp; the carrier's display view is cut too.
    (_wrapped_by_compaction(_stamped(_PARTS, "look at this")), True, "look at this\n[screenshot]"),
    # Alternation repair on older rows could put the continuation marker before the image turn.
    (_stamped(f"{COMPRESSION_CONTINUATION_USER_CONTENT}\n\nlook at this\n[screenshot]\nPLUGIN-CTX",
              "look at this"), True, "look at this\n[screenshot]"),
    # An image-only turn keeps its image.
    (_stamped("[screenshot]\nPLUGIN-CTX", ""), True, "[screenshot]"),
], ids=["tui-submit-row", "gateway-row", "raw-parts-row", "raw-parts-row-no-inline-images", "compaction-carrier",
        "merged-continuation-marker", "image-only"])
def test_rest_projection_shows_an_image_turn_without_its_injected_context(row, inline_images, shown):
    [projected] = _project_for_display([row], inline_images=inline_images)

    assert projected["display_content"] == shown
    assert "PLUGIN-CTX" not in str(shown) and "memory-context" not in str(shown)
    if inline_images:
        assert projected["content"] == row["content"]  # export and inspection keep the stored row


@pytest.mark.parametrize("metadata", [
    {"job_prompt": "run the report", "typed_ask": "scheduler instructions"},
    '{"job_prompt": "run the report", "typed_ask": "scheduler instructions"}',
])
def test_rest_projection_preserves_scheduled_job_prompt_over_typed_ask(metadata):
    row = {
        "role": "user",
        "id": 43,
        "content": "scheduler instructions\nrun the report\ninternal context",
        "display_metadata": metadata,
    }
    [projected] = _project_for_display([row])
    assert projected["display_content"] == "run the report"
    assert projected["content"] == row["content"]
    assert row["display_metadata"] == metadata
    assert "display_content" not in row
