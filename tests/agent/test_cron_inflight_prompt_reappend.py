"""Regression coverage for #100818: compaction of a single-prompt session
(the cron shape) must not leave the model with nothing to obey.

A cron run is one user message — the job prompt — followed by nothing but
assistant/tool turns. When ContextCompressor fires mid-run, that prompt is
folded into the handoff summary and no user message survives *after* it.
SUMMARY_PREFIX then reads literally:

    If no user message appears AFTER this summary, do nothing.

so the model correctly does nothing, the scheduler sees the ``[SILENT]``
sentinel, and records ``last_status: ok`` — a silent failure.

The fix re-appends the in-flight user task after the handoff so the prefix's
"latest user message" pointer resolves to the job prompt again. The
#80622 contract is unchanged: an idle session with no in-flight task must
still be left with nothing to act on.
"""

from typing import Any
from unittest.mock import MagicMock, patch

from agent.context_compressor import (
    _SUMMARY_END_MARKER,
    _strip_leading_one_shot_note,
    SUMMARY_PREFIX,
    ContextCompressor,
)
import itertools


JOB_SENTINEL = "CRON_JOB_PROMPT_sentinel_brief_the_inbox_and_write_a_digest"


def _make_compressor() -> ContextCompressor:
    with patch(
        "agent.context_compressor.get_model_context_length", return_value=100_000
    ):
        compressor = ContextCompressor(
            model="test",
            quiet_mode=True,
            protect_first_n=2,
            protect_last_n=2,
        )
    compressor.tail_token_budget = 500
    return compressor


def _tool_pairs(count: int, start: int = 0) -> list[dict[str, Any]]:
    """``count`` assistant(tool_calls) + tool result pairs."""
    turns: list[dict[str, Any]] = []
    for i in range(start, start + count):
        turns.append(
            {
                "role": "assistant",
                "content": f"step {i}",
                "tool_calls": [
                    {"id": f"c{i}", "function": {"name": "terminal", "arguments": "{}"}}
                ],
            }
        )
        turns.append(
            {
                "role": "tool",
                "tool_call_id": f"c{i}",
                "content": ("tool output " * 200) + f" {i}",
            }
        )
    return turns


def _cron_transcript() -> list[dict[str, Any]]:
    """system + one user job prompt + many tool turns, NO trailing user."""
    return [
        {
            "role": "system",
            "content": "You are Hermes. Cron preamble: if nothing to report, "
            "return [SILENT].",
        },
        {"role": "user", "content": JOB_SENTINEL},
        *_tool_pairs(40),
    ]


def _compress(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = (
        "## Historical Task Snapshot\nUser asked: '" + JOB_SENTINEL + "'\n"
        "## Summary\nRan a bunch of terminal steps."
    )
    compressor = _make_compressor()
    with patch("agent.context_compressor.call_llm", return_value=response):
        return compressor.compress(messages, current_tokens=200_000, force=True)


def _handoff_idx(compressed: list[dict[str, Any]]) -> int:
    """Index of the handoff row (standalone summary or merged carrier)."""
    for idx in range(len(compressed) - 1, -1, -1):
        content = compressed[idx].get("content")
        text = content if isinstance(content, str) else str(content)
        if SUMMARY_PREFIX[:60] in text or _SUMMARY_END_MARKER in text:
            return idx
    return -1


def _text(message: dict[str, Any]) -> str:
    content = message.get("content")
    return content if isinstance(content, str) else str(content)


def _actionable_user_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        m
        for m in rows
        if ContextCompressor._is_actionable_user_turn(m)
        and not ContextCompressor._is_synthetic_compression_user_turn(m)
    ]


def test_cron_job_prompt_survives_after_the_handoff():
    """The in-flight job prompt must be readable AFTER the summary boundary."""
    compressed = _compress(_cron_transcript())

    idx = _handoff_idx(compressed)
    assert idx >= 0, "expected a compaction handoff in the compressed transcript"

    after = compressed[idx + 1:]
    # The re-append may also land inside the handoff carrier itself, after the
    # end marker (the alternation-safe merge layout) — accept either shape.
    carrier_tail = _text(compressed[idx]).split(_SUMMARY_END_MARKER)[-1]

    job_after_summary = any(
        JOB_SENTINEL in _text(m) for m in _actionable_user_rows(after)
    ) or (JOB_SENTINEL in carrier_tail)
    assert job_after_summary, (
        "the in-flight cron job prompt must appear in a user message AFTER the "
        "handoff summary — SUMMARY_PREFIX orders the model to do nothing "
        "otherwise (#100818)"
    )




def test_role_alternation_and_head_are_preserved():
    """The re-append must not create two same-role rows in a row, and must
    not disturb the cached head prefix."""
    messages = _cron_transcript()
    compressed = _compress([dict(m) for m in messages])

    assert compressed[0]["role"] == "system"
    visible = [
        m.get("role")
        for m in compressed
        if not (
            m.get("role") == "tool"
            or (m.get("role") == "assistant" and m.get("tool_calls"))
        )
    ]
    for previous, current in itertools.pairwise(visible):
        assert not (previous == current == "user"), (
            f"consecutive user rows in compressed transcript: {visible}"
        )


def test_idle_session_without_inflight_task_is_not_reanimated():
    """#80622 must hold: a session whose only user-role row is an inherited
    handoff has no in-flight task, so compaction must not manufacture one."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are Hermes."},
        {
            "role": "user",
            "content": (
                SUMMARY_PREFIX
                + "\n## Historical Task Snapshot\nUser asked: 'a finished task'\n\n"
                + _SUMMARY_END_MARKER
            ),
        },
        *_tool_pairs(40),
    ]
    compressed = _compress(messages)

    assert not _actionable_user_rows(compressed), (
        "no real user turn existed before compaction — none may be invented"
    )


def test_completed_exchange_is_not_replayed():
    """Only an in-flight task is re-appended. A turn that already produced a
    final assistant reply must not be handed back to the model as a fresh
    instruction."""
    messages = [
        *_cron_transcript(),
        {"role": "assistant", "content": "Digest written. Nothing else to do."},
    ]
    compressed = _compress(messages)

    idx = _handoff_idx(compressed)
    after = compressed[idx + 1:]
    assert not any(
        JOB_SENTINEL in _text(m) for m in _actionable_user_rows(after)
    ), "a completed exchange must not be re-appended as a new user instruction"


# ---------------------------------------------------------------------------
# Follow-up coverage (salvage of #101170)
# ---------------------------------------------------------------------------


def _pending_tail_transcript() -> list[dict[str, Any]]:
    """Cron shape whose LAST row is an assistant tool_calls turn still awaiting
    its result — compaction fired inside the tool-execution window."""
    msgs = _cron_transcript()
    msgs.append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "pending", "function": {"name": "terminal", "arguments": "{}"}}
            ],
        }
    )
    return msgs


def test_pending_trailing_tool_call_survives_the_replay():
    """The replay row must not make a genuinely in-flight tool_call look
    orphaned: _sanitize_tool_pairs runs before the re-append, so the trailing
    assistant(tool_calls) keeps its calls and the late tool result still pairs."""
    out = _compress(_pending_tail_transcript())
    pending = [
        m
        for m in out
        if m.get("role") == "assistant"
        and any(tc.get("id") == "pending" for tc in (m.get("tool_calls") or []))
    ]
    assert pending, "trailing in-flight tool_calls were stripped"
    replay_idx = max(
        i for i, m in enumerate(out)
        if m.get("role") == "user" and JOB_SENTINEL in str(m.get("content"))
    )
    assert replay_idx > out.index(pending[0])


def _compress_with(protect_first_n: int, compression_count: int, messages):
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = SUMMARY_PREFIX + "\n## Summary\nran steps."
    with patch(
        "agent.context_compressor.get_model_context_length", return_value=100_000
    ):
        compressor = ContextCompressor(
            model="test",
            quiet_mode=True,
            protect_first_n=protect_first_n,
            protect_last_n=2,
        )
    compressor.tail_token_budget = 500
    compressor.compression_count = compression_count
    with patch.object(
        compressor, "_generate_summary", return_value=response.choices[0].message.content
    ):
        return compressor.compress(messages, current_tokens=90_000)


def _job_copies(messages) -> int:
    return sum(
        str(m.get("content")).count(JOB_SENTINEL)
        for m in messages
        if m.get("role") == "user"
    )


def test_merged_restatement_is_not_anchored_twice():
    """Later cycle: protect_first_n has decayed, the prompt is summarised away
    and the summary is pinned to role=user followed by an exempt tool tail, so
    the restatement is MERGED onto the carrier. The later
    _ensure_compressed_has_user_turn pass must see intent as present instead
    of inserting a second copy of the job prompt."""
    from agent.conversation_compression import _ensure_compressed_has_user_turn

    original = [{"role": "user", "content": JOB_SENTINEL}, *_tool_pairs(40)]
    out = _compress_with(2, 1, original)
    assert any(
        ContextCompressor._has_merged_inflight_replay(m) for m in out
    ), "expected merge layout"
    assert _job_copies(out) == 1
    assert _ensure_compressed_has_user_turn(original, out) == "already_present"
    assert _job_copies(out) == 1


def test_restatement_survives_repeated_compactions_without_stacking():
    """A task alive across three compactions is restated exactly once per
    output — one copy, one header, always after the summary."""
    from agent.context_compressor import _INFLIGHT_TASK_REPLAY_HEADER

    out = [{"role": "user", "content": JOB_SENTINEL}, *_tool_pairs(40)]
    for cycle in (1, 2, 3):
        extra = _tool_pairs(40, start=100 * cycle) if cycle > 1 else []
        out = _compress_with(2, cycle, out + extra)
        users = [m for m in out if m.get("role") == "user"]
        assert _job_copies(out) == 1, cycle
        assert max(
            str(m.get("content")).count(_INFLIGHT_TASK_REPLAY_HEADER) for m in users
        ) == 1, cycle
        last = str(users[-1].get("content"))
        assert last.rfind(JOB_SENTINEL) > last.rfind(_SUMMARY_END_MARKER), cycle


def test_replay_row_does_not_carry_the_original_timestamp():
    """#121064: the standalone replay row is a NEW row at the compaction
    boundary. Persisting it with the in-flight turn's original timestamp
    puts the question after its own answer in timestamp-ordered views."""
    import time

    from agent.context_compressor import (
        _INFLIGHT_TASK_REPLAY_HEADER,
        COMPRESSED_SUMMARY_METADATA_KEY,
    )

    old_ts = 1757577257.0
    carrier = {
        "role": "assistant",
        "content": SUMMARY_PREFIX + "\n## Summary\nran steps.\n\n" + _SUMMARY_END_MARKER,
        COMPRESSED_SUMMARY_METADATA_KEY: True,
    }
    compressed = [
        {"role": "system", "content": "You are Hermes."},
        carrier,
        {
            "role": "assistant",
            "content": "step 0",
            "tool_calls": [{"id": "c0", "function": {"name": "terminal", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c0", "content": "tool output 0"},
    ]
    inflight = {"role": "user", "content": JOB_SENTINEL, "timestamp": old_ts}
    before = time.time()
    out = _make_compressor()._reappend_inflight_user_task(compressed, inflight)
    replays = [
        m for m in out
        if m is not carrier and _INFLIGHT_TASK_REPLAY_HEADER in _text(m)
    ]
    assert len(replays) == 1, "expected one standalone replay row"
    assert replays[0].get("timestamp", before) >= before, (
        "replay row kept the original task timestamp — it must be stamped "
        "at compaction time (#121064)"
    )


def test_flagged_scaffolding_row_is_never_the_inflight_task():
    """A trailing user-role scaffolding row flagged synthetic (todo snapshot)
    must not be mistaken for the live request and replayed as an instruction."""
    msgs = _cron_transcript()
    msgs.append(
        {
            "role": "user",
            "content": "[Your active task list was preserved across context compression]\n- x",
            "_todo_snapshot_synthetic": True,
        }
    )
    found = ContextCompressor._find_inflight_user_task(msgs)
    assert found is not None
    assert JOB_SENTINEL in str(found.get("content"))


SWITCH_NOTE = (
    "[Note: model was just switched from gpt-6-sol to claude-fable-5-1 "
    "via Nous Portal. Adjust your self-identification accordingly.]"
)


def _noted_transcript() -> list[dict[str, Any]]:
    """A session that switched models before its first prompt: the CLI's
    one-shot note rides in the in-memory first user row (the persisted and
    displayed value is clean) so the cached prompt prefix stays stable."""
    return [
        {"role": "system", "content": "You are Hermes."},
        {"role": "user", "content": f"{SWITCH_NOTE}\n\n{JOB_SENTINEL}"},
        *_tool_pairs(40),
    ]


def test_switch_note_is_not_restated_after_the_handoff():
    """Regression for #124170: the one-shot /model note was written for the
    turn it was prepended to. Restating the in-flight task after a compaction
    re-delivered it verbatim — reading as if the switch had just happened
    again. The replay must carry the user's text only."""
    compressed = _compress(_noted_transcript())

    idx = _handoff_idx(compressed)
    assert idx >= 0, "expected a compaction handoff in the compressed transcript"
    after = compressed[idx + 1:]
    carrier_tail = _text(compressed[idx]).split(_SUMMARY_END_MARKER)[-1]

    replayed = [
        _text(m) for m in _actionable_user_rows(after) if JOB_SENTINEL in _text(m)
    ]
    if JOB_SENTINEL in carrier_tail and not replayed:
        replayed = [carrier_tail]
    assert replayed, "expected the in-flight task to be restated after the handoff"
    for text in replayed:
        assert "model was just switched" not in text, text


def test_repeated_compactions_never_nest_the_switch_note():
    """The note must not survive into any restated request, and must not nest
    inside the replay header across repeated compactions."""
    out: list[dict[str, Any]] = _noted_transcript()
    for cycle in (1, 2, 3):
        extra = _tool_pairs(40, start=100 * cycle) if cycle > 1 else []
        out = _compress_with(2, cycle, out + extra)
        for m in out:
            if m.get("role") == "user":
                assert "model was just switched" not in str(m.get("content")), cycle
        assert _job_copies(out) == 1, cycle


SKILLS_NOTE_DESC_BRACKET = (
    "[USER INITIATED SKILLS RELOAD:\n"
    "Added Skills: 1\n"
    "    - pdf: Returns a list [str] of rows\n"
    "Use skills_list to see the updated catalog.]"
)


def test_skills_reload_note_with_bracketed_description_strips_cleanly():
    """The skills-reload note embeds user-supplied skill descriptions; a `]` inside one
    (an ordinary type hint) must not cut the strip mid-note — the restated task keeps
    its first line and no note fragment survives."""
    text = f"{SKILLS_NOTE_DESC_BRACKET}\n\n{JOB_SENTINEL} first line matters"
    stripped = _strip_leading_one_shot_note(text)
    assert stripped == f"{JOB_SENTINEL} first line matters"

    # Well-formed note through the trailer the producer emits.
    text2 = f"{SKILLS_NOTE_DESC_BRACKET}\n\n{JOB_SENTINEL}"
    assert _strip_leading_one_shot_note(text2) == JOB_SENTINEL

    # Unknown text is returned unchanged.
    assert _strip_leading_one_shot_note(JOB_SENTINEL) == JOB_SENTINEL


def test_model_switch_note_with_bracketed_model_name_strips_cleanly():
    """The model-switch note interpolates the model name and provider label
    verbatim (format_model_for_display returns non-opaque names unchanged);
    a `]` inside one must not cut the strip mid-note — no truncated fragment
    of the note survives into the restated task."""
    text = (
        "[Note: model was just switched from gpt-5.5 to qwen/qwen3.6-35b[2b] "
        "via openrouter. Adjust your self-identification accordingly.]"
        f"\n\n{JOB_SENTINEL} first line matters"
    )
    stripped = _strip_leading_one_shot_note(text)
    assert stripped == f"{JOB_SENTINEL} first line matters"

    # A bracketed provider label hits the same first-"]" cut.
    text2 = (
        "[Note: model was just switched from gpt-5.5 to claude-opus-4 "
        "via my.provider[v2] (via relay). Adjust your self-identification accordingly.]"
        f"\n\n{JOB_SENTINEL}"
    )
    assert _strip_leading_one_shot_note(text2) == JOB_SENTINEL

    # The one-turn variant keeps the same trailer.
    text3 = (
        "[Note: model was just switched from gpt-5.5 to qwen/qwen3.6-35b[2b] "
        "via openrouter. This override applies to the next turn only. "
        f"Adjust your self-identification accordingly.]\n\n{JOB_SENTINEL}"
    )
    assert _strip_leading_one_shot_note(text3) == JOB_SENTINEL

    # Unknown text is returned unchanged.
    assert _strip_leading_one_shot_note(JOB_SENTINEL) == JOB_SENTINEL


MODEL_NOTE_BRACKETED = (
    "[Note: model was just switched from gpt-5.5 to qwen/qwen3.6-35b[2b] "
    "via openrouter. Adjust your self-identification accordingly.]"
)


def test_stacked_notes_are_stripped_until_the_task():
    """One turn can carry several one-shot notes: the gateway drains both pending
    stores (model note, then the skills note) and the CLI adds the speech note on
    top — each prepended as ``note + blank line + rest``. The strip must keep
    going until the text no longer starts with a note, or the inner notes survive
    into the restated task."""
    text = f"{SKILLS_NOTE_DESC_BRACKET}\n\n{MODEL_NOTE_BRACKETED}\n\n{JOB_SENTINEL} first line matters"
    assert _strip_leading_one_shot_note(text) == f"{JOB_SENTINEL} first line matters"

    speech = "[Note: the user interrupted your previous spoken reply before it finished.]"
    text3 = f"{speech}\n\n{SKILLS_NOTE_DESC_BRACKET}\n\n{MODEL_NOTE_BRACKETED}\n\n{JOB_SENTINEL}"
    assert _strip_leading_one_shot_note(text3) == JOB_SENTINEL


def test_replay_replaces_surviving_user_row_with_same_message_uid():
    """A protected copy of the in-flight request must not remain active beside its replay."""
    from agent.context_compressor import (
        _INFLIGHT_TASK_REPLAY_HEADER,
        COMPRESSED_SUMMARY_METADATA_KEY,
        _template_visible_role,
    )
    from agent.message_metadata import ABSORBED_MESSAGE_UIDS

    uid = "request-uid"
    carrier = {
        "role": "assistant",
        "content": SUMMARY_PREFIX + "\n## Summary\nran steps.\n\n" + _SUMMARY_END_MARKER,
        COMPRESSED_SUMMARY_METADATA_KEY: True,
    }
    original = {"role": "user", "content": JOB_SENTINEL, "message_uid": uid}
    out = _make_compressor()._reappend_inflight_user_task(
        [original, carrier], {**original}
    )

    def holders(rows):
        return [m for m in rows if uid == m.get("message_uid") or uid in m.get(ABSORBED_MESSAGE_UIDS, ())]

    matching = holders(out)
    assert len(matching) == 1
    assert _INFLIGHT_TASK_REPLAY_HEADER in str(matching[0].get("content"))

    # Real compress(): the head-protected original is the head's only user row.
    # Removing it must not leave the window opening system -> assistant.
    messages = _cron_transcript()
    messages[1] = {**messages[1], "message_uid": uid}
    compressed = _compress(messages)
    assert len(holders(compressed)) == 1
    # Raw role: _template_visible_role skips a leading assistant(tool_calls)
    # row, which native Gemini rejects as the first turn.
    assert compressed[1]["role"] == "user", [m["role"] for m in compressed]
    visible = [r for r in map(_template_visible_role, compressed[1:]) if r is not None]
    assert visible[0] == "user", visible
    assert all(a != b for a, b in itertools.pairwise(visible)), visible
    assert JOB_SENTINEL in _text(compressed[_handoff_idx(compressed)]).split(_SUMMARY_END_MARKER)[-1]

    # Visible assistant text in the tail makes the summary merge into tail[0],
    # an assistant(tool_calls) row: it must stay adjacent to its tool results.
    messages += [{"role": "assistant", "content": "interim note"}, *_tool_pairs(1, 40)]
    compressed = _compress(messages)
    assert compressed[1]["role"] == "user", [m["role"] for m in compressed]
    assert len(holders(compressed)) == 1  # #131104: never leave two active rows with the same message_uid
    for i, msg in enumerate(compressed):
        if msg.get("tool_calls"):
            ids = [c["id"] for c in msg["tool_calls"]]
            assert [m.get("tool_call_id") for m in compressed[i + 1 : i + 1 + len(ids)]] == ids, i
