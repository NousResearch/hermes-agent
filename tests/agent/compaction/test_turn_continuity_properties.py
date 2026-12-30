"""End-to-end properties for two compaction continuity promises (zero mocks).

Each case drives the shipped ``ContextCompressor.compress`` over a growing transcript. The only stand-in is
the summary model: ``_call_summary_llm`` answers with a fixed text (or raises, for a provider outage), so no
network call is made.

1. Every skill a compaction prunes from the middle is named by exactly one ``[SKILL_PRUNED: name]`` marker,
   however many times it was loaded there, with the summary model up or down (deterministic fallback).
2. When a mid-tool steer carries the active turn, the turn's opening ask and every steer of it stay
   actionable after the summary in last-occurrence order, with tool pairs whole and no summary row
   next to a same-role row.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent.compaction.stubs import _skill_pruned_marker
from session_rules.turns import _INFLIGHT_TASK_REPLAY_HEADER, MODEL_ONLY_DISPLAY_METADATA_KEY, TODO_INJECTION_HEADER
from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.persistence.store import commit_compaction
from agent.model_metadata import estimate_messages_tokens_rough
from agent.prompt_builder import steer_user_row
from persistence.conversation.messages import ConversationRequest
from persistence_assembly import open_persistence, profile_scope
from session_rules.turns import _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER, COMPRESSED_SUMMARY_METADATA_KEY
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

Row = dict[str, Any]

_SYSTEM = "You are a coding agent. Use tools to inspect and change the repository."
_LARGE_CHARS = 14_000
_SETTINGS = settings(max_examples=12, deadline=None,
                     suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])


class _ScriptedCompressor(ContextCompressor):
    """The shipped compressor; its one summary-model call returns ``reply`` or, when ``down``, raises."""

    reply: str = "## Goal\nContinue the user's current task."
    down: bool = False

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        if self.down:
            raise RuntimeError("summary provider unavailable (scripted outage)")
        return self.reply


def _compressor(context_length: int, *, down: bool = False, reply: str | None = None) -> _ScriptedCompressor:
    comp = _ScriptedCompressor(model="test-model", config_context_length=context_length, quiet_mode=True)
    comp.down = down
    if reply is not None:
        comp.reply = reply
    return comp


class _Ids:
    def __init__(self) -> None:
        self.n = 0

    def round(self, *calls: tuple[str, dict[str, Any]]) -> list[Row]:
        """One parallel tool round: the assistant tool-call row, then one large result per call."""
        tool_calls, results = [], []
        for name, args in calls:
            self.n += 1
            cid = f"call_{self.n}"
            tool_calls.append({"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}})
            head = f"# Skill: {args['name']}\n" if name == "skill_view" else f"{name} {cid}:\n"
            line = f"{cid} line of output for {name}\n"
            results.append({"role": "tool", "tool_call_id": cid,
                            "content": (head + line * (_LARGE_CHARS // len(line) + 1))[:_LARGE_CHARS]})
        return [{"role": "assistant", "content": "", "tool_calls": tool_calls}, *results]

    def terminal(self, count: int = 1) -> list[Row]:
        return self.round(*[("terminal", {"command": f"make step{self.n + i}"}) for i in range(count)])


def _text(row: Mapping[str, Any]) -> str:
    content = row.get("content")
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return content if isinstance(content, str) else ""


def _is_summary(row: Mapping[str, Any]) -> bool:
    return bool(row.get(COMPRESSED_SUMMARY_METADATA_KEY))


def _carried_text(row: Mapping[str, Any]) -> str:
    """A row's own words as the model reads them (its ``api_content`` sidecar when set): for a row holding the
    summary, only the text outside it."""
    sidecar = row.get("api_content")
    text = sidecar if isinstance(sidecar, str) and sidecar else _text(row)
    if not _is_summary(row):
        return text
    before = text.split(_MERGED_SUMMARY_DELIMITER, 1)[0] if _MERGED_SUMMARY_DELIMITER in text else ""
    after = text.rpartition(_SUMMARY_END_MARKER)[2]
    return before + "\n" + after


def _check_tool_pairs(rows: Sequence[Mapping[str, Any]]) -> None:
    i = 0
    while i < len(rows):
        assert rows[i].get("role") != "tool", f"orphan tool row at {i}"
        ids = [tc["id"] for tc in rows[i].get("tool_calls") or []]
        j = i + 1
        while ids and j < len(rows) and rows[j].get("role") == "tool":
            j += 1
        assert sorted(str(r.get("tool_call_id")) for r in rows[i + 1:j]) == sorted(ids), f"round at {i} split"
        i = j


def _check_alternation(rows: Sequence[Mapping[str, Any]]) -> None:
    """No two adjacent assistant text replies, and no standalone summary row beside a same-role visible row."""
    visible = [(i, row["role"]) for i, row in enumerate(rows)
               if row.get("role") not in ("tool", "system") and not (row["role"] == "assistant" and row.get("tool_calls"))]
    for (i, a), (j, b) in itertools.pairwise(visible):
        assert not (a == b == "assistant"), f"adjacent assistant replies at {i} and {j}"
        standalone = [k for k in (i, j) if _is_summary(rows[k]) and _text(rows[k]).rstrip().endswith(_SUMMARY_END_MARKER)]
        assert not (a == b and standalone), f"standalone summary row beside a same-role row at {i}, {j}"


# ---- 1. one marker per pruned skill ------------------------------------------------------------


@_SETTINGS
@given(loads=st.integers(min_value=1, max_value=4), down=st.booleans(), echoes=st.integers(min_value=0, max_value=3),
       context_length=st.sampled_from((32_000, 48_000)))
def test_a_skill_loaded_k_times_in_the_middle_is_marked_once(loads: int, down: bool, echoes: int,
                                                              context_length: int) -> None:
    """``loads`` skill_view loads of one skill sit in the compacted middle. The summary model is down
    (deterministic fallback: one Completed-Actions stub per load) or echoes the marker ``echoes`` times."""
    skill = "git-workflow"
    ids = _Ids()
    rows: list[Row] = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": "hello"},
                       {"role": "assistant", "content": "Hi."}, {"role": "user", "content": "load the skills"}]
    for _ in range(loads):
        rows += ids.round(("skill_view", {"name": skill}), ("terminal", {"command": "ls"}))
    rows.append({"role": "assistant", "content": "Loaded."})
    for t in range(8):
        rows += [{"role": "user", "content": f"turn {t}: fix the flaky deploy test"}, *ids.terminal(2),
                 {"role": "assistant", "content": f"Done with turn {t}."}]
    reply = "## Goal\nContinue.\n" + "\n".join([_skill_pruned_marker(skill)] * echoes)
    comp = _compressor(context_length, down=down, reply=reply)

    out = comp.compress(rows, force=True)

    assert any(_is_summary(row) for row in out), "nothing was compacted"
    still_loaded = any(tc["function"]["name"] == "skill_view" for row in out for tc in row.get("tool_calls") or [])
    assert not still_loaded, "the skill loads were kept, so nothing was pruned"
    marker = _skill_pruned_marker(skill)
    assert sum(_text(row).count(marker) for row in out) == 1, [_text(r).count(marker) for r in out]
    assert comp._last_summary_fallback_used is down


# ---- 2. the opening ask survives a later steer -------------------------------------------------


@_SETTINGS
@given(context_length=st.sampled_from((32_000, 48_000)),
       steer_rounds=st.lists(st.integers(min_value=0, max_value=4), min_size=1, max_size=3, unique=True).map(sorted),
       later_rounds=st.integers(min_value=6, max_value=10), down=st.booleans(), prior_turn=st.booleans())
def test_the_opening_ask_and_every_steer_stay_actionable_in_order(context_length: int, steer_rounds: list[int],
                                                                    later_rounds: int, down: bool,
                                                                    prior_turn: bool) -> None:
    """One active turn: the ask, tool rounds, a mid-tool steer after each round in ``steer_rounds`` (the first one
    a correction of the ask), more rounds. The transcript is compacted whenever it crosses the threshold, as the
    turn loop would. After every pass the ask and each steer sent so far are a user row's own words after the
    summary exactly once, in the order the user sent them: a restated ask never comes back without the
    steers that corrected it."""
    ask = "fix the flaky deploy test and push"
    steers = ["do not push, keep it local", "also check the logs", "and run lint"][:len(steer_rounds)]
    ids = _Ids()
    comp = _compressor(context_length, down=down)
    rows: list[Row] = [{"role": "system", "content": _SYSTEM}]
    if prior_turn:
        rows += [{"role": "user", "content": "read the readme"}, *ids.terminal(), {"role": "assistant", "content": "Read."}]
    rows.append({"role": "user", "content": ask})
    sent = [ask]
    passes = 0
    for r in range(steer_rounds[-1] + 1 + later_rounds):
        rows += ids.terminal(3)
        if r in steer_rounds:
            steer = steers[steer_rounds.index(r)]
            rows.append(steer_user_row(steer))
            sent.append(steer)
        if estimate_messages_tokens_rough(rows) < comp.threshold_tokens:
            continue
        rows = comp.compress(rows, force=True)
        passes += 1
        _check_tool_pairs(rows)
        _check_alternation(rows)
        newest = max((i for i, row in enumerate(rows) if _is_summary(row)), default=None)
        assert newest is not None, "a compaction pass left no summary"
        carried = "\n".join(_carried_text(row) for row in rows[newest:] if row.get("role") == "user")
        counts = [carried.count(words) for words in sent]
        assert counts == [1] * len(sent), f"after pass {passes}: {list(zip(sent, counts))}"
        assert sorted(sent, key=carried.index) == sent, f"after pass {passes}: restated out of order"
    assert passes, "the turn never crossed the threshold"


# ---- 3. what the walk-back crosses, and what counts as already present --------------------------


def _steered_turn(ask: str, steer: str, *, interim: Row | None = None, nudge: Row | None = None,
                  rounds: int = 8) -> list[Row]:
    """An earlier finished turn, then the active one: the ask, a round, an optional interim reply and another
    round, the steer, enough rounds to force a compaction, and optionally a stop gate's held reply and runtime
    nudge with two more rounds (so the nudge, not the steer, is the newest user-role row in the kept tail)."""
    ids = _Ids()
    rows: list[Row] = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": "read the readme"},
                       *ids.terminal(), {"role": "assistant", "content": "Read."}, {"role": "user", "content": ask},
                       *ids.terminal(3)]
    if interim is not None:
        rows += [interim, *ids.terminal(3)]
    rows.append(steer_user_row(steer))
    for _ in range(rounds):
        rows += ids.terminal(3)
    if nudge is not None:
        # A stop gate held the reply back and nudged the model on: the turn goes on for a couple of rounds.
        rows += [{"role": "assistant", "content": "All done.", "finish_reason": "verification_required"}, nudge,
                 *ids.terminal(), *ids.terminal()]
    return rows


def _after_summary(rows: list[Row]) -> str:
    newest = max(i for i, row in enumerate(rows) if _is_summary(row))
    return "\n".join(_carried_text(row) for row in rows[newest:] if row.get("role") == "user")


def _repeated_steer_turn(ids: _Ids) -> tuple[list[Row], list[str]]:
    ask, main, dev, last = "Fix the login test.", "Compare with main.", "Compare with dev.", "Put it in a table."
    rows: list[Row] = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": ask}]
    for steer in (main, dev, main):
        rows += [*ids.terminal(3), steer_user_row(steer)]
    for _ in range(6):
        rows += ids.terminal(3)
    rows.append(steer_user_row(last))
    return rows, [ask, dev, main, last]


def test_a_repeated_steer_is_restated_at_its_last_position() -> None:
    rows, expected = _repeated_steer_turn(_Ids())
    carried = _after_summary(_compressor(32_000).compress(rows, force=True))

    assert [carried.count(words) for words in expected] == [1] * len(expected)
    assert sorted(expected, key=carried.index) == expected


def test_repeated_steer_order_survives_reopen_and_recompaction(tmp_path: Path) -> None:
    """A fresh compressor must recover the corrections from the stored replay, not the archived turn."""
    ids = _Ids()
    rows, expected = _repeated_steer_turn(ids)
    system, *first = rows
    followup = "Keep it short."
    more = [row for _ in range(8) for row in ids.terminal(3)]
    more.append(steer_user_row(followup))

    scope = profile_scope(home=tmp_path)
    replay = ConversationRequest(repair_alternation=True)
    with open_persistence(scope) as db:
        sid = seed_session(db, "sid", "cli")

    for additions, order in ((first, expected), (more, [*expected, followup])):
        with open_persistence(scope) as db:
            seed_messages(db, sid, *additions)
            live = [system, *conversation(db, sid, replay)]
            comp = _compressor(32_000)
            out = comp.compress(live, force=True)
            assert comp.compression_count == 1, "a previous summary alone must not satisfy this pass"
            compacted = [row for row in out if row["role"] != "system"]
            commit_compaction(None, db, sid, compacted)

        with open_persistence(scope) as db:
            restored = conversation(db, sid, replay)
        carried = _after_summary(restored)
        assert sorted(order, key=carried.rindex) == order
        assert [(row["message_uid"], row["role"]) for row in restored] == [
            (row["message_uid"], row["role"]) for row in compacted
        ]
        _check_alternation(restored)
        _check_tool_pairs(restored)


_INTERIM_REPLIES = {
    "length continuation": {"role": "assistant", "content": "Partial answer, continuing", "finish_reason": "length",
                            "_length_continuation_fragment": True},
    "codex incomplete": {"role": "assistant", "content": "Working on it", "finish_reason": "incomplete"},
    "late lsp note": {"role": "assistant", "content": "Edited the file", "finish_reason": "verification_required"},
    "kanban stop gate": {"role": "assistant", "content": "Card still open", "finish_reason": "kanban_terminal_required"},
}


@pytest.mark.parametrize("kind", sorted(_INTERIM_REPLIES))
def test_an_interim_reply_does_not_end_the_walk_back(kind: str) -> None:
    ask, steer = "fix the flaky deploy test and push", "do not push, keep it local"
    out = _compressor(32_000).compress(_steered_turn(ask, steer, interim=dict(_INTERIM_REPLIES[kind])), force=True)
    carried = _after_summary(out)
    assert (carried.count(ask), carried.count(steer)) == (1, 1), carried[-800:]
    assert carried.index(ask) < carried.index(steer)


@pytest.mark.parametrize("flag", ["_verification_stop_synthetic", "_pre_verify_synthetic"])
def test_a_runtime_nudge_after_the_steer_is_never_the_ask(flag: str) -> None:
    """A stop-gate nudge kept after the summary is runtime scaffolding: it neither stands in for the user's
    request (so the compacted steer is still restated with the ask it corrects) nor becomes the ask (so the
    nudge text is never restated as one)."""
    ask, steer, nudge_text = "fix the flaky deploy test and push", "do not push, keep it local", "Please run tests."
    nudge = {"role": "user", "content": nudge_text, flag: True}
    out = _compressor(32_000).compress(_steered_turn(ask, steer, nudge=nudge), force=True)
    carried = _after_summary(out)
    assert (carried.count(ask), carried.count(steer)) == (1, 1), carried[-800:]
    restated = [_carried_text(r) for r in out if _INFLIGHT_TASK_REPLAY_HEADER in _carried_text(r)]
    assert not any(nudge_text in text.rpartition(_INFLIGHT_TASK_REPLAY_HEADER)[2] for text in restated)


@pytest.mark.parametrize("ask,steer", [("go", "use gofmt first"), ("user", "the user wants tabs"),
                                       ("check the logs", "check the logs again after the fix")])
def test_an_ask_quoted_inside_a_steer_still_counts_as_missing(ask: str, steer: str) -> None:
    """Presence is decided on whole requests: words of the ask inside a kept steer (or inside the steer
    marker's own wording) do not make the ask present."""
    out = _compressor(32_000).compress(_steered_turn(ask, steer), force=True)
    newest = max(i for i, row in enumerate(out) if _is_summary(row))
    requests = [ContextCompressor._turn_request_text(row) for row in out[newest:] if row.get("role") == "user"]
    from agent.compaction.assembly import _request_units
    units = [unit for text in requests for unit in _request_units(text)]
    assert units.count(ask) == 1, units


def test_a_task_list_snapshot_after_the_summary_takes_the_restatement() -> None:
    """A task-list snapshot left by an earlier pass sits right after an assistant-role summary: it carries the
    restated ask (and stops being a snapshot-only row a refresh would delete), and no display read shows it."""
    ask, steer = "fix the flaky deploy test and push", "do not push, keep it local"
    comp = _compressor(32_000)
    ids = _Ids()
    summary = comp._with_summary_prefix("## Goal\nContinue.")
    todo = {"role": "user", "content": f"{TODO_INJECTION_HEADER}\n- [ ] fix the test", "_todo_snapshot_synthetic": True}
    messages = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": ask}, *ids.terminal(),
                steer_user_row(steer), *ids.terminal()]
    compressed = [messages[0], {"role": "user", "content": "read the readme"},
                  {"role": "assistant", "content": summary, COMPRESSED_SUMMARY_METADATA_KEY: True}, todo,
                  *messages[2:]]
    turn = comp._find_inflight_turn_requests(messages, comp._find_inflight_user_task(messages))
    out = comp._restate_inflight_turn_requests(compressed, turn)
    assert out[3] is todo and "_todo_snapshot_synthetic" not in todo
    assert todo["content"].startswith(_INFLIGHT_TASK_REPLAY_HEADER + "\n" + ask)
    assert todo["display_metadata"][MODEL_ONLY_DISPLAY_METADATA_KEY] is True
    _check_alternation(out)
    _check_tool_pairs(out[1:])


def test_a_second_pass_keeps_an_ask_the_summary_was_merged_into() -> None:
    """The first pass merged the summary into the row holding the ask (its own words, no frame). The next pass
    still finds that ask behind the carrier and restates it with the kept steer."""
    ask, steer = "fix the flaky deploy test and push", "do not push, keep it local"
    comp = _compressor(32_000)
    ids = _Ids()
    summary = comp._with_summary_prefix("## Goal\nContinue.")
    from session_rules.turns import _MERGED_PRIOR_CONTEXT_HEADER
    carrier = {"role": "user", COMPRESSED_SUMMARY_METADATA_KEY: True,
               "content": f"{_MERGED_PRIOR_CONTEXT_HEADER}\n{ask}\n\n{_MERGED_SUMMARY_DELIMITER}\n\n{summary}"}
    messages = [{"role": "system", "content": _SYSTEM}, carrier, *ids.terminal(3), *ids.terminal(3),
                steer_user_row(steer)]
    for _ in range(8):
        messages += ids.terminal(3)
    out = comp.compress(messages, force=True)
    carried = _after_summary(out)
    assert (carried.count(ask), carried.count(steer)) == (1, 1), carried[-800:]
    assert carried.index(ask) < carried.index(steer)
