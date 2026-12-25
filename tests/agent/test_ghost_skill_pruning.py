"""Ghost-skill defense tests (#32106, salvage of PR #44166).

When compaction reduces an old ``skill_view`` result to a metadata-only
summary, the model still believes the skill is loaded even though its
instructions are gone. The defense has three layers:

- P0/P1: the pruned tool-result summary carries a canonical
  ``[SKILL_PRUNED: ...]`` marker with the exact reload call, and the
  system prompt (SKILLS_GUIDANCE) tells the model how to react to it.
- Phase-1 protection: a skill loaded just before compaction (or actively
  referenced in the protected tail) keeps its full body through the
  ordinary prune passes.
- P2: markers entering the summarizer are extracted BEFORE the aux LLM
  call and deterministically re-injected if the model paraphrased them
  away — including on the static fallback path.

Test patterns for the marker emit checks adapted from PR #32375
(@LeonSGP43) with credit.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agent.context_compressor import (
    SKILL_PRUNED_MARKER_PREFIX,
    SUMMARY_PREFIX,
    ContextCompressor,
    _collect_ghosted_skill_names,
    _extract_pruned_skill_names,
    _reinject_pruned_skill_markers,
    _skill_pruned_marker,
    _summarize_tool_result,
)

# Well-formed JSON the decoder still refuses: RecursionError, and a ValueError that is not a JSONDecodeError.
_DEEP_JSON = '{"a":' * 100_000 + "1" + "}" * 100_000
_OVERSIZED_INTEGER_JSON = '{"n": ' + "9" * 5_000 + "}"

def _make_compressor(**overrides):
    kwargs = dict(
        model="test/model",
        quiet_mode=True,
        protect_first_n=1,
        protect_last_n=2,
    )
    kwargs.update(overrides)
    with patch(
        "agent.context_compressor.get_model_context_length", return_value=100000
    ):
        return ContextCompressor(**kwargs)

def _skill_view_pair(call_id, skill_name, size=6000):
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {
                    "name": "skill_view",
                    "arguments": f'{{"name":"{skill_name}"}}',
                },
            }],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": f"# {skill_name} instructions\n" + "x" * size,
        },
    ]

class TestSkillPrunedMarkerEmit:
    """Marker emit — patterns adapted from PR #32375 (@LeonSGP43)."""

    def test_skill_view_summary_marks_pruned_content(self):
        summary = _summarize_tool_result(
            "skill_view", '{"name":"docker-management"}', "x" * 6000
        )
        assert summary.startswith("[skill_view] name=docker-management (6,000 chars)")
        assert _skill_pruned_marker("docker-management") in summary
        assert "reload with skill_view(name='docker-management')" in summary

    def test_every_loaded_skill_view_is_marked_failed_views_are_not(self):
        """Small skills lose their body to the stub too, so they get the marker; a failed view loaded nothing."""
        summary = _summarize_tool_result(
            "skill_view", '{"name":"docker-management"}', "x" * 1234
        )
        assert summary == "[skill_view] name=docker-management (1,234 chars) " + _skill_pruned_marker("docker-management")
        failed = json.dumps({"success": False, "error": "Skill 'nope' not found. " + "Available: a, b. " * 30})
        failed_stub = _summarize_tool_result("skill_view", '{"name":"nope"}', failed)
        assert SKILL_PRUNED_MARKER_PREFIX not in failed_stub
        # Neither the raw failure nor its stub is listed for reload later, by the collector or the fallback summary.
        for content in (failed, failed_stub):
            turns = _skill_view_pair("call_nope", "nope")
            turns[1]["content"] = content
            assert _collect_ghosted_skill_names(turns) == []
            assert "skill_view(name='nope')" not in _make_compressor()._build_static_fallback_summary(turns)
        # Parallel loads on one assistant row are each listed under their own name.
        pair_one, pair_two = _skill_view_pair("call_1", "one", 300), _skill_view_pair("call_2", "two", 300)
        row = {**pair_one[0], "tool_calls": pair_one[0]["tool_calls"] + pair_two[0]["tool_calls"]}
        assert _collect_ghosted_skill_names([row, pair_one[1], pair_two[1]]) == ["one", "two"]

    def test_marker_extractor_round_trips_the_emitted_marker(self):
        """Emit and check sides share one canonical string.

        The original PR #44166 emitted ``[SKILL_PRUNED:`` but presence-
        checked ``[SKILL_PRUNED]`` — re-injection fired even when the
        marker had survived. Pin the round trip.
        """
        summary = _summarize_tool_result("skill_view", '{"name":"pdf"}', "x" * 6000)
        assert _extract_pruned_skill_names(summary) == ["pdf"]
        assert _skill_pruned_marker("pdf") in summary

class TestReinjectPrunedSkillMarkers:

    def test_reinjects_when_marker_paraphrased_away(self):
        out = _reinject_pruned_skill_markers(
            "The pdf skill was loaded earlier but its content was summarized.",
            ["pdf"],
        )
        assert _skill_pruned_marker("pdf") in out
        assert "## Pruned Skills" in out

    def test_partial_survival_reinjects_only_missing(self):
        marker_a = _skill_pruned_marker("alpha")
        out = _reinject_pruned_skill_markers("body\n" + marker_a, ["alpha", "beta"])
        assert out.count(_skill_pruned_marker("alpha")) == 1
        assert out.count(_skill_pruned_marker("beta")) == 1

    def test_reinjected_summary_still_classifies_standalone(self):
        body = _reinject_pruned_skill_markers("## Goal\nwork\n", ["pdf"])
        full = SUMMARY_PREFIX + "\n\n" + body
        assert ContextCompressor.classify_summary_content(full) == "standalone"

    def test_existing_heading_merges_without_duplicate(self):
        """The summarizer echoes the '## Pruned Skills' section of the PREVIOUS summary and
        may drop markers from it. Missing markers must merge into the existing section
        instead of appending a second heading — observed 2026-12-11: 9/161 stored summaries
        carried the heading twice (summarizer-formatted section + code-appended section)."""
        marker_alpha = _skill_pruned_marker("alpha")
        summary = f"## Goal\nwork\n\n## Pruned Skills\n\n{marker_alpha}\n"
        out = _reinject_pruned_skill_markers(summary, ["alpha", "beta"])
        assert out.count("## Pruned Skills") == 1
        assert out.count(marker_alpha) == 1
        assert out.count(_skill_pruned_marker("beta")) == 1
        # the merged marker stays inside the section, ahead of the surviving one
        assert out.index(_skill_pruned_marker("beta")) < out.index(marker_alpha)

    def test_existing_heading_as_last_line_still_gets_marker(self):
        """Heading present but the final line (no trailing newline): the merged marker still
        lands below it and the heading is not duplicated."""
        summary = "## Goal\nwork\n\n## Pruned Skills"
        out = _reinject_pruned_skill_markers(summary, ["pdf"])
        assert out.count("## Pruned Skills") == 1
        assert _skill_pruned_marker("pdf") in out

class TestProtectedSkillPrune:
    """Phase-1 prune must not demote a just-loaded skill (#32106)."""

    def _filler(self, n, start=0):
        out = []
        for i in range(n):
            role = "user" if (start + i) % 2 == 0 else "assistant"
            out.append({"role": role, "content": f"filler {start + i} " + "y" * 400})
        return out

    def test_recently_loaded_skill_survives_prune(self):
        c = _make_compressor()
        # skill loaded within the last 10 messages, but OUTSIDE the
        # protected tail count — without the guard it would be demoted.
        msgs = (
            self._filler(10)
            + _skill_view_pair("call_s", "fresh-skill")
            + self._filler(6, start=10)
        )
        result, _ = c._prune_old_tool_results(msgs, protect_tail_count=4)
        skill_row = result[11]
        assert skill_row["content"].startswith("# fresh-skill instructions")
        assert SKILL_PRUNED_MARKER_PREFIX not in skill_row["content"]

    def test_pressure_demotion_overrides_skill_protection(self):
        """Pass-4 must still demote protected skill bodies (#61932 guard).

        The round is settled by an assistant answer: an *unread* skill_view round is spared instead
        (the #137105 protection), which is a different path from the skill guard this test pins.
        """
        c = _make_compressor()
        msgs = (
            self._filler(2)
            + _skill_view_pair("call_s", "fresh-skill", size=60000)
            + [
                {"role": "assistant", "content": "Read the skill."},
                {"role": "user", "content": "active ask"},
            ]
        )
        # Tiny token budget → protected region exceeds the soft ceiling and
        # the pressure pass must reclaim the skill body despite protection.
        result, pruned = c._prune_old_tool_results(
            msgs, protect_tail_count=4, protect_tail_tokens=100
        )
        skill_row = result[3]
        assert pruned >= 1
        assert _skill_pruned_marker("fresh-skill") in skill_row["content"]

class TestMarkerSurvivesRealCompress:
    """P2 layer: markers survive a real compress() with a mocked aux LLM."""

    def _mock_response(self, text):
        response = MagicMock()
        response.choices = [MagicMock()]
        response.choices[0].message.content = text
        return response

    def _messages_with_pruned_skill_in_middle(self):
        """Transcript whose compressed middle carries a prune marker row."""
        pruned_row_content = (
            "[skill_view] name=pdf (48,201 chars) " + _skill_pruned_marker("pdf")
        )
        msgs = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "Build the PDF report"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_pdf",
                    "type": "function",
                    "function": {
                        "name": "skill_view",
                        "arguments": '{"name":"pdf"}',
                    },
                }],
            },
            {"role": "tool", "tool_call_id": "call_pdf", "content": pruned_row_content},
            {"role": "assistant", "content": "Loaded the skill, working."},
            {"role": "user", "content": "continue"},
            {"role": "assistant", "content": "more work " + "z" * 500},
            {"role": "user", "content": "latest ask"},
            {"role": "assistant", "content": "ack"},
        ]
        return msgs

    def _summary_text_of(self, result):
        for msg in result:
            if ContextCompressor.classify_summary_content(msg.get("content")):
                return msg["content"]
        raise AssertionError(f"no summary message found in {result!r}")

    def test_marker_reinjected_when_summarizer_drops_it(self):
        c = _make_compressor(protect_first_n=1, protect_last_n=2)
        msgs = self._messages_with_pruned_skill_in_middle()
        drop_response = self._mock_response(
            "## Goal\nBuild the PDF report.\n\n## Completed Actions\n"
            "1. Loaded some skills and worked on the report."
        )
        with (
            patch.object(c, "_find_tail_cut_by_tokens", return_value=9),
            patch(
                "agent.context_compressor.call_llm", return_value=drop_response
            ) as mock_call,
        ):
            result = c.compress(msgs, force=True)
        assert mock_call.called
        summary_text = self._summary_text_of(result)
        assert _skill_pruned_marker("pdf") in summary_text
        # Stored iterative-update state carries the marker too.
        assert _skill_pruned_marker("pdf") in c._previous_summary

    @pytest.mark.parametrize("field, undecodable", [
        pytest.param("arguments", _DEEP_JSON, id="deep-arguments"),
        pytest.param("arguments", _OVERSIZED_INTEGER_JSON, id="oversized-integer-arguments"),
        pytest.param("result", _DEEP_JSON, id="deep-result"),
        pytest.param("result", _OVERSIZED_INTEGER_JSON, id="oversized-integer-result"),
    ])
    def test_json_past_decoder_limits_keeps_other_skill_evidence(self, field, undecodable):
        """JSON the decoder refuses (not only malformed JSON) reads as no fields: compaction still runs, and
        the valid skill loads around that row keep their verdicts."""
        c = _make_compressor(protect_first_n=1, protect_last_n=2)
        msgs = self._messages_with_pruned_skill_in_middle()
        odd = _skill_view_pair("call_odd", "odd")
        if field == "arguments":
            odd[0]["tool_calls"][0]["function"]["arguments"] = undecodable
        else:
            odd[1]["content"] = undecodable
        failed = _skill_view_pair("call_nope", "nope")
        failed[1]["content"] = json.dumps({"success": False, "error": "Skill 'nope' not found."})
        msgs[4:4] = odd + failed
        with (
            patch.object(c, "_find_tail_cut_by_tokens", return_value=len(msgs)),
            patch("agent.context_compressor.call_llm", return_value=self._mock_response("## Goal\nReport.")),
        ):
            result = c.compress(msgs, force=True)
        summary_text = self._summary_text_of(result)
        assert _skill_pruned_marker("pdf") in summary_text
        assert (_skill_pruned_marker("odd") in summary_text) == (field == "result")
        assert _skill_pruned_marker("nope") not in summary_text

    @pytest.mark.parametrize("prefix, suffix", [('{"a":', "}"), ("[", "]")])
    def test_deep_raw_result_survives_excerpt_spill_and_archive_paging(self, prefix, suffix):
        from agent.context_compressor_prune import tool_output_text
        from tools.results import _pageable_text, pageable_archive_text

        # The decoder can accept arrays whose indented form grows quadratically.
        depth = 256 if prefix == "[" else 100_000
        raw = prefix * depth + "0" + suffix * depth
        assert tool_output_text("terminal", raw) == raw
        assert _pageable_text(raw).content == raw
        page, wrapped = pageable_archive_text(raw, "result.json", 200)
        assert wrapped and page.replace("\n", "") == raw
        assert pageable_archive_text("[1,2]", "result.json", 200) == ("[\n  1,\n  2\n]", False)

    def test_failed_summary_lists_files_from_deeply_nested_arguments(self):
        """Arguments that decode but nest past Python's recursion limit still reach the local fallback
        summary, whose file list keeps document order and stops at 12."""
        c = _make_compressor(protect_first_n=1, protect_last_n=2)
        msgs = self._messages_with_pruned_skill_in_middle()
        nested = '{"a":' * 3_000 + '{"file_path": "/p/4"}' + "}" * 3_000
        rest = json.dumps([f"/p/{i}" for i in range(6, 20)])
        odd = _skill_view_pair("call_odd", "odd")
        odd[0]["tool_calls"][0]["function"]["arguments"] = (
            '{"path": "/p/0", "items": ["see /p/1, then /p/2", {"workdir": "/p/3"}], '
            f'"nested": {nested}, "output_path": "/p/5", "rest": {rest}}}'
        )
        msgs[2:2] = odd
        with (
            patch.object(c, "_find_tail_cut_by_tokens", return_value=len(msgs)),
            patch("agent.context_compressor.call_llm", side_effect=RuntimeError("summary outage")),
        ):
            result = c.compress(msgs, force=True)
        files = self._summary_text_of(result).split("## Relevant Files\n")[1].split("\n\n")[0]
        assert files.splitlines() == [f"- /p/{i}" for i in range(12)]

    def test_marker_survives_iterative_recompression(self):
        """Markers in a rehydrated handoff summary survive iterative rewrites.

        On re-compression the previous handoff (carrying the marker) is
        rehydrated into ``_previous_summary``; even when the summarizer's
        iterative update drops the marker, re-injection restores it.
        """
        c = _make_compressor(protect_first_n=1, protect_last_n=2)
        prior_handoff = (
            SUMMARY_PREFIX
            + "\n\n## Goal\nOld work.\n\n## Pruned Skills\n"
            + _skill_pruned_marker("pdf")
        )
        msgs = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": prior_handoff},
        ] + [
            {"role": "assistant" if i % 2 == 0 else "user", "content": f"turn {i} " + "q" * 300}
            for i in range(8)
        ]
        drop_response = self._mock_response("## Goal\nNext task in flight.")
        with (
            patch.object(c, "_find_tail_cut_by_tokens", return_value=8),
            patch("agent.context_compressor.call_llm", return_value=drop_response),
        ):
            result = c.compress(msgs, force=True)
        summary_text = self._summary_text_of(result)
        assert _skill_pruned_marker("pdf") in summary_text

    def test_slash_invoked_skill_is_marked_and_quoted_as_typed(self):
        """A /skill turn carries its body inline: compaction lists the skill for reload and quotes only what
        the user typed, never the skill body as "the user's actual words"."""
        from agent.skill_commands import _build_skill_message
        note = ('[IMPORTANT: The user has invoked the "probe-inv" skill, indicating they want '
                "you to follow its instructions. The full skill content is loaded below.]")
        body = "RULE: include INV-HERON.\n" + "skill body prose. " * 600
        invocation = _build_skill_message({"name": "probe-inv", "content": body}, Path("/skills/probe-inv"), note,
                                          user_instruction="remember PLUM-77")
        # A gateway auto-load turn whose skill lists supporting files: the request follows those blocks.
        auto = _build_skill_message(
            {"name": "gw-skill", "content": "gateway skill body", "linked_files": {"references": ["references/gw.md"]},
             "setup_needed": True, "setup_note": "First setup step.\nSecond setup step."},
            Path("/skills/gw-skill"),
            '[IMPORTANT: The "gw-skill" skill is auto-loaded. Follow its instructions for this session.]',
        ) + "\n\nhello from the gateway"
        c = _make_compressor(protect_first_n=1, protect_last_n=2, tail_mode="lean")
        msgs = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "start"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": auto},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": invocation},
            {"role": "assistant", "content": "INV-HERON noted. " + "w" * 400},
            {"role": "user", "content": "continue " + "c" * 400},
            {"role": "assistant", "content": "more work " + "z" * 500},
            {"role": "user", "content": "latest ask"},
            {"role": "assistant", "content": "ack"},
        ]
        with (
            patch.object(c, "_find_tail_cut_by_tokens", return_value=9),
            patch("agent.context_compressor.call_llm", return_value=self._mock_response("## Goal\nWork.")),
        ):
            result = c.compress(msgs, force=True)
        summary_text = self._summary_text_of(result)
        assert _skill_pruned_marker("probe-inv") in summary_text
        assert "/probe-inv remember PLUM-77" in summary_text
        assert "skill body prose" not in summary_text
        assert "scripts/foo.js" not in summary_text  # the scaffold footer's example path is not session work
        assert _skill_pruned_marker("gw-skill") in summary_text
        assert "> hello from the gateway" in summary_text and "references/gw.md" not in summary_text


class TestReinjectionBoundsAndRedaction:
        # The cap is applied at the collection sites in _generate_summary /
        # _build_static_fallback_summary; the helper itself is mechanical.

    def test_reinjection_block_is_redacted(self, monkeypatch):
        import agent.redact as redact_mod

        # force=True redaction must win even when redaction is disabled.
        monkeypatch.setattr(redact_mod, "_REDACT_ENABLED", False, raising=False)
        secret = "ghp_" + "a1B2" * 6
        out = _reinject_pruned_skill_markers("body", [f"x {secret}"])
        assert secret not in out
