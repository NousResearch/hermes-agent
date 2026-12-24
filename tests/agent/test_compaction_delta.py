"""Iterative compaction writes only what changed and code merges it (#169875)."""

from agent.compaction_delta import CHANGES_HEADING, PreviousSummary
from agent.context_compressor import ContextCompressor
from tests.fakes.fake_llm_provider import Text

_PREVIOUS = """## Historical Task Snapshot
User asked: fix the parser

## Goal
Fix the parser in src/parse.py

## Constraints & Preferences
- Never push to main without review

## Completed Actions
1. READ src/parse.py:10 — found `==` [tool: read_file]
2. PATCH src/parse.py:12 — changed to `!=` [tool: patch]
3. TEST pytest tests/test_parse.py — 3/3 pass [tool: terminal]

## Critical Context
- Release branch is rel/2026-12, commit 4e1f0c2a9b

## Anchor Index (mechanically extracted, exact)
- files: src/parse.py

## User Messages (verbatim, newest first)
> fix the parser, never push to main without review"""

_REPLY = """## Historical Task Snapshot
User asked: document the parser fix

## Goal
Fix and document the parser

## Completed Actions
4. WRITE docs/parse.md — documented the fix [tool: write_file]

## Anchor Index (mechanically extracted, exact)
- files: a list the summarizer rewrote

## Changes to Previous Entries
DROP E4
REPLACE E5: - Release branch is rel/2026-12, commit 4e1f0c2a9b, tagged v1.4.0"""


def _compressor(fake_llm):
    return ContextCompressor(
        model="test/model", config_context_length=100_000, provider="custom", base_url=fake_llm.base_url,
        api_key="sk-fake-test", quiet_mode=True, tail_mode="lean",
    )


def test_update_reply_with_only_changes_keeps_every_entry_it_does_not_name(fake_llm):
    compressor = _compressor(fake_llm)
    compressor._previous_summary = _PREVIOUS
    fake_llm.push_aux(Text(_REPLY))
    assert compressor._generate_summary([{"role": "user", "content": "document the parser fix"}]) is not None

    system, *_turns, user = fake_llm.aux_requests()[0]["messages"]
    assert CHANGES_HEADING in system["content"]
    assert "[E1|" in user["content"] and "[E4|" in user["content"]  # list entries carry ids, state sections do not
    assert "] User asked: fix the parser" not in user["content"]

    merged = compressor._previous_summary
    for kept in ("- Never push to main without review", "1. READ src/parse.py:10", "2. PATCH src/parse.py:12"):
        assert kept in merged
    assert "3. TEST pytest" not in merged  # DROP E4
    assert "tagged v1.4.0" in merged and merged.count("rel/2026-12") == 1  # REPLACE E5
    assert "4. WRITE docs/parse.md" in merged and "Fix and document the parser" in merged
    assert "Fix the parser in src/parse.py" not in merged  # a state section is replaced whole


def test_code_built_sections_come_from_the_new_turns_never_from_the_reply_or_the_previous_summary(fake_llm):
    compressor = _compressor(fake_llm)
    compressor._previous_summary = _PREVIOUS
    fake_llm.push_aux(Text(_REPLY))
    compressor._generate_summary([{"role": "user", "content": "document the parser fix in docs/parse.md"}])

    user = fake_llm.aux_requests()[0]["messages"][-1]["content"]
    assert "- files: src/parse.py" in user and "] - files: src/parse.py" not in user  # shown, without an id
    merged = compressor._previous_summary
    assert merged.count("## Anchor Index (mechanically extracted, exact)") == 1 and "docs/parse.md" in merged
    assert "- files: src/parse.py" not in merged and "a list the summarizer rewrote" not in merged
    assert merged.count("## User Messages (verbatim, newest first)") == 1
    assert "> document the parser fix in docs/parse.md" in merged and "> fix the parser, never push" not in merged


def test_a_copied_entry_stays_once_and_a_copy_with_new_text_replaces_it():
    previous = PreviousSummary.parse(_PREVIOUS, (), 10_000)
    numbered = previous.numbered().splitlines()
    copied = "- " + next(line for line in numbered if "Never push" in line)  # also behind a bullet
    changed = next(line for line in numbered if "rel/2026-12" in line).replace("4e1f0c2a9b", "4e1f0c2a9b (tagged v1.4.0)")
    merged = previous.merge(f"## Constraints & Preferences\n{copied}\n\n## Critical Context\n{changed}\n[E99|3] - a new entry")
    assert merged.count("Never push to main without review") == 1 and "|" not in merged
    assert "commit 4e1f0c2a9b (tagged v1.4.0)" in merged and merged.count("rel/2026-12") == 1
    assert "- a new entry" in merged


def test_merge_holds_the_cap_and_trims_the_oldest_entries_of_the_largest_list():
    log = "\n".join(f"- step {n}: ran command number {n} with a long enough line" for n in range(40))
    previous = PreviousSummary.parse(
        f"## Constraints & Preferences\n- keep the user's rule\n\n## Detailed Session Log (oldest first)\n{log}", (), 150,
    )
    merged = previous.merge("## Detailed Session Log (oldest first)\n- step 40: the newest line\n\n## Changes to Previous Entries\n")
    assert PreviousSummary.parse(merged, (), 150).tokens <= 150
    assert "- keep the user's rule" in merged and "- step 40: the newest line" in merged
    assert "- step 0:" not in merged and "- step 39:" in merged


def test_cap_never_trims_the_users_standing_constraints():
    rules = "\n".join(f"- standing rule {n}: " + "never do this without asking first " * 4 for n in range(3))
    previous = PreviousSummary.parse(f"## Constraints & Preferences\n{rules}\n\n## Detailed Session Log (oldest first)\n- a\n- b", (), 20)
    merged = previous.merge("## Changes to Previous Entries\n")
    assert all(f"- standing rule {n}:" in merged for n in range(3)) and "- a" not in merged


def test_operations_read_only_ids_never_list_numbers_or_reasons():
    decisions = "\n".join(f"{n + 1}. decision {n}" for n in range(1, 9))  # list number = id + 1
    # Entry 9 holds a one-line ```span```, which opens no fence: "## Relevant Files" stays a section.
    previous = PreviousSummary.parse(f"## Key Decisions\n{decisions}\n```make lint``` passed\n\n## Relevant Files\n- a.py", (), 10_000)
    merged = previous.merge(
        "## Changes to Previous Entries:\n"
        "DROP E5, E6 — 3 sessions were deleted\n"
        "DROP [E7|4]: duplicate of E2\n"
        "- DROP E8 (superseded by E1)\n"
        "DROP E10\n"
        "DROP 2\n"
        "REPLACE 3: 3. a list number, not an id\n"
        "REPLACE E4: 5. decision 4, revised\n"
        "  with a second line\n"
    )
    kept = [f"{n + 1}. decision {n}" in merged for n in range(1, 9)]
    assert kept == [True, True, True, True, False, False, False, False]
    assert "5. decision 4, revised\n  with a second line" in merged and "a list number" not in merged
    assert "```make lint``` passed" in merged and "- a.py" not in merged


def test_a_state_section_replaces_every_copy_and_a_fenced_reply_still_merges():
    # A deterministic fallback nests the previous summary, so "## Goal" can appear twice.
    previous = PreviousSummary.parse(
        "## Goal\nOLD-GOAL\n\n## Previous Summary Snapshot\n- old line\n```\ncode\n```\n\n## Goal\nOLDER-GOAL", (), 10_000,
    )
    merged = previous.merge("```markdown\n## Goal\nNEW-GOAL\n\n## Changes to previous entries\nDROP E1\n```")
    assert merged.count("## Goal") == 1 and "NEW-GOAL" in merged and "OLD" not in merged
    assert "old line" not in merged and "code" not in merged  # the fenced block belongs to entry 1


def test_a_rehydrated_handoff_is_merged_once_not_stacked(fake_llm):
    from agent.context_compressor import SUMMARY_PREFIX

    compressor = _compressor(fake_llm)
    old = "OLD-HANDOFF-ENTRY unique continuity fact"
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": f"{SUMMARY_PREFIX}\n{old}"},
        {"role": "assistant", "content": "acknowledged"},
        {"role": "user", "content": "new turn"},
        {"role": "assistant", "content": "new work"},
        {"role": "user", "content": "latest request"},
    ]
    fake_llm.push_aux(Text("## Goal\nNEW-GOAL"))
    result = compressor.compress(messages, force=True)
    joined = "\n".join(str(m.get("content") or "") for m in result)
    assert joined.count(old) == 1 and "NEW-GOAL" in joined


def test_left_out_blockers_and_doubts_are_resolved_but_goal_stays():
    previous = PreviousSummary.parse(
        "## Goal\nShip it\n\n## Blocked\nCI red\n\n## Unverified / Working Hypotheses\nUNVERIFIED: cache stale", (), 10_000,
    )
    merged = previous.merge("## Active State\nCI green\n\n## Changes to Previous Entries\n")
    assert "Ship it" in merged and "CI green" in merged and "CI red" not in merged and "cache stale" not in merged
    junk = previous.merge("<tool_call>\n<function=terminal>\n</tool_call>")  # no section at all: nothing resolved
    assert junk.startswith("<tool_call>") and "CI red" in junk and "cache stale" in junk
