"""Sub-agent prompt building, tolerant JSON parsing and the deterministic fallback."""

from __future__ import annotations

from plugins.memagent import curator


def test_parse_strips_markdown_fences() -> None:
    raw = '```json\n{"goal": "ship it", "add": []}\n```'

    assert curator.parse_response(raw) == {"goal": "ship it", "add": []}


def test_parse_ignores_trailing_prose() -> None:
    raw = 'Here you go: {"goal": "x"} — hope that helps.'

    assert curator.parse_response(raw) == {"goal": "x"}


def test_parse_prose_only_is_empty() -> None:
    assert curator.parse_response("Nothing to remember this turn.") == {}


def test_normalize_drops_malformed_folds() -> None:
    result = curator.normalize({
        "fold": [{"ids": ["t1"]}, {"ids": ["t2", "t3"], "summary": "merged"}],
        "unknown": "ignored",
    })

    assert result["fold"] == [{"ids": ["t2", "t3"], "subproblem": "", "summary": "merged"}]
    assert "unknown" not in result


def test_normalize_caps_list_sizes() -> None:
    result = curator.normalize({"project": [{"text": f"fact {i}"} for i in range(20)]})

    assert len(result["project"]) == 8


def test_fallback_operations_record_one_resolved_thought() -> None:
    result = curator.fallback_operations(
        "Fix the flaky test\nsecond line",
        "Pinned the clock in the fixture.\nmore detail",
        turn=4,
    )

    assert result["add"][0]["subproblem"] == "Fix the flaky test"
    assert result["add"][0]["outcome"] == "Pinned the clock in the fixture."
    assert result["add"][0]["status"] == "resolved"


def test_fallback_is_empty_without_text() -> None:
    assert curator.fallback_operations("", "only an answer", turn=1) == {"add": []}


def test_build_messages_keeps_the_turn_bounded() -> None:
    messages = curator.build_messages(
        goal="g",
        thoughts=[],
        project_entries=[],
        user_message="u" * 5000,
        assistant_response="a" * 5000,
        turn_digest="tool: " + "x" * 5000,
    )

    assert messages[0]["role"] == "system"
    assert "TURN:" in messages[1]["content"]
    assert len(messages[1]["content"]) < 5500


def test_digest_history_truncates_each_message() -> None:
    digest = curator.digest_history(
        [{"role": "tool", "content": "y" * 1000}], limit=5, per_message=50)

    assert digest.startswith("tool: ")
    assert len(digest) < 80


def test_normalize_drops_placeholders_small_models_copy() -> None:
    result = curator.normalize({
        "goal": "one line, or empty",
        "add": [{"subproblem": "...", "outcome": "x"},
                {"subproblem": "Fix the parser", "outcome": "green"}],
        "project": [{"kind": "fact", "text": "..."},
                    {"kind": "fact", "text": "Tests use pytest"}],
        "global": [{"kind": "fact", "text": "   "}],
    })

    assert result["goal"] == ""
    assert [item["subproblem"] for item in result["add"]] == ["Fix the parser"]
    assert [item["text"] for item in result["project"]] == ["Tests use pytest"]
    assert result["global"] == []
