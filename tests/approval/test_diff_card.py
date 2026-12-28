"""The generic diff card's shared helpers: unified diff, secret masking before cutting, and the
head / tail cap with its ``partial`` flag."""

from approval import diff_card


def test_a_changed_value_becomes_a_unified_diff():
    field = diff_card.diff_field("prompt", "Prompt", "line one\nline two", "line one\nline three")
    assert field["format"] == "diff" and field["partial"] is False
    assert "-line two" in field["diff"] and "+line three" in field["diff"]
    assert field["before"] == "line one\nline two" and field["after"] == "line one\nline three"


def test_a_secret_is_masked_before_the_diff_is_cut(monkeypatch):
    secret = "sk-" + "a" * 48
    monkeypatch.setattr(diff_card, "FILE_DIFF_MAX_CHARS", 24)
    field = diff_card.diff_field("prompt", "Prompt", f"key {secret}", f"key {secret}x")
    assert field["partial"] is True
    assert "sk-aaaa" not in field["diff"]


def test_no_diff_falls_back_to_code_values():
    assert diff_card.diff_field("prompt", "Prompt", "same", "same")["format"] == "code"
    big = "x" * (diff_card.MAX_DIFF_CHARS + 1)
    assert diff_card.diff_field("prompt", "Prompt", big, big + "y")["format"] == "code"


def test_redact_card_masks_metadata_and_text_fields_but_not_the_masked_diff():
    card = {"title": "Change sk-" + "b" * 48, "summary": "why", "icon": "watch",
            "fields": [{"key": "prompt", "label": "Prompt", "format": "diff",
                        "before": "sk-" + "c" * 48, "after": "sk-" + "d" * 48, "diff": "kept as built"}],
            "facts": [{"label": "Note", "value": "sk-" + "e" * 48}]}
    out = diff_card.redact_card(card)
    assert "sk-bbbb" not in out["title"] and "sk-cccc" not in out["fields"][0]["before"]
    assert out["fields"][0]["diff"] == "kept as built"
    assert "sk-eeee" not in out["facts"][0]["value"]
