"""``/research`` keeps an editable brief per session: invalid domains never reach the tools, and
each approval is a numbered revision the history keeps."""

from hermes_cli.research_command import dispatch_research_command
from tools.research_brief import load_brief


def test_domain_edits_are_validated_and_approvals_are_versioned():
    sid = "cmd-test-session"
    assert dispatch_research_command(sid, "Where is rail freight growing?").prompt is None

    for bad in ("*.example.org", "user@docs.example.org", "docs.example.org:8443", "localhost"):
        result = dispatch_research_command(sid, f"set only {bad}")
        assert result.error, bad
    assert load_brief(sid).only == ()

    dispatch_research_command(sid, "set only https://Docs.Example.org/guide, docs.example.org")
    assert load_brief(sid).only == ("docs.example.org",)
    first = dispatch_research_command(sid, "approve")
    assert first.prompt and "revision 1" in first.prompt

    dispatch_research_command(sid, "set geography EU only")
    assert load_brief(sid).under_review  # an amendment pauses retrieval until approved again
    assert "revision 2" in dispatch_research_command(sid, "approve").prompt
    history = load_brief(sid).history
    assert [h["revision"] for h in history] == [1, 2] and history[0]["geography"] == ""
    assert dispatch_research_command(sid, "approve").error  # nothing left to approve
    assert dispatch_research_command(None, "anything").error
