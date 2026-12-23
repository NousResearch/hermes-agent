"""Tests for acp_adapter.permissions: the approval card an editor shows."""

from acp_adapter.permissions import _build_permission_options, _build_permission_tool_call


def test_card_offers_every_scope_the_gate_honours():
    """allow_session=False collapses the editor menu to once/deny: Hermes discards any broader scope for the
    protected agent-instruction gate, so "Allow for session" would re-prompt on the next write (#81887)."""
    def ids(**kw):
        return [option.option_id for option in _build_permission_options(**kw)]

    assert ids(allow_permanent=True) == ["allow_once", "allow_session", "allow_always", "deny", "deny_always"]
    assert ids(allow_permanent=False, allow_session=False) == ["allow_once", "deny"]


def test_card_names_the_command_and_has_its_own_id():
    first, second = (_build_permission_tool_call("git push --force", "rewrites remote history") for _ in range(2))
    assert (first.kind, first.status) == ("execute", "pending")
    assert first.raw_input == {"command": "git push --force", "description": "rewrites remote history"}
    assert "$ git push --force" in first.content[0].content.text and "rewrites remote history" in first.title
    assert first.tool_call_id != second.tool_call_id
