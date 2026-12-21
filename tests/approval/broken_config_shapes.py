"""Broken ``config.yaml`` shapes shared by the tool-dispatch and terminal-guard fail-closed tests (#173731).

Each ``MAY_DECLARE`` prefix is valid YAML that loads as ``approvals.tools == {"terminal": "deny"}``; the tests
append :data:`TYPO`, an unrelated syntax error, so the loader serves defaults and only the raw text is left.
Each ``STOCK`` prefix is valid YAML with no ``approvals.tools``, whose ``tools`` keys belong to Tool Search,
an MCP server or block-scalar text.
"""

TYPO = "model: [unterminated\n"
POLICY = {"terminal": "deny"}

MAY_DECLARE = {
    # Astra e0e6f4d 1: a quoted scalar's continuation line reads like a block-scalar header.
    "quoted-scalar-then-header": 'approvals:\n  note: "abc\nexample: |\n    end"\n  tools:\n    terminal: deny\n',
    # Astra e0e6f4d 2: a compact sequence mapping's block scalar ends at its sibling key, which anchors the policy.
    "compact-sequence-anchor": (
        "entries:\n  - description: |\n      ordinary text\n    policy: &p\n      tools:\n        terminal: deny\n"
        "approvals: *p\n"),
    # ...and the same two under a stock parent, where only the uncertainty (or the anchor) can block.
    "quoted-scalar-reads-as-tool-search": 'approvals:\n  note: "abc\ntools: x"\n  tools:\n    terminal: deny\n',
    "quoted-scalar-reads-as-mcp-servers": "approvals:\n  note: 'abc\nmcp_servers: x'\n  tools:\n    terminal: deny\n",
    "compact-sequence-anchor-under-mcp-servers": (
        "mcp_servers:\n  - description: |\n      ordinary text\n    policy: &p\n      tools:\n        terminal: deny\n"
        "approvals: *p\n"),
    "compact-sequence-empty-block-scalar-anchor": (
        "mcp_servers:\n  - description: |\n    policy: &p\n      tools:\n        terminal: deny\napprovals: *p\n"),
    # Opus 2c: inside a multi-line quoted flow scalar, an apparent full-line comment or block-scalar header.
    "flow-single-quote-comment": "{x: 'abc\n# ', approvals: {tools: {terminal: deny}}}\n",
    "flow-double-quote-comment": '{x: "abc\n# ", approvals: {tools: {terminal: deny}}}\n',
    "flow-single-quote-header": "{x: 'abc\n  def: |\n    ', approvals: {tools: {terminal: deny}}}\n",
    "flow-double-quote-header": '{x: "abc\n  def: >\n    ", approvals: {tools: {terminal: deny}}}\n',
}

STOCK = {
    "block-scalar-text": "agent:\n  system_prompt: |-\n    Use tools: sparingly.\n    tools: [none\n",
    "compact-sequence-block-scalar": (
        "agent:\n  notes:\n    - text: >\n        tools: a note\n      tag: x\n"
        "mcp_servers:\n  gh:\n    command: gh-mcp\n    tools:\n      include: [list_issues]\n"),
}


def assert_valid_prefix(prefix: str, *, declares: bool) -> None:
    """*prefix* loads (as the intended policy when *declares*), and the appended typo breaks it."""
    import hermes_yaml

    loaded = hermes_yaml.safe_load(prefix)
    assert isinstance(loaded, dict)
    approvals = loaded.get("approvals") or {}
    if declares:
        assert approvals.get("tools") == POLICY
    else:
        assert "tools" not in approvals
    try:
        hermes_yaml.safe_load(prefix + TYPO)
    except hermes_yaml.YAMLError:
        return
    raise AssertionError("the typo must make the file unparseable")
