"""read_tree()/click_ref()/fill_ref(): the text accessibility tree browser_exec adds to browser-harness."""

import types

from tools import browser_use_tree as tree


def _node(nid, role, name="", parent=None, children=(), backend=None, ignored=False, props=()):
    node = {"nodeId": nid, "role": {"value": role}, "name": {"value": name}, "childIds": list(children),
            "ignored": ignored, "properties": [{"name": k, "value": {"value": v}} for k, v in props]}
    if parent:
        node["parentId"] = parent
    if backend:
        node["backendDOMNodeId"] = backend
    return node


def test_tree_lists_actionable_refs_and_rereads_return_only_changes():
    page = [
        _node("1", "RootWebArea", "Shop", children=["2", "3", "4", "6"]),
        _node("2", "heading", "Results", parent="1", props=[("level", 1)]),
        _node("3", "generic", "", parent="1", ignored=True),
        _node("4", "button", "Buy", parent="1", children=["5"], backend=40),
        _node("5", "StaticText", "Buy", parent="4"),
        _node("6", "checkbox", "Gift wrap", parent="1", backend=60),
    ]
    lines = tree.tree_lines(page)
    assert lines == ['RootWebArea "Shop"', 'heading "Results" h1', 'button "Buy" [ref=40]',
                     'checkbox "Gift wrap" [ref=60]']

    page[-1]["properties"] = [{"name": "checked", "value": {"value": "true"}}]
    diff = tree.tree_diff(tree.remember(lines), tree.tree_lines(page))
    assert diff.splitlines()[1:] == ['+ checkbox "Gift wrap" checked=true [ref=60]', "- 1 old lines"]
    assert "3 lines unchanged" in diff

    # Order and repeats are changes too: a re-sorted list or one more copy of a row never reads "unchanged".
    rows = ['link "a" [ref=1]', 'link "b" [ref=2]', 'StaticText "x"']
    assert "unchanged since" not in tree.tree_diff(tree.remember(rows), list(reversed(rows)))
    assert tree.tree_diff(tree.remember(rows), rows + ['StaticText "x"']).splitlines()[1:] == ['+ StaticText "x"']
    assert tree.tree_diff(tree.remember(rows), rows[:1]).splitlines()[1:] == ["- 2 old lines, refs gone: 2"]


def test_a_read_keeps_field_values_off_the_disk_and_apart_per_conversation(tmp_path, monkeypatch):
    """The vault may have filled the field: the state file must not hold its value, nor another chat's page."""
    def field(value):
        return {"nodes": [{**_node("1", "textbox", "Card", backend=7), "value": {"value": value}}]}

    page = field("4111 1111 1111 1111")
    helpers = types.SimpleNamespace(cdp=lambda method, **_k: page if method.endswith("getFullAXTree") else {},
                                    page_info=lambda: {"url": "https://shop.test/?token=tok123"})
    read_tree = tree.make_helpers(helpers)["read_tree"]
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("BH_AGENT_WORKSPACE", str(workspace))
    monkeypatch.setenv("BH_OWNER", "chat-a")
    assert read_tree() == "textbox \"Card\" value='(card number ending 1111)' [ref=7]"
    page = field("482913")
    assert read_tree().splitlines()[1:] == ["= textbox \"Card\" value='482913' [ref=7]"]  # a new value is never "unchanged"
    saved = "".join(p.read_text(encoding="utf-8") for p in workspace.iterdir())
    assert saved and not any(secret in saved for secret in ("4111", "482913", "tok123"))
    monkeypatch.setenv("BH_OWNER", "chat-b")
    assert read_tree() == "textbox \"Card\" value='482913' [ref=7]"


def test_install_keeps_a_helper_the_agent_defined_in_its_workspace():
    def mine(*_a, **_k):
        return "agent's own"

    helpers = types.SimpleNamespace(cdp=lambda *a, **k: {}, page_info=dict, click_at_xy=lambda x, y: None,
                                    read_tree=mine)
    tree.install(helpers)
    assert helpers.read_tree is mine
    assert callable(helpers.click_ref) and callable(helpers.fill_ref)
