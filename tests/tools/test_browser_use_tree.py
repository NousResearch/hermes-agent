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
    diff = tree.tree_diff(lines, tree.tree_lines(page))
    assert diff.splitlines()[1:] == ['+ checkbox "Gift wrap" checked=true [ref=60]', '- checkbox "Gift wrap" [ref=60]']
    assert "3 lines unchanged" in diff

    # Order and repeats are changes too: a re-sorted list or one more copy of a row never reads "unchanged".
    rows = ['link "a" [ref=1]', 'link "b" [ref=2]', 'StaticText "x"']
    assert "unchanged since" not in tree.tree_diff(rows, list(reversed(rows)))
    assert tree.tree_diff(rows, rows + ['StaticText "x"']).splitlines()[1:] == ['+ StaticText "x"']


def test_install_keeps_a_helper_the_agent_defined_in_its_workspace():
    def mine(*_a, **_k):
        return "agent's own"

    helpers = types.SimpleNamespace(cdp=lambda *a, **k: {}, page_info=dict, click_at_xy=lambda x, y: None,
                                    read_tree=mine)
    tree.install(helpers)
    assert helpers.read_tree is mine
    assert callable(helpers.click_ref) and callable(helpers.fill_ref)
