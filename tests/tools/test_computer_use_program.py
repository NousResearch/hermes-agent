"""Real QuickJS plans only; no desktop device or backend required."""

import pytest

from tools.computer_use import program

pytestmark = pytest.mark.skipif(not program.available(), reason="requires quickjs-ng")


def test_plans_ordered_inputs_and_only_json_state_survives():
    row = {"index": 9, "role": "AXButton", "label": "Save 💾"}
    steps, state, output = program.evaluate(
        """
        globalThis.ephemeral = 1;
        state.button = find('saVE')[0];
        emit(find('button'));
        press(state.button.index); click(1,2); key('ctrl+a'); type('💾');
        drag(1,2,3,4); scroll('down',2); step({action:'right_click',element:9});
        """,
        [{**row, "private": "not exposed"}],
        {},
    )
    assert steps == [
        {"action": "click", "element": 9},
        {"action": "click", "coordinate": [1, 2]},
        {"action": "key", "keys": "ctrl+a"},
        {"action": "type", "text": "💾"},
        {"action": "drag", "from_coordinate": [1, 2], "to_coordinate": [3, 4]},
        {"action": "scroll", "direction": "down", "amount": 2},
        {"action": "right_click", "element": 9},
    ]
    assert output == [[row]]
    assert program.evaluate(
        "emit(state.button); emit([typeof ephemeral, typeof process, typeof fetch, typeof require])",
        [],
        state,
    ) == ([], {"button": row}, [row, ["undefined"] * 4])

@pytest.mark.parametrize(
    "source",
    [
        "throw Error('stop')",
        "Promise.resolve().then(() => press(2)); 0",
        "(async () => { throw Error('stop') })()",
        "queueMicrotask(() => press(2))",
        "void (async () => { throw Error('stop') })()",
        "void Function('return as' + 'ync () => { throw 0 }')()()",
        "void Array.fromAsync([])",
        "void import('missing')",
        "drag([[1], [2,3,4]])",
        "while(true) {}",
        "new ArrayBuffer(128 << 20)",
        "(function recur() { recur() })()",
        "state.self = state",
        "state.bad = undefined",
        "state.bad = Infinity",
        "state = []",
        "state.big = 'x'.repeat(100000)",
        "emit('x'.repeat(100000))",
        "step(null)",
        "for(let i = 0; i < 16; i++) press(i)",
    ],
)
def test_errors_discard_the_whole_plan(source):
    state = {"n": 1}
    with pytest.raises(ValueError):
        program.evaluate("state.n++; press(1); " + source, [], state)
    assert state == {"n": 1}


def test_literal_async_is_data_not_a_deferred_action():
    assert program.evaluate("type('async') // async", [], {})[0] == [{"action": "type", "text": "async"}]


def test_full_batch_and_untrusted_labels():
    label = "'); throw Error('not code'); //"
    steps, _, output = program.evaluate(
        "for(let i=0; i<16; i++) press(i); emit(elements[0].label)",
        [{"index": 1, "role": "text", "label": label}],
        {},
    )
    assert [step["element"] for step in steps] == list(range(16))
    assert output == [label]

@pytest.fixture
def notebook():
    runtime = program.Runtime()
    try:
        yield runtime
    finally:
        runtime.close()


def test_notebook_keeps_closures_but_reloads_host_snapshot(notebook):
    target = {"pid": 2, "window_id": 4, "app": "Editor"}
    row = {"index": 9, "role": "button", "label": "Save", "bounds": [2, 4, 6, 8]}
    assert notebook.evaluate(
        """
        var count = (() => { let n = 0; return () => ++n })();
        function save() { press(find(/SAVE/ig)[0].index) }
        state.n = count(); click(1, 2); verify(/done/im);
        """, [], {}, windows=[], target=None,
    ) == ([{"action": "click", "coordinate": [1, 2]}], {"n": 1}, [])
    assert notebook.verify_pattern == ("done", "im")
    assert notebook.evaluate(
        """
        save(); emit(count(), state.n, target, windows, ax === elements,
                     tree.includes('Save'), find('save'));
        """, [row], {"n": 42}, windows=[target], target=target,
    ) == ([{"action": "click", "element": 9}], {"n": 42}, [2, 42, target, [target], True, True, [row]])
    assert notebook.verify_pattern is None
    notebook.close()
    assert notebook.evaluate("emit(typeof count)", [], {}, windows=[], target=None) == ([], {}, ["undefined"])


def test_wait_never_infers_uniqueness_from_a_notebook_prefix():
    from tools.computer_use.backend import UIElement
    from tools.computer_use.tool import _NOTEBOOK_ROWS, _unique_wait_label

    rows = [UIElement(i, "button", "Ready" if i == 0 else "Other") for i in range(_NOTEBOOK_ROWS)]
    assert _unique_wait_label(rows, "Ready")
    assert not _unique_wait_label(rows, "Rea")
    assert not _unique_wait_label(rows + [UIElement(len(rows), "button", "Other")], "Ready")
    rows[-1].label = "Ready"
    assert not _unique_wait_label(rows, "Ready")
    label = "A" * 120
    rows[0].label, rows[-1].label = label + " extra", label
    assert not _unique_wait_label(rows, label)
    assert _unique_wait_label(rows[-1:], label)


def test_wait_label_belongs_only_to_its_yield(notebook):
    program_text = 'live(function*(){yield refresh("Ready"); emit(tree); yield refresh()})'
    notebook.evaluate(program_text, [], {}, windows=[], target=None)
    assert notebook.wait_label == "Ready"
    rows = [{"index": 3, "role": "button", "label": "Ready"}]
    notebook.resume(rows, {}, windows=[], target=None)
    assert notebook.pending and notebook.wait_label is None
    assert notebook.resume([], {}, windows=[], target=None)[2] == ["- [3] button Ready"]
    for call, message in [('yield refresh(" ")', 'label'), ('refresh("Ready")', 'use yield'),
                          ('yield refresh("x".repeat(121))', '120 characters')]:
        with pytest.raises(ValueError, match=message):
            notebook.evaluate('live(function*(){click(1,2);' + call + '})', [], {}, windows=[], target=None)


@pytest.mark.parametrize("label", ["North", "South", "Unknown"])
def test_live_generator_resumes_once_with_new_rows_and_no_prefix_replay(notebook, label):
    code = """
        live(function*(){
            const before = tree;
            state.visits = (state.visits || 0) + 1;
            press(1);
            const rows = yield refresh();
            emit(before, tree, rows === ax, ax === elements);
            const hit = find(/North|South/);
            if (hit.length === 1) press(hit[0].index);
        });
    """
    rows = [{"index": 1, "role": "button", "label": "Reveal"}]
    steps, state, _ = notebook.evaluate(code, rows, {}, windows=[], target=None)
    assert notebook.pending and steps == [{"action": "click", "element": 1}]
    fresh = [{"index": 7, "role": "button", "label": label}]
    steps, state, output = notebook.resume(fresh, state, windows=[], target=None)
    assert not notebook.pending and state == {"visits": 1}
    assert output == ["- [1] button Reveal", f"- [7] button {label}", True, True]
    assert steps == ([] if label == "Unknown" else [{"action": "click", "element": 7}])
    with pytest.raises(ValueError, match="continuation"):
        notebook.resume(fresh, state, windows=[], target=None)


def test_notebook_queues_window_and_pointer_actions(notebook):
    steps, _, _ = notebook.evaluate(
        """
        shot(); refresh(); bind(2,4); move(1,2); double(3,4); wait(125);
        drag([[1,2],[3,4]]); drag(1,2,3,4,5,6); drag([[1,2],[3,4],[5,6]]);
        """, [], {}, windows=[], target=None,
    )
    assert steps == [
        {"action": "bind", "pid": 2, "window_id": 4},
        {"action": "move", "coordinate": [1, 2]},
        {"action": "double_click", "coordinate": [3, 4]},
        {"action": "wait", "seconds": 0.125},
        {"action": "drag", "from_coordinate": [1, 2], "to_coordinate": [3, 4]},
        {"action": "drag", "path": [[1, 2], [3, 4], [5, 6]]},
        {"action": "drag", "path": [[1, 2], [3, 4], [5, 6]]},
    ]


def test_notebook_no_implicit_actions_from_previous_cells(notebook):
    def cell(code):
        return notebook.evaluate(code, [], {}, windows=[], target=None)

    cell("""
        var stale = click;
        var inject = () => type('stale');
        click = inject; globalThis.press = inject; Array.prototype.push = inject;
        Object.prototype.toJSON = inject; JSON.stringify = inject;
        try { Object.defineProperty(globalThis, 'state', {set: inject}) } catch {}
        try { Object.defineProperty(Array.prototype, '0', {set: inject}) } catch {}
    """)
    assert cell("shot()") == ([], {}, [])
    assert cell("click(1,2); press(3)")[0] == [
        {"action": "click", "coordinate": [1, 2]}, {"action": "click", "element": 3},
    ]
    with pytest.raises(ValueError):
        cell("stale(1,2)")
    for code in ["while (true) {}", "drag(1,2,3)", "emit({get a(){ click(1,2) }})", "throw 1"]:
        with pytest.raises(ValueError):
            cell("verify(/x/); press(3); " + code)
        assert notebook.verify_pattern is None
        assert cell("refresh()") == ([], {}, [])


@pytest.mark.parametrize("install", [
    "Object.setPrototypeOf(globalThis, {get userValue(){ press(1) }})",
    "Object.defineProperty(globalThis, 'userValue', {get(){ press(1) }})",
])
def test_global_accessors_cannot_run_in_later_cells(notebook, install):
    with pytest.raises(ValueError):
        notebook.evaluate(install, [], {}, windows=[], target=None)
    assert notebook.evaluate("emit(typeof userValue)", [], {}, windows=[], target=None) == (
        [], {}, ["undefined"],
    )


def test_iterator_prototypes_cannot_intercept_later_notebook_calls(notebook):
    notebook.evaluate("""
        Object.getPrototypeOf([][Symbol.iterator]()).next = () => {
            type('stale'); return {done:true};
        };
    """, [], {}, windows=[], target=None)
    assert notebook.evaluate("emit([...ax])", [], {}, windows=[], target=None) == ([], {}, [[]])


def test_lost_post_input_frame_disarms_target_not_committed_js():
    from tools.computer_use import tool
    from tools.computer_use.cua_backend import CuaDriverBackend

    backend = CuaDriverBackend()
    book = backend.notebook
    parent = {"pid": 2, "window_id": 4, "app": "Editor", "title": "Records"}
    try:
        book.runtime.evaluate("var w = bindApp()", [], {}, windows=[parent], target=parent)
        backend._set_active_target({"pid": 2, "window_id": 5})
        book.target = backend._last_target
        tool._observation_failure(backend, {"ok": True, "completed": 1}, "closed")
        assert book.target is backend._last_target is None
        steps, _, _ = book.runtime.evaluate("w.press('Edit')", [], {}, windows=[parent], target=parent)
        assert [step["window"] for step in steps] == [parent]
    finally:
        book.close()


def test_dialog_return_requires_original_parent_and_missing_child():
    from tools.computer_use.notebook import Dialog

    parent = {"pid": 2, "window_id": 4, "app": "Editor", "title": "Records"}
    child = {"pid": 2, "window_id": 5}
    dialog = Dialog(child, parent)
    assert dialog.dismissed(child, [parent])
    assert not dialog.dismissed(child, [parent, child])
    assert not dialog.dismissed(child, [])
    for change in ({"pid": 8}, {"window_id": 6}, {"title": "Other"}):
        assert not dialog.dismissed(child, [{**parent, **change}])
    assert not dialog.dismissed({**child, "window_id": 7}, [parent])
