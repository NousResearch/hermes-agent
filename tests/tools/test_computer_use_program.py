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
