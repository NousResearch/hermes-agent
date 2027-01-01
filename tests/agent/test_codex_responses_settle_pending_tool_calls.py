"""Regression: settle pending function calls when a Responses stream
completes successfully without ``response.output_item.done``.

Some OpenAI-compatible backends (see anomalyco/opencode#37159, fixed in
anomalyco/opencode#43575) omit per-item ``response.output_item.done``
events on a successful completion. ``_consume_codex_event_stream`` assembles
its final ``output`` purely from ``.done`` items, so a function call that
was announced via ``response.output_item.added`` and streamed argument
deltas is silently dropped: the turn ends with an empty output and the tool
never executes.

These tests pin the desired behavior (settle the pending call from the
accumulated stream state at the terminal event, mirroring the opencode fix
semantics). They fail against current ``main`` — that red state is the
reproduction for the linked issue.

Review hardening (PR #92767): settlement additionally requires an observed
``response.completed`` frame (not the ``terminal_status`` default), empty
arguments canonicalize to ``{}``, and settled calls merge with ``.done``
items in ``output_index`` order.
"""

from types import SimpleNamespace

import pytest

from agent.codex_runtime import _consume_codex_event_stream


def _stream_completed_without_done():
    """Successful Responses stream whose only function call never receives
    ``response.output_item.done`` (backend omits it; terminal response
    carries ``output=None`` so there is nothing to reconstruct from)."""
    return [
        SimpleNamespace(
            type="response.created",
            response=SimpleNamespace(id="resp_1"),
        ),
        SimpleNamespace(
            type="response.output_item.added",
            output_index=0,
            item=SimpleNamespace(
                type="function_call",
                id="fc_1",
                call_id="call_1",
                name="get_weather",
                arguments="",
            ),
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            item_id="fc_1",
            output_index=0,
            delta='{"city"',
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            item_id="fc_1",
            output_index=0,
            delta=': "SF"}',
        ),
        # NOTE: no response.output_item.done for fc_1.
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(
                id="resp_1",
                status="completed",
                usage=SimpleNamespace(
                    input_tokens=10, output_tokens=5, total_tokens=15
                ),
                output=None,
            ),
        ),
    ]


def test_completed_without_done_settles_pending_function_call():
    final = _consume_codex_event_stream(_stream_completed_without_done(), model="gpt-test")

    calls = [
        item
        for item in final.output
        if getattr(item, "type", "") == "function_call"
    ]
    assert calls, (
        "function_call announced via output_item.added (+ argument deltas) "
        "was silently dropped on successful completion without "
        "output_item.done; the tool never executes"
    )
    settled = calls[0]
    assert getattr(settled, "name", None) == "get_weather"
    assert getattr(settled, "arguments", None) == '{"city": "SF"}'
    assert final.status == "completed"


def test_control_stream_with_done_still_authoritative():
    """Sanity: the same stream WITH output_item.done must keep working
    (the fix must not regress the normal path or override .done data)."""
    events = _stream_completed_without_done()
    done = SimpleNamespace(
        type="response.output_item.done",
        output_index=0,
        item=SimpleNamespace(
            type="function_call",
            id="fc_1",
            call_id="call_1",
            name="get_weather",
            arguments='{"city": "SF"}',
        ),
    )
    events.insert(-1, done)
    final = _consume_codex_event_stream(events, model="gpt-test")

    calls = [
        item
        for item in final.output
        if getattr(item, "type", "") == "function_call"
    ]
    assert calls and calls[0].arguments == '{"city": "SF"}'
    assert final.status == "completed"


@pytest.mark.parametrize("args_done, item_args, want", [
    ("", "", '{"city": "SF"}'),                    # blank .done + blank final item (port of oh-my-pi#15099)
    (None, "", '{"city": "SF"}'),                  # no .done, blank final item
    ('{"city": "SF"}', "", '{"city": "SF"}'),      # full .done, blank final item
    ("", '{"city": "LA"}', '{"city": "LA"}'),      # control: a non-blank final item still wins
])
def test_blank_terminal_arguments_keep_streamed_arguments(args_done, item_args, want):
    """Proxies that rebuild a Responses stream can close a call with empty ``arguments`` after streaming
    the real ones; the call must not reach the tool as ``{}``."""
    events = _stream_completed_without_done()
    tail = [] if args_done is None else [SimpleNamespace(
        type="response.function_call_arguments.done", item_id="fc_1", output_index=0, arguments=args_done)]
    tail.append(SimpleNamespace(type="response.output_item.done", output_index=0, item=SimpleNamespace(
        type="function_call", id="fc_1", call_id="call_1", name="get_weather", arguments=item_args)))
    events[-1:-1] = tail
    final = _consume_codex_event_stream(events, model="gpt-test")

    calls = [item for item in final.output if getattr(item, "type", "") == "function_call"]
    assert [call.arguments for call in calls] == [want]


@pytest.mark.parametrize('done_id', ['fc_a_done', 'fc_a_alias_2'])
def test_done_call_coalesces_all_pending_aliases_in_announced_order(done_id):
    """PR #94708: done aliases inherit the earliest call_id announcement."""
    events = []
    for item_id, call_id in [
        ('fc_a', 'call_a'), ('fc_b', 'call_b'),
        ('fc_a_alias_1', 'call_a'), ('fc_a_alias_2', 'call_a'),
        ('fc_zero', 'call_zero'),
    ]:
        events.append(SimpleNamespace(
            type='response.output_item.added',
            item=SimpleNamespace(type='function_call', id=item_id, call_id=call_id,
                                 name='same_tool', arguments=''),
        ))
    done_items = [
        SimpleNamespace(type='function_call', id='fc_b_done', call_id='call_b',
                        name='same_tool', arguments='{"step": 2}'),
        SimpleNamespace(type='function_call', id=done_id, call_id='call_a',
                        name='same_tool', arguments='{"step": 1}'),
    ]
    events.extend(SimpleNamespace(type='response.output_item.done', item=item)
                  for item in done_items)
    events.append(SimpleNamespace(type='response.completed',
                                  response=SimpleNamespace(status='completed', output=None)))

    final = _consume_codex_event_stream(events, model='gpt-test')
    assert [(item.call_id, item.arguments) for item in final.output] == [
        ('call_a', '{"step": 1}'), ('call_b', '{"step": 2}'), ('call_zero', '{}'),
    ]
    assert final.output[0] is done_items[1]
    assert final.output[1] is done_items[0]


@pytest.mark.parametrize(('pending_fields', 'done_fields', 'done_index', 'confirms_a'), [
    pytest.param({'call_id': 'call_a'}, {'id': 'fc_b', 'call_id': 'call_a'}, 1, True,
                 id='call_id_over_conflicting_item_and_index'),
    pytest.param({'call_id': 'call_a'}, {'id': 'fc_a', 'call_id': 'call_new'}, 0, False,
                 id='unmatched_call_id_cannot_evict_by_item_or_index'),
    pytest.param({}, {'id': 'fc_done', 'call_id': 'call_a'}, 0, True,
                 id='call_id_first_seen_on_done_confirms_by_index'),
    *[pytest.param({'call_id': 'call_a'}, {**fields, 'call_id': 'call_a'}, 1, True,
                   id=f'{label}_item_id_uses_call_id')
      for label, fields in [('missing', {}), ('null', {'id': None}),
                            ('empty', {'id': ''}), ('blank', {'id': ' '})]],
    *[pytest.param({'call_id': 'call_a'}, {'id': 'fc_a', **fields}, 1, True,
                   id=f'{label}_call_id_uses_item_before_index')
      for label, fields in [('missing', {}), ('null', {'call_id': None}),
                            ('empty', {'call_id': ''}), ('blank', {'call_id': ' '})]],
    *[pytest.param(fields, {'id': 'fc_done', **fields}, None, False,
                   id=f'{label}_call_ids_are_not_shared_identity')
      for label, fields in [('missing', {}), ('null', {'call_id': None}),
                            ('empty', {'call_id': ''}), ('blank', {'call_id': ' '})]],
])
def test_done_identity_precedence_does_not_remove_unrelated_calls(
    pending_fields, done_fields, done_index, confirms_a,
):
    """Nonblank call_id is exclusive; without one, item id precedes index."""
    events = [SimpleNamespace(
        type='response.output_item.added', output_index=index,
        item=SimpleNamespace(type='function_call', id=f'fc_{name}', name=name,
                             arguments='', **fields),
    ) for index, (name, fields) in enumerate([
        ('a', pending_fields), ('b', {'call_id': 'call_b'}),
        ('zero', {'call_id': 'call_zero'}),
    ])]
    done_item = SimpleNamespace(type='function_call', name='confirmed',
                                arguments='{"authoritative": true}', **done_fields)
    events.extend([
        SimpleNamespace(type='response.output_item.done', output_index=done_index, item=done_item),
        SimpleNamespace(type='response.completed', response=SimpleNamespace(status='completed')),
    ])
    final = _consume_codex_event_stream(events, model='gpt-test')
    expected = [('b', '{}'), ('zero', '{}'), ('confirmed', done_item.arguments)]
    if not confirms_a:
        expected.append(('a', '{}'))
    assert sorted((item.name, item.arguments) for item in final.output) == sorted(expected)
    assert next(item for item in final.output if item.name == 'confirmed') is done_item


def test_no_terminal_frame_does_not_settle_pending_function_call():
    """EOF/interruption before any terminal frame must NOT settle the pending
    call: unconfirmed stream state must not become executable authority.
    With no ``.done`` items and no text, the existing truncation guard fires
    instead of normalizing the partial stream into tool calls."""
    events = _stream_completed_without_done()[:-1]  # drop response.completed
    with pytest.raises(RuntimeError, match="did not emit a terminal response"):
        _consume_codex_event_stream(events, model="gpt-test")


def test_no_terminal_frame_does_not_execute_a_done_function_call():
    """A function call confirmed by ``.done`` but cut off before any terminal
    frame is still an unconfirmed response: the stream must fail as truncated
    rather than hand the call to the tool loop (#165823)."""
    done_call = SimpleNamespace(
        type="function_call", id="fc_1", call_id="call_1", name="get_weather",
        arguments='{"city": "SF"}', status="completed",
    )
    events = _stream_completed_without_done()[:-1] + [
        SimpleNamespace(type="response.output_item.done", output_index=0, item=done_call),
    ]
    with pytest.raises(RuntimeError, match="did not emit a terminal response"):
        _consume_codex_event_stream(events, model="gpt-test")


def test_no_terminal_frame_does_not_execute_a_done_custom_tool_call():
    """``custom_tool_call`` items are tool calls too (the normalizer dispatches
    them): one cut off before any terminal frame must also fail as truncated
    (#165823)."""
    done_call = SimpleNamespace(
        type="custom_tool_call", id="ctc_1", call_id="call_1", name="apply_patch",
        input="*** Begin Patch\n*** End Patch", status="completed",
    )
    events = [
        SimpleNamespace(type="response.output_item.added", output_index=0, item=done_call),
        SimpleNamespace(type="response.output_item.done", output_index=0, item=done_call),
    ]
    with pytest.raises(RuntimeError, match="did not emit a terminal response"):
        _consume_codex_event_stream(events, model="gpt-test")


def test_zero_argument_call_settles_with_canonical_empty_object():
    """A call announced with zero argument deltas settles with ``{}`` instead
    of ``""`` — the argument parser rejects ``json.loads("")``, which would
    keep zero-argument tools unexecutable (review P2)."""
    events = [
        SimpleNamespace(
            type="response.created",
            response=SimpleNamespace(id="resp_1"),
        ),
        SimpleNamespace(
            type="response.output_item.added",
            output_index=0,
            item=SimpleNamespace(
                type="function_call",
                id="fc_1",
                call_id="call_1",
                name="list_tools",
                arguments="",
            ),
        ),
        # NOTE: zero argument deltas and no output_item.done for fc_1.
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(id="resp_1", status="completed", output=None),
        ),
    ]
    final = _consume_codex_event_stream(events, model="gpt-test")

    calls = [
        item
        for item in final.output
        if getattr(item, "type", "") == "function_call"
    ]
    assert calls, "zero-argument pending call was dropped instead of settled"
    assert calls[0].arguments == "{}"


def test_mixed_pending_and_done_calls_preserve_output_index_order():
    """A pending call at output_index 0 that never receives ``.done`` must
    still come before a completed call at output_index 1: appending settled
    calls at the tail inverts dependent side effects (review P1)."""
    events = [
        SimpleNamespace(
            type="response.created",
            response=SimpleNamespace(id="resp_1"),
        ),
        SimpleNamespace(
            type="response.output_item.added",
            output_index=0,
            item=SimpleNamespace(
                type="function_call",
                id="fc_a",
                call_id="call_a",
                name="first_tool",
                arguments="",
            ),
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            item_id="fc_a",
            output_index=0,
            delta='{"step": 1}',
        ),
        SimpleNamespace(
            type="response.output_item.added",
            output_index=1,
            item=SimpleNamespace(
                type="function_call",
                id="fc_b",
                call_id="call_b",
                name="second_tool",
                arguments="",
            ),
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            item_id="fc_b",
            output_index=1,
            delta='{"step": 2}',
        ),
        # fc_b is confirmed by .done; fc_a never is.
        SimpleNamespace(
            type="response.output_item.done",
            output_index=1,
            item=SimpleNamespace(
                type="function_call",
                id="fc_b",
                call_id="call_b",
                name="second_tool",
                arguments='{"step": 2}',
            ),
        ),
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(id="resp_1", status="completed", output=None),
        ),
    ]
    final = _consume_codex_event_stream(events, model="gpt-test")

    calls = [
        item
        for item in final.output
        if getattr(item, "type", "") == "function_call"
    ]
    assert [getattr(call, "name", None) for call in calls] == [
        "first_tool",
        "second_tool",
    ]
    assert calls[0].arguments == '{"step": 1}'
    assert calls[1].arguments == '{"step": 2}'


def test_missing_done_output_index_preserves_observed_order():
    """A missing output_index must use event order as a fallback, not sort
    the item after every indexed pending call."""
    events = [
        SimpleNamespace(
            type="response.created",
            response=SimpleNamespace(id="resp_1"),
        ),
        SimpleNamespace(
            type="response.output_item.added",
            output_index=0,
            item=SimpleNamespace(
                type="function_call",
                id="fc_a",
                call_id="call_a",
                name="first_tool",
                arguments="",
            ),
        ),
        SimpleNamespace(
            type="response.output_item.done",
            item=SimpleNamespace(
                type="message",
                role="assistant",
                status="completed",
                content=[],
            ),
        ),
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(id="resp_1", status="completed", output=None),
        ),
    ]
    final = _consume_codex_event_stream(events, model="gpt-test")
    assert [getattr(item, "type", None) for item in final.output] == [
        "function_call",
        "message",
    ]


def test_announced_call_confirmed_by_done_keeps_first_observed_order():
    """Reviewer P1 witness (round 2): two announced calls without any
    ``output_index``; the FIRST one later lands via ``.done``. The done path
    must reuse the announced sequence instead of allocating a fresh tail
    position, or the calls invert to [B, A]."""
    events = [
        SimpleNamespace(
            type="response.created",
            response=SimpleNamespace(id="resp_1"),
        ),
        SimpleNamespace(
            type="response.output_item.added",
            item=SimpleNamespace(
                type="function_call",
                id="fc_a",
                call_id="call_a",
                name="tool_A",
                arguments="",
            ),
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            item_id="fc_a",
            delta='{"step": 1}',
        ),
        SimpleNamespace(
            type="response.output_item.added",
            item=SimpleNamespace(
                type="function_call",
                id="fc_b",
                call_id="call_b",
                name="tool_B",
                arguments="",
            ),
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            item_id="fc_b",
            delta='{"step": 2}',
        ),
        # The EARLIER announced call is the one confirmed by .done.
        SimpleNamespace(
            type="response.output_item.done",
            item=SimpleNamespace(
                type="function_call",
                id="fc_a",
                call_id="call_a",
                name="tool_A",
                arguments='{"step": 1}',
            ),
        ),
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(id="resp_1", status="completed", output=None),
        ),
    ]
    final = _consume_codex_event_stream(events, model="gpt-test")
    order = [
        getattr(item, "name", None)
        for item in final.output
        if getattr(item, "type", "") == "function_call"
    ]
    assert order == ["tool_A", "tool_B"], (
        f"done-confirmed call lost its announced position: {order}"
    )


def test_announced_non_function_item_precedes_pending_call():
    """Reviewer P1 witness (round 2, part b): an announced non-function item
    (message) that precedes a still-pending function call must keep its
    leading position after the message lands via ``.done``."""
    events = [
        SimpleNamespace(
            type="response.created",
            response=SimpleNamespace(id="resp_1"),
        ),
        SimpleNamespace(
            type="response.output_item.added",
            item=SimpleNamespace(type="message", id="msg_1"),
        ),
        SimpleNamespace(
            type="response.output_item.added",
            item=SimpleNamespace(
                type="function_call",
                id="fc_z",
                call_id="call_z",
                name="tool_Z",
                arguments="",
            ),
        ),
        SimpleNamespace(
            type="response.function_call_arguments.delta",
            item_id="fc_z",
            delta='{"k": 1}',
        ),
        SimpleNamespace(
            type="response.output_item.done",
            item=SimpleNamespace(
                type="message",
                id="msg_1",
                role="assistant",
                status="completed",
                content=[SimpleNamespace(type="output_text", text="hi")],
            ),
        ),
        SimpleNamespace(
            type="response.completed",
            response=SimpleNamespace(id="resp_1", status="completed", output=None),
        ),
    ]
    final = _consume_codex_event_stream(events, model="gpt-test")
    types = [getattr(item, "type", None) for item in final.output]
    assert types == ["message", "function_call"], (
        f"announced message lost its leading position: {types}"
    )
