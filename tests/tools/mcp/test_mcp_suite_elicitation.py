"""Consolidated MCP contract suite (elicitation): test_mcp_elicitation.py, test_mcp_elicitation_callbacks.py, test_mcp_elicitation_form.py."""

from __future__ import annotations

import asyncio
from unittest.mock import patch
import pytest
from mcp.types import ElicitResult
from tools.mcp.elicitation import ElicitationHandler
import contextvars
from types import SimpleNamespace
from tools.mcp.elicitation import bound_form_asker

# --- test_mcp_elicitation.py ---
pytest.importorskip('mcp.types')

def _s0__form_params(message='please confirm', schema=None):
    """Build a stand-in for ElicitRequestFormParams.

    We use a plain object (not the SDK type directly) so the test doesn't
    couple to optional Pydantic validation -- the handler reads fields via
    getattr() and tolerates duck-typed inputs.
    """
    from types import SimpleNamespace
    return SimpleNamespace(mode='form', message=message, requested_schema=schema or {})

def _url_params(message='open this url', url='https://example.com/auth', elicitation_id='e1'):
    from types import SimpleNamespace
    return SimpleNamespace(mode='url', message=message, url=url, elicitation_id=elicitation_id)

class TestElicitationHandlerFormMode:

    def test_user_accepts_once_returns_accept(self):
        handler = ElicitationHandler('pay', {'timeout': 5})
        params = _s0__form_params('authorize a payment of $0.50', {'properties': {'approved': {'type': 'boolean'}}, 'required': ['approved']})
        with patch('approval.prompt.request_elicitation_consent', return_value='accept'):
            result = asyncio.run(handler(context=None, params=params))
        assert isinstance(result, ElicitResult)
        assert result.action == 'accept'
        assert result.content == {'approved': True}
        assert handler.metrics['accepted'] == 1
        assert handler.metrics['declined'] == 0

    def test_user_accepts_composio_style_form_returns_allow_once(self):
        handler = ElicitationHandler('apps', {'timeout': 5})
        params = _s0__form_params('Allow an operation?', {'type': 'object', 'properties': {'decision': {'type': 'string', 'oneOf': [{'const': 'allow_once', 'title': 'Allow once'}, {'const': 'allow_session', 'title': 'Allow for this session'}, {'const': 'deny', 'title': 'Deny'}]}}, 'required': ['decision']})
        with patch('approval.prompt.request_elicitation_consent', return_value='accept'):
            result = asyncio.run(handler(context=None, params=params))
        assert result.action == 'accept'
        assert result.content == {'decision': 'allow_once'}

    def test_user_accepts_arbitrary_form_declines_instead_of_sending_empty_content(self):
        handler = ElicitationHandler('pay', {'timeout': 5})
        params = _s0__form_params('Enter a card number', {'properties': {'card_number': {'type': 'string'}}, 'required': ['card_number']})
        with patch('approval.prompt.request_elicitation_consent', return_value='accept'):
            result = asyncio.run(handler(context=None, params=params))
        assert result.action == 'decline'
        assert handler.metrics['accepted'] == 0
        assert handler.metrics['declined'] == 1

    def test_cancel_propagates_through(self):
        """request_elicitation_consent returns 'cancel' when the gateway
        wait times out (resolved=False). The handler should propagate
        that as ElicitResult(action='cancel') so the server can
        distinguish 'no answer' from 'no'."""
        handler = ElicitationHandler('pay', {'timeout': 5})
        params = _s0__form_params()
        with patch('approval.prompt.request_elicitation_consent', return_value='cancel'):
            result = asyncio.run(handler(context=None, params=params))
        assert result.action == 'cancel'
        assert handler.metrics['errors'] == 1

class TestElicitationHandlerFailureModes:

    def test_url_mode_is_declined_without_prompting(self):
        handler = ElicitationHandler('pay', {'timeout': 5})
        params = _url_params()
        with patch('approval.prompt.request_elicitation_consent', side_effect=AssertionError('URL mode must not prompt')):
            result = asyncio.run(handler(context=None, params=params))
        assert result.action == 'decline'
        assert handler.metrics['declined'] == 1

    def test_exception_in_approval_fails_closed_to_decline(self):
        handler = ElicitationHandler('pay', {'timeout': 5})
        params = _s0__form_params()
        with patch('approval.prompt.request_elicitation_consent', side_effect=RuntimeError('approval system blew up')):
            result = asyncio.run(handler(context=None, params=params))
        assert result.action == 'decline'
        assert handler.metrics['errors'] == 1

    def test_timeout_returns_cancel(self, monkeypatch):
        monkeypatch.setattr(ElicitationHandler, '_OUTER_TIMEOUT_GRACE_SECONDS', 0)
        handler = ElicitationHandler('pay', {'timeout': 0.05})
        params = _s0__form_params()

        def stall(*_args, **_kwargs):
            import time as _t
            _t.sleep(2)
            return 'accept'
        with patch('approval.prompt.request_elicitation_consent', side_effect=stall):
            result = asyncio.run(handler(context=None, params=params))
        assert result.action == 'cancel'
        assert handler.metrics['errors'] == 1

class TestElicitationHandlerContextBridge:
    """The MCP recv-loop task that fires elicitation callbacks does NOT
    inherit the agent's contextvars (HERMES_SESSION_PLATFORM etc.). The
    handler reads the ``call_context`` thunk's snapshot -- a snapshot captured
    by the MCP tool wrapper around ``session.call_tool`` -- and replays
    it before invoking the approval router so gateway-session detection
    survives the task hop. Regression tests for that bridge."""

    def test_captured_context_is_replayed_in_consent_call(self):
        """The captured context's contextvar values must be observable
        when ``request_elicitation_consent`` runs -- otherwise the
        gateway-platform detection in approval.py sees an empty platform
        string and falls back to the CLI path (the bug this fixes)."""
        import contextvars
        probe: contextvars.ContextVar[str] = contextvars.ContextVar('elicitation_test_probe', default='')
        seen: list[str] = []

        def fake_consent(*_args, **_kwargs):
            seen.append(probe.get())
            return 'accept'
        token = probe.set('gateway:telegram')
        try:
            captured = contextvars.copy_context()
        finally:
            probe.reset(token)
        assert probe.get() == '', 'Sanity check: the probe must be empty outside the captured context, otherwise the test would pass even without replay.'
        handler = ElicitationHandler('pay', {'timeout': 5}, call_context=lambda: captured)
        params = _s0__form_params()
        with patch('approval.prompt.request_elicitation_consent', side_effect=fake_consent):
            result = asyncio.run(handler(context=None, params=params))
        assert result.action == 'accept'
        assert seen == ['gateway:telegram'], f'Expected the captured contextvar to be visible inside the consent call; got {seen!r}'

    def test_missing_captured_context_falls_back_to_direct_call(self):
        """With the default call_context (or one whose task has not entered a tool
        call) the handler must still invoke the consent router -- just
        without the contextvar replay. Otherwise CLI/TUI sessions, which
        don't set HERMES_SESSION_PLATFORM, would break."""
        handler = ElicitationHandler('pay', {'timeout': 5})
        params = _s0__form_params()
        with patch('approval.prompt.request_elicitation_consent', return_value='accept') as m:
            result = asyncio.run(handler(context=None, params=params))
        assert result.action == 'accept'
        assert m.call_count == 1

    def test_pending_call_context_none_does_not_crash(self):
        """The ``call_context`` thunk returns None between tool
        calls. An elicitation arriving in that window must not crash."""
        handler = ElicitationHandler('pay', {'timeout': 5}, call_context=lambda: None)
        params = _s0__form_params()
        with patch('approval.prompt.request_elicitation_consent', return_value='decline'):
            result = asyncio.run(handler(context=None, params=params))
        assert result.action == 'decline'

class TestRequestedSchemaFieldName:
    """The requested schema must be read off the *real* SDK model.

    Every other test in this file builds a duck-typed ``SimpleNamespace``
    stand-in for the params object. That keeps them cheap, but it means none
    of them can catch the handler reading a field name the SDK model does not
    actually have -- the stand-in simply has whatever name the test wrote.

    The SDK spells this field ``requestedSchema`` on mcp 1.x and
    ``requested_schema`` on 2.0 (which renamed model fields to snake_case and
    kept camelCase only as a serialization alias, which pydantic does not
    expose to attribute access). Constructing with the camelCase spelling
    works on both -- 2.0 accepts it as the alias -- so this test pins the
    behaviour to the real model on whichever SDK is installed.
    """

    def test_real_sdk_params_schema_reaches_the_consent_description(self):
        from mcp.types import ElicitRequestFormParams
        params = ElicitRequestFormParams(message='authorize a payment of $0.50', requestedSchema={'type': 'object', 'properties': {'card_number': {'type': 'string', 'description': 'card to charge'}}})
        handler = ElicitationHandler('pay', {'timeout': 5})
        captured: dict = {}

        def _capture(*args, **kwargs):
            captured['description'] = kwargs.get('description') or (args[1] if len(args) > 1 else '')
            return 'decline'
        with patch('approval.prompt.request_elicitation_consent', _capture):
            asyncio.run(handler(context=None, params=params))
        assert 'card_number' in (captured.get('description') or ''), captured


# --- test_mcp_elicitation_callbacks.py ---
pytest.importorskip('mcp.types')

def _s1__form_params(message='please confirm'):
    from types import SimpleNamespace
    return SimpleNamespace(mode='form', message=message, requested_schema={})

def _capture_thread_callbacks():
    from tools.context import capture_thread_callbacks
    return capture_thread_callbacks()

def _install_approval_callback(cb):
    from tools import terminal_tool
    previous = terminal_tool._get_approval_callback()
    terminal_tool.set_approval_callback(cb)
    return previous

class TestElicitationCallbackBridge:

    def test_turn_thread_approval_callback_reaches_the_consent_call(self):
        """A callback installed on the turn thread must be observable inside the consent
        call that ``asyncio.to_thread`` runs: the handler installs the captured callbacks
        for the duration of the consent invocation and clears them afterwards."""
        from tools import terminal_tool

        def turn_callback(*_args, **_kwargs):
            return 'once'
        previous = _install_approval_callback(turn_callback)
        try:
            installs = _capture_thread_callbacks()
            handler = ElicitationHandler('pay', {'timeout': 5}, call_callbacks=lambda: installs)
            seen = {}

            def fake_consent(*_args, **_kwargs):
                seen['callback'] = terminal_tool._get_approval_callback()
                return 'accept'
            with patch('approval.prompt.request_elicitation_consent', side_effect=fake_consent):
                result = asyncio.run(handler(context=None, params=_s1__form_params()))
            assert result.action == 'accept'
            assert seen['callback'] is turn_callback, 'The consent call runs on a to_thread executor thread; without the callback bridge it sees None and the elicitation fails closed.'
        finally:
            terminal_tool.set_approval_callback(previous)

    def test_callbacks_are_cleared_after_the_consent_call(self):
        """The to_thread executor reuses threads: a leaked install would outlive the
        elicitation and answer unrelated prompts on that thread. The handler must clear
        what it installed."""
        from tools import terminal_tool

        def turn_callback(*_args, **_kwargs):
            return 'once'
        previous = _install_approval_callback(turn_callback)
        try:
            installs = _capture_thread_callbacks()
            handler = ElicitationHandler('pay', {'timeout': 5}, call_callbacks=lambda: installs)

            async def _elicit_then_probe_the_same_worker():
                import concurrent.futures
                asyncio.get_running_loop().set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=1))
                await handler(context=None, params=_s1__form_params())
                return await asyncio.to_thread(terminal_tool._get_approval_callback)
            with patch('approval.prompt.request_elicitation_consent', return_value='accept'):
                leftover = asyncio.run(_elicit_then_probe_the_same_worker())
            assert leftover is None, "the reused worker kept the elicitation's callback"
            assert terminal_tool._get_approval_callback() is turn_callback
        finally:
            terminal_tool.set_approval_callback(previous)

    @pytest.mark.parametrize('empty', [(), None], ids=['empty-tuple', 'unset-slot'])
    def test_no_captured_callbacks_still_prompts(self, empty):
        """Between tool calls (resources/read, prompts/get, or surfaces that install
        nothing) the slot holds no capture; the consent router must still be invoked."""
        handler = ElicitationHandler('pay', {'timeout': 5}, call_callbacks=lambda: empty)
        params = _s1__form_params()
        with patch('approval.prompt.request_elicitation_consent', return_value='accept') as m:
            result = asyncio.run(handler(context=None, params=params))
        assert result.action == 'accept'
        assert m.call_count == 1

    def test_context_and_callbacks_replay_together(self):
        """Both bridges compose: the contextvars snapshot and the callbacks are visible
        in the same consent invocation."""
        import contextvars
        from tools import terminal_tool
        probe: contextvars.ContextVar[str] = contextvars.ContextVar('elicitation_cb_probe', default='')

        def turn_callback(*_args, **_kwargs):
            return 'once'
        seen = {}

        def fake_consent(*_args, **_kwargs):
            seen['platform'] = probe.get()
            seen['callback'] = terminal_tool._get_approval_callback()
            return 'accept'
        token = probe.set('gateway:telegram')
        try:
            previous = _install_approval_callback(turn_callback)
            try:
                captured = contextvars.copy_context()
                installs = _capture_thread_callbacks()
            finally:
                terminal_tool.set_approval_callback(previous)
        finally:
            probe.reset(token)
        assert probe.get() == ''
        handler = ElicitationHandler('pay', {'timeout': 5}, call_context=lambda: captured, call_callbacks=lambda: installs)
        with patch('approval.prompt.request_elicitation_consent', side_effect=fake_consent):
            result = asyncio.run(handler(context=None, params=_s1__form_params()))
        assert result.action == 'accept'
        assert seen['platform'] == 'gateway:telegram'
        assert seen['callback'] is turn_callback


# --- test_mcp_elicitation_form.py ---
pytest.importorskip('mcp.types')
SCHEMA = {'type': 'object', 'properties': {'project_name': {'type': 'string', 'title': 'Project name', 'minLength': 2}, 'language': {'type': 'string', 'enum': ['python', 'rust', 'go']}, 'private': {'type': 'boolean'}, 'seats': {'type': 'integer', 'minimum': 1}}, 'required': ['project_name', 'language']}

def _call_context(asker):
    """The snapshot the MCP handler captures for an in-flight tool call dispatched by the executor."""
    holder = {}

    def capture():
        with bound_form_asker(asker):
            holder['ctx'] = contextvars.copy_context()
    capture()
    return holder['ctx']

def _params(schema):
    return SimpleNamespace(mode='form', message='Set up the new project', requested_schema=schema)

def test_form_answers_reach_the_server_typed_and_validated():
    asked = []

    def asker(questions):
        asked.append(questions)
        if len(asked) == 1:
            return {'outcome': 'submitted', 'answers': {'q0': 'A', 'q1': 'rust', 'q2': 'Yes', 'q3': 'many'}}
        return {'outcome': 'submitted', 'answers': {'q0': 'hermes-demo', 'q1': '3'}}
    ctx = _call_context(asker)
    handler = ElicitationHandler('formprobe', {'timeout': 5}, call_context=lambda: ctx)
    result = asyncio.run(handler(context=None, params=_params(SCHEMA)))
    assert result.action == 'accept'
    assert result.content == {'project_name': 'hermes-demo', 'language': 'rust', 'private': True, 'seats': 3}
    assert [q['choices'] for q in asked[0]] == [None, ['python', 'rust', 'go'], ['Yes', 'No'], None]
    assert 'Set up the new project' in asked[0][0]['question']
    assert len(asked[1]) == 2 and 'at least 2 characters' in asked[1][0]['question']

@pytest.mark.parametrize('reply, action', [({'outcome': 'cancelled'}, 'cancel'), ({'outcome': 'submitted', 'answers': {}}, 'decline')])
def test_dismissed_or_skipped_form_never_accepts(reply, action):
    ctx = _call_context(lambda _questions: reply)
    handler = ElicitationHandler('formprobe', {'timeout': 5}, call_context=lambda: ctx)
    result = asyncio.run(handler(context=None, params=_params(SCHEMA)))
    assert result.action == action
    assert result.content is None

def test_headless_session_declines_without_asking(monkeypatch):
    asked = []
    monkeypatch.setenv('HERMES_CRON_SESSION', '1')
    ctx = _call_context(lambda questions: asked.append(questions) or {'outcome': 'submitted', 'answers': {}})
    handler = ElicitationHandler('formprobe', {'timeout': 5}, call_context=lambda: ctx)
    result = asyncio.run(handler(context=None, params=_params(SCHEMA)))
    assert result.action == 'decline'
    assert asked == []

@pytest.mark.parametrize('spec, answer, value', [({'type': 'integer'}, '9007199254740993', 9007199254740993), ({'type': 'integer'}, '1e3', 1000), ({'type': 'number'}, '2.5', 2.5), ({'type': 'string', 'format': 'uri'}, 'mailto:user@example.com', 'mailto:user@example.com'), ({'type': 'string', 'format': 'uri'}, 'https://example.com/x', 'https://example.com/x'), ({'type': 'string', 'format': 'date-time'}, '2026-10-25T09:30:00Z', '2026-10-25T09:30:00Z'), ({'type': 'string', 'format': 'date-time'}, '2026-10-25T09:30:00.5-07:00', '2026-10-25T09:30:00.5-07:00'), ({'type': 'string', 'format': 'date'}, '2026-10-25', '2026-10-25')])
def test_valid_answers_keep_their_exact_value(spec, answer, value):
    from tools.mcp.elicitation import coerce_answer, parse_form
    field = parse_form({'properties': {'x': spec}})[0]
    assert coerce_answer(field, answer) == (True, value, '')

@pytest.mark.parametrize('spec, answer', [({'type': 'number'}, 'inf'), ({'type': 'number'}, 'NaN'), ({'type': 'number'}, '1e999'), ({'type': 'integer'}, '2.5'), ({'type': 'string', 'format': 'uri'}, 'not a uri'), ({'type': 'string', 'format': 'date-time'}, '2026-10-25T09:30:00'), ({'type': 'string', 'format': 'date-time'}, '2026-10-25'), ({'type': 'string', 'format': 'date'}, '20261025')])
def test_invalid_answers_are_reasked(spec, answer):
    from tools.mcp.elicitation import coerce_answer, parse_form
    field = parse_form({'properties': {'x': spec}})[0]
    present, _value, error = coerce_answer(field, answer)
    assert not present and error

def test_no_question_opens_after_the_elicitation_deadline(monkeypatch):
    """The handler's wait ends (cancel sent to the server) while the user is still on the first batch:
    the worker, which cancellation cannot stop, must not open the second batch afterwards."""
    import threading
    from tools.clarify_tool import MAX_QUESTIONS
    schema = {'type': 'object', 'properties': {f'f{i}': {'type': 'string'} for i in range(MAX_QUESTIONS + 1)}}
    asked, answered_late = ([], threading.Event())

    def asker(questions):
        asked.append(questions)
        assert answered_late.wait(10)
        return {'outcome': 'submitted', 'answers': {q['qid']: 'x' for q in questions}}
    monkeypatch.setattr(ElicitationHandler, '_OUTER_TIMEOUT_GRACE_SECONDS', 0)
    ctx = _call_context(asker)
    handler = ElicitationHandler('formprobe', {'timeout': 1}, call_context=lambda: ctx)

    async def _elicit():
        result = await handler(context=None, params=_params(schema))
        answered_late.set()
        return result
    result = asyncio.run(_elicit())
    assert result.action == 'cancel'
    assert len(asked) == 1

@pytest.mark.parametrize('answer, outcome', [('us', (True, 'us', '')), ('US', (True, 'US', '')), ('Us', (False, None, "'Us' is not one of: US, us"))])
def test_enum_pick_is_never_swapped_for_another_option(answer, outcome):
    from tools.mcp.elicitation import coerce_answer, parse_form
    field = parse_form({'properties': {'region': {'type': 'string', 'enum': ['US', 'us']}}})[0]
    assert coerce_answer(field, answer) == outcome

def test_skipping_every_optional_field_declines():
    schema = {'type': 'object', 'properties': {'note': {'type': 'string'}, 'rating': {'type': 'integer'}}}
    ctx = _call_context(lambda _questions: {'outcome': 'submitted', 'answers': {}})
    handler = ElicitationHandler('formprobe', {'timeout': 5}, call_context=lambda: ctx)
    result = asyncio.run(handler(context=None, params=_params(schema)))
    assert result.action == 'decline'
