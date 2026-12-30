"""Regression for #156465: an intentional silence must stay quiet on the LOCAL viewer.

From @100yenadmin's reproduction (715de128bc7a) and fix (#164212)."""
import asyncio
import json
from pathlib import Path

import pytest

from gateway.config import GatewayConfig, StreamingConfig
from gateway.response_filters import silence_allowed
from gateway.run import GatewayRunner
from gateway.session_authority import admission_row, initialize_session_authority
from gateway.session_contract import SessionActor, Submission
from gateway.session_local import create_local_session
from gateway.session_results import finish_result
from hermes_cli import plugins
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptView
from tests.fakes.fake_llm_provider import MODEL_ID, Error, FakeLLMServer, Response, Text, write_hermes_home
from tests.fixtures.storage_read import conversation
from tests.waiting import async_wait_until

SILENT = "[SILENT]"
PROSE = "A streamed reply."
WAKE = "Check the fixture."
HIDDEN = "A hidden assistant answer."
PLUGIN = "silence-fixture"
CAPABILITIES = frozenset({"session:create", "session:submit", "session:read"})


def _scripted_replies(case) -> tuple[str, list[Response]]:
    if case == 'A-noreply-red':
        return '*NO_REPLY*', [Text('*NO_REPLY*', chunk_chars=2), Text('Next human reply.', chunk_chars=4)]
    answer = SILENT if case.startswith(('A-', 'D-', 'R-settle', 'R-unknown')) or case == 'M-managed-marker' or 'managed-settle' in case else '' if case.startswith('I-') else PROSE
    scripts: list[Response] = [Error(401, message='fixture provider failure')] * 8 if case.startswith('P-') else [Text(answer, chunk_chars=4), Text('Next human reply.', chunk_chars=4)]
    if case in ('R-tool', 'M-managed-tool'):
        from tests.fakes.fake_llm_provider import ToolCall
        scripts = [ToolCall('todo_list', {}, text='Checking the fixture.'), Text(PROSE)]
    if case == 'R-continuation':
        scripts = [Text('First fragment. ', finish_reason='length'), Text(PROSE)]
    return answer, scripts


def _configure_repair_case(authority, runner, live, case, monkeypatch):
    restore = None
    if 'settle-' in case:
        repo = authority.persistence.messages
        original_settle = type(repo).settle_reply_visibility
        def unavailable(*args, **kwargs):
            if case.endswith('settle-error'):
                raise OSError('fixture settlement unavailable')
            return False
        monkeypatch.setattr(type(repo), 'settle_reply_visibility', unavailable)
        restore = lambda: monkeypatch.setattr(type(repo), 'settle_reply_visibility', original_settle)
    if case == 'R-resume':
        runner.session_store.get_or_create_session(live.source)
        entry = runner.session_store.lookup_by_session_key(live.route)
        entry.resume_pending = True
    if case == 'R-stale':
        original_stop, original_current = runner._hmwa_stop_typing_for_turn, runner._is_session_run_current
        returned = []
        async def stop(*args, **kwargs):
            await original_stop(*args, **kwargs)
            returned.append(True)
        monkeypatch.setattr(runner, '_hmwa_stop_typing_for_turn', stop)
        monkeypatch.setattr(runner, '_is_session_run_current', lambda *args: not returned and original_current(*args))
    return restore


async def _retry_settlement_failure(restore, authority, ref):
    if restore is None:
        return
    restore()
    from gateway.session_local_recovery import local_history, prepare_history
    rows = local_history(authority, ref, await prepare_history(authority, ref))
    assistants = [row for row in rows if row['role'] == 'assistant']
    assert assistants and all(row.get('display_kind') == 'hidden' for row in assistants)
    assert all('pending_silence_turn' not in row.get('display_metadata', {}) for row in assistants)
    assert all(row['display_metadata'].get('silence_admission_id') for row in assistants)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [
    "A-marker-red", "A-noreply-red", "B-transform-red", "C-normal-control", "D-human-control",
    "E-held-transform-red", "F-retry-red", "G-next-human", "H3-hidden-context-control", "I-empty",
    "M-managed-marker", "M-managed-normal", "N-managed-transform", "P-provider-error",
    "R-tool", "R-continuation", "R-resume", "R-stale", "R-settle-false", "R-settle-error",
    "M-managed-tool", "M-managed-settle-false", "M-managed-settle-error",
])
async def test_local_viewer_silence(case, tmp_path, monkeypatch, record_property):
    human = case.startswith(("D-", "H3-"))
    transformed = case.startswith(("B-", "E-", "F-", "G-"))
    held = case.startswith("E-")
    answer, scripts = _scripted_replies(case)
    managed = case.startswith(("M-", "N-"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-e2e")
    checks = []

    def track_silence_allowed(display_kind, reply_expected, **kwargs):
        allowed = silence_allowed(display_kind, reply_expected, **kwargs)
        if not kwargs:
            checks.append([display_kind, reply_expected, allowed])
        return allowed

    monkeypatch.setattr("gateway.response_filters.silence_allowed", track_silence_allowed)
    plugins._reset_plugin_managers_for_tests()

    with FakeLLMServer(scripts) as model:
        write_hermes_home(tmp_path, model.base_url, extra_config=(
            "platform_toolsets: {tui: [todo], cli: [todo]}\n"
            + ("gateway: {managed_workers: true}\n" if managed else "")
            + 'tools: {tool_search: {enabled: "off"}}\n'
            "skills: {creation_nudge_interval: 0}\n"
            "memory: {nudge_interval: 0}\n"
            f"plugins: {{entries: {{{PLUGIN}: {{allow_gateway_injection: true}}}}" + (f", enabled: [{PLUGIN}]" if case.startswith('N-') else '') + "}\n"
        ))
        if case.startswith('N-'):
            plugin = tmp_path / 'plugins' / PLUGIN
            plugin.mkdir(parents=True)
            (plugin / 'plugin.yaml').write_text(f'name: {PLUGIN}\nversion: 0.1.0\n', encoding='utf-8')
            (plugin / '__init__.py').write_text(
                "def register(ctx):\n    ctx.register_hook('transform_llm_output', lambda **_: '[SILENT]')\n", encoding='utf-8')
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", streaming=StreamingConfig()))
        runner._running = True
        runner._gateway_loop = asyncio.get_running_loop()
        if managed:
            from gateway.run_runtime import initialize_gateway_runtime, publish_gateway_runtime_ready
            from gateway.run_runtime_listener import start_gateway_runtime_api
            from gateway.control_socket import GatewayControlServer, build_identify_payload
            from gateway.runtime_ownership import process_ownership
            process_ownership.reserve([tmp_path])
            await initialize_gateway_runtime(runner)
            authority = runner.session_authority
            control = runner.session_control_server = GatewayControlServer(
                tmp_path, verb_handlers={'identify': lambda: {**build_identify_payload(), 'supervisor': 'none', **runner.session_runtime_descriptor}})
            control.ticket_store = runner.session_ticket_store
            assert await control.start()
            await start_gateway_runtime_api(runner)
            publish_gateway_runtime_ready(runner)
            from hermes_cli.gateway_runtime import discover_gateway_endpoint
            discovery = await asyncio.to_thread(discover_gateway_endpoint, tmp_path, timeout=5)
            assert discovery.state == 'ready', discovery
        else:
            authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id="fixture")
        try:
            actor = SessionActor("fixture", authority.profile_id, CAPABILITIES, "fixture")
            ref = create_local_session(authority, actor, {
                "request_id": "create", "source": "cli" if managed else "tui", "cwd": str(tmp_path), "model": MODEL_ID,
                "toolsets": ["todo"],
                **({"provider": "custom", "base_url": model.base_url, "api_key": "sk-fake-e2e"} if managed else {}),
            })
            live = authority.sessions[ref.session_id]
            restore_settlement = _configure_repair_case(authority, runner, live, case, monkeypatch)
            frames = []
            live.event_stream.observers.add(lambda frame: frames.append(frame["params"]))
            runner._install_plugin_message_injector()
            plugins.discover_plugins()
            ctx = plugins.PluginContext(
                plugins.PluginManifest(name=PLUGIN, key=PLUGIN, source="user"), plugins.get_plugin_manager(),
            )
            if transformed:
                rewrites = iter([SILENT, None])
                ctx.register_hook('transform_llm_output', lambda **_: next(rewrites, None), hold_stream=held)
            if case.startswith("H3-"):
                target = authority.persistence.bindings.receipt(ref.session_id).current_target
                authority.persistence.messages.append(target, NewMessage(role="user", content="Earlier prompt."))
                authority.persistence.messages.append(target, NewMessage(
                    role="assistant", content=HIDDEN, display_kind="hidden",
                ))
            if human:
                await authority.submit(actor, Submission("prompt", ref, {"text": WAKE}, "queue"))
            else:
                assert ctx.inject_message(WAKE, session_key=live.route) is True
            try:
                await async_wait_until(
                    lambda: any(f["type"] == "message.complete" for f in frames),
                    timeout=60 if managed else 15, what="the LOCAL viewer's completion",
                )
            except AssertionError:
                if managed:
                    log = tmp_path / 'logs' / 'managed-worker.log'
                    pytest.fail(log.read_text() if log.exists() else 'Managed child timed out without a log.')
                raise
            await asyncio.wait_for(asyncio.shield(live.task), timeout=10)
            if managed:
                log = tmp_path / 'logs' / 'managed-worker.log'
                failure_log = log.read_text() if log.exists() else 'No managed-worker log was written.'
                assert any(f['type'] == 'message.complete' and f['payload'].get('outcome') == 'completed' for f in frames), failure_log
            saved, = authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
            target = authority.persistence.bindings.receipt(ref.session_id).current_target
            rows = conversation(authority.persistence, target, ConversationRequest(view=TranscriptView.ALL))
            user = next(r for r in rows if r["role"] == "user" and r["content"] == WAKE)
            final = next(r for r in reversed(rows) if r["role"] == "assistant")
            if case in ('R-tool', 'R-continuation', 'R-resume', 'R-stale', 'M-managed-tool'):
                assistants = [r for r in rows if r['role'] == 'assistant']
                assert len(assistants) >= (2 if case in ('R-tool', 'R-continuation', 'M-managed-tool') else 1)
                assert all(r.get('display_kind') != 'hidden' for r in assistants), assistants
                assert all('pending_silence_turn' not in (r.get('display_metadata') or {}) for r in assistants)
                return
            complete, = [f["payload"] for f in frames if f["type"] == "message.complete"]
            deltas = [f["payload"].get("text") for f in frames if f["type"] == "message.delta"]
            receipt = {
                "deltas": deltas, "complete_text": complete.get("text"),
                "response_transformed": complete.get("response_transformed", "<absent>"),
                "final": [final["content"], final.get("display_kind")],
                "user": [user["content"], user.get("display_kind")],
                "silence_args_and_result": checks, "outcome": complete.get("outcome"),
            }
            if case.startswith("F-"):
                _, retry_text = finish_result(
                    authority.persistence, epoch=authority.epoch, row=admission_row(saved),
                    response="", outcome="completed",
                )
                receipt["retry_text"] = retry_text
            if case.startswith("H3-"):
                requests = model.main_requests()
                hidden_on_wire = next(m for m in requests[0]["messages"] if m.get("content") == HIDDEN)
                receipt["api_hidden_row"] = hidden_on_wire
                receipt["api_history"] = [
                    [m["role"], m.get("content")] for m in requests[0]["messages"] if m["role"] != "system"
                ]
                receipt["hidden_row"] = [
                    [r["content"], r.get("display_kind")] for r in rows if r["content"] == HIDDEN
                ]
            record_property("phase0", json.dumps(receipt))
            if case.startswith('P-'):
                assert complete['outcome'] == 'failed' and complete.get('text'), receipt
                assert final.get('display_kind') != 'hidden', receipt
                from gateway.session_results import admission_result
                failed_result = admission_result(authority.persistence, saved.admission_id)
                assert failed_result is not None and failed_result['result'].get('silenced') is not True
                return
            assert complete["outcome"] == "completed", receipt
            assert managed or any(kind == user.get("display_kind") and allowed is not human
                                  for kind, _, allowed in checks), receipt
            assert silence_allowed(user.get('display_kind'), None) is not human

            if case.startswith("H3-"):
                assert receipt["hidden_row"] == [[HIDDEN, "hidden"]]
                assert hidden_on_wire == {"role": "assistant", "content": HIDDEN}
            elif case.startswith("F-"):
                assert retry_text == "", receipt
            elif case.startswith(("A-", "B-", "E-", "G-", "I-", "N-", "R-settle", "R-unknown")) or case == 'M-managed-marker' or 'managed-settle' in case:
                assert (not any(deltas) and not complete.get("text") and final.get("display_kind") == "hidden"), receipt
                all_records = authority.persistence.messages.read_conversation(target, ConversationRequest(view=TranscriptView.ALL, include_row_ids=True))
                final_id = next(r.row_id for r in reversed(all_records) if r.role == 'assistant')
                display = authority.persistence.messages.read_conversation(target, ConversationRequest(view=TranscriptView.DISPLAY, include_row_ids=True))
                # DISPLAY preserves rows for hydration; clients honor their hidden kind.
                assert final_id is not None and next(r for r in display if r.row_id == final_id).display_kind == 'hidden', receipt
            else:
                # Suppressible automation replies wait for their final disposition;
                # ordinary human controls still stream exactly as before.
                assert "".join(t for t in deltas if t) == (answer if human else ""), receipt
                if human:
                    assert "needed a reply" in complete["text"], receipt
                else:
                    assert complete.get("text") == answer, receipt
                assert final["content"] == answer and final.get("display_kind") != "hidden", receipt
            from gateway.session_results import admission_result
            stored = admission_result(authority.persistence, saved.admission_id)
            await _retry_settlement_failure(restore_settlement, authority, ref)
            if complete.get('text') == '' and case.startswith(('A-', 'B-', 'E-', 'F-', 'G-', 'I-', 'M-', 'N-')):
                assert stored['result']['silenced'] is True
                assert stored['result']['final_response'] == ''
                assert stored['result']['pre_transform_response'] is None
            if case.startswith('G-'):
                boundary = len(frames)
                await authority.submit(actor, Submission('human-next', ref, {'text': 'Continue normally.'}, 'queue'))
                await async_wait_until(lambda: any(f['type'] == 'message.complete' for f in frames[boundary:]), timeout=15)
                await asyncio.wait_for(asyncio.shield(live.task), timeout=10)
                second_deltas = [f['payload'].get('text') for f in frames[boundary:] if f['type'] == 'message.delta']
                assert ''.join(t for t in second_deltas if t) == 'Next human reply.'
                hidden_on_wire = [m for m in model.main_requests()[1]['messages'] if m.get('content') == SILENT]
                assert hidden_on_wire == [{'role': 'assistant', 'content': SILENT}]
        finally:
            if managed:
                await runner.stop()
                await control.stop()
                process_ownership.close()
            runner._clear_plugin_message_injector()
            runner.session_store.close_all_db_handles()
            plugins._reset_plugin_managers_for_tests()


@pytest.mark.asyncio
@pytest.mark.parametrize('first', [PROSE, SILENT, PROSE + '\nNO_REPLY', 'transformed', 'human'])
async def test_late_steer_seals_only_the_visible_first_reply(first, tmp_path, monkeypatch):
    """Two replies share one completion: a held first answer needs its own interim, not a local send."""
    from types import SimpleNamespace
    from gateway.session_busy_controls import correct

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr('gateway.run._hermes_home', tmp_path)
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-fake-e2e')
    plugins._reset_plugin_managers_for_tests()
    loop = asyncio.get_running_loop()
    frames, steers = [], []
    human = first == 'human'
    second = 'Next human reply.'

    def respond(_request):
        if steers:
            return Text(second, chunk_chars=4)
        # The provider has the final request: the steer cannot be consumed by another tool batch.
        params = {'session_id': ref.session_id, 'text': 'Extra instruction',
                  'execution_generation': authority.executing[ref.session_id]}
        steer = correct(SimpleNamespace(authority=authority, actor=actor), ref, params, verb='steer')
        steers.append(asyncio.run_coroutine_threadsafe(steer, loop).result(timeout=10)['status'])
        return Text(PROSE if human or first == 'transformed' else first, chunk_chars=4)

    with FakeLLMServer(respond) as model:
        write_hermes_home(tmp_path, model.base_url, extra_config=(
            'platform_toolsets: {tui: [todo]}\ntools: {tool_search: {enabled: "off"}}\n'
            f'plugins: {{entries: {{{PLUGIN}: {{allow_gateway_injection: true}}}}}}\n'))
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions', streaming=StreamingConfig()))
        runner._running = True
        runner._gateway_loop = loop
        authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='fixture')
        try:
            actor = SessionActor('fixture', authority.profile_id, CAPABILITIES | {'session:control'}, 'fixture')
            ref = create_local_session(authority, actor, {
                'request_id': 'create', 'source': 'tui', 'cwd': str(tmp_path), 'model': MODEL_ID, 'toolsets': ['todo'],
            })
            live = authority.sessions[ref.session_id]
            live.event_stream.observers.add(lambda frame: frames.append(frame['params']))
            if human:
                await authority.submit(actor, Submission('prompt', ref, {'text': WAKE}, 'queue'))
            else:
                runner._install_plugin_message_injector()
                plugins.discover_plugins()
                ctx = plugins.PluginContext(plugins.PluginManifest(name=PLUGIN, key=PLUGIN, source='user'),
                                            plugins.get_plugin_manager())
                if first == 'transformed':
                    rewrites = iter([SILENT, None])
                    ctx.register_hook('transform_llm_output', lambda **_: next(rewrites, None))
                assert ctx.inject_message(WAKE, session_key=live.route)
            await async_wait_until(lambda: any(f['type'] == 'message.complete' for f in frames), timeout=20)
            await asyncio.wait_for(asyncio.shield(live.task), timeout=10)
            events = [(f['type'], f['payload'].get('text'), f['payload'].get('already_streamed'))
                      for f in frames if f['type'] in ('message.delta', 'message.interim', 'message.complete')]
            assert steers == ['queued']
            assert [e for e in events if e[0] == 'message.complete'] == [('message.complete', second, None)]
            assert ''.join(text or '' for kind, text, _ in events if kind == 'message.delta') == (
                PROSE + second if human else second)
            interims = [e for e in events if e[0] == 'message.interim']
            if first in (SILENT, 'transformed'):
                assert not interims
            elif human:
                assert interims == [('message.interim', '', True)]
            else:
                assert interims == [events[0]] == [('message.interim', PROSE, False)]
        finally:
            runner._clear_plugin_message_injector()
            runner.session_store.close_all_db_handles()
            plugins._reset_plugin_managers_for_tests()
