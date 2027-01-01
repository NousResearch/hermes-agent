"""Private exec entry. No agent/config imports before adopted process authority.

stdin is the owner's bounded bootstrap/control pipe; a duplicate of stdout is
reserved for framed events before runtime imports redirect ordinary output.
Neither assignment secrets nor launch credentials appear in argv or logs.
"""
# Spawned as a bare ``sys.executable -m``: in a PM install that interpreter carries no dependencies
# until hermes_bootstrap selects the committed environment, so it must be the first import.
try:
    import hermes_bootstrap
except ModuleNotFoundError as exc:
    if exc.name != "hermes_bootstrap" and not "hermes_bootstrap".startswith(f"{exc.name}."):
        raise

import contextlib
import json
import logging
import os
import re
from pathlib import Path
import sys
import threading
import time

logger = logging.getLogger(__name__)

MAX_FRAME = 4 * 1024 * 1024
BOOTSTRAP_FIELDS = {'version', 'home', 'scope', 'policy', 'api_key', 'text', 'route', 'user_id', 'chat_id',
                    'turn_author', 'safe_mode', 'ignore_user_config'}
# The bounded run_conversation fields a turn receipt keeps (outcome, exit reason, tokens, cost,
# model): what the in-process projection commits and ``-z --usage-file`` reads.
RESULT_FIELDS = ('final_response', 'failed', 'interrupted', 'completed', 'partial', 'error', 'turn_exit_reason',
                 'api_calls', 'model', 'provider', 'prompt_tokens', 'completion_tokens', 'total_tokens',
                 'cache_read_tokens', 'cache_write_tokens', 'reasoning_tokens',
                 'estimated_cost_usd', 'cost_status', 'cost_source', 'service_tier', 'failure_reason',
                 'session_id', 'requested_model', 'served_model', '_turn_input_tokens', '_turn_output_tokens',
                 'failure_retryable', 'failure_resets_at', 'auth_kind', 'billing_block', 'free_tier', 'free_plan_limit', 'usage_window_message', 'compression_deferred',
                 'tools_may_have_run', 'refused_turn_boundary_row_id', 'pending_steer', 'silence_turn_id', 'preapproved_skipped',
                 'prompt_cache_miss_v1')
# The chat's content-free prompt-cache miss ledger (``agent.prompt_cache_lifecycle.miss.CARRY_FIELD``): sent
# only when the owner's request asked for it; a JSON object the owner parses strictly or drops.
CACHE_MISS_FIELD = 'prompt_cache_miss_v1'
# Person-authored text kept whole (``MAX_FRAME`` bounds the frame): a cut leftover /steer is a lost one.
_WHOLE_TEXT = ('final_response', 'pending_steer')
# The structured fields and their allowed keys: ``billing_block`` (``agent/billing_links.BillingBlock``
# plus ``unverified``) and ``free_tier`` (``agent/turn_recovery._stamp_free_tier``). With
# ``failure_reason``, ``failure_retryable`` and ``failure_resets_at`` they are what
# ``agent.error_surface.build_error_surface_from_result`` reads for the owner's error card.
BILLING_FIELDS = ('provider', 'provider_label', 'model', 'billing_url', 'is_nous', 'message', 'unverified')
STRUCTURED_FIELDS = {'billing_block': BILLING_FIELDS, 'free_tier': ('kind', 'message'),
                     'free_plan_limit': ('org_id', 'billing_url')}


# The owner's answer to a worker's job card nobody in the chat can answer (gateway/session_managed_worker.py).
UNWATCHED_WITHDRAW = 'withdraw_unwatched'
UNWATCHED_CAUSE = 'nobody is in this chat to answer it'
# The owner's word that the person sent new input while this worker's job suggestion waits.
DISMISS_SUGGESTION = 'dismiss_suggestion'

def _scalar(value):
    return value is None or type(value) in (bool, int, float) or (isinstance(value, str) and len(value) <= 4096)


def _structured(key, value):
    return isinstance(value, dict) and not set(value) - set(STRUCTURED_FIELDS[key]) and all(map(_scalar, value.values()))


def result_frame(result):
    """Worker side: the receipt fields of ``run_conversation``'s result, scalars only, text bounded."""
    frame = {k: (v[:4096] if isinstance(v, str) and k not in _WHOLE_TEXT else v) for k, v in result.items()
             if k in RESULT_FIELDS and k not in STRUCTURED_FIELDS and k != CACHE_MISS_FIELD
             and (v is None or type(v) in (bool, int, float, str))}
    if isinstance(result.get(CACHE_MISS_FIELD), dict):
        frame[CACHE_MISS_FIELD] = result[CACHE_MISS_FIELD]
    for key, fields in STRUCTURED_FIELDS.items():
        if isinstance(block := result.get(key), dict):
            frame[key] = {k: v[:4096] if isinstance(v, str) else v for k, v in block.items()
                          if k in fields and (v is None or type(v) in (bool, int, float, str))}
    return frame


def accept_result(result):
    """Owner side of the worker's result frame: ``(result, usage)`` in the in-process turn's shape
    (gateway projection: prompt/completion tokens as input/output), or ValueError."""
    if (not isinstance(result, dict) or set(result) - set(RESULT_FIELDS) or not isinstance(result.get('final_response'), str)
            or not isinstance(result.get('pending_steer', ''), (str, type(None)))
            or any(result.get(key) is not None and not _structured(key, result[key]) for key in STRUCTURED_FIELDS)
            or not isinstance(result.get(CACHE_MISS_FIELD, {}), dict)
            or any(not _scalar(value) for key, value in result.items()
                   if key not in _WHOLE_TEXT and key not in STRUCTURED_FIELDS and key != CACHE_MISS_FIELD)):
        raise ValueError('invalid_worker_result')
    if result.get('silence_turn_id') is not None and (not isinstance(result['silence_turn_id'], str) or not result['silence_turn_id']):
        raise ValueError('invalid_worker_result')
    accepted = dict(result)
    if not accepted.get('pending_steer'):
        accepted.pop('pending_steer', None)
    for key in STRUCTURED_FIELDS:
        if accepted.get(key) is None:
            # A failure other than a billing wall or a free-tier refusal carries no block.
            accepted.pop(key, None)
    turn_in, turn_out = accepted.pop('_turn_input_tokens', None), accepted.pop('_turn_output_tokens', None)
    if any(value is not None and (type(value) is not int or value < 0) for value in (turn_in, turn_out)):
        raise ValueError('invalid_worker_result')
    incoming, outgoing = accepted.pop('prompt_tokens', None), accepted.pop('completion_tokens', None)
    if incoming is None and outgoing is None:
        return accepted, {}
    usage = {'input_tokens': incoming or 0 if turn_in is None else turn_in,
             'output_tokens': outgoing or 0 if turn_out is None else turn_out}
    usage['total_tokens'] = usage['input_tokens'] + usage['output_tokens']
    accepted.update(input_tokens=incoming or 0, output_tokens=outgoing or 0)
    return accepted, usage


def read_frame(stream):
    line = stream.readline(MAX_FRAME + 1)
    if not line:
        raise EOFError('managed_worker_pipe_closed')
    if len(line) > MAX_FRAME or not line.endswith(b'\n'):
        raise ValueError('managed_worker_frame_too_large')
    frame = json.loads(line)
    if not isinstance(frame, dict):
        raise ValueError('invalid_managed_worker_frame')
    return frame


def encode_frame(frame):
    data = json.dumps(frame, ensure_ascii=True, allow_nan=False, separators=(',', ':')).encode() + b'\n'
    if len(data) > MAX_FRAME:
        raise ValueError('managed_worker_frame_too_large')
    return data


def validate_bootstrap(frame):
    if set(frame) - {'attachments_v1', 'detach_v1'} != BOOTSTRAP_FIELDS or frame['version'] != 1:
        raise ValueError('invalid_managed_worker_bootstrap')
    scope = frame['scope']
    fields = {'profile_id', 'session_id', 'execution_id', 'generation', 'pid', 'birth', 'secret', 'epoch'}
    if (not isinstance(scope, dict) or set(scope) != fields or scope['pid'] != os.getpid()
            or scope['profile_id'] != frame['home'] or not Path(frame['home']).is_absolute()
            or not isinstance(frame['policy'], dict)
            or any(not isinstance(frame[k], str) for k in ('text', 'route', 'user_id', 'chat_id'))
            or type(frame['safe_mode']) is not bool or type(frame['ignore_user_config']) is not bool
            or (frame['safe_mode'] and not frame['ignore_user_config'])
            or (frame['api_key'] is not None and not isinstance(frame['api_key'], str))):
        raise ValueError('invalid_managed_worker_bootstrap')
    from agent.turn_author import parse_turn_author
    if frame['turn_author'] is not None and (not isinstance(frame['turn_author'], dict)
                                            or parse_turn_author(frame['turn_author']) is None):
        raise ValueError('invalid_managed_worker_bootstrap')
    return frame


def worker_request(frame):
    """The hydrated ``request_json`` every worker-side frame reader consults, decoded once per read.
    A corrupt owner record (invalid JSON, a non-string value, or JSON that is not an object) is the
    same controlled bootstrap failure as a wrong shape, never a raw ``JSONDecodeError``/``AttributeError``."""
    policy = frame.get('policy') if isinstance(frame, dict) else None
    if not isinstance(policy, dict):
        raise ValueError('invalid_managed_worker_bootstrap')
    raw = policy.get('request_json')
    try:
        request = json.loads('{}' if raw is None or raw == '' else raw)
    except (TypeError, ValueError) as exc:
        raise ValueError('invalid_managed_worker_bootstrap') from exc
    if not isinstance(request, dict):
        raise ValueError('invalid_managed_worker_bootstrap')
    return request


def bind_worker_policy(frame):
    """Freeze the owner's assignment process-wide before any config/provider/agent import.

    The session's frozen config (never the live profile file) is what every config reader in
    this process returns afterwards, so a profile edit after creation cannot reshape it (MCP
    server definitions included). Ordinary sessions keep plugins, MCP and hooks; bypass sessions
    also bind the safe / ignore-user-config policy.
    """
    config = json.loads(frame['policy']['config_json'])
    if not frame['ignore_user_config']:
        from agent.safe_worker_policy import _bind_worker_config
        _bind_worker_config(config)
        return
    from agent.safe_worker_policy import _bind_safe_worker_policy
    _bind_safe_worker_policy(safe_mode=frame['safe_mode'], ignore_user_config=True, config=config)


class WorkerChannel:
    def __init__(self, stream):
        self.stream = stream
        self.lock = threading.Lock()

    def send(self, kind, **payload):
        data = encode_frame({'type': kind, **payload})
        with self.lock:
            self.stream.write(data)
            self.stream.flush()


# While a turn runs, the worker tells the owner its agent is still active: a quiet tool sends no
# other frame, and the owner's restart wait reads frame silence past agent.gateway_timeout as a
# wedged turn. The owner picks the interval from that timeout (``activity_interval``).
ACTIVITY_FRAME_SECONDS = 30
ACTIVITY_FRAME = {'type': 'activity'}
# The approval card fields a worker forwards and its owner admits (gateway/session_managed_worker.py):
# one set, so a field the gate adds (``runs_on``, ``boundary``, ``why``, the connector ``effect``) is never
# stripped on one side and refused on the other.
APPROVAL_FRAME_FIELDS = frozenset({'request_id', 'command', 'description', 'allow_session', 'allow_permanent',
                                   'smart_denied', 'edit', 'runs_on', 'boundary', 'why', 'effect', 'kind', 'jobs',
                                   'optional', 'file_diff', 'shell_masked', 'title'})


def activity_interval(wedge_timeout):
    """Several frames inside one wedge window, so no gap between two of them reads as silence."""
    if wedge_timeout <= 0:
        return ACTIVITY_FRAME_SECONDS  # wedge detection off: the frames only keep the clock fresh
    return max(0.05, min(ACTIVITY_FRAME_SECONDS, wedge_timeout / 4))


def forward_activity(agent, channel, done, interval=ACTIVITY_FRAME_SECONDS):
    """Send ``ACTIVITY_FRAME`` each ``interval`` in which the agent itself recorded activity
    (``_touch_activity``: tool-loop and provider-wait heartbeats), until ``done`` is set. A wedged
    agent stops touching, so its frames stop too; nothing here is user-visible."""
    while not done.wait(interval):
        idle = agent.get_activity_summary().get('seconds_since_activity')
        if idle is not None and idle < interval:
            try:
                channel.send(ACTIVITY_FRAME['type'])
            except (OSError, ValueError):
                return  # the channel closed under a finishing turn


def activity_frame_interval(frame):
    """Seconds between ``ACTIVITY_FRAME``s the owner asked for in the hydrated request, or None: an
    older owner rejects unknown frames, so it never asks and never receives one."""
    asked = worker_request(frame).get('activity_frames_v1')
    if isinstance(asked, dict) and isinstance(asked.get('interval'), (int, float)) and asked['interval'] > 0:
        return float(asked['interval'])
    return None


def schedule_outcome_callback(frame, channel):
    """The agent's ``status_callback``: forwards only what a turn-end job card saved or left out, and only
    to an owner that asked (an older one rejects unknown frames). Every other status stays in the worker."""
    if worker_request(frame).get('schedule_outcome_v1') is not True:
        return None
    from tools.cronjob_turn_proposals import OUTCOME_STATUS_KIND  # health: allow PLC0415 -- after the policy is frozen
    return lambda kind, text=None: channel.send('schedule_outcome', text=str(text)) if kind == OUTCOME_STATUS_KIND and text else None


_INTERRUPTED = object()
# The owner's control pipe closing under a live worker means the owner died (a closing owner
# signals the worker itself). The agent is interrupted at once; cooperative tools get this long.
ORPHAN_GRACE_SECONDS = 10
# When the owner dies, in-flight background subagents (daemon threads in this process) are about to be
# SIGKILLed with the process group. Give them a bounded drain to finish + persist a real terminal result
# first; a killed one is otherwise recovered next boot only as "outcome unknown" (recover_abandoned_delegations).
DELEGATION_DRAIN_SECONDS = 30


def _drain_background_delegations(budget):
    """Wait (bounded) for in-flight background subagents to finish + persist so an owner-death SIGKILL does
    not amputate a near-done one mid-write. Best-effort and read-only; on timeout the caller's hard-exit
    guarantee still fires (those get recovered next boot as outcome unknown). Returns units still in flight."""
    try:
        from agent.subagents.background import active_count
    except Exception:  # health: allow BLE001 -- best-effort on the owner-death exit path
        return 0
    deadline = time.monotonic() + budget
    while True:
        try:
            remaining = active_count()
        except Exception:  # health: allow BLE001 -- best-effort on the owner-death exit path
            return 0
        if remaining <= 0:
            return 0
        if time.monotonic() >= deadline:
            logger.warning(
                "managed worker: %d background delegation(s) still in flight after %.0fs drain; "
                "hard-exit will end them (recovered next boot as outcome unknown)", remaining, budget,
            )
            return remaining
        time.sleep(0.2)


def _die_with_owner(delay=ORPHAN_GRACE_SECONDS, before=None):
    """Then end this worker and, on POSIX, every descendant still in its process group: the owner
    spawns it as a group leader (``start_new_session``). Tools that open their own session (the
    terminal tool, background processes meant to outlive the turn) are not in it. Never a group
    this process does not lead. ``before`` runs first: it removes what the SIGKILL would otherwise leave on disk."""
    def kill():
        if before is not None:
            before()
        if os.name != 'nt' and os.getpgrp() == os.getpid():
            import signal
            os.killpg(os.getpid(), signal.SIGKILL)  # windows-footgun: ok — POSIX only
        os._exit(1)
    timer = threading.Timer(delay, kill)  # non-daemon: an exiting main thread still lets it fire
    timer.start()
    return timer


class WorkerControls:
    # Set when the owner reads ``shell_masked``: *command* is a shell command, and whether it is masked already.
    tags_shell = False
    # Set when the owner reads ``reason`` on a settle frame.
    tells_timeout = False
    # Set when the owner reads ``title``. An owner still running the version before an update refuses the frame.
    takes_title = False

    def __init__(self, channel, route, stream=None):
        self.channel, self.route = channel, route
        self.stream = stream if stream is not None else sys.stdin.buffer
        self.agent = None
        self.stopped = threading.Event()
        self.finish = threading.Event()
        self.finish_persisted = threading.Event()
        self.clarifications = {}
        self.lock = threading.Lock()
        self.reader = threading.Thread(target=self.read, name='managed-controls', daemon=True)
        self.reader.start()

    def stop(self):
        self.stopped.set()
        if self.agent is not None:
            from agent.interrupt_compat import request_hard_interrupt
            request_hard_interrupt(self.agent)  # parity with the canonical Stop (SessionAuthority.interrupt)
        with self.lock:
            for state in self.clarifications.values():
                state['answer'] = _INTERRUPTED
                state['event'].set()

    def read(self):
        stream = self.stream
        await_owner = getattr(self.channel, 'await_owner', None)
        while True:
            try:
                if not self.finish.is_set():
                    self._read_controls(stream)
                if await_owner is None:
                    return
                # Acknowledgment ends controls, not owner liveness: finish still needs its RPC.
                # Raw reads avoid holding Python's stdin buffer lock during interpreter exit.
                while os.read(stream.fileno(), 4096):
                    pass
            except ValueError:
                self.stop()
                self.finish.set()
                return
            except (EOFError, OSError):
                pass
            if self.finish_persisted.is_set():
                return
            # The turn still needs an owner: continue on its successor's socket.
            stream = await_owner(stream) if await_owner is not None else None
            if stream is None:
                break
        self.stop()
        # The owner is gone (EOF/OSError) — before the hard-exit SIGKILLs this process group, give
        # in-flight background subagents a bounded chance to finish + persist a real result (an orphaned
        # detached worker reaches this at its grace, when the timer is already ending the group, so it
        # gets no drain).
        _drain_background_delegations(DELEGATION_DRAIN_SECONDS)
        self.finish.set()
        _die_with_owner()

    def _read_controls(self, stream):
        from approval.gate import resolve_gateway_approval, withdraw_gateway_approval
        while True:
            frame = read_frame(stream)
            if frame == {'type': 'stop'}:
                self.stop()
                continue
            if frame == {'type': 'finish'}:
                self.finish.set()
                return
            include = frame.pop('include', None) if frame.get('type') == 'approval' else None
            if (set(frame) != {'type', 'prompt_id', 'value'} or frame['type'] not in {'approval', 'clarify'}
                    or not isinstance(frame['prompt_id'], str) or not isinstance(frame['value'], str)
                    or len(frame['value']) > 16384):
                raise ValueError('invalid_managed_control')
            if frame['type'] == 'approval' and frame['value'] == UNWATCHED_WITHDRAW and include is None:
                # The owner found nobody able to answer this job card: withdrawn, never allowed or denied.
                withdraw_gateway_approval(self.route, frame['prompt_id'], UNWATCHED_CAUSE)
            elif frame['type'] == 'approval' and frame['value'] == DISMISS_SUGGESTION and include is None:
                from approval.schedule_card import dismiss_optional_cards
                dismiss_optional_cards(self.route, {frame['prompt_id']})  # never a required approval
            elif frame['type'] == 'approval':
                if frame['value'] not in {'once', 'deny', 'session', 'always'}:
                    raise ValueError('invalid_managed_control')
                if include is not None and (not isinstance(include, list)
                                            or any(type(i) is not int for i in include)):
                    raise ValueError('invalid_managed_control')
                try:  # the owner checked the selection; a stale one settles nothing and keeps the reader alive
                    resolve_gateway_approval(self.route, frame['value'], request_id=frame['prompt_id'], include=include)
                except ValueError:
                    logger.warning('managed worker: job selection for %s does not fit its card', frame['prompt_id'])
            else:
                with self.lock:
                    state = self.clarifications.get(frame['prompt_id'])
                    if state is not None:
                        state['answer'] = frame['value']
                        state['event'].set()

    def approval(self, data):
        from agent.redact_approval_display import ShellCommand, redact_approval_display  # health: allow PLC0415 -- after the policy is frozen
        from approval.gate import observe_gateway_settle
        prompt_id = data['request_id']
        from approval.schedule_card import is_optional_card
        frame = {k: v for k, v in data.items() if k in APPROVAL_FRAME_FIELDS}
        if not getattr(self, 'takes_title', False):
            frame.pop('title', None)
        if getattr(self, 'tags_shell', False) and isinstance(data.get('command'), ShellCommand):
            # Neither the tag nor its ``source`` survives the frame, and every owner surface asks for ``force``.
            frame['command'] = redact_approval_display(data['command'], force=True)
            frame['shell_masked'] = True
        self.channel.send('approval', data={**frame, **({'optional': True} if is_optional_card(data) else {})})

        def settled(reason):
            timed_out = self.tells_timeout and reason == 'timeout'
            self.channel.send('prompt_settled', prompt_id=prompt_id, **({'reason': reason} if timed_out else {}))

        # Register after sending, so even an immediate answer cannot withdraw a not-yet-sent card.
        if not observe_gateway_settle(self.route, prompt_id, settled):
            settled(None)

    def clarify(self, questions):
        """clarify_tool's batch contract: ``callback(questions) -> {answers, outcome, notice?}``.
        One owner prompt per question, stopping at the first that is interrupted or unanswered;
        an empty answer is a skip (``None``), as on the other surfaces. A finite turn (``chat -q`` /
        ``-z``, bound by worker_turn_scope) answers headless at once: its viewer cannot answer."""
        from gateway.session_finite import finite_clarify_reply, finite_turn_required
        if finite_turn_required() is True:
            return finite_clarify_reply()
        answers = {}
        reply = {'answers': answers, 'outcome': 'submitted'}
        for entry in questions:
            answer = self._ask(entry['question'], entry['choices'], entry['multi_select'])
            if answer is _INTERRUPTED:
                reply['outcome'] = 'cancelled'
                break
            if answer is None:
                reply['outcome'] = 'timed_out'
                break
            answers[entry['qid']] = answer.strip() or None
        return reply

    def _ask(self, question, choices, multi_select):
        import uuid
        from approval.clarify_gateway import get_clarify_timeout
        timeout = get_clarify_timeout()  # the frozen worker config; <= 0 is unlimited, as on every surface
        prompt_id = uuid.uuid4().hex
        state = {'event': threading.Event(), 'answer': None}
        with self.lock:
            if self.stopped.is_set() or len(self.clarifications) >= 16:
                return _INTERRUPTED
            self.clarifications[prompt_id] = state
        try:
            self.channel.send('clarify', prompt_id=prompt_id, question=question,
                              choices=list(choices or []), multi_select=bool(multi_select))
            state['event'].wait(timeout if timeout > 0 else None)
            return state['answer']
        finally:
            with self.lock:
                self.clarifications.pop(prompt_id, None)
            self.channel.send('prompt_settled', prompt_id=prompt_id)


_OUTBOX_NAME = re.compile(r'[A-Za-z0-9_-]{1,200}')


def outbox_dir(home, execution_id):
    """execution_id is a ledger key ('admission-worker:<hex>'); ':' is not a legal Windows path
    character, so the private outbox directory is a portable spelling of the same identity."""
    # A legacy-imported admission id is arbitrary text; never let it name a path outside
    # worker-outboxes (``../`` on POSIX, ``..\\`` or drive spellings on Windows).
    name = execution_id.replace(':', '-') if isinstance(execution_id, str) else ''
    if not _OUTBOX_NAME.fullmatch(name):
        raise ValueError('invalid_execution_id')
    return Path(home) / 'worker-outboxes' / name


def discover_profile_mcp(policy):
    """The owner's MCP registry never crosses into this fresh interpreter; connect the profile's
    configured servers here, filtered to the frozen toolset selection, before tool discovery snapshots
    agent.tools. Safe mode keeps its deliberate no-MCP policy (discover_mcp_tools returns [])."""
    from hermes_cli.mcp_startup import connect_for_one_turn_process
    connect_for_one_turn_process(list(policy.toolsets), logger=logger)


def retire_agent(agent):
    """A settled admission is a turn boundary, not the end of the session: the owner's
    in-process agent keeps its background processes, sandbox and browser between turns
    (release_clients), so the worker must too. Only memory extraction is turn-final work.
    A Kanban worker is one-shot: its post-turn review is a daemon thread the exit would kill
    mid-write, so the worker waits (bounded) for it first."""
    from agent.background_review import REVIEW_TEARDOWN_WAIT_SECONDS, kanban_worker_turn, wait_for_background_review
    if kanban_worker_turn():
        wait_for_background_review(agent, timeout=REVIEW_TEARDOWN_WAIT_SECONDS)
    # A boundary task queued this turn (LLM-bound extraction) would be cancelled by the
    # provider shutdown's short drain; give it the same bounded head start cli_shutdown does.
    manager = getattr(agent, '_memory_manager', None)
    if manager is not None:
        manager.flush_pending(timeout=10)
    messages = getattr(agent, '_session_messages', None)
    agent.shutdown_memory_provider(messages if isinstance(messages, list) else None)
    agent.release_clients()


def tool_frame(call_id, name, args, *result):
    """The callback arguments an in-process turn publishes from (executor-redacted display args,
    the result and its failure verdict); the owner builds the shared tool event from them."""
    frame = {'tool_call_id': str(call_id or ''), 'name': str(name or 'tool'), 'args': args if isinstance(args, dict) else {}}
    if result:
        from agent.display import _detect_tool_failure
        frame['result'] = result[0] if isinstance(result[0], str) else str(result[0])
        frame['is_error'] = bool(_detect_tool_failure(frame['name'], result[0])[0])
    from gateway.session_tool_events import bounded_args, bounded_result
    frame['args'] = bounded_args(frame['args'])
    if result:
        frame['result'] = bounded_result(result[0], frame['is_error'])
    return json.loads(json.dumps(frame, default=str))


def _adopt_worker(rpc, scope, channel):
    """``worker.adopt`` for this turn's reservation. A detachable worker's owner can change while
    adoption is in flight: the successor's newer epoch is accepted only once that successor has
    reattached the control channel with it, and the turn's fence then follows it."""
    from agent.runtime_session_store import WorkerOwnerUnavailable
    claim = {k: v for k, v in scope.items() if k != 'epoch'}
    try:
        adopted = rpc('worker.adopt', **claim)
    except WorkerOwnerUnavailable:
        # Discovery failed before anything was sent: retry once, only with a confirmed successor.
        if channel is None or not channel.await_reattach(0):
            raise
        with channel.lock:
            if channel.orphaned or channel.epoch is None or channel.epoch <= scope['epoch']:
                raise
        adopted = rpc('worker.adopt', **claim)
    if adopted['owner_epoch'] != scope['epoch']:
        if channel is None or adopted['owner_epoch'] < scope['epoch'] or not channel.await_reattach(0):
            raise RuntimeError('stale_epoch')
        with channel.lock:
            if channel.orphaned or channel.epoch != adopted['owner_epoch']:
                raise RuntimeError('stale_epoch')
            scope['epoch'] = channel.epoch
    return adopted


def execute(frame, channel, controls_in=None):
    # The owner RPC below imports gateway/config modules (hermes_cli.config, providers,
    # hermes_cli.plugins) transitively; the policy must already be frozen when they load.
    bind_worker_policy(frame)
    from agent.runtime_session_store import RuntimeSessionStore, WorkerRPC
    scope = dict(frame['scope'])
    # This process serves exactly one turn of one profile: bind it as the runtime scope. The
    # profile state is this process's own (its environment names the home), so only the slot.
    from hermes_scope import LOCAL_OWNER, LOCAL_TENANT, Fence, Scope, push_state
    push_state(scope=Scope(LOCAL_TENANT, frame['home'], LOCAL_OWNER).for_turn(
        scope['session_id'], scope['execution_id'], Fence(scope['epoch'], scope['generation'])))
    rpc = WorkerRPC(frame['home'])
    detachable = 'detach_v1' in frame
    # A detachable worker must notice owner EOF from adoption on (and while MCP discovery blocks):
    # that EOF is what lets a successor reattach a worker whose owner stopped mid-adoption.
    controls = WorkerControls(channel, frame['route'], controls_in) if detachable else None
    if detachable:
        from agent.managed_worker_detach.channel import DetachedRPC
        rpc = DetachedRPC(rpc, channel)
    adopted = _adopt_worker(rpc, scope, channel if detachable else None)
    if scope['epoch'] != frame['scope']['epoch']:
        push_state(scope=Scope(LOCAL_TENANT, frame['home'], LOCAL_OWNER).for_turn(
            scope['session_id'], scope['execution_id'], Fence(scope['epoch'], scope['generation'])))
    store = RuntimeSessionStore(rpc, scope, outbox_dir(frame['home'], scope['execution_id']), adopted)
    from agent.tool_dispatch_evidence import owner_requests_tool_dispatch
    store.records_tool_dispatch = owner_requests_tool_dispatch(frame)
    from gateway.session_kanban import bind_worker_context
    bind_worker_context(frame)
    # Background processes a previous admission of this session started outlive that worker
    # (F24); adopt them so process_manage in this turn can poll and kill them.
    from terminal_backends.process_registry import process_registry
    process_registry.recover_from_checkpoint()
    # Store construction binds the delegation ledger before tool discovery.
    from gateway.session_policy import restore_policy, policy_scope, register_worker_hooks
    policy = restore_policy(frame['policy'])
    register_worker_hooks(policy)
    discover_profile_mcp(policy)
    from run_agent import AIAgent
    from approval.gate import register_gateway_notify, unregister_gateway_notify
    from approval.context import set_current_session_key
    # Bound before the attachment rebinding below widens ``frame``'s inferred value type.
    route: str = frame['route']
    set_current_session_key(route)
    os.environ['HERMES_GATEWAY_SESSION'] = '1'
    from gateway.session_worker_construct import (
        checkpoint_agent_kwargs, construct_kwargs, routing_agent_kwargs, worker_disabled_toolsets)
    config = policy.config()
    construct = {'ephemeral_system_prompt': policy.skills_prompt, **construct_kwargs(frame)}
    from agent.background_review import kanban_worker_turn
    # A Kanban turn keeps the post-turn review (the card's native skill/memory improvement) only
    # for a profile that opted in; the worker waits for it in retire_agent before the one-shot exit.
    kanban_turn = kanban_worker_turn()
    if controls is None:
        controls = WorkerControls(channel, frame['route'], controls_in)
    request = worker_request(frame)
    controls.tags_shell = request.get('approval_shell_v1') is True
    controls.tells_timeout = request.get('settle_timeout_v1') is True
    controls.takes_title = request.get('approval_title_v1') is True
    register_gateway_notify(frame['route'], controls.approval)
    agent = None
    turn_done = threading.Event()  # ends forward_activity
    try:
        with policy_scope(policy, home=frame['home']):
            # The owner holds this chat's miss ledger between workers; asked, this turn continues it.
            from agent.prompt_cache_lifecycle.miss import export_state as export_cache_miss, restore_state
            carried_miss = request.get(CACHE_MISS_FIELD)
            if isinstance(carried_miss, dict):
                restore_state(scope['session_id'], carried_miss)
            agent = _construct_agent(frame, AIAgent, policy, model=policy.model, provider=policy.provider, base_url=policy.base_url,
                api_key=frame['api_key'], session_db=store, session_id=scope['session_id'],
                # delegate_task stays offered: each child is reserved by the owner under this
                # execution (agent/runtime_session_child.py) and retires with it.
                enabled_toolsets=list(policy.toolsets), disabled_toolsets=worker_disabled_toolsets(policy, config),
                max_iterations=policy.max_turns,
                reasoning_config=policy.reasoning_config,
                # ``tool`` / ``oneshot`` are storage labels for a CLI-surface agent (session_policy.SURFACES).
                platform=policy.platform if policy.source in ('tool', 'oneshot') else policy.source,
                gateway_session_key=frame['route'], user_id=frame['user_id'], chat_id=frame['chat_id'],
                skip_context_files=policy.ignore_rules, load_soul_identity=not policy.ignore_rules,
                skip_memory=policy.ignore_rules, skip_memory_prompt=policy.ignore_rules,
                skip_background_review=not kanban_turn, quiet_mode=True,
                pass_session_id=policy.pass_session_id,
                **checkpoint_agent_kwargs(config), **construct,
                **routing_agent_kwargs(config, policy.model, policy.provider, policy.base_url),
                stream_delta_callback=lambda text: channel.send('delta', text=text) if text else None,
                clarify_callback=controls.clarify, status_callback=schedule_outcome_callback(frame, channel),
                tool_start_callback=lambda call_id, name, args: channel.send('tool.start', **tool_frame(call_id, name, args)),
                tool_complete_callback=lambda call_id, name, args, result: channel.send('tool.complete',
                                                                                         **tool_frame(call_id, name, args, result)))
            controls.agent = agent
            if isinstance(carried_miss, dict):
                # The engine restored its counts while the agent was built; the turn has rewritten nothing yet.
                from agent.prompt_cache_lifecycle.miss import adopt_worker_baseline
                adopt_worker_baseline(agent)
            interval = activity_frame_interval(frame)
            if interval is not None:
                from agent.memory_provider import spawn_context_thread
                spawn_context_thread(forward_activity, name='managed-activity',
                                     args=(agent, channel, turn_done, interval)).start()
            if controls.stopped.is_set():
                from agent.interrupt_compat import request_hard_interrupt
                request_hard_interrupt(agent)
            channel.send('ready', pid=os.getpid())
            history = store.get_messages_as_conversation(scope['session_id'], repair_alternation=True)
            from gateway.session_kanban import run_worker_turns
            if 'attachments_v1' in frame:
                from gateway.session_ingress_media import restore_attachments
                from agent.image_routing import build_native_content_parts
                media = restore_attachments(frame)
                content, skipped = build_native_content_parts(frame['text'], media['media_urls'])
                if skipped:
                    raise ValueError('managed_attachment_unavailable')
                frame = {**frame, 'text': content}
            before = (getattr(agent, 'session_prompt_tokens', 0) or 0,
                      getattr(agent, 'session_completion_tokens', 0) or 0)
            # Most failed results name no provider or model; the owner's error card needs the agent's.
            result = {'provider': getattr(agent, 'provider', None), 'model': getattr(agent, 'model', None),
                      **run_worker_turns(agent, frame, history)}
            # A preapproved-only chat's skips happened in this process; the owner keeps the chat's report.
            from approval.preapproved import export as export_preapproved_skipped
            if (skipped_report := export_preapproved_skipped(route)) is not None:
                result['preapproved_skipped'] = skipped_report
            if isinstance(carried_miss, dict) and (miss_state := export_cache_miss(agent)) is not None:
                result[CACHE_MISS_FIELD] = miss_state
            turn_done.set()
            result['_turn_input_tokens'] = max(0, (getattr(agent, 'session_prompt_tokens', 0) or 0) - before[0])
            result['_turn_output_tokens'] = max(0, (getattr(agent, 'session_completion_tokens', 0) or 0) - before[1])
            retire_agent(agent)
            agent = None
            # The auto-title thread bills through this store from a daemon thread; a title landing
            # after execution.finish is a stale_generation write that fails the close-time flush.
            from agent.title_generator import wait_for_title_upgrades
            wait_for_title_upgrades()
            store.flush_token_counts()
            if result.get('final_response') is None and (result.get('interrupted') or result.get('failed')):
                result['final_response'] = ''
            channel.send('result', result=result_frame(result))
            if not _await_finish(controls, channel):
                raise ValueError('managed_finish_timeout')
            store.finish()
            if detachable:
                controls.finish_persisted.set()
            channel.send('finished')
    finally:
        turn_done.set()
        unregister_gateway_notify(frame['route'])
        if agent is not None:
            retire_agent(agent)
        try:
            store.close()
        finally:
            with contextlib.suppress(Exception):  # a failing socket close never replaces the turn's outcome
                rpc.close()


def _await_finish(controls, channel):
    """The owner's ``finish`` for the sent result. A detachable channel whose owner went away
    meanwhile waits for the next owner, which is handed the result again on reattach."""
    resend = getattr(channel, 'hold_result', None)
    if resend is not None:
        return resend(controls.finish)
    return controls.finish.wait(30)


def _construct_agent(frame, factory, policy, **kwargs):
    """Agent construction resolves the provider credentials; a Kanban attempt that fails here
    still books the one-shot exit mapping (quota wall 75, re-login 78) before the crash."""
    try:
        from gateway.session_worker_construct import worker_route
        return factory(**{**kwargs, **worker_route(policy, kwargs)})
    except Exception as exc:
        from gateway.session_kanban import record_start_failure
        record_start_failure(frame, exc)
        raise


def hello():
    """Identity the owner verifies before it reserves: this interpreter's pid and birth plus
    the ancestor chain it observes. Launchers (uv's venv python.exe) put the owner's Popen
    handle one or two hops above; the owner, never this process, decides whether they match."""
    import psutil
    from hermes_cli.process_identity import worker_birth
    me = psutil.Process()
    return {'pid': me.pid, 'birth': worker_birth(me), 'ancestors': [p.pid for p in me.parents()[:3]]}


def _claim_stdin_control():
    """Control frames come from a private, non-inheritable dup of stdin; fd 0 is left on NUL.

    The owner keeps the control pipe's write end open for the whole run, so anything else holding
    the pipe blocks on it instead of seeing EOF. A child started without ``stdin=`` gets fd 0 (and
    on Windows a duplicate of ``STD_INPUT_HANDLE``): ``git rev-parse`` from the version probe never
    returned and the worker hung before its first model call (#152551, #146955). On Windows a
    blocking read on fd 0 also holds the UCRT per-fd lock, so a native DLL init that probes stdin
    (libgfortran inside numpy, reached from ``mem0 -> qdrant_client``) waits on it forever (#142271).

    The returned stream is this process's for its whole life: the reader may still be parked in it
    when the process ends, so nothing closes it (a close would hand its fd number to the next open).
    """
    stream = os.fdopen(os.dup(sys.stdin.fileno()), 'rb')  # windows-footgun: ok — binary control frames; os.dup is non-inheritable
    try:
        null_fd = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null_fd, sys.stdin.fileno())
        os.close(null_fd)
    except BaseException:
        stream.close()  # fd 0 still on the control pipe: give the dup back instead of leaking it while raising
        raise
    if sys.platform == 'win32':
        import ctypes
        import msvcrt
        # Popen hands a child without stdin= GetStdHandle(STD_INPUT_HANDLE), not fd 0.
        ctypes.windll.kernel32.SetStdHandle(-10, msvcrt.get_osfhandle(0))  # type: ignore[attr-defined]  # STD_INPUT_HANDLE
    return stream


def main():
    channel = WorkerChannel(os.fdopen(os.dup(sys.stdout.fileno()), 'wb', buffering=0))  # windows-footgun: ok — binary frames
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    # This process's own stderr only, never the channel. The owner drains it into the profile's
    # private managed-worker.log, redacting each line (patterns plus this worker's launch key and
    # assignment secret) before it reaches disk; this process never opens a profile log itself.
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler(sys.stderr))
    logger.propagate = False
    try:
        channel.send('hello', **hello())
        # Claimed inside the try so a failure still reaches the owner as an error frame instead of a
        # silent death; nothing reads stdin before this point, so the deadlock window is unchanged.
        controls_in = _claim_stdin_control()
        frame = validate_bootstrap(read_frame(controls_in))
        if 'detach_v1' in frame:
            from agent.managed_worker_detach.channel import DetachableChannel, detach_spec, identity
            channel = DetachableChannel(channel.stream, detach_spec(frame), identity(frame['scope']))
        execute(frame, channel, controls_in)
    except Exception:
        # Runtime exceptions can contain credentials; the owner gets no raw traceback.
        logger.exception('managed worker failed')
        channel.send('error', reason='managed_worker_failed')
        return 1
    finally:
        drain = getattr(channel, 'drain_before_exit', None)
        if drain is not None:
            drain()
        channel.stream.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
