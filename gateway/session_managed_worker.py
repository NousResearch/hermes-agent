"""Admission-owned production exec; observers never own the worker lifetime."""
import asyncio
from contextlib import contextmanager, suppress
from collections import deque
from dataclasses import asdict, replace
from functools import partial
import json
import logging
import os
import queue
import threading
from types import SimpleNamespace
from pathlib import Path
import subprocess
import sys
import time

from agent.managed_worker import (
    ACTIVITY_FRAME, APPROVAL_FRAME_FIELDS, CACHE_MISS_FIELD, UNWATCHED_WITHDRAW, accept_result, activity_interval,
    encode_frame, read_frame, worker_request,
)
from agent.redact_approval_display import ShellCommand
from approval import preapproved
from gateway.session_worker_reservation import owner_worker_subject, reserve_admission_worker
from persistence.core.errors import AuthorityRefusal
from persistence.workers.vocabulary import admission_id_from_worker_execution_id, admission_worker_execution_id

# The interpreter only imports psutil before it introduces itself; a child silent this long
# is wedged (loader/stdio stall), not slow.
HELLO_SECONDS = 60
# After Stop the child interrupts its agent and emits its result; the owner terminates a
# child that has not acknowledged within this window instead of waiting on the pipe forever.
STOP_ACK_SECONDS = 30
# How long a lost attempt's board note may hold up settling its admission (the note is
# advisory; a busy board's write finishes in the background).
LOSS_RECORD_WAIT_S = 10
# Own session (POSIX): a worker whose owner died kills its whole group (managed_worker
# _die_with_owner), at once or, with gateway.detached_workers, once no new owner reattached it
# within its grace; on Windows it exits itself.
# detached-spawn: ok — covered: the worker kills its own group when no owner holds it (_die_with_owner)
WORKER_POPEN = {'start_new_session': True, 'close_fds': True}

logger = logging.getLogger(__name__)


class ManagedExecutionUnknown(RuntimeError):
    """The committed unknown verdict stops the FIFO without forging failed settlement."""


class ManagedWorkerHandedOff(asyncio.CancelledError):
    """A stopping owner handed its detachable worker to the next one (``gateway.detached_workers``):
    the turn is neither settled nor lost here, and the drain ends as if cancelled."""


def managed_policy(authority, ref):
    from gateway.session_policy import policy_for_source
    return policy_if_managed(policy_for_source(authority.runner, authority.sessions[ref.session_id].source))


def policy_if_managed(policy):
    """``policy`` when its session executes out of process, else None. Bypass (safe / config-only)
    sessions always do; other local sessions only under the explicit custom-provider opt-in.

    The frozen creation snapshot, not current profile config, chooses execution.
    """
    if policy is None:
        return None
    if policy.ignore_user_config or policy.kanban_json is not None:
        return policy
    if policy.config().get('gateway', {}).get('managed_workers') is not True:
        return None
    request = json.loads(policy.request_json)
    if policy.platform != 'cli' or request.get('provider') != 'custom' or not request.get('base_url'):
        raise AuthorityRefusal('unsupported_managed_policy')
    return policy


def _automation_kind(row):
    """The display kind a LOCAL automation turn's reply is settled under, or None for a person's turn.
    Read from the committed admission row, so a resumed turn settles as the one its first owner launched."""
    automation = row['payload'].get('local_automation_v1')
    if not automation:
        return None
    from gateway.response_filters import INTERNAL_NOTIFICATION_DISPLAY_KIND, MACHINERY_DISPLAY_KINDS
    kind = automation.get('display_kind')
    return kind if kind in MACHINERY_DISPLAY_KINDS else INTERNAL_NOTIFICATION_DISPLAY_KIND


def _bootstrap(authority, ref, row, policy, scope, text=None):
    from gateway.session_ingress import row_turn_author
    from gateway.session_authorities import owner_scope
    from gateway.session_policy import later_backups, profile_read_scope, route_launch_key
    from gateway.session_policy_credentials import recover_config_secrets
    from hermes_cli.fallback_config import get_fallback_chain
    terminal = json.loads(policy.terminal_json)
    if policy.config_secret_ref:
        for path, value in recover_config_secrets(authority, policy).items():
            if path[0] is None:
                terminal[path[1]] = value
    live = authority.sessions[ref.session_id]
    # This turn's facts ride the per-turn hydrated request (the bootstrap field set is closed):
    # the admission's one-shot flags, the route's YOLO as of now (never the frozen launch flag) and
    # the committed surface (HUD / live voice / voice turn) when admission recorded one.
    # A Kanban card's turn is the dispatcher's: finite (a card admitted before cards were finite keeps
    # its committed payload) and never a person's; a `chat -q` a Hermes turn ran says so itself.
    card = policy.kanban_json is not None
    automation_kind = _automation_kind(row)
    request: dict[str, object] = dict(json.loads(policy.request_json), turn_v1={
        **({'automation_kind': automation_kind} if automation_kind else {}),
        'finite': row['payload'].get('finite', False) or card, 'unattended': row['payload'].get('unattended') is True,
        'yolo': _session_yolo(authority, live.route, policy),
        # The chat's /approvals preapproved lives in this process: the child refuses as the owner would.
        **({'preapproved': True} if preapproved.is_active(live.route) else {}),
        **({'hermes_launched': True} if row['payload'].get('hermes_launched') is True or card else {}),
        **({'surface_v1': row['payload']['surface_v1']} if row['payload'].get('surface_v1') else {}),
        **({'display_v1': row['payload']['display_v1']} if row['payload'].get('display_v1') else {})})
    from gateway.session_worker_construct import construct_inputs, with_backup_entries
    # This owner consumes the worker's ACTIVITY_FRAME, often enough for its wedge timeout.
    from gateway.run import _float_env
    request['activity_frames_v1'] = {'interval': activity_interval(_float_env("HERMES_AGENT_TIMEOUT", 1800))}
    # This owner stores the worker's tool.dispatch receipts; the worker records one before each handler.
    request['tool_dispatch_v1'] = {'before_handler': True}
    # This owner shows the chat what a turn-end job card saved (``_schedule_outcome_frame``).
    request['schedule_outcome_v1'] = True
    # This owner reads ``shell_masked`` on an approval frame (an older one refuses the unknown field).
    request['approval_shell_v1'] = True
    request['approval_title_v1'] = True  # and ``title``, likewise
    request['settle_timeout_v1'] = True  # and ``reason: timeout`` on a settle frame
    # This owner holds the chat's prompt-cache miss ledger between workers (``_hold_cache_miss``).
    from agent.prompt_cache_lifecycle.miss import held_state
    request[CACHE_MISS_FIELD] = held_state(authority.profile_id, scope['session_id'])
    # One read of a following session's profile: its model, endpoint, key and fallbacks never come from two configs.
    with profile_read_scope(policy, authority, for_turn=True):
        request['construct_v1'] = construct_inputs(authority, policy, live.source.chat_id, live.source)
        config, model = _worker_config(authority, policy), policy.current_model(authority)
        with owner_scope(authority):
            if backups := later_backups(authority, policy):
                config = with_backup_entries(config, backups)
                request['construct_v1']['fallback_model'] = get_fallback_chain(backups)  # the read its entries came from
    hydrated = replace(policy, model=model, toolsets=policy.current_toolsets(config), config_json=json.dumps(config),
                       request_json=json.dumps(request), terminal_json=json.dumps(terminal),
                       credential_ref=None, config_secret_ref=None)
    return {'version': 1, 'home': authority.profile_id, 'scope': scope,
            'policy': asdict(hydrated), 'api_key': route_launch_key(authority, policy, config),
            'text': row['payload']['text'] if text is None else text, 'route': live.route,
            **({'attachments_v1': row['payload']['attachments_v1']} if 'attachments_v1' in row['payload'] else {}),
            'user_id': live.source.user_id, 'chat_id': live.source.chat_id,
            'turn_author': row_turn_author(policy, row),
            'safe_mode': policy.safe_mode, 'ignore_user_config': policy.ignore_user_config}


def _worker_config(authority, policy):
    """The frozen session config the child binds as its only config (``bind_worker_policy``).
    ``command_allowlist`` is approval state rather than launch policy: an ``always`` grant an
    earlier worker of an ordinary session persisted, or one the operator removed by hand, comes
    from the live profile file, as it did before the child's config was frozen. So does
    ``openrouter.min_coding_score``, a request option. Bypass sessions never read the profile."""
    config = policy.config(authority)
    home = Path(str(authority.profile_id))
    if policy.ignore_user_config or not home.is_absolute():
        return config
    from gateway.run import _load_gateway_config
    from hermes_cli.config import cfg_get
    live = _load_gateway_config(home / 'config.yaml')
    config.pop('command_allowlist', None)
    if live.get('command_allowlist') is not None:
        config['command_allowlist'] = live['command_allowlist']
    config['openrouter'] = {**(config.get('openrouter') or {}),
                            'min_coding_score': cfg_get(live, 'openrouter', 'min_coding_score')}
    return config


def _session_yolo(authority, route, policy):
    """The route's bypass as the in-process turn arms it on the owner, the one place a revocation
    is recorded: a ``--yolo`` launch seeded once per boundary, then the persisted ``/yolo`` copy."""
    from approval.gate import is_session_yolo_enabled
    from approval.yolo import restore_gateway_yolo
    store = getattr(authority.runner, 'session_store', None)
    entry = store.lookup_by_session_key(route) if store is not None else None
    restore_gateway_yolo(route, getattr(entry, 'yolo', None), launch=bool(policy.yolo))
    return is_session_yolo_enabled(route)


@contextmanager
def worker_turn_scope(frame):
    """Child side of ``turn_v1``: bind what the in-process turn binds on the owner
    (execute_finite_admission, the route's YOLO, the committed surface), so ``chat -q``/``-z``
    never park a prompt, the session's current YOLO governs this child and a HUD / live-voice /
    voice turn reaches the model as it does in process. Frames without it bind nothing."""
    from gateway.session_finite import finite_turn_scope
    from gateway.session_display import display_turn_scope, restore_display
    from gateway.session_surface import restore_surface, surface_turn_scope
    turn = worker_request(frame).get('turn_v1')
    if turn is None:
        yield
        return
    from gateway.response_filters import MACHINERY_DISPLAY_KINDS
    flags = {k: v for k, v in turn.items() if k not in ('surface_v1', 'display_v1', 'automation_kind')} if isinstance(turn, dict) else None
    if (isinstance(turn, dict) and 'automation_kind' in turn
            and (not isinstance(turn['automation_kind'], str) or turn['automation_kind'] not in MACHINERY_DISPLAY_KINDS)):
        raise ValueError('invalid_managed_worker_bootstrap')
    if (flags is None
            or not {'finite', 'unattended', 'yolo'} <= set(flags) <= {'finite', 'unattended', 'yolo', 'hermes_launched', 'preapproved'}
            or any(type(v) is not bool for v in flags.values()) or (turn['unattended'] and not turn['finite'])
            or flags.get('hermes_launched') is False or flags.get('preapproved') is False):
        raise ValueError('invalid_managed_worker_bootstrap')
    try:
        surface = restore_surface(turn['surface_v1']) if 'surface_v1' in turn else None
        display = restore_display(turn['display_v1']) if 'display_v1' in turn else None
    except AuthorityRefusal as exc:
        raise ValueError('invalid_managed_worker_bootstrap') from exc
    if turn['yolo']:
        from approval.gate import enable_session_yolo
        enable_session_yolo(frame['route'])
    if turn.get('preapproved'):
        preapproved.enable(frame['route'])
    with finite_turn_scope(turn['finite'], turn['unattended'], turn.get('hermes_launched') is True), \
            surface_turn_scope(surface), \
            display_turn_scope(frame['scope']['execution_id'], display):
        from agent.reply_delivery import reply_admission
        token = reply_admission.set(admission_id_from_worker_execution_id(frame['scope']['execution_id']))
        try:
            yield
        finally:
            reply_admission.reset(token)


class ManagedWorker:
    def __init__(self, process):
        self.process = process
        # Verified interpreter behind the handle (a launcher trampoline may sit between).
        self.worker = None
        self.write_lock = threading.Lock()
        self.commands = queue.Queue(maxsize=16)
        self.closed = threading.Event()
        # Owner-side activity clock: a turn with no frame past agent.gateway_timeout is wedged.
        self.last_frame_at = time.monotonic()
        # Latched the moment Stop is admitted, before any pipe write: the owner's read loop
        # supervises it even while the child has not yet said hello or read its bootstrap.
        self.stop = asyncio.Event()
        # Monotonic instant of the FIRST Stop: one acknowledgment budget runs from here, never
        # renewed by the child's later output or by a repeated Stop.
        self.stopped_at = None
        # The gateway restart/shutdown reason when that stop (not a user's) signalled this worker.
        self.stop_cause = None
        self.writer = threading.Thread(target=self._write_controls, name='managed-control-writer', daemon=True)
        # One dedicated reader thread per worker (never the loop's shared default executor, which
        # parked pipe reads would exhaust). It reads one frame per demand, so the pipe keeps its
        # backpressure, and posts it here; a cancelled next_frame leaves the frame for the next.
        self.reader = None
        self._demand = threading.Semaphore(0)
        self._requested = False
        self._frames = deque()
        self._arrived = None
        self.stderr_drain = None
        # Exact secrets this worker was handed; the stderr sink scrubs them besides the patterns.
        self.secrets = []
        # Bootstrapped with ``detach_v1``: a stopping owner hands it over instead of stopping it.
        self.detachable = False
        self.handed_off = False

    def _write_controls(self):
        try:
            while not self.closed.is_set():
                try:
                    frame = self.commands.get(timeout=.5)
                except queue.Empty:
                    continue
                self.send(frame)
        except (OSError, ValueError):
            self.closed.set()

    def _read_frames(self, loop):
        """Reader thread body. It owns ``stdout``: no other thread closes it under a blocked read."""
        try:
            while self._demand.acquire() and not self.closed.is_set():
                item = self._read_turn_frame()
                try:
                    loop.call_soon_threadsafe(self._deliver, item)
                except RuntimeError:
                    return  # the owner loop has closed; nobody is left to read for
                if isinstance(item, Exception):
                    return
        finally:
            self.process.stdout.close()

    def _read_turn_frame(self):
        """The next frame the turn loop handles. ``ACTIVITY_FRAME`` (the worker's agent is still
        active) only moves ``last_frame_at`` and never reaches it, so it renders nowhere and never
        counts as a Stop acknowledgment."""
        while True:
            try:
                item = read_frame(self.process.stdout)
            except (EOFError, ValueError, OSError, RecursionError) as exc:
                return exc  # EOF / invalid or oversized frame / closed pipe: the owner raises it
            if item != ACTIVITY_FRAME:
                return item
            self.last_frame_at = time.monotonic()

    def _deliver(self, item):
        self.last_frame_at = time.monotonic()
        self._frames.append(item)
        self._arrived.set()

    def _take(self):
        item = self._frames[0]
        if isinstance(item, Exception):
            raise item  # stays queued: the reader has exited, every later read fails the same way
        self._frames.popleft()
        self._requested = False
        if not self._frames:
            self._arrived.clear()
        return item

    def drain_stderr(self, path):
        """Route the child's stderr (its tracebacks and redirected prints) into the profile's
        bounded, redacted, private log instead of discarding it."""
        from agent.memory_provider import spawn_context_thread
        from gateway.session_managed_worker_log import drain_worker_stderr
        self.stderr_drain = spawn_context_thread(drain_worker_stderr, name='managed-stderr-drain',
                                                 args=(self.process.stderr, path, self.process.pid, lambda: self.secrets))
        self.stderr_drain.start()

    def control(self, frame):
        if self.closed.is_set():
            raise AuthorityRefusal('managed_worker_lost')
        if frame == {'type': 'stop'}:
            if self.stopped_at is None:
                self.stopped_at = time.monotonic()
            self.stop.set()
        try:
            self.commands.put_nowait(frame)
        except queue.Full as exc:
            raise AuthorityRefusal('worker_control_backpressure') from exc

    def _stop_budget(self, ack):
        """Seconds left of the ``ack`` window that opened at the first Stop. Pure: only
        ``control`` stamps ``stopped_at``, so a read before any Stop (the hello) never starts
        the window a later Stop must receive in full."""
        return self.stopped_at + ack - time.monotonic()

    async def next_frame(self, timeout, ack):
        """Read one frame. A requested Stop bounds supervision to ``ack`` seconds TOTAL from the
        first Stop: a child that keeps emitting valid frames is escalated on the same deadline as a
        silent one, instead of leaving the turn started behind it."""
        if self.reader is None:
            self._arrived = asyncio.Event()
            from agent.memory_provider import spawn_context_thread
            self.reader = spawn_context_thread(self._read_frames, name='managed-frame-reader',
                                               args=(asyncio.get_running_loop(),))
            self.reader.start()
        if not self._frames and not self._requested:
            self._requested = True
            self._demand.release()
        arrived = asyncio.ensure_future(self._arrived.wait())
        stopper = asyncio.ensure_future(self.stop.wait())
        try:
            if not self._frames and not self.stop.is_set():
                await asyncio.wait({arrived, stopper}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                if not self._frames and not self.stop.is_set():
                    raise AuthorityRefusal('managed_worker_hello_timeout')
            if not self._frames:
                # Only a latched Stop gets here; its window runs from the first Stop.
                remaining = self._stop_budget(ack)
                if remaining > 0:
                    await asyncio.wait({arrived}, timeout=remaining)
            if not self._frames:
                raise AuthorityRefusal('managed_worker_stopped')
            return self._take()
        finally:
            stopper.cancel()
            arrived.cancel()

    def interrupt(self, message=None):
        """The ``interrupt(message=None)`` ABI ``request_hard_interrupt`` falls back to; the worker
        takes no message, only Stop."""
        if self.handed_off:
            raise AuthorityRefusal('runtime_draining')
        self.control({'type': 'stop'})

    def respond(self, kind, prompt_id, value, include=None):
        # A handed-off worker reads its next owner's controls: the prompt stays pending for that owner.
        if self.handed_off:
            raise AuthorityRefusal('runtime_draining')
        self.control({'type': kind, 'prompt_id': prompt_id, 'value': value,
                      **({'include': include} if include is not None else {})})

    def send(self, frame):
        with self.write_lock:
            self.process.stdin.write(encode_frame(frame))
            self.process.stdin.flush()
            if self.handed_off:
                # A hand_off that found this write in progress left the hang-up to it.
                self._hang_up()

    def _signal_worker(self, kill):
        """Signal the verified interpreter, not only the handle: a launcher that exec-chained
        or exited leaves the real worker outside the Popen's reach."""
        import psutil
        if self.worker is None or self.worker[0] == self.process.pid:
            return
        try:
            proc = psutil.Process(self.worker[0])
            from hermes_cli.process_identity import worker_birth
            if worker_birth(proc) == self.worker[1]:
                (proc.kill if kill else proc.terminate)()
        except psutil.Error:
            pass

    def _signal_group(self, kill):
        """POSIX: signal the worker's whole process group (it leads one, WORKER_POPEN), so the tool
        children a killed worker never reaps with _die_with_owner go too. Only while the leader is
        unreaped and still leads its group; otherwise (Windows, gone) the handle alone."""
        if os.name != 'nt' and self.process.poll() is None:
            import signal
            try:
                if os.getpgid(self.process.pid) == self.process.pid:
                    os.killpg(self.process.pid, signal.SIGKILL if kill else signal.SIGTERM)  # windows-footgun: ok — POSIX only
                    return
            except (ProcessLookupError, PermissionError):
                pass
        (self.process.kill if kill else self.process.terminate)()

    def hand_off(self):
        """Leave the worker running for the next owner: close this side's control stream (the
        worker reads EOF and listens on its socket). No signal is sent. Called on the loop, so it
        never waits for a control write in progress (a worker that stopped reading can hold one
        forever): that write's ``send`` hangs up as soon as it returns."""
        self.handed_off = True
        if self.write_lock.acquire(blocking=False):
            try:
                self._hang_up()
            finally:
                self.write_lock.release()

    def _hang_up(self):
        hangup = getattr(self.process, 'hangup', None)
        with suppress(OSError, ValueError):
            (hangup or self.process.stdin.close)()

    def release(self):
        """``close`` without the signals and the wait: a handed-off worker keeps running. A writer
        still blocked in a control write keeps the stream: that ``send`` hangs up when it returns."""
        self.closed.set()
        self._demand.release()
        if self.writer.ident is not None:
            self.writer.join(timeout=5)
        if self.write_lock.acquire(blocking=False):
            try:
                self._hang_up()
            finally:
                self.write_lock.release()
        if self.reader is None:
            self.process.stdout.close()
        else:
            self.reader.join(timeout=5)
        if self.stderr_drain is not None:
            self.stderr_drain.join(timeout=5)

    def close(self):
        self.closed.set()
        self._demand.release()  # a reader parked between frames exits; one mid-read ends at EOF
        if self.process.poll() is None:
            self._signal_worker(kill=False)
            self._signal_group(kill=False)
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._signal_worker(kill=True)
            self._signal_group(kill=True)
            # Still unreaped after SIGKILL (a launcher's handle): the teardown below must still run.
            with suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=5)
        else:
            self._signal_worker(kill=True)
        if self.writer.ident is not None:
            self.writer.join(timeout=5)
        self.process.stdin.close()
        if self.reader is None:
            self.process.stdout.close()
        else:
            self.reader.join(timeout=5)
        if self.stderr_drain is not None:
            self.stderr_drain.join(timeout=5)  # EOF once the child is gone; the thread closes it
        elif self.process.stderr is not None:
            self.process.stderr.close()


def interrupt_managed(authority, actor, ref, generation):
    worker = getattr(authority, '_managed_workers', {}).get(ref.session_id)
    if worker is None:
        return False
    authority.authorize(actor, ref, 'session:control')
    authority.check_approval_generation(ref.session_id, generation)
    if worker.handed_off:
        raise AuthorityRefusal('runtime_draining')
    worker.control({'type': 'stop'})
    return True


def _unwatched_job_card(live, row, data) -> bool:
    """A worker's job card (``kind`` schedule/schedule_edit) or paid-job card (``spend``) for a LOCAL turn its viewer did not submit (a
    teammate bot's message, a relayed or background delivery), with no attached subscriber holding
    ``session:approve``: the owner-side form of ``approval.context.is_unwatched_local_turn``."""
    from gateway.config import Platform  # health: allow PLC0415 -- config loads with the gateway, after this module
    from gateway.platforms.base_exec_approval import PROSE_KINDS  # health: allow PLC0415 -- platform base loads late
    from gateway.session_operator import is_viewer_input  # health: allow PLC0415 -- operator imports this module
    if data.get('kind') not in PROSE_KINDS or getattr(getattr(live, 'source', None), 'platform', None) != Platform.LOCAL:
        return False
    if is_viewer_input(row):
        return False
    with live.event_stream.lock:
        return not any('session:approve' in member.capabilities for member in live.subscribers.values())


def _prompt_frame(authority, ref, row, worker, frame):
    live = authority.sessions[ref.session_id]
    controls = live.controls
    kind = frame.get('type')
    if kind == 'prompt_settled' and set(frame) - {'reason'} == {'type', 'prompt_id'}:
        prompt_id = frame['prompt_id']
        controls.close(ref.session_id, prompt_id, 'timeout' if frame.get('reason') == 'timeout' else None)
        from gateway.session_prompt_restore import settle_prompt
        settle_prompt(authority, ref.session_id, prompt_id)
        return True
    if kind not in {'approval', 'clarify'}:
        return False
    if len(controls.remote_responders) >= 16:
        raise AuthorityRefusal('worker_control_backpressure')
    if kind == 'approval':
        data = frame.get('data')
        if set(frame) != {'type', 'data'} or not isinstance(data, dict) or set(data) - APPROVAL_FRAME_FIELDS:
            raise AuthorityRefusal('invalid_worker_frame')
        prompt_id = data.get('request_id')
    else:
        if (set(frame) != {'type', 'prompt_id', 'question', 'choices', 'multi_select'}
                or not isinstance(frame['question'], str) or not isinstance(frame['choices'], list)
                or any(not isinstance(c, str) for c in frame['choices']) or type(frame['multi_select']) is not bool):
            raise AuthorityRefusal('invalid_worker_frame')
        prompt_id = frame['prompt_id']
    if not isinstance(prompt_id, str) or not prompt_id or prompt_id in controls.pending:
        raise AuthorityRefusal('invalid_worker_frame')
    if kind == 'approval' and _unwatched_job_card(live, row, data):
        # The worker cannot see who is watching (its turn runs outside this process's admission), so the
        # owner decides at receipt: a job card in a local chat whose turn nobody there sent, with nobody
        # able to answer, is withdrawn at once. Never an approval and never a user deny: the worker's
        # tool hears that nobody could answer, and the chat is not held for the approval timeout.
        logger.info('managed worker job card %s withdrawn: nobody in session %s can answer it', prompt_id, ref.session_id)
        worker.control({'type': 'approval', 'prompt_id': prompt_id, 'value': UNWATCHED_WITHDRAW})
        return True
    controls.remote_responders[prompt_id] = worker.respond
    if kind == 'approval':
        if type(masked := data.pop('shell_masked', None)) is bool and isinstance(data.get('command'), str):
            data['command'] = ShellCommand(data['command'], masked=masked)
        authority.register_approval(ref.session_id, row['generation'], live.route, data)
    else:
        entry = SimpleNamespace(clarify_id=prompt_id, question=frame['question'], choices=frame['choices'],
                                multi_select=frame['multi_select'], event=threading.Event())
        authority.register_clarify(ref.session_id, row['generation'], entry)
    return True


def _schedule_outcome_frame(authority, ref, row, frame):
    """What a worker's turn-end job card saved or left out, published to this chat's own viewers as an
    in-process turn publishes it: ``status.update`` (Desktop's transcript line) and ``agent.print`` (the
    classic CLI). A messaging chat's answer already gets a reply. False for any other frame."""
    if frame.get('type') != 'schedule_outcome' or set(frame) != {'type', 'text'} or not isinstance(frame['text'], str):
        return False
    from gateway.config import Platform  # health: allow PLC0415 -- config loads with the gateway, after this module
    from gateway.session_detached import detached_route_of  # health: allow PLC0415 -- loads with the gateway
    from tools.cronjob_turn_proposals import OUTCOME_STATUS_KIND  # health: allow PLC0415 -- tools load late
    source = authority.sessions[ref.session_id].source
    if getattr(source, 'platform', None) == Platform.LOCAL or detached_route_of(source) is not None:
        for event, payload in (('agent.print', {'text': frame['text']}),
                               ('status.update', {'kind': OUTCOME_STATUS_KIND, 'text': frame['text']})):
            authority.publish_execution(ref.session_id, row['generation'], event, payload)
    return True


def _worker_env(authority, policy=None):
    """Child env for the OWNING profile under multiplex: its HERMES_HOME plus its ``.env``
    secrets over a scrubbed base, never the launch profile's process environment (the same
    rule MCP stdio children and shell hooks follow) — except for the launch profile's own
    worker, whose scope legitimately includes its frozen launch env. Single-profile gateways
    inherit the process env byte-for-byte, exactly as before."""
    from pathlib import Path
    from agent.secret_scope import is_multiplex_active
    from terminal_backends.local import _is_routed_home
    home = Path(str(authority.profile_id))
    if not home.is_absolute():
        return None
    # Keyed on the worker's OWNING profile, not only the process-wide multiplex flag: a worker for
    # another profile must never inherit the launch environ even when that flag reads False.
    routed = _is_routed_home(home)
    bypass = policy is not None and policy.ignore_user_config
    saved_terminal = (
        json.loads(policy.terminal_json)
        if policy is not None and getattr(policy, 'terminal_json', None) is not None
        else None
    )
    from agent.runtime_scope import bind_state, scope_for_profile
    from agent.secret_scope import build_profile_secret_scope
    from hermes_cli.profile_env import is_process_home
    from terminal_backends.terminal_scope import (
        TerminalPolicyRefusal,
        TerminalPolicyUnavailable,
        prepare_profile_terminal_scope,
    )
    if not routed and not is_multiplex_active() and not bypass:
        if saved_terminal is None:
            return None
        # Never call launch_terminal_env() on single-profile gateways (which would freeze the
        # global launch snapshot early), and preserve the inherited process env byte-for-byte
        # except for the frozen session HOME projection.
        live_overlay = (
            {k: v for k, v in os.environ.items() if k.startswith('TERMINAL_')}
            if is_process_home(home)
            else None
        )
        live_scope = prepare_profile_terminal_scope(home, env_overlay=live_overlay)
        if isinstance(live_scope, TerminalPolicyRefusal):
            raise TerminalPolicyUnavailable(live_scope.reason)
        from hermes_constants import apply_subprocess_home_env
        probe = dict(os.environ)
        probe['HERMES_HOME'] = str(home)
        with bind_state(scope_for_profile(home), secrets=build_profile_secret_scope(home),
                        hydrate_secrets=False, terminal_policy=saved_terminal, env_overlay=live_overlay):
            apply_subprocess_home_env(probe)
        if probe.get('HOME') == os.environ.get('HOME'):
            return None
        return probe
    # Only the process owner's ordinary policy receives its frozen launch
    # overlay; routed profiles and frozen recovery policies own their settings.
    from tui_gateway.launch_profile_policy import launch_terminal_env
    overlay = launch_terminal_env() if not bypass and is_process_home(home) else None
    terminal = saved_terminal
    if not bypass and saved_terminal is not None:
        # Preserve malformed-YAML refusal handling for ordinary sessions while keeping a valid
        # session's launch HOME aligned with the frozen policy.terminal_json sent in _bootstrap.
        live_scope = prepare_profile_terminal_scope(home, env_overlay=overlay)
        if isinstance(live_scope, TerminalPolicyRefusal):
            terminal = live_scope
    from terminal_backends.local import _scrub_credentials, build_subprocess_env, strip_launch_profile_env
    # The scrub removes credentials, not settings: the launch profile's TERMINAL_* policy and
    # its ``.env`` settings would otherwise reach the secondary's worker (cron/kanban rule).
    # Strip the RAW environ before the constructor injects this turn's own session/bridge context:
    # a launch ``.env`` name (HERMES_SESSION_ID...) must not erase a value derived for this turn.
    # Bind the owner atomically before even the first HOME projection. Recovery uses
    # its frozen policy, never the ignored user YAML or a caller's refusal.
    with bind_state(scope_for_profile(home), secrets=build_profile_secret_scope(home),
                    hydrate_secrets=False, terminal_policy=terminal, env_overlay=overlay):
        env = build_subprocess_env(base=strip_launch_profile_env(os.environ.copy(), home),
                                   scrub_secrets=True, base_is_snapshot=True)
        secrets = build_profile_secret_scope(home)
        if routed:
            _scrub_credentials(env, inherit_credentials=False)
        else:
            secrets = {**_launch_env_only_credentials(home, env), **secrets}
        env.update({k: v for k, v in secrets.items() if v is not None})
        env['HERMES_HOME'] = str(home)
        from hermes_constants import apply_subprocess_home_env
        apply_subprocess_home_env(env)
    return env


_DEFAULT_WORKER_ENV = _worker_env


def _launch_env_only_credentials(home, env):
    """Credentials the LAUNCH profile's owner resolves from its frozen launch env
    (``launch_secret_scope``: systemd ``Environment=`` / ``op run`` keys with no ``.env`` line) that
    the scrub removed from *env* — the same mapping the owner's own ``get_secret`` reads for this
    profile. Credential names only: non-credential names the constructor removed on purpose
    (unbound session context, venv markers) stay removed, and Hermes-internal secrets
    (``AUXILIARY_*_API_KEY``, relay auth) never reach a child. Only the launch home's worker calls
    this; a routed home's worker sees its own files only."""
    from terminal_backends.local import _scrub_credentials
    from terminal_backends.local_env_policy import _is_hermes_internal_secret
    from tui_gateway.launch_profile_policy import launch_secret_scope
    missing = {k: v for k, v in launch_secret_scope(home).items()
               if k not in env and not _is_hermes_internal_secret(k)}
    plain = _scrub_credentials(dict(missing), inherit_credentials=False)
    return {k: v for k, v in missing.items() if k not in plain}


def _interrupted_before_bootstrap(authority, row, cause=None):
    authority.pending_results[row['admission_id']] = {
        'result': {'final_response': '', 'interrupted': True, **({'interrupt_message': cause} if cause else {})},
        'usage': {}}
    return ''


def _latched_stop_cause(authority, session_id, generation):
    """The gateway restart/shutdown cause latched for this generation before its worker existed
    (``run_runtime._stop_spawning_managed``), consumed once; None for a user's Stop."""
    latched = getattr(authority, 'pending_stop_causes', {}).pop(session_id, None)
    return latched[1] if latched and latched[0] == generation else None


def _with_stop_cause(accepted, worker):
    """The wire result carries no interruption cause; the owner recorded which stop it sent."""
    if accepted.get('interrupted') and worker.stop_cause:
        return {**accepted, 'interrupt_message': worker.stop_cause}
    return accepted


def _settled_session_usage(authority, session_id, accepted, execution_id=None):
    """A managed turn's ``message.complete.usage``: the worker exits with its turn, so the session-cumulative counters come from the rows its usage writes committed. A worker that compresses mid-turn ends on a child of this reservation's session; the owner's execution row records that tip (compression moves it in the same transaction), so the path from the tip back to the reservation plus the reservation's own compression ancestors is summed, and stale siblings or the conversation a branch came from never count."""
    from gateway.session_persistence import authority_persistence
    from persistence.core.errors import STORE_FAILURES
    store = authority_persistence(authority)
    try:
        tip = store.worker_executions.execution_session(execution_id=execution_id) if execution_id else None
        path = _continuation_path(store, session_id, tip) if tip and tip != session_id else None
        ids = list(dict.fromkeys([*_compression_ancestors(store, session_id), *(path or [session_id])]))
        rows = [store.sessions.get(sid) for sid in ids]
    except STORE_FAILURES:  # usage is display-only; settlement never waits on it
        return {}
    counts = {key: sum(int(getattr(row, key, None) or 0) for row in rows) for key in (
        'input_tokens', 'output_tokens', 'cache_read_tokens', 'cache_write_tokens', 'reasoning_tokens')}
    prompt = counts['input_tokens'] + counts['cache_read_tokens'] + counts['cache_write_tokens']
    return {'session_usage': {**counts, 'prompt_tokens': prompt, 'completion_tokens': counts['output_tokens'],
                              'total_tokens': prompt + counts['output_tokens'],
                              'api_calls': sum(int(getattr(row, 'api_call_count', None) or 0) for row in rows),
                              'model': str(accepted.get('model') or getattr(rows[-1], 'model', None) or '')}}




def _hold_cache_miss(authority, scope, carried):
    """Keep the finished worker's prompt-cache miss ledger as this chat's, under the reservation's session and the
    compression tip the turn ended on (the next worker runs there); the ``prompt_cache_miss`` payload, or None.
    Display-only: a malformed state or an unreadable tip never touches settlement."""
    from agent.prompt_cache_lifecycle.miss import held_payload, hold_state
    from gateway.session_persistence import authority_persistence
    from persistence.core.errors import STORE_FAILURES
    if not isinstance(carried, dict):
        return None
    tip = None
    with suppress(*STORE_FAILURES):
        tip = authority_persistence(authority).worker_executions.execution_session(execution_id=scope['execution_id'])
    hold_state(authority.profile_id, (scope['session_id'], tip), carried)
    return held_payload(authority.profile_id, tip or scope['session_id'])


def _continuation_path(store, start, tip):
    """Ids from *start* to *tip* when *tip* reaches *start* through compression continuations only, else None."""
    path, current = [tip], tip
    while current != start and len(path) <= 200:
        row = store.sessions.get(current)
        if not row or not store.lineage.is_compression_child(row):
            return None
        current = row.parent_session_id
        path.append(current)
    return path[::-1] if current == start else None


def _compression_ancestors(store, session_id):
    """Root-first ids of the sessions *session_id* continues by compression, excluding itself."""
    ancestors, current = [], store.sessions.get(session_id)
    while current and store.lineage.is_compression_child(current) and len(ancestors) < 200:
        parent = current.parent_session_id
        if parent in ancestors or parent == session_id:
            break
        ancestors.append(parent)
        current = store.sessions.get(parent)
    return ancestors[::-1]


def _mark_spawning(authority, ref, row):
    """Mark the generation pre-worker: until the worker registers, a gateway stop has nothing to
    signal, so it latches for this generation instead (#134889 GW-22). Set before ``@`` expansion,
    which may await the network, so a Stop there is never lost."""
    spawning = getattr(authority, '_managed_spawning', None)
    if spawning is None:
        spawning = authority._managed_spawning = {}
    spawning[ref.session_id] = row.get('generation')
    return spawning


def _stopped_before_spawn(authority, ref, row):
    """A Stop latched for this generation while it had no worker (a gateway stop during ``@``
    expansion, or a user's Stop): consume it and record the interrupted result, never spawning."""
    generation = row.get('generation')
    stops = getattr(authority, 'pending_stops', {})
    if generation is None or stops.get(ref.session_id) != generation:
        return False
    del stops[ref.session_id]
    authority._managed_spawning.pop(ref.session_id, None)
    _interrupted_before_bootstrap(authority, row, _latched_stop_cause(authority, ref.session_id, generation))
    return True


def _record_lost_attempt(authority, policy, exc, reason, scope):
    """Start the board disposition (``worker_lost``) for a lost Kanban card attempt; the task, or None.

    A worker that dies in ``worker.adopt`` never writes ``worker_bound``/``worker_result``, so
    without it the card's run learns nothing from its own loss. A deliberate Stop or a
    superseded generation is not a loss. Tracked, so retirement joins the write.
    """
    if (not getattr(policy, 'kanban_json', None) or isinstance(exc, asyncio.CancelledError)
            or reason in ('managed_worker_stopped', 'stale_generation')):
        return None
    from gateway.session_kanban import record_worker_loss
    from gateway.session_runtime_workers import track_mutation
    return track_mutation(authority, asyncio.to_thread(partial(record_worker_loss, policy, reason,
                                                               pid=(scope or {}).get('pid'), bound=scope is not None)))


async def _settle_lost(authority, row, scope, recording):
    """Settle a lost worker's admission ``unknown`` once its board note (``recording``) landed.

    The note comes first: the submitter exits on the settled 'unknown' and the crash sweep then
    books the bound interpreter, so a later write is dropped and an exit-0 worker_result reads
    as a protocol violation. A busy board holds this up ``LOSS_RECORD_WAIT_S`` at most (the
    write carries on, tracked), and a cancellation during the wait still settles.
    """
    from gateway.session_worker_reservation import lose_admission_worker
    from gateway.session_runtime_workers import tracked_write
    from gateway.session_detached_workers import read_hold_slots, schedule_unverified_checks

    # The hold is durable but the Stop latch is not (the failing drain clears it next): an accepted Stop
    # rides the hold, so its reattach, in this owner or after a restart (``read_resume_slots``), delivers it.
    sid = row['target_session_id'] if scope.get('require_exit') else None
    generation, pending = scope['generation'], None
    if sid is not None:
        # Registered before the snapshot below: a Stop accepted while the write is in flight waits on it.
        pending = _hold_writes(authority)[sid, generation] = _HoldWrite(asyncio.get_running_loop().create_future())
    release = partial(_release_hold_write, authority, (sid, generation), pending)

    def settle():
        lose_admission_worker(authority, row, scope)
        return read_hold_slots(authority).get(scope['execution_id'])

    async def settled(hold):
        # In the tracked write's own task: a caller cancelled mid-commit, or a retiring owner, still runs it.
        error = None
        try:
            if hold is not None and pending is not None and hold.get('stop_generation') != generation and (
                    pending.stopped or authority.pending_stops.get(sid) == generation):
                hold, error = dict(hold, stop_generation=generation), await _carry_late_stop(authority, scope)
        finally:
            release(error)
        # A worker this owner could not inspect is held, not lost: its hold gets the bounded re-checks.
        if hold is not None and not authority.retiring and not getattr(authority.runner, '_draining', False):
            authority.detached_hold_slots[hold['execution_id']] = hold
            schedule_unverified_checks(authority)

    try:
        if recording is not None:
            await asyncio.wait({recording}, timeout=LOSS_RECORD_WAIT_S)
    finally:
        if sid is not None and authority.pending_stops.get(sid) == generation:
            scope['stop_generation'] = generation
        task = asyncio.current_task()
        cancels = task.cancelling() if task is not None else 0
        try:
            await tracked_write(authority, settle, settled, refused=lambda _exc: release())
        except asyncio.CancelledError:
            if task is not None and task.cancelling() == cancels:  # the write itself was cancelled, not this caller
                release()
            raise


class _HoldWrite:
    """A hold write in flight (``_settle_lost``) and whether a Stop accepted meanwhile waits on it."""

    __slots__ = ('done', 'stopped')

    def __init__(self, done):
        self.done, self.stopped = done, False


def _hold_writes(authority):
    writes = getattr(authority, '_hold_writes', None)
    if writes is None:
        writes = authority._hold_writes = {}
    return writes


def _release_hold_write(authority, key, pending, error=None):
    """Answer the Stops waiting on this hold write (``wait_for_hold_stop``); idempotent."""
    if pending is None:
        return
    writes = _hold_writes(authority)
    if writes.get(key) is pending:
        del writes[key]
    if not pending.done.done():
        pending.done.set_result(error)


async def _carry_late_stop(authority, scope):
    """Write a Stop accepted after the hold write's snapshot onto that exact hold; the refusal, or None."""
    from gateway.session_persistence import authority_persistence
    executions = authority_persistence(authority).worker_executions
    try:
        await asyncio.to_thread(partial(executions.record_hold_stop, epoch=scope['epoch'],
                                        execution_id=scope['execution_id'], generation=scope['generation']))
    except AuthorityRefusal as exc:
        logger.warning('A Stop for held worker %s was not stored (%s): a restart before it reattaches drops it',
                       scope['execution_id'], exc.reason)
        return exc
    return None


async def wait_for_hold_stop(authority, session_id, generation):
    """A Stop latched while this generation's hold write is in flight is acknowledged once the hold
    carries it (``_settle_lost``); acknowledged earlier, a restart before the reattach would drop it."""
    pending = getattr(authority, '_hold_writes', {}).get((session_id, generation))
    if pending is not None and authority.pending_stops.get(session_id) == generation:
        pending.stopped = True  # carried even when the drain clears its latch before the write returns
        error = await asyncio.shield(pending.done)
        if error is not None:
            raise error


def _worker_launch(authority, row, policy):
    """The worker's ``(argv, env, detachable)``, prepared together and off the loop (the scope probe may block).

    A detachable worker of a systemd-supervised gateway runs in its own transient user scope
    (``systemd-run --scope`` execs in place: same pid, same pipes), so the service's cgroup kill
    on a restart does not reach it. The wrapper gets the user-bus variables the probe was given
    (derived from this process's environ: a system-level unit inherits no session variables) over
    the worker's own env. Without a scope there (``degraded``) the restart kills the worker anyway,
    so it is not detachable and keeps the ordinary Stop. Everywhere else ``start_new_session``
    already detaches it, with ``_worker_env`` unchanged."""
    if _worker_env is _DEFAULT_WORKER_ENV:
        env = _worker_env(authority, policy)
    else:
        import inspect
        sig = inspect.signature(_worker_env)
        params = [p for p in sig.parameters.values()
                  if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        env = _worker_env(authority, policy) if (has_varargs or len(params) >= 2) else _worker_env(authority)
    argv = [sys.executable, '-m', 'agent.managed_worker']
    from gateway.session_detached_workers import detach_enabled
    if policy is None or not detach_enabled(policy):
        return argv, env, False
    from gateway.systemd_scope import restart_safe_gateway_child_argv, systemd_user_bus_env
    dispatch = restart_safe_gateway_child_argv(argv, unit_suffix='mw-' + row['admission_id'][:12],
                                               require_restart_safe_scope=False,
                                               degraded_consequence=_UNSCOPED_DETACH_CONSEQUENCE)
    if dispatch.mode != 'scoped':
        return argv, env, dispatch.mode == 'in_process'
    probed = systemd_user_bus_env()
    bus = {name: probed[name] for name in ('XDG_RUNTIME_DIR', 'DBUS_SESSION_BUS_ADDRESS') if name in probed}
    return dispatch.argv, {**(os.environ if env is None else env), **bus}, True


_UNSCOPED_DETACH_CONSEQUENCE = (
    "gateway.detached_workers is off for managed workers until then: they run inside the gateway's "
    "cgroup and a gateway restart stops them as without the setting."
)


async def _spawn_registered_worker(authority, ref, row, policy=None):
    """Spawn the turn's child and register it for Stops: ``(worker, process, detachable)``, or None when the spawn was
    cancelled (the interrupted result is already recorded). The generation stays marked spawning until registration."""
    spawning = _mark_spawning(authority, ref, row)
    generation = row.get('generation')
    try:
        argv, env, detachable = await asyncio.to_thread(_worker_launch, authority, row, policy)
        cwd = (await asyncio.to_thread(Path(__file__).resolve)).parents[1]
        from gateway.session_worker_spawn import acquire_process
        from gateway.session_managed_worker_log import worker_log_path
        log_path = worker_log_path(authority.profile_id)
        process = await acquire_process(subprocess.Popen, argv,
            cwd=cwd, stdin=subprocess.PIPE, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL if log_path is None else subprocess.PIPE, **WORKER_POPEN)
    except asyncio.CancelledError:
        # acquire_process owns late-child cleanup; no bootstrap or reservation was sent.
        spawning.pop(ref.session_id, None)
        _interrupted_before_bootstrap(authority, row, _latched_stop_cause(authority, ref.session_id, generation))
        return None
    except BaseException:
        spawning.pop(ref.session_id, None)
        raise
    worker = ManagedWorker(process)
    if log_path is not None:
        worker.drain_stderr(log_path)
    workers = getattr(authority, '_managed_workers', None)
    if workers is None:
        workers = authority._managed_workers = {}
    workers[ref.session_id] = worker
    spawning.pop(ref.session_id, None)
    worker.stop_cause = _latched_stop_cause(authority, ref.session_id, generation)
    return worker, process, detachable


async def admit_managed(authority, ref, row, policy):
    """The ingress route into a managed worker. A removed folder is refused before a worker exists,
    like the in-process runner: a worker failing in its policy scope reads as a LOST execution
    (``unknown``) and parks every follower behind it."""
    from gateway.session_policy import recover_workspace, workspace_ready, workspace_unavailable_result
    if not workspace_ready(policy) and await asyncio.to_thread(
            recover_workspace, authority, ref.session_id, policy) is None:
        result = workspace_unavailable_result(policy)
        authority.pending_results[row['admission_id']] = {'result': result, 'usage': {}}
        return result['final_response']
    result = _unsupported_command_result(row) or await _held_for_local_result(authority, ref, row)
    if result is not None:
        authority.pending_results[row['admission_id']] = {'result': result, 'usage': {}}
        return result['final_response']
    return await execute_managed(authority, ref, row, policy)


def _unsupported_command_result(row):
    """The never-run result for a managed turn whose text is ``/moa``, else None. The worker runs the
    session's frozen route and never binds a preset, so every route into it (raw ``prompt.submit``,
    a queued row, a slash.exec that got past its own check) is refused here instead of handing the
    worker the literal command. A finite prompt's exit code is its only verdict, so it fails."""
    text = row['payload'].get('text')
    if not isinstance(text, str):
        return None
    from gateway.platforms.event import MessageEvent
    from hermes_cli.commands import resolve_command
    name = MessageEvent(text=text).get_command()
    command = resolve_command(name) if name else None
    if command is None or command.name != 'moa':
        return None
    from agent.i18n import t
    text = t('gateway.moa.managed_session')
    if row['payload'].get('finite') is not True:
        return {'final_response': text, 'messages': []}
    from agent.turn_failure_copy import stamp_failure
    return stamp_failure({'final_response': text, 'messages': [], 'api_calls': 0, 'tools': [],
                          'failed': True, 'completed': False, 'error': text}, 'command_unavailable', False)


async def _held_for_local_result(authority, ref, row):
    """The never-run result while a pick of the local model waits (``session_deferred_pick._hold_for_local``), else
    None: the worker only knows the committed route. The message stays on screen, out of the model's history."""
    held = getattr(authority.sessions[ref.session_id], 'local_pick', None)
    if held is None:
        return None
    from agent.turn_failure_copy import stamp_failure
    from gateway.run_turn_runner import _resolution_failure_identity
    error, target = held[1], await asyncio.to_thread(authority.physical_target, ref)
    if _automation_kind(row) is None:
        await authority.runner._hmwa_store_unrun_message(target, {
            'role': 'user', 'content': row['payload'].get('text'), 'timestamp': time.time(),
            'message_id': row['admission_id']}, str(error), stopped=True)
    return stamp_failure({'final_response': f'⚠️ {error}', 'messages': [], 'failed': True, 'completed': False,
                          'error': str(error), **_resolution_failure_identity(error, None, authority.runner)},
                         error.error_code, error.retryable)


async def _finalize_managed_refusal(authority, session_id, accepted):
    """Owner-side drop of a managed worker's safety-refused turn (Bot Chat / safe-mode).

    The worker flushed the refused turn to the SHARED transcript and has now exited (its lease
    released), but a managed worker cannot rewind its own transcript — so the refused turn must be
    dropped HERE or the next worker reloads it and the deterministic safety filter re-refuses every
    later message (the "stuck session" report; #149708 review). No cached owner agent to evict (the
    subprocess is gone), so session_key is None. Best-effort: a refusal must never crash settlement.
    """
    if accepted.get('turn_exit_reason') == 'context_compression_timeout':
        # Refused before any request: its input was saved only to survive a crash during the summary (#7100).
        if row_id := accepted.pop('refused_turn_boundary_row_id', None):
            with suppress(Exception):
                await asyncio.to_thread(authority.persistence.messages.deactivate_message, session_id, row_id)
        return
    if accepted.get('failure_reason') != 'content_policy_blocked':
        return
    with suppress(Exception):
        await authority.runner._hmwa_retain_content_policy_refused_turn(
            session_id, None, accepted.get('refused_turn_boundary_row_id'))


async def execute_managed(authority, ref, row, policy):
    # This route never passes the inbound prepare step, so the worker would read ``@`` tokens as typed.
    from gateway.session_context_refs import managed_turn_text, refused_turn_result
    _mark_spawning(authority, ref, row)
    try:
        text, refusal = await managed_turn_text(authority, row, policy)
    except BaseException:
        authority._managed_spawning.pop(ref.session_id, None)
        raise
    if refusal is not None:
        authority._managed_spawning.pop(ref.session_id, None)
        authority.pending_results[row['admission_id']] = {'result': refused_turn_result(row, refusal), 'usage': {}}
        return refusal
    if _stopped_before_spawn(authority, ref, row):
        return ''
    spawned = await _spawn_registered_worker(authority, ref, row, policy)
    if spawned is None:
        return ''
    worker, process, detachable = spawned
    workers = authority._managed_workers
    # A Stop acknowledged during the env/spawn awaits found no worker and was latched for this
    # generation; consume it in the same step that makes the worker reachable to interrupt_managed.
    authority.adopt_agent(ref.session_id, row['generation'], worker)
    scope = None
    try:
        # The interpreter behind the handle introduces itself first; the owner verifies that
        # identity (alive, same birth, descends from the handle) before reserving for it.
        hello = await worker.next_frame(HELLO_SECONDS, ack=0)
        if worker.stop.is_set():
            # Stopped before the child could receive controls: hello raced the latch; never bootstrap.
            raise AuthorityRefusal('managed_worker_stopped')
        from gateway.session_detached_workers import socket_path
        detach = (await asyncio.to_thread(socket_path, authority.profile_id, admission_worker_execution_id(row['admission_id']))
                  if detachable else None)
        # psutil + BEGIN IMMEDIATE: off-loop and retirement-tracked, like admission and claim.
        from gateway.session_runtime_workers import tracked_write
        scope = await tracked_write(authority, partial(reserve_admission_worker, authority,
                    admission_id=row['admission_id'], process=process, principal_id=row['principal_id'], hello=hello,
                    worker_subject=owner_worker_subject(), detach_socket=detach))
        worker.worker = (scope['pid'], scope['birth'])
        # The child reads nothing else until the exact reservation has committed.
        frame = await asyncio.to_thread(_bootstrap, authority, ref, row, policy, scope, text)
        if detach is not None:
            frame['detach_v1'] = {'socket': detach}
        worker.secrets.extend(v for v in (frame['api_key'], scope['secret']) if isinstance(v, str) and v)
        await asyncio.to_thread(worker.send, frame)
        worker.detachable = detach is not None
        worker.writer.start()
        return await _pump(authority, ref, row, worker, process, scope)
    except (Exception, asyncio.CancelledError) as exc:  # health: allow BLE001 -- every loss settles unknown (or hands off)
        return await _turn_lost(authority, ref, row, policy, worker, scope, exc)
    finally:
        workers.pop(ref.session_id, None)
        await asyncio.to_thread(_closer(worker))


def _closer(worker):
    """How the turn lets go of its worker: a handed-off one keeps running for the next owner."""
    return worker.release if getattr(worker, 'handed_off', False) else worker.close


async def resume_managed(authority, ref, row, record):
    """A turn whose worker outlived the previous owner (``gateway.detached_workers``): reattach
    over its socket and take the rest of its frames. A failed reattach is the ordinary loss, unless this
    owner is stopping for a successor: then the worker is handed on again."""
    from gateway.session_detached_workers import kill_recorded, reattach, resume_scope
    scope, worker = resume_scope(authority, record), None
    sid = ref.session_id
    reattaching = authority._managed_reattaching
    reattaching[sid] = False
    try:
        try:
            worker = await reattach(authority, ref, row, record, ManagedWorker)
        except (AuthorityRefusal, asyncio.CancelledError) as exc:
            # A transport failure after retirement is for the next owner to reconcile.
            # An identity refusal or a user Stop still follows native loss handling.
            transport_lost = isinstance(exc, AuthorityRefusal) and exc.reason == 'managed_worker_lost'
            if (isinstance(exc, asyncio.CancelledError) or transport_lost) and reattaching[sid]:
                if authority.pending_stops.get(sid) != row['generation']:
                    authority.sessions[sid].handed_off_generation = row['generation']
                    raise ManagedWorkerHandedOff() from exc
            raise
        finally:
            handoff = reattaching.pop(sid)
        if handoff and authority.pending_stops.get(sid) != row['generation']:
            authority.sessions[sid].handed_off_generation = row['generation']
            if worker is not None:
                worker.hand_off()
            raise ManagedWorkerHandedOff()
        authority.adopt_agent(ref.session_id, row['generation'], worker)
        worker.writer.start()
        return await _pump(authority, ref, row, worker, worker.process, scope)
    except ManagedWorkerHandedOff:
        raise
    except (Exception, asyncio.CancelledError) as exc:  # health: allow BLE001 -- every loss settles unknown (or hands off)
        if worker is None:
            await asyncio.to_thread(kill_recorded, record)
            # A best-effort signal is not proof that the detached worker exited.
            scope['require_exit'] = True
        # Successor policy is for the optional Kanban loss note, not for admission routing.
        from gateway.session_policy import policy_for_source
        policy = None
        with suppress(AuthorityRefusal):
            policy = policy_for_source(authority.runner, authority.sessions[sid].source)
        return await _turn_lost(authority, ref, row, policy, worker, scope, exc)
    finally:
        if worker is not None:
            authority._managed_workers.pop(ref.session_id, None)
            await asyncio.to_thread(_closer(worker))


async def _pump(authority, ref, row, worker, process, scope):
    """Consume frames; expose the pending result only after execution.finish returns."""
    from gateway.run_turn_progress import publish_worker_tool_event
    accepted = usage = carried_miss = None
    while True:
        frame = await worker.next_frame(None, ack=STOP_ACK_SECONDS)
        # The claim's execution stamp, not a ledger read per frame (publish_execution fences the same way).
        if authority.executing.get(ref.session_id) != row['generation']:
            raise AuthorityRefusal('stale_generation')
        with authority.sessions[ref.session_id].event_stream.lock:
            if _prompt_frame(authority, ref, row, worker, frame):
                continue
        if frame == {'type': 'error', 'reason': 'managed_worker_failed'}:
            raise AuthorityRefusal('managed_worker_failed')
        kind = frame.get('type')
        if kind == 'ready' and set(frame) == {'type', 'pid'} and frame['pid'] == scope['pid']:
            continue
        if kind == 'delta' and set(frame) == {'type', 'text'} and isinstance(frame['text'], str):
            authority.publish_execution(ref.session_id, row['generation'], 'message.delta', {'text': frame['text']})
            continue
        if publish_worker_tool_event(authority, ref.session_id, row['generation'], frame):
            continue
        if _schedule_outcome_frame(authority, ref, row, frame):
            continue
        if kind == 'result' and set(frame) == {'type', 'result'} and accepted is None:
            try:
                accepted, usage = accept_result(frame['result'])
            except ValueError as exc:
                raise AuthorityRefusal('invalid_worker_result') from exc
            live = authority.sessions[ref.session_id]
            # What the child skipped joins this chat's report, which /approvals reads here.
            skipped_report = accepted.pop('preapproved_skipped', None)
            carried_miss = accepted.pop(CACHE_MISS_FIELD, None)  # this owner holds it (``_hold_cache_miss``)
            if route := getattr(live, 'route', None):
                preapproved.absorb(route, skipped_report)
            live.controls.snapshot(ref.session_id, None)
            await asyncio.to_thread(worker.send, {'type': 'finish'})
            continue
        if frame == {'type': 'finished'} and accepted is not None:
            # 'finished' follows the worker's durable execution.finish: the turn is complete.
            # A slow or non-zero interpreter exit after it is close()'s cleanup, not a loss.
            with suppress(subprocess.TimeoutExpired):
                await asyncio.to_thread(process.wait, 10)
            accepted = _with_stop_cause(accepted, worker)
            await _finalize_managed_refusal(authority, scope['session_id'], accepted)
            from gateway.reply_delivery import settle_managed_reply
            response = await asyncio.to_thread(settle_managed_reply, authority.persistence, accepted, _automation_kind(row),
                                               session_id=authority.physical_target(ref), work_succeeded=(
                                                   row['payload'].get('local_automation_v1') or {}).get('work_succeeded') is True)
            # Like in-process execution, settlement belongs to the drain's stream lock.
            settled = await asyncio.to_thread(_settled_session_usage, authority, scope['session_id'], accepted, scope['execution_id'])
            miss = await asyncio.to_thread(_hold_cache_miss, authority, scope, carried_miss)
            if miss is not None and isinstance(settled.get('session_usage'), dict):
                settled['session_usage']['prompt_cache_miss'] = miss
            authority.pending_results[row['admission_id']] = {
                'result': {**accepted, 'local_viewer': True}, 'usage': usage, **settled}
            return response
        raise AuthorityRefusal('invalid_worker_frame')


async def _turn_lost(authority, ref, row, policy, worker, scope, exc):
    """Use native loss settlement unless the owner is handing off a live worker."""
    from storage_user_copy import error_type_name
    if getattr(worker, 'handed_off', False):
        logger.info('Managed worker handed off for re-adoption: pid %s', (worker.worker or (None,))[0])
        raise ManagedWorkerHandedOff() from exc
    reason = exc.reason if isinstance(exc, AuthorityRefusal) else error_type_name(exc)
    logger.warning('Managed worker lost: %s', reason)
    if scope is None:
        if isinstance(exc, asyncio.CancelledError) or (
                isinstance(exc, AuthorityRefusal) and exc.reason == 'managed_worker_stopped'):
            # Stopped before the child ever received its bootstrap: nothing executed, so
            # this settles like an ordinary interrupted turn (the finally kills the child).
            return _interrupted_before_bootstrap(authority, row, worker.stop_cause)
        _record_lost_attempt(authority, policy, exc, reason, scope)  # nothing bound: a late note is dropped, never misbooked
        raise exc
    await _settle_lost(authority, row, scope, _record_lost_attempt(authority, policy, exc, reason, scope))
    live = authority.sessions[ref.session_id]
    authority._publish_pending(ref)  # reads storage: before the lock (persistence.core.io_guard)
    with live.event_stream.lock:
        live.controls.snapshot(ref.session_id, None)
        live.event_stream.publish(ref.session_id, {'text': 'Worker execution is unknown.',
            'content': 'Worker execution is unknown.', 'admission_id': row['admission_id'], 'outcome': 'unknown',
            'status': 'error'})  # the message.complete TurnStatus: never painted as a normal finish
    waiter = authority.waiters.pop(row['admission_id'], None)
    if waiter is not None and not waiter.done():
        waiter.set_result('Worker execution is unknown.')
    # Stop this drain without its ordinary Exception→failed settlement. The
    # committed unknown row deliberately pauses every accepted follower.
    raise ManagedExecutionUnknown('managed_worker_unknown') from exc
