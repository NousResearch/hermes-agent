"""Authenticated WS projection of the gateway authority; no TUI execution fallback."""
import asyncio
import contextlib
from contextvars import copy_context
import importlib
import logging
import re
from dataclasses import asdict
from functools import partial
from pathlib import Path
import sqlite3
import time
import uuid
import weakref

from gateway.config import Platform
from gateway.session_contract import (
    CANONICAL_GATEWAY_PROTOCOL, SUBSCRIPTION_REQUIRED, SessionActor, SessionRef, Submission,
)
from gateway.session_llm_oneshot import DeferredReply
from gateway.session_persistence import authority_persistence
from gateway.session_queue_hold import in_flight
from gateway.session_runtime_workers import cancel_turn_warmup
from hermes_constants import profile_name_for_home
from persistence.core.answering import answers_client, to_thread
from persistence.core.errors import STORE_FAILURES, AuthorityRefusal, PersistenceError
from storage_errors import is_disk_full_error
from tui_gateway.server_requests import answers_requests

logger = logging.getLogger(__name__)


def _storage_failure_data(exc: BaseException | None) -> dict:
    """The ``error.data`` for a store failure. The reason stays ``storage_unavailable`` (clients retry on
    it); a full disk adds ``cause`` so the client can say so instead of blaming the model connection."""
    return {'reason': 'storage_unavailable'} | ({'cause': 'disk_full'} if is_disk_full_error(exc) else {})


# A refusal names the check that fired: the client prints ``field``/``detail`` beside the reason
# code, and this log line is what a report can quote when the client's copy is not enough.
def _refusal_data(exc: AuthorityRefusal) -> dict:
    """The ``error.data`` for one ``AuthorityRefusal``: always the reason, plus the field and the
    detail when the raiser named them."""
    data = _storage_failure_data(exc.__cause__) if exc.reason == 'storage_unavailable' else {'reason': exc.reason}
    for key in ('field', 'detail', 'platform', 'model_reasoning_effort'):
        value = getattr(exc, key, None)
        if value:
            data[key] = value
    for key in ('revision', 'execution_generation'):
        if isinstance(getattr(exc, key, None), int):
            data[key] = getattr(exc, key)
    if getattr(exc, 'admitted', None) is False:
        # Nothing of this request was admitted: bot_relay.deliver's sender may finalize with
        # ``bot_relay.settle``; groups.send's words may come back for editing.
        data['admitted'] = False
    # Flat keys: the client keeps only scalar ``error.data`` values (``gateway_client._bounded_error_data``).
    for key, value in (getattr(exc, 'holder', None) or {}).items():
        data[f'holder_{key}'] = value
    return data


def _profile_label(profile_id) -> str:
    """The profile as a log line should carry it: a named profile by name, a root profile (keyed by its
    home path) by its name, never the path itself."""
    if not profile_id:
        return 'default'
    text = str(profile_id)
    if '/' not in text and '\\' not in text:
        return text
    return profile_name_for_home(text) or 'default'


# The refused turn controls whose ``execution_generation`` a Desktop/Webapp build older than its
# ``session.mutate``-only adoption takes as its own next fence (``canonical-protocol.failure``).
_CONTROL_REFUSALS = frozenset({'session.interrupt', 'session.steer', 'session.redirect',
                               'approval.respond', 'clarify.respond', 'prompt.cancel'})
_DESKTOP_CLIENT_KINDS = frozenset({'desktop', 'webapp'})


def _withholds_control_generation(transport) -> bool:
    """Whether *transport* is a Desktop/Webapp peer that has not declared
    ``control_refusal_generation``. The self-declared ``client`` label and the local-Desktop ticket
    only pick the refusal shape; neither grants anything."""
    if getattr(transport, 'control_refusal_generation', False):
        return False
    if getattr(transport, 'desktop_local', False):
        return True
    kind = (getattr(transport, 'client_identity', None) or {}).get('kind')
    if kind is not None:
        return kind in _DESKTOP_CLIENT_KINDS
    # A Desktop that opens with ``client.hello {server_requests: true}`` announces its client label in
    # a second call: until then, a peer that answers server→client requests can be that build. A CLI,
    # TUI or API client that never advertised them (or already named its kind) keeps the fence.
    return answers_requests(transport)


def _wire_refusal_data(exc: AuthorityRefusal, method: str, transport) -> dict:
    """The ``error.data`` for one refusal. An older Desktop/Webapp peer moves its cached generation
    on a refused turn control naming one, ahead of the turn's own ``message.start``; it gets the fence
    only once it declares ``control_refusal_generation``. Every other client (CLI, TUI, API) never
    adopts it, so it keeps the generation."""
    data = _refusal_data(exc)
    if method in _CONTROL_REFUSALS and _withholds_control_generation(transport):
        data.pop('execution_generation', None)
    return data


def _log_refusal(profile, method, exc: AuthorityRefusal) -> None:
    """One line per refusal, at the level its audience deserves.

    A refusal that names the check that fired is a launch diagnostic (warning). A bare reason code is
    the client's own state: ``permission_denied`` on a submit, ``not_found``, ``session_busy`` are
    routine, and a retrying client must not be able to flood the gateway log, so those stay at debug
    where they were silent before. A ``stale_generation`` naming the turn's ``execution_generation`` or
    ``execution_state`` is the same client state (a Stop or steer that lost the turn-claim race), so it
    stays at debug; a route or deadline one is a launch diagnostic and warns.
    ``admission_conflict field=request_id`` is a client's explicit retry of
    a send already admitted (the dedupe working), so it is info: expected, never in errors.log; so is
    ``admission_started field=admission_id``, an exact steer retry after its turn ended. Any other
    reason tagged ``field=request_id`` (session.create's ``invalid_params``) is a real refusal: warning.
    Repeated ``storage_unavailable`` or ``field=subscription`` refusals for the same ``(method, profile)``
    warn once so operators see the failure without letting a retry loop rotate ``errors.log``. The shape
    follows the gateway's own refusal log lines (``gateway/run_notifications.py``): what was refused, for
    which profile, and why."""
    line = '%s refused for profile=%s: %s%s%s'
    args = (method, _profile_label(profile), exc.reason,
            f' field={exc.field}' if getattr(exc, 'field', None) else '',
            f' detail={exc.detail}' if getattr(exc, 'detail', None) else '')
    field = getattr(exc, 'field', None)
    if (exc.reason == 'session_busy'
            or (exc.reason == 'stale_generation' and field in {'execution_generation', 'execution_state'})
            or not (field or getattr(exc, 'detail', None))):
        logger.debug(line, *args)
    elif (field, exc.reason) in (('request_id', 'admission_conflict'), ('admission_id', 'admission_started')):
        logger.info(line, *args)
    elif (exc.reason == 'storage_unavailable' or field == 'subscription') and _seen_storage_refusal((method, *args[1:])):
        # A stored receipt or an un-resumed client refuses the same way on every retry (Desktop
        # reopens a chat dozens of times, or a reconnected client retries without session.resume):
        # the first line names the check at warning, and repeats stay at debug.
        logger.debug(line, *args)
    else:
        logger.warning(line, *args)


# (method, profile, reason, field, detail) of the named storage refusals this process already warned.
_STORAGE_REFUSALS = set()


def _seen_storage_refusal(key) -> bool:
    if key in _STORAGE_REFUSALS:
        return True
    if len(_STORAGE_REFUSALS) < 512:
        _STORAGE_REFUSALS.add(key)
    return False


# (method, error class) pairs whose traceback this process already logged.
_STORAGE_TRACEBACKS = set()


def _log_storage_failure(profile, method, session_id, exc: sqlite3.Error | PersistenceError) -> None:
    """Keep SQLite's diagnostic at the gateway while its wire error stays retryable.

    Clients retry on ``storage_unavailable``, so, like ``_log_refusal``, a retrying client must not
    flood the log: every failure keeps one line with its cause, the traceback comes once per method
    and error class, and the client-supplied ``session_id`` is capped."""
    key = (method, type(exc).__name__)
    first = key not in _STORAGE_TRACEBACKS
    _STORAGE_TRACEBACKS.add(key)
    shown = repr(session_id)
    if len(shown) > 64:
        shown = f'{shown[:48]}… ({len(shown)} chars)'
    logger.warning('%s storage failure for profile=%s session_id=%s: %s',
                   method, _profile_label(profile), shown, exc, exc_info=first)


# ``session.detach end_reason``: a short snake_case label, stored verbatim as ``sessions.end_reason``.
_END_REASON = re.compile(r'[a-z][a-z_]{0,31}')
# Verbs whose param sets are closed and never carried a ``profile`` key.
_PROFILE_IMPLICIT = frozenset({'session.create', 'session.list', 'session.info', 'session.resume', 'session.detach',
                               'prompt.submit', 'prompt.receipt', 'prompt.cancel', 'prompt.resolve_unknown',
                               'prompt.recheck_detached_hold',
                               'prompt.steer_queued', 'prompt.replace_queued', 'prompt.resume_queue',
                               'prompt.send_queued_next',
                               'session.interrupt', 'session.events.since', 'session.mutate', 'session.stats',
                               'session.account_usage',
                               'approval.respond', 'clarify.respond',
                               'bot_relay.roster.sync', 'bot_relay.outbox.drain', 'bot_relay.reply'})
# A session's own readouts. The Hermes Mobile iOS app sends these with ``session_id`` alone for a chat of
# any profile, so a host-scoped socket finds the served profile that holds it (``_sibling_holding``).
_SESSION_READOUTS = frozenset({'session.stats', 'session.account_usage', 'session.context_breakdown', 'session.info'})
# Connection-local verbs touch only ``self.transport`` and need no off-loop profile-scope hop.
_CONNECTION_LOCAL_METHODS = frozenset({'client.capabilities', 'client.activity'})


def _dispatch_scope(authority, method):
    if method in _CONNECTION_LOCAL_METHODS:
        return contextlib.nullcontext()
    from gateway.session_authorities import async_owner_scope
    return async_owner_scope(authority)


def display_projection(history, profile_home, image_urls=True):
    """Main's TUI display rows for a snapshot's stored rows: the sidecar's own
    ``_history_to_messages`` (compaction handoffs stripped, ``/steer`` unwrapped, tool rows
    labelled from the paired assistant ``tool_calls``), never a re-implementation. ``image_urls=False``:
    image parts read ``[image]``."""
    from tui_gateway import server
    rows = [{**row, '_row_id': row['row_id']} if 'row_id' in row else row for row in history]
    return server._history_to_messages(rows, profile_home=profile_home, image_urls=image_urls)


def model_only(row):
    """A live row the model reads but nobody typed as one message (a micro-compaction merge): never rendered."""
    from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY
    metadata = row.get('display_metadata')
    return isinstance(metadata, dict) and bool(metadata.get(MODEL_ONLY_DISPLAY_METADATA_KEY))


async def _resume_transcript(authority, ref, snapshot, history, omit):
    """A resume reply's transcript fields. *omit* (``omit_messages``): no rows and ``messages_omitted``, the
    stored count and the todo plan of the physical target the attach resolved, as the stdio resume answers
    it; the display-row lineage read is skipped (the todo lookup still walks the lineage's todo rows)."""
    # Its home module, not tui_gateway.server: importing the stdio sidecar points sys.stdout at stderr.
    from tui_gateway.tool_progress import _todo_state_from_history
    if not omit:
        # The newest todo result in the transcript, the snapshot the session's agent hydrates
        # from and its ``todo.updated`` frames carried: a viewer attaching shows the plan now.
        return {'messages': history, 'message_count': len(history), 'todo_state': _todo_state_from_history(history)}
    from gateway.session_local_recovery import omitted_history_state
    # A delete committed since the attach is ``not_found``, as one during the attach is.
    todo_state, count = await to_thread(authority.unless_deleted, ref, partial(
        omitted_history_state, authority_persistence(authority), snapshot.transcript_target))
    return {'messages': [], 'messages_omitted': True, 'message_count': count, 'todo_state': todo_state}


_TEARDOWNS: set = set()  # running connection teardowns; one whose caller was cancelled has no other owner


def _log_abandoned_teardown(task):
    if not task.cancelled() and task.exception() is not None:
        logging.getLogger(__name__).error('connection teardown failed', exc_info=task.exception())


def _retire_sibling(old):
    """Release a replaced sibling connection so stale entries do not linger in its authority's events."""
    from gateway.session_llm_oneshot import forget
    forget(old)
    retired = getattr(getattr(old, 'authority', None), 'retired', False) is True
    if retired or not (getattr(old, '_siblings', None) or getattr(old, 'subscriptions', None)
                       or getattr(old, 'handed_back', None)):
        old._release()
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        old._release()
        return
    task = loop.create_task(old.close())
    _TEARDOWNS.add(task)
    task.add_done_callback(_TEARDOWNS.discard)
    task.add_done_callback(_log_abandoned_teardown)


_SPANNING: "weakref.WeakSet[AuthorityConnection]" = weakref.WeakSet()  # connections that reached a sibling profile


def release_siblings_of(authority):
    """*authority* retired: a socket that stays open for days must not keep it (and its store) until it closes."""
    for connection in list(_SPANNING):
        sibling = connection._siblings.get(authority.profile_id)
        if sibling is not None and sibling.authority is authority:
            del connection._siblings[authority.profile_id]
            _retire_sibling(sibling)


def _stopping(runner):
    # Draining resets after teardown, but the runner is no longer running.
    return (getattr(runner, '_turn_warmup_cancelled', False) or getattr(runner, '_draining', False)
            or not getattr(runner, '_running', True))


def _warm_turn_modules(stopping, skills):
    """No agent, credentials, plugins or workspace snapshot. The turn owns all live decisions."""
    import importlib

    for name in ("gateway.stream_consumer", "agent.tool_executor", "agent.chat_completion_helpers",
                 "agent.system_prompt"):
        if stopping():
            return
        try:
            importlib.import_module(name)
        except Exception:
            logger.debug("Deferring first-turn import: %s", name, exc_info=True)
    if skills and not stopping():
        try:
            from agent.prompt_builder import warm_skill_headers
            warm_skill_headers(stopping)
        except Exception:
            logger.debug("Deferring skill index to first turn", exc_info=True)


def _warm_if_idle(authority, session_id):
    runner = authority.runner
    live = authority.sessions.get(session_id)
    if live is None or not live.subscribers or live.task is not None or _stopping(runner):
        return
    try:
        if runner._active_work_count():
            return
        # A submitted turn can still be awaiting its admission read, before the work count sees it.
        from gateway.session_authorities import all_authorities
        if any(session.task is not None and not session.task.done()
               for owner in all_authorities(runner) for session in owner.sessions.values()):
            return
        from gateway.session_policy import policy_for_source
        policy = policy_for_source(runner, live.source)
        skills = (policy is not None and not policy.ignore_user_config and not policy.safe_mode
                  and 'skills' in policy.toolsets and not getattr(runner.config, 'multiplex_profiles', False))
        asyncio.get_running_loop().run_in_executor(
            None, copy_context().run, _warm_turn_modules, lambda: _stopping(runner) or not live.subscribers, skills)
    except Exception:
        logger.debug("First-turn preparation skipped", exc_info=True)


# What ``AuthorityConnection.handlers`` imports (``gateway.session_<name>``).
_HANDLER_MODULES = (
    'busy_controls', 'queued_controls', 'config', 'tui_config', 'ancillary', 'shell', 'tui_ops', 'file_versions', 'tui_side',
    'hello', 'llm_oneshot', 'teammate_waits', 'images', 'complete_path', 'prune', 'prompt_history', 'usage',
    'active_list', 'viewer_automation', 'reactions', 'clarify_lock', 'connections', 'handoff', 'control_actions',
    'onboarding', 'stored_reads', 'inbox', 'worktrees', 'setup', 'detached_workers',
)


def preload_handler_modules() -> None:
    """Import, on a worker thread, what the first request of a socket needs: ``handlers`` imports it all while it
    answers on the loop, about 150 ms in which no other chat or window moves. One that fails here is imported
    again by that request, which reports it."""
    for name in _HANDLER_MODULES:
        try:
            importlib.import_module(f'gateway.session_{name}')
        except Exception:  # health: allow BLE001 -- the request that needs it imports it again and answers the error
            logger.debug('handler module session_%s did not preload', name, exc_info=True)


class AuthorityConnection:
    def __init__(self, authority, transport, identity, *, operator=False):
        self.authority = authority
        self.transport = transport
        capabilities = frozenset({'session:read', 'session:submit', 'session:control',
                                  'session:approve', 'session:respond'})
        if identity:
            capabilities |= {'session:create'}
        if 'capabilities' in identity:
            capabilities = frozenset(identity['capabilities'])
        # Only verified transport gates may issue this capability, never identity data.
        capabilities -= {'session:operator'}
        if operator is True:
            capabilities |= {'session:operator'}
        if (not identity.get('user_id')
                or identity.get('instance_id', authority.instance_id) != authority.instance_id):
            capabilities = frozenset()
        from gateway.owner_identity import principal_subject
        self.actor = SessionActor(principal_subject(identity),
                               identity.get('profile_id', authority.profile_id),
                               capabilities, uuid.uuid4().hex)
        from gateway.session_local_migration import bind_native_transport
        bind_native_transport(authority, self.actor, identity)
        self.native_owner = identity.get('native_bootstrap') is True
        self.subscriptions = {}
        self._canonical_attachments = False
        # session_id -> [{'path', 'mime'}, ...] staged via image.attach_bytes for non-canonical plain prompt.submit.
        self.staged_images = {}
        # (session_id, request_id) -> staged attachments admitted on this connection (idempotent same-connection retry).
        self._admitted_staged = {}
        # session_id -> (epoch, sequence) the last reconnect replay answered; spent by the next resume.
        self.replay_cursors = {}
        # Sessions this connection asked to catch up on (``session.events.since``): a reconnect, so its
        # next ``session.resume`` re-attaches a view the client already had, even when replay needed a snapshot.
        self.reconnects = set()
        self.handed_back = set()  # sessions this live client detached without closing (the TUI's switcher)
        self._identity, self._operator, self._siblings = identity, operator, {}
        authority.events[self.actor.transport_id] = transport
        # Here, not where the socket's code is imported: this module is as old as mem_trim in a gateway that is
        # still running from before an update, and tui_gateway.ws is not.
        from hermes_cli.mem_trim import freeze_client_code
        freeze_client_code()

    @property
    def host_scoped(self):
        """A host-scoped grant (the Desktop's shared-primary socket, the dashboard gate) acts for
        every profile this process serves; any other grant is bound to its own profile."""
        return self._identity.get('profile_scope') == 'host'

    @property
    def client(self):
        """The label this connection announced (``client.capabilities``), or ``None``. A sibling
        profile's connection shares the transport, so it carries the same label."""
        from gateway.session_client import client_problem
        value = getattr(self.transport, 'client_identity', None)
        return value if value is not None and client_problem(value) is None else None

    def explicit_attachments_client(self) -> bool:
        """True when this peer negotiates the canonical explicit-attachments contract (called
        ``runtime.describe`` or announced ``desktop``/``webapp``/``tui`` via ``client.capabilities``).
        Those clients manage composer attachments explicitly and skip ``image.detach`` on canonical
        gateways, so auto-attaching staged uploads on a text-only submit would send deleted pastes."""
        if getattr(self, '_canonical_attachments', False) or getattr(self.transport, 'canonical_attachments', False):
            return True
        client = self.client
        return isinstance(client, dict) and client.get('kind') in {'desktop', 'webapp', 'tui'}

    def _sibling_for(self, profile):
        """Connection bound to the sibling authority a ``profile`` param names, or None for our own
        home. Only a host-scoped grant (the Desktop's shared-primary socket, the dashboard gate)
        reaches a sibling; a profile-bound ticket naming any other profile is a mismatch, exactly
        like a profile nobody here serves. Never a fallback, never a rewritten profile_id."""
        from hermes_cli.profiles import profile_matches_home
        if profile_matches_home(profile, Path(self.authority.profile_id)):
            return None
        if not self.host_scoped:
            raise AuthorityRefusal('profile_mismatch')
        registry = getattr(getattr(self.authority, 'runner', None), 'session_authorities', None)
        for sibling in (registry or ()):
            if sibling is not self.authority and profile_matches_home(profile, Path(sibling.profile_id)):
                return self._sibling_connection(sibling)
        if registry is not None and registry.starting(profile) is not None:
            # Hot-serve is still building it: retryable, not the final verdict for an unserved profile.
            # A shared socket holds such a frame until the start ends (``awaits_profile_start``); this
            # answers one whose wait ran out.
            raise AuthorityRefusal('runtime_draining', field='profile', detail='the profile is still starting')
        raise AuthorityRefusal('profile_mismatch')

    def _sibling_connection(self, sibling):
        """This socket's connection to the *sibling* authority, made on first use."""
        connection = self._siblings.get(sibling.profile_id)
        # A re-served profile is a new authority under the same id: never keep routing to
        # the retired one (it refuses every admission for the rest of this socket's life).
        if connection is None or connection.authority is not sibling:
            previous = connection
            identity = dict(self._identity, profile_id=sibling.profile_id, instance_id=sibling.instance_id)
            connection = AuthorityConnection(sibling, self.transport, identity, operator=self._operator)
            self._siblings[sibling.profile_id] = connection
            _SPANNING.add(self)
            if previous is not None:
                _retire_sibling(previous)
        return connection

    async def _sibling_holding(self, sid, method):
        """The connection to the one other served profile that holds session *sid*, or None: our own
        profile holds it, no profile or several do, or this grant is bound to its own profile. A sibling
        whose store cannot be read is passed over; its failure is the answer only when no other holds *sid*."""
        if not (self.host_scoped and isinstance(sid, str) and sid) or getattr(self.authority, 'retired', False):
            return None
        from gateway.session_authorities import serving_authorities
        siblings = [a for a in serving_authorities(getattr(self.authority, 'runner', None)) if a is not self.authority]
        if not siblings:
            return None

        def holders():
            def holds(authority):
                # ``list_row`` never waits on another profile's queued token writes.
                return sid in authority.sessions or authority_persistence(authority).sessions.list_row(sid) is not None
            if holds(self.authority):
                return []
            held, failure = [], None
            for sibling in siblings:
                try:
                    if holds(sibling):
                        held.append(sibling)
                except (sqlite3.Error, *STORE_FAILURES) as exc:
                    _log_storage_failure(sibling.profile_id, method, sid, exc)
                    failure = exc
            if failure is not None and not held:
                raise failure
            return held
        found = await to_thread(holders)
        return self._sibling_connection(found[0]) if len(found) == 1 else None

    def serving_connection(self, params):
        """The connection ``dispatch`` hands a request with *params* to: this one, or the sibling a
        served ``profile`` names (``_sibling_for``); None when dispatch would refuse the profile."""
        profile = params.get('profile') if isinstance(params, dict) else None
        if not (isinstance(profile, str) and profile):
            return self
        try:
            return self._sibling_for(profile) or self
        except AuthorityRefusal:
            return None

    def awaits_profile_start(self, request, held=()):
        """Whether a shared socket holds *request* off its serial lane: ``(key, started)`` when a
        host-scoped frame names a profile hot-serve is still building (``started`` is set once the
        build ends), ``(key, None)`` when it names one of *held*, the starts whose earlier frames the
        socket still holds, so it queues behind them. None for every other frame."""
        params = request.get('params') if isinstance(request, dict) else None
        profile = params.get('profile') if isinstance(params, dict) else None
        registry = getattr(getattr(self.authority, 'runner', None), 'session_authorities', None)
        if not (self.host_scoped and isinstance(profile, str) and profile and registry is not None):
            return None
        from hermes_cli.profiles import profile_matches_home
        key = next((key for key in held if profile_matches_home(profile, Path(key))), None)
        return (key, None) if key is not None else registry.starting(profile)

    def handlers(self):
        """Method → handler for every verb ``dispatch`` serves outside the group controls; each
        name is declared in ``tui_gateway/contracts`` (``METHODS`` or ``CANONICAL_METHODS``)."""
        handlers = {'session.create': self.create, 'ping': self.ping, 'runtime.describe': self.describe,
                    'commands.catalog': self.command_catalog, 'complete.slash': self.slash_completions,
                    'plugins.list': self.plugins_list, 'command.observe': self.command_observe,
                    'slash.exec': self.slash_exec, 'command.dispatch': self.command_dispatch,
                    'session.list': self.list_sessions, 'session.info': self.info,
                    'session.mutate': self.mutate, 'bot_relay.deliver': self.bot_deliver,
                    'bot_relay.settle': self.bot_settle, 'bot_relay.cancel': self.bot_cancel,
                    'bot_relay.roster.sync': self.bot_roster, 'bot_relay.outbox.drain': self.bot_outbox,
                    'bot_relay.reply': self.bot_reply, 'a2a.forward': self.a2a_forward,
                    'kanban.run': self.kanban_run,
                    'cron.submit': self.cron_submit, 'cron.status': self.cron_status,
                    'cron.cancel': self.cron_cancel, 'cron.recover': self.cron_recover,
                    'worker.register': self.worker_register, 'worker.adopt': self.worker_adopt,
                    'worker.persist': self.worker_persist,
                    'setup.status': self.setup_status, 'setup.runtime_check': self.setup_runtime_check,
                    'session.resume': self.resume, 'session.detach': self.detach,
                    'prompt.submit': self.submit,
                    'prompt.receipt': self.receipt, 'prompt.cancel': self.cancel,
                    'prompt.resolve_unknown': self.resolve_unknown,
                    'session.interrupt': self.interrupt, 'session.events.since': self.events_since,
                    'approval.respond': self.respond, 'clarify.respond': self.respond_clarify}
        from gateway.session_busy_controls import handlers as busy_handlers
        handlers.update(busy_handlers(self))
        from gateway.session_queued_controls import handlers as queued_handlers
        handlers.update(queued_handlers(self))
        from gateway.session_config import handlers as config_handlers
        handlers.update(config_handlers(self))
        from gateway.session_tui_config import handlers as tui_config_handlers
        handlers.update(tui_config_handlers(self))
        from gateway.session_ancillary import handlers as ancillary_handlers
        handlers.update(ancillary_handlers(self))
        from gateway.session_shell import handlers as shell_handlers
        handlers.update(shell_handlers(self))
        from gateway.session_tui_ops import handlers as tui_ops_handlers
        handlers.update(tui_ops_handlers(self))
        from gateway.session_file_versions import handlers as file_version_handlers
        handlers.update(file_version_handlers(self))
        from gateway.session_tui_side import handlers as side_handlers
        handlers.update(side_handlers(self))
        from gateway.session_hello import handlers as hello_handlers
        handlers.update(hello_handlers(self))
        from gateway.session_llm_oneshot import handlers as oneshot_handlers
        handlers.update(oneshot_handlers(self))
        from gateway.session_teammate_waits import handlers as teammate_wait_handlers
        handlers.update(teammate_wait_handlers(self))
        from gateway.session_images import attach_bytes
        from functools import partial
        handlers['image.attach_bytes'] = partial(attach_bytes, self)
        handlers['media.attach_bytes'] = partial(attach_bytes, self, media=True)
        from gateway.session_complete_path import complete_path
        handlers['complete.path'] = partial(complete_path, self)
        from gateway.session_prune import prune
        handlers['session.prune'] = partial(prune, self)
        from gateway.session_prompt_history import handlers as prompt_history_handlers
        handlers.update(prompt_history_handlers(self))
        from gateway.session_usage import account_usage, stats
        handlers['session.stats'] = partial(stats, self)
        handlers['session.account_usage'] = partial(account_usage, self)
        from gateway.session_active_list import active_list
        handlers['session.active_list'] = partial(active_list, self)
        from gateway.session_viewer_automation import automation
        handlers['session.automation'] = partial(automation, self)
        from gateway.session_reactions import react
        handlers['message.react'] = partial(react, self)
        from gateway.session_clarify_lock import clarify_activity, clarify_lock
        handlers['clarify.lock'] = partial(clarify_lock, self)
        handlers['clarify.activity'] = partial(clarify_activity, self)
        from gateway.session_connections import handlers as connection_handlers
        handlers.update(connection_handlers(self))
        from gateway.session_handoff import handlers as handoff_handlers
        handlers.update(handoff_handlers(self))
        from gateway.session_control_actions import control
        handlers['session.control'] = partial(control, self)
        from gateway.session_onboarding import handlers as onboarding_handlers
        handlers.update(onboarding_handlers(self))
        from gateway.session_stored_reads import handlers as stored_read_handlers
        handlers.update(stored_read_handlers(self))
        from gateway.session_inbox import handlers as inbox_handlers
        handlers.update(inbox_handlers(self))
        from gateway.session_worktrees import handlers as worktree_handlers
        handlers.update(worktree_handlers(self))
        return handlers

    async def dispatch(self, request):
        from gateway.session_server_requests import is_response_frame
        if is_response_frame(request):
            # A viewer answering one of the owner's server→client requests (the sudo prompt): a
            # response gets no reply (JSON-RPC), and only a viewer entitled to respond on that
            # session settles it.
            self._resolve_response(request)
            return None
        rid = request.get('id')
        method = request.get('method')
        params = request.get('params') or {}
        if not isinstance(params, dict):
            # Every handler indexes params as a mapping; refuse the frame before ``.get``.
            return {'jsonrpc': '2.0', 'id': rid, 'error': {
                'code': 4001, 'message': 'invalid_params', 'data': {'reason': 'invalid_params'}}}
        if method in _SESSION_READOUTS and not params.get('profile'):
            try:
                holder = await self._sibling_holding(params.get('session_id'), method)
            except (sqlite3.Error, *STORE_FAILURES) as exc:
                return self._storage_failure_reply(rid, method, params, exc)
            if holder is not None:
                return await holder.dispatch(request)
        from gateway.drain_control import ws_method_refused_while_draining
        from tui_gateway.connection_capabilities import owner_draining
        from gateway.early_attach import client_request
        token = client_request.set(True)
        try:
            with owner_draining(bool(getattr(getattr(self.authority, 'runner', None), '_draining', False))):
                return await self._dispatch_checked(request, rid, method, params)
        finally:
            client_request.reset(token)

    async def _dispatch_checked(self, request, rid, method, params):
        from gateway.drain_control import ws_method_refused_while_draining
        if self._operator is True and ws_method_refused_while_draining(getattr(self.authority, 'runner', None), method):
            # An interactive socket reaches a draining owner only in a restart's after-turn wait:
            # it may answer the parked turn and queue input, never change this owner's state.
            exc = AuthorityRefusal('runtime_draining')
            _log_refusal(getattr(self.actor, 'profile_id', None), method, exc)
            return {'jsonrpc': '2.0', 'id': rid, 'error': {
                'code': 4001, 'message': exc.reason, 'data': _refusal_data(exc)}}
        profile = params.get('profile')
        if isinstance(profile, str) and profile:
            try:
                routed = self._sibling_for(profile)
            except AuthorityRefusal as exc:
                _log_refusal(getattr(self.actor, 'profile_id', None), method, exc)
                return {'jsonrpc': '2.0', 'id': rid, 'error': {
                    'code': 4001, 'message': exc.reason, 'data': _refusal_data(exc)}}
            if routed is not None:
                return await routed.dispatch(request)
            # Our own home: the scope is implicit for the strict session verbs, which refuse
            # unknown keys; every other handler validates ``profile`` itself.
            if method in _PROFILE_IMPLICIT:
                params = {key: value for key, value in params.items() if key != 'profile'}
        if getattr(self.authority, 'retired', False):
            # Retirement closed this authority's store reference: refuse so the client re-attaches.
            exc = AuthorityRefusal('runtime_retired')
            _log_refusal(getattr(self.actor, 'profile_id', None), method, exc)
            return {'jsonrpc': '2.0', 'id': rid, 'error': {
                'code': 4001, 'message': exc.reason, 'data': _refusal_data(exc)}}
        from gateway.session_presence import INPUT_METHODS, touch
        try:
            touch(self, method, params)  # the user's own input, even when the request is then refused
        except Exception:  # health: allow BLE001 -- observing input never fails the request
            logger.debug('presence touch failed for %s', method, exc_info=True)
        ref = SessionRef(self.actor.profile_id, params.get('session_id', ''))
        if method in INPUT_METHODS:
            from gateway.session_viewer_close import unpark_viewers
            unpark_viewers(self.authority, ref.session_id, self.actor)
        from tui_gateway.contracts.registry import (
            CANONICAL_METHODS, METHODS, canonical_param_problems, check_params_accepted, check_result,
            unknown_method_message,
        )
        contract = CANONICAL_METHODS.get(method)
        if method == 'session.create' and isinstance(params.get('source'), str):
            from gateway.session_policy import CREATE_SOURCE_ALIASES
            params = {**params, 'source': CREATE_SOURCE_ALIASES.get(params['source'], params['source'])}
        if contract is not None and (problems := canonical_param_problems(contract, params)):
            # The declared wire contract (``tui_gateway/contracts/canonical.py``) is the closed
            # key set: an unknown or missing key never reaches the handler.
            return {'jsonrpc': '2.0', 'id': rid, 'error': {
                'code': 4001, 'message': 'invalid_params', 'data': {'reason': 'invalid_params', 'fields': problems}}}
        original_params = dict(params)
        contract = contract or METHODS.get(method)
        authority = self.authority
        if method == 'prompt.submit':  # Cold adoption and profile setup can both suspend.
            cancel_turn_warmup(getattr(authority, 'runner', None))
        if (isinstance(ref.session_id, str) and ref.session_id and not getattr(authority, 'retiring', False)
                and ref.profile_id == getattr(authority, 'profile_id', None)
                and ref.session_id not in getattr(authority, 'sessions', {ref.session_id: None})):
            # A first read of a session recovery never restored: its compression catch-up (#140060)
            # commits in a worker here, so the handler's synchronous restore only reads.
            from gateway.session_local_adoption import adopt_before_restore
            await adopt_before_restore(authority, ref.session_id)
        handlers = self.handlers()
        try:
            from gateway.session_group_controls import GROUP_METHODS, dispatch_group_control
            # Every handler reads config/jobs/policy for the OWNING profile: enter its home so
            # ``_load_gateway_config`` / ``build_policy(get_hermes_home())`` never snapshot the
            # launch profile's config into a served secondary's session. Under a single profile
            # the scope is that profile's own home, so behaviour is unchanged.
            from gateway.session_connections import METHODS as CONNECTION_METHODS, session_owned
            from gateway.session_plugin_rpc import call_plugin_rpc, resolve_plugin_rpc
            async with _dispatch_scope(self.authority, method):
                if getattr(self.authority, 'retired', False):
                    raise AuthorityRefusal('runtime_retired')
                if method in GROUP_METHODS or method == 'profiles.list':
                    result = await dispatch_group_control(self, method, params)
                elif method not in handlers and (plugin := await resolve_plugin_rpc(self, method)) is not None:
                    return {'jsonrpc': '2.0', 'id': rid, 'result': await call_plugin_rpc(self, ref, method, plugin, params)}
                elif method not in handlers or (method in CONNECTION_METHODS and not session_owned(params)):
                    # JSON-RPC's own verdict: clients key compat fallbacks on -32601, and a
                    # 4001 'invalid_params' would read as a bad argument on a method that exists.
                    # An account-owned connector call (the Connectors page) keeps its legacy handler.
                    return {'jsonrpc': '2.0', 'id': rid, 'error': {
                        'code': -32601, 'message': unknown_method_message(method),
                        'data': {'reason': 'unknown_method'}}}
                else:
                    result = await handlers[method](ref, params)
                    if isinstance(result, DeferredReply):  # answered off the serial dispatch
                        check_params_accepted(contract, original_params)
                        return result.start(self, rid, partial(check_result, contract))
            check_params_accepted(contract, original_params)
            check_result(contract, result)
            return {'jsonrpc': '2.0', 'id': rid, 'result': result}
        except AuthorityRefusal as exc:
            _log_refusal(getattr(self.actor, 'profile_id', None), method, exc)
            # A connector refusal keeps the legacy handlers' code and message (gateway/session_connections.py).
            return {'jsonrpc': '2.0', 'id': rid, 'error': {
                'code': getattr(exc, 'wire_code', 4001), 'message': getattr(exc, 'wire_message', exc.reason),
                'data': _wire_refusal_data(exc, method, self.transport)}}
        except (sqlite3.Error, *STORE_FAILURES) as exc:
            return self._storage_failure_reply(rid, method, params, exc)

    def _storage_failure_reply(self, rid, method, params, exc):
        _log_storage_failure(getattr(self.actor, 'profile_id', None), method,
                             params.get('session_id'), exc)
        return {'jsonrpc': '2.0', 'id': rid, 'error': {
            'code': 5001, 'message': 'storage_unavailable', 'data': _storage_failure_data(exc)}}

    async def a2a_forward(self, ref, params):
        from gateway.session_a2a import forward
        return await forward(self, params)

    async def kanban_run(self, ref, params):
        from gateway.session_kanban import run_task
        return await run_task(self, params)

    async def cron_recover(self, ref, params):
        from gateway.session_cron import rpc
        return await rpc(self, 'recover', params)

    async def cron_submit(self, ref, params):
        from gateway.session_cron import rpc
        return await rpc(self, 'submit', params)

    async def cron_status(self, ref, params):
        from gateway.session_cron import rpc
        return await rpc(self, 'status', params)

    async def cron_cancel(self, ref, params):
        from gateway.session_cron import rpc
        return await rpc(self, 'cancel', params)

    async def bot_roster(self, ref, params):
        from gateway.session_bot import relay_operation
        return relay_operation(self, 'roster', params)

    async def bot_outbox(self, ref, params):
        from gateway.session_bot import relay_operation
        return relay_operation(self, 'outbox', params)

    async def bot_reply(self, ref, params):
        from gateway.session_bot import relay_operation
        return relay_operation(self, 'reply', params)

    async def bot_deliver(self, ref, params):
        from gateway.session_bot import deliver
        return await deliver(self, params)

    async def bot_settle(self, ref, params):
        from gateway.session_bot import settle
        return await settle(self, params)

    async def bot_cancel(self, ref, params):
        from gateway.session_bot_cancel import cancel
        return await cancel(self, params)

    async def worker_register(self, ref, params):
        from gateway.session_worker import worker_request
        return await worker_request(self, ref, params, operation='register')

    async def worker_adopt(self, ref, params):
        from gateway.session_worker import worker_request
        return await worker_request(self, ref, params, operation='adopt')

    async def worker_persist(self, ref, params):
        from gateway.session_worker import worker_request
        return await worker_request(self, ref, params, operation='persist')

    async def slash_exec(self, ref, params):
        from gateway.session_commands import execute_command
        return await execute_command(self, ref, params)

    async def command_dispatch(self, ref, params):
        from gateway.session_commands import execute_command
        return await execute_command(self, ref, params, dispatch=True)

    async def command_observe(self, ref, params):
        from gateway.session_commands import observe_command
        return await observe_command(self, ref, params)

    async def command_catalog(self, ref, params):
        from gateway.session_discovery import discover_commands
        return await discover_commands(self.authority, self.actor, params)

    async def plugins_list(self, ref, params):
        from gateway.session_discovery import list_plugins
        return await list_plugins(self.authority, self.actor, params)

    async def slash_completions(self, ref, params):
        from gateway.session_discovery import discover_commands
        return await discover_commands(self.authority, self.actor, params, completion=True)

    async def setup_status(self, ref, params):
        from gateway.session_readiness import readiness
        return await readiness(self.authority, self.actor, params, runtime=False)

    async def setup_runtime_check(self, ref, params):
        from gateway.session_readiness import readiness
        return await readiness(self.authority, self.actor, params, runtime=True)

    async def create(self, ref, params):
        from gateway.session_local_title import validate_title
        title = validate_title(params.pop('title')) if 'title' in params else None
        # The client's terminal width (typed by the contract) is ignored as session.resume ignores it: it is
        # never part of the frozen launch request (#143653: the Hermes-Relay app sends it on every create).
        params.pop('cols', None)
        if title is None:
            if not (params.get('editor') or {}).get('mcp_servers'):
                return await self._create(params, None)
            # The editor's servers start off the loop: a retry of the same request waits for the first
            # attempt and gets its session, instead of starting (and stopping) the same servers again.
            params.setdefault('request_id', uuid.uuid4().hex)
            locks = vars(self.authority).setdefault('_editor_create_locks', weakref.WeakValueDictionary())
            lock = locks.setdefault((self.actor.subject, params['request_id']), asyncio.Lock())
            async with lock:
                return await self._create(params, None)
        # ``-c <title> --create-if-missing``: resolve -> create -> title is one owner step per
        # authority (the commits run off the loop), so concurrent programmatic callers converge.
        lock = getattr(self.authority, '_titled_create_lock', None)
        if lock is None:
            lock = self.authority._titled_create_lock = asyncio.Lock()
        async with lock:
            return await self._create(params, title)

    async def _create(self, params, title):
        from gateway.session_local import commit_local_session, stage_client_session, staged_creation_follows
        from gateway.session_local_recovery import restore_local_session
        from gateway.session_local_title import resolve_settled_title, title_new_session
        from gateway.session_policy import BYPASS_FIELDS
        from gateway.session_runtime_workers import tracked_write
        store = authority_persistence(self.authority)
        # Bot Mode's forever-chat mint: born hidden from the sidebar. `follow_profile_config` stays in
        # the frozen request: the policy re-reads the profile's current route every turn.
        hidden = params.pop('hidden', False)
        if type(hidden) is not bool:
            raise AuthorityRefusal('invalid_params', field='hidden', detail='must be a boolean')
        held = None
        try:
            ref = title and await resolve_settled_title(self.authority, self.actor, title, missing_ok=True)
        except AuthorityRefusal as exc:
            from gateway.session_bot import unadoptable_bot_chat
            if exc.reason != 'not_found' or (held := unadoptable_bot_chat(self.authority, self.actor, title)) is None:
                raise
            ref = None  # moved aside below, once the replacement request has been validated
        if (not ref and title == 'Bot Chat'
                and not any(params.get(name) is True for name in BYPASS_FIELDS)
                and staged_creation_follows(self.authority, self.actor, params.get('request_id'))):
            # ``chat -c "Bot Chat" --create-if-missing`` and any other titled create. A safe-mode
            # or ignore-user-config launch never reads the profile, so it stays frozen. An exact
            # retry of a creation staged without the flag keeps that frozen request.
            params.setdefault('follow_profile_config', True)
        if not ref:
            skills_prompt = None
            if 'skills' in params:
                # Skill files are read off the owner loop, once per NEW session (a retried
                # request_id resumes the frozen policy and never re-renders).
                from persistence.authority.bindings import local_session_id
                from gateway.session_policy import render_launch_skills
                params.setdefault('request_id', uuid.uuid4().hex)
                sid = local_session_id(self.authority.profile_id, self.actor.subject, params['request_id'])
                if store.sessions.get(sid) is None:
                    skills_prompt = await asyncio.to_thread(render_launch_skills, params, sid)
            # Host-bound client values apply only over the gateway's own ticketed attach (run_api).
            ref = await stage_client_session(self.authority, self.actor, params, skills_prompt=skills_prompt,
                                             client_local=self.native_owner,
                                             desktop_local=getattr(self.transport, 'desktop_local', False))
            if held is not None:
                from gateway.session_bot import _displace_bot_chat
                logger.warning("Bot Chat title held by %s, history no open can adopt: moving it aside", held)
                if (not await tracked_write(self.authority, partial(_displace_bot_chat, store, held))
                        and store.sessions.get_by_title(title) is not None):
                    raise AuthorityRefusal('not_found')
            if isinstance(ref, dict):
                # The creation commit runs off the owner loop: a held writer must not freeze
                # every session behind one new chat (N50).
                receipt = ref
                await tracked_write(self.authority, partial(
                    commit_local_session, store, epoch=self.authority.epoch, receipt=receipt))
                ref = restore_local_session(self.authority, receipt['session_id'])
            # `--accept-hooks`: record this launch's consent; ``resume`` below registers the hooks.
            if params.get('accept_hooks') is True:
                from gateway.session_policy import accept_launch_hooks, restore_policy
                policy = restore_policy(store.bindings.receipt(ref.session_id).policy)
                await asyncio.to_thread(accept_launch_hooks, policy)
            if title:
                await tracked_write(self.authority, partial(title_new_session, self.authority, ref, title))
            if hidden:
                await tracked_write(self.authority, partial(store.sessions.set_hidden, ref.session_id, True))
        snapshot = await self.resume(ref, {})
        # One opportunity per gateway. Give immediate submissions priority over speculative imports.
        runner = self.authority.runner
        if (self.native_owner and not hidden and not title and params.get('source') in ('cli', 'tui')
                and not any(params.get(name) for name in BYPASS_FIELDS)
                and not getattr(runner, '_turn_imports_scheduled', False)):
            runner._turn_imports_scheduled = True
            asyncio.get_running_loop().call_later(0.25, _warm_if_idle, self.authority, ref.session_id)
        return snapshot

    async def ping(self, ref, params):
        if not self.actor.capabilities:
            raise AuthorityRefusal('permission_denied')
        if params:
            raise AuthorityRefusal('invalid_params')
        return {'pong': True}

    async def describe(self, ref, params):
        await self.ping(ref, params)
        self._canonical_attachments = True
        with contextlib.suppress(AttributeError, TypeError):
            self.transport.canonical_attachments = True
        from gateway.session_policy import CREATE_FIELDS, SURFACES
        from gateway.session_skin import resolved_skin
        return {'instance_id': self.authority.instance_id, 'profile_id': self.authority.profile_id,
                'authority_epoch': self.authority.epoch,
                'capabilities': ['durable-admission-v1', 'event-replay-v1', 'local-cli-create-v1', 'acp-editor-policy-v1',
                                 'acp-session-mcp-v1', 'clarify-batch-v1', 'plugin-rpc-v1', 'session-client-v1', 'session-transcript-v1', 'session-list-picker-v1',
                                 'session-list-cursor-v1', 'client-identity-v1', 'client-activity-v1',
                                 'slash-exec-attachments-v1'],
                'session_create': {'sources': sorted(SURFACES),
                                   'parameters': sorted(CREATE_FIELDS | {'title'})},
                # Main's ``gateway.ready.skin``: the canonical client's own ready carries it.
                'skin': await asyncio.to_thread(resolved_skin)}

    @answers_client
    async def info(self, ref, params):
        from gateway.session_local_inventory import snapshot_info
        if set(params) != {'session_id'}:
            raise AuthorityRefusal('invalid_params')
        from gateway.session_local_migration import local_segment_owner
        ref = local_segment_owner(self.authority, self.actor, ref)
        await self.authority.resolve(self.actor, ref)
        return await snapshot_info(self.authority, ref)

    @answers_client
    async def list_sessions(self, ref, params):
        if 'session:read' not in self.actor.capabilities:
            raise AuthorityRefusal('permission_denied')
        limit, workspace, picker = params.get('limit', 200), params.get('workspace'), params.get('picker', False)
        if (set(params) - {'limit', 'title', 'include_hidden', 'scope', 'workspace', 'picker', 'query', 'cursor'}
                or type(limit) is not int or not 1 <= limit <= 200
                or (workspace is not None and not (isinstance(workspace, str) and workspace))
                or type(picker) is not bool):
            raise AuthorityRefusal('invalid_params')
        if (params.get('scope', 'live') not in {'live', 'stored'}
                or ('title' in params and ('scope' in params or workspace is not None or picker))):
            raise AuthorityRefusal('invalid_params')
        from gateway.session_listing import check_page_params, stored_picker_sessions
        check_page_params(params)
        if params.get('scope') == 'stored':
            return await to_thread(stored_picker_sessions, self.authority, self.actor,
                limit=limit, include_hidden=params.get('include_hidden', False), workspace=workspace, picker=picker,
                query=params.get('query'), cursor=params.get('cursor'))
        if 'title' in params:
            # Title-as-identity lookup (the Bots roster's forever-chat registry): the same
            # resolver `session.resume title=` uses, so a hidden canonical chat answers here
            # instead of being re-minted. Never confirms another principal's titles.
            # A deliberately archived Bot Chat is skipped inside sessions.get_by_title /
            # resolve_by_title (#139779); recoverable auto-archives still resolve.
            from gateway.session_local_title import resolve_settled_title
            try:
                found = await resolve_settled_title(self.authority, self.actor, params['title'], missing_ok=True)
            except AuthorityRefusal as exc:
                from gateway.session_bot import unadoptable_bot_chat
                if exc.reason != 'not_found' or unadoptable_bot_chat(self.authority, self.actor, params['title']) is None:
                    raise
                found = None  # its titled create moves the holder aside and mints the bound Bot Chat
            if found is None:
                return {'sessions': [], 'scope': 'stored'}
            store = authority_persistence(self.authority)
            row = store.sessions.get(found.session_id)
            root = store.sessions.get(store.sessions.resolve_by_title(params['title']) or found.session_id) or row
            # Count the segment a resume serves: after a /new reset, the receipt's fresh child, not the ended row.
            sid = found.session_id
            if params['title'] == 'Bot Chat':
                from bots.live_delivery import bot_chat_target
                head = bot_chat_target(store, sid)
                session_id, resolved = head.owner, head.tip
                served = store.sessions.get(head.tip) or row
            else:
                session_id = root.session_id if root else sid
                resolved = sid
                served = store.sessions.get(store.lineage.current_segments([sid]).get(sid, sid)) or row
            return {'sessions': [{'session_id': found.session_id,
                                  'id': session_id,
                                  'resolved_id': resolved,
                                  'title': (row.title if row is not None else None) or '',
                                  'root_title': (root.title if root is not None else None) or '',
                                  'source': row.source if row is not None else None,
                                  'started_at': row.started_at if row is not None else None,
                                  'message_count': served.message_count if served is not None else 0,
                                  'running': found.session_id in self.authority.sessions}],
                    'scope': 'stored'}
        from persistence.conversation.sessions import INTERNAL_LISTING_SOURCES
        from gateway.session_live_listing import live_entries
        sessions = []
        for entry in await live_entries(self.authority, self.actor):
            row = entry.row
            # The human picker feed (TUI switcher): kanban workers, `--source tool` integrations and
            # finite one-shot runs are not conversations, as on every other picker. Closed by its last
            # viewer and idle: main lists it as resumable (the stored feed), not as a live session.
            if row.get('source') in INTERNAL_LISTING_SOURCES or entry.closed or (
                    not params.get('include_hidden') and (row.get('hidden') or row.get('archived'))):
                continue
            sessions.append({'session_id': entry.session_id, 'id': entry.session_id, 'title': row.get('title') or '',
                             'source': row.get('source'), 'started_at': row.get('started_at'),
                             'message_count': row.get('message_count', 0), 'model': row.get('model'),
                             'running': entry.handle.execution_state == 'running'})
        sessions.sort(key=lambda row: row['started_at'] or 0, reverse=True)
        from gateway.session_picker_fields import live_picker_page
        return {'sessions': await asyncio.to_thread(live_picker_page, self.authority, sessions, limit, workspace, picker),
                'scope': 'live'}

    async def _resume_local_info(self, ref, live, opening, *, live_reconnect: bool, inventory_may_follow: bool):
        if live.source is None:  # a history mount runs nothing
            return {'desktop_protocol': CANONICAL_GATEWAY_PROTOCOL}
        if live.source.platform != Platform.LOCAL:
            # A messaging lane has no launch policy (no banner inventory), and opening it builds no agent, so
            # this reply is the only place a viewer reads the model and effort its next turn runs. Its
            # status-bar usage rides here too: a messaging chat opened in a local viewer paints its cache
            # hit, context and t/s from this snapshot before a turn of its own has run.
            from gateway.session_local import local_session_info
            from gateway.session_usage import snapshot_usage

            def read_usage(agent):
                with contextlib.suppress(Exception):  # the model and effort still show without it
                    return snapshot_usage(self.authority, ref, agent)
            try:
                info, usage = await asyncio.gather(
                    to_thread(local_session_info, self.authority, ref),
                    to_thread(read_usage, self.authority.agent(ref)))
            except Exception:  # health: allow BLE001 -- a display read never fails the open
                logger.warning('messaging session info unavailable on resume', exc_info=True)
                return {'desktop_protocol': CANONICAL_GATEWAY_PROTOCOL}
            return {**info, 'usage': usage} if usage is not None else info
        from gateway.session_policy import policy_for_source, refresh_profile_hooks
        policy = policy_for_source(self.authority.runner, live.source)
        if not live_reconnect:
            await asyncio.to_thread(refresh_profile_hooks, policy)
        if opening is not None:
            opening.fire(policy, live.route)
        from gateway.session_local_inventory import snapshot_info
        return await snapshot_info(self.authority, ref, live_reconnect=live_reconnect, resume=True,
                                   inventory_may_follow=inventory_may_follow)

    @answers_client
    async def resume(self, ref, params):
        requested = ref.session_id
        replay_from = self.replay_cursors.get(requested)
        reconnect = requested in self.reconnects
        if 'latest' in params:
            # Bare `-c` / `--resume latest`: the most recent session of that surface family the
            # actor may read (workspace first), resolved by the owner like a title.
            from gateway.session_local_title import resolve_latest_session
            ref = resolve_latest_session(self.authority, self.actor, params['latest'], params.get('workspace'))
        elif 'title' in params:
            from gateway.session_local_title import resolve_settled_title
            ref = await resolve_settled_title(self.authority, self.actor, params['title'])
        else:
            # The TUI exit hint abbreviates canonical local IDs to ``local-`` plus 16 hex
            # characters. Resolve only that family before authorization so a unique hint reaches
            # the same durable local route as its full ID; ambiguous and missing prefixes retain
            # the normal not_found result.
            if re.fullmatch(r'local-[0-9a-f]{16}', ref.session_id):
                resolved_id = authority_persistence(self.authority).sessions.resolve_id(ref.session_id)
                if resolved_id is not None:
                    ref = SessionRef(ref.profile_id, resolved_id)
            from gateway.session_local_migration import adopts_client_history, resolve_local_target
            from gateway.session_policy_refresh import refresh_settled
            from persistence.authority.vocabulary import LEGACY_LOCAL_SOURCES
            # Another viewer's refresh mid-cleanup has committed a policy it has not published yet.
            await refresh_settled(self.authority, ref.session_id)
            store = authority_persistence(self.authority)
            row = store.sessions.get(ref.session_id)
            # Canonical LOCAL compression/reset segments keep the receipt on their logical
            # owner, not on the physical transcript ID the history picker / Desktop supplies
            # after list_sessions projects the tip (#139306). A hosted-room member (``bot_room``)
            # or a cron job runs on a local session whose row carries that label instead of
            # ``local`` (#148581), so the row's local owner ``chat_id`` decides, as in authorize().
            local_session = (row is not None and str(row.chat_id or '').startswith('local-')
                             and ref.session_id != row.chat_id)  # the owner id keeps its own catch-up
            if row and (row.source in LEGACY_LOCAL_SOURCES | {Platform.LOCAL.value}
                        or local_session
                        or adopts_client_history(self.authority, self.actor, row)):
                ref = resolve_local_target(self.authority, self.actor, store.lineage.tip(ref.session_id))
            elif row:
                # A messaging compression continuation attaches to its lineage root, the session
                # its lane's turns stream to; the reply names that root.
                from gateway.session_route_recovery import messaging_owner_ref
                ref = messaging_owner_ref(self.authority, ref)
        if params.get('editor') is not None:
            self.authority.authorize(self.actor, ref, 'session:control')
            from gateway.session_local_mcp import resume_editor_mcp
            resume_editor_mcp(self.authority, ref, params['editor'])
        if 'api_key' in params:
            # A launch-only key re-supplied after a restart (`--resume <id> --api-key`).
            self.authority.authorize(self.actor, ref, 'session:control')
            from gateway.session_policy import rebind_launch_key
            rebind_launch_key(self.authority, ref, params['api_key'])
        # Read-only mount (#85303): an ended row stays ended until the first admitted turn
        # reopens it (``reopen_local_session`` in the drain), so opening a finished chat
        # never re-lights DB-derived liveness with no new activity.
        self.authority.authorize(self.actor, ref, 'session:read')
        mounted = self.authority.sessions[ref.session_id].source
        replay_from = replay_from if ref.session_id == requested else None
        live_reconnect = reconnect and replay_from is not None
        # Only a local route has a stored creation policy to refresh; a platform lane's turns read the profile.
        if 'session:control' in self.actor.capabilities and getattr(mounted, 'platform', None) == Platform.LOCAL:
            # A client attaching (main's `hermes -c` was a new process) re-reads the config-derived settings
            # (CFG-2); a snapshot poll on this attachment or a live same-epoch reconnect does not. Any open
            # still adopts a frozen Bot Chat whose earlier open found it busy (Desktop's warm
            # `session.activate` resumes on one connection).
            from gateway.session_policy_refresh import refresh_resumed_policy
            await refresh_resumed_policy(
                self.authority, ref, attached=(ref.session_id in self.subscriptions or live_reconnect))
        # ``omit_messages``: the client pages the transcript itself (Desktop over REST), so the attach reads no
        # compression lineage (a whole-lineage read here made every open of a long chat cost seconds).
        omit = params.get('omit_messages') is True
        # A client opening the session (not a poll on its attachment, not a reconnect): the open is queued
        # before the attach yields, so no turn another viewer submits meanwhile runs ahead of it.
        opening = None
        if ref.session_id not in self.subscriptions and not (reconnect and ref.session_id == requested):
            from gateway.session_open import open_local
            opening = open_local(self.authority, ref)
        try:
            snapshot = await self.authority.attach(self.actor, ref, history=not omit, replay_from=replay_from)
            if self.replay_cursors.get(requested) == replay_from:
                self.replay_cursors.pop(requested, None)
            if reconnect:
                self.reconnects.discard(requested)
            self.subscriptions[ref.session_id] = snapshot.subscription_id
            self.handed_back.discard(ref.session_id)
            self._spawn_notice(ref)
            # Only local routes have a frozen local launch policy to project; with it, main's banner and
            # status-bar inventory (tools, skills, MCP, version, branch) for that policy.
            live = self.authority.sessions[snapshot.handle.ref.session_id]
            # A client that pages the transcript itself paints no banner from this reply (the classic CLI and
            # the TUI do, and they never omit).
            info = await self._resume_local_info(snapshot.handle.ref, live, opening, live_reconnect=live_reconnect,
                                                 inventory_may_follow=omit)
        finally:
            if opening is not None:  # not fired (a refusal, a messaging lane, a history mount): nothing waits
                opening.release()
        from gateway.session_connections import pending_connection
        from gateway.session_queue_hold import queue_held
        from gateway.session_server_requests import open_requests
        history, display = list(snapshot.history), {}
        if params.get('display_projection'):
            # A micro-compaction merge stays in ``messages`` (an undo target); its originals are what shows.
            from cron.bot_chat_provenance import holds_old_reports
            shown = [row for row in history if not model_only(row)]
            display['display_messages'] = (
                await to_thread(display_projection, shown, self.authority.profile_id) if holds_old_reports(shown)
                else display_projection(shown, self.authority.profile_id))
        transcript = await _resume_transcript(self.authority, ref, snapshot, history, omit)
        if params.get('source') == 'desktop' and not omit:
            # Desktop paints ``messages`` as it paints a REST history page, so they get that page's display
            # fields (``display_content``, ``display_kind``); ``content`` stays the stored text.
            from hermes_cli.web_routers.sessions import _project_for_display
            transcript['messages'] = await to_thread(_project_for_display, history, home=self.authority.profile_id)
        return {'session_id': ref.session_id, 'stored_session_id': ref.session_id, **transcript, **display,
                'running': snapshot.handle.execution_state == 'running',
                'turn_started_at': snapshot.turn_started_at,
                'wait_notice': (live.event_stream.wait_for(snapshot.handle.execution_generation)
                                if snapshot.handle.execution_state == 'running' else None),
                'authority_epoch': snapshot.handle.authority_epoch,
                'replay_epoch': snapshot.replay_epoch, 'last_sequence': snapshot.last_sequence,
                'subscription_id': snapshot.subscription_id, 'revision': snapshot.handle.revision,
                'execution_generation': snapshot.handle.execution_generation,
                'pending': (pending := [asdict(r) for r in snapshot.pending]),
                'queue_held': queue_held(self.authority.sessions[snapshot.handle.ref.session_id], pending),
                'prompts': list(snapshot.prompts),
                'info': {**info, 'turn_started_at': snapshot.turn_started_at},  # one read: never two answers
                'pending_connection': pending_connection(self.authority, ref.session_id),
                # Still-waiting server→client requests: the event ring cannot say "still open".
                'open_requests': open_requests(self.authority.sessions[snapshot.handle.ref.session_id].event_stream,
                                               snapshot.handle.ref.session_id)}

    def _spawn_notice(self, ref):
        """Low-disk auto-prune question for this viewer, off the resume reply's path."""
        from gateway.run_housekeeping_disk import publish_local_auto_prune_notice
        task = asyncio.get_running_loop().create_task(publish_local_auto_prune_notice(self.authority, ref))
        tasks = self.__dict__.setdefault('_notice_tasks', set())
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def detach(self, ref, params):
        if set(params) - {'end_reason', 'reset_to_session_id'} != {'session_id', 'subscription_id'}:
            raise AuthorityRefusal('invalid_params')
        session_id = params['session_id']
        subscription_id = params['subscription_id']
        # ``end_reason``: this viewer is CLOSING the conversation (main's classic CLI stamped its row
        # ``cli_close`` / ``new_session`` / ``resumed_other`` / ``branched`` itself); the owner ends the
        # idle local row once no viewer is left. Absent, a detach is only a viewer leaving.
        end_reason = params.get('end_reason')
        if (not isinstance(session_id, str) or not session_id
                or not isinstance(subscription_id, str) or not subscription_id
                or (end_reason is not None
                    and not (isinstance(end_reason, str) and _END_REASON.fullmatch(end_reason)))):
            raise AuthorityRefusal('invalid_params')
        # ``reset_to_session_id``: an explicit /new names the replacement it opened first. Only a
        # closing detach may carry one, and only toward a different session this connection holds.
        reset_to = params.get('reset_to_session_id')
        if reset_to is not None and (not end_reason or not isinstance(reset_to, str) or not reset_to
                                     or reset_to == session_id or reset_to not in self.subscriptions):
            raise AuthorityRefusal('invalid_params')
        result = {'session_id': session_id, 'subscription_id': subscription_id,
                  'detached': False}
        if self.subscriptions.get(session_id) != subscription_id:
            return result
        await self.authority.detach(self.actor, subscription_id, end_reason=end_reason, reset_to=reset_to)
        if self.subscriptions.get(session_id) == subscription_id:
            del self.subscriptions[session_id]
        self.staged_images.pop(session_id, None)
        for key in [k for k in self._admitted_staged if k[0] == session_id]:
            self._admitted_staged.pop(key, None)
        (self.handed_back.discard if end_reason else self.handed_back.add)(session_id)
        self.reconnects.discard(session_id)
        result['detached'] = True
        return result

    async def events_since(self, ref, params):
        # A live viewer holds the session's live id; a physical segment id is a stored-read
        # selector (transcript/history/info/export/save/context_breakdown), never a connection.
        # No local owner mapping here: the subscription/replay state is keyed by the live id.
        self.authority.authorize(self.actor, ref, 'session:read')
        sequence = params.get('last_sequence', params.get('last_seen', 0))
        epoch = params.get('replay_epoch')
        max_bytes = params.get('max_bytes')
        if (type(sequence) is not int or sequence < 0 or (epoch is not None and not isinstance(epoch, str))
                or (max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0))):
            raise AuthorityRefusal('invalid_params')
        from gateway.session_server_requests import open_requests
        stream = self.authority.sessions[ref.session_id].event_stream
        replay = stream.since(epoch, sequence, max_bytes=max_bytes)
        # A read by a viewer holding the session (clarify recovery), or one this connection itself
        # detached (a backgrounded tab's probe), is no reconnect: its next resume is a real open. A
        # read from a connection that never held it cannot be told from a reconnect's, and counts as one.
        if ref.session_id not in self.subscriptions and ref.session_id not in self.handed_back:
            self.reconnects.add(ref.session_id)
        if not replay['snapshot_required']:
            self.replay_cursors[ref.session_id] = (
                replay['replay_epoch'], max((frame['seq'] for frame in replay['events']), default=sequence))
        return {**replay, 'open_requests': open_requests(stream, ref.session_id)}

    async def submit(self, ref, params):
        cancel_turn_warmup(self.authority.runner)
        live, key = self.authority.sessions.get(ref.session_id), self._voice_stop_key(ref, params)
        if live is None or key is None:  # nothing here to Stop, or refused below without a wait
            return await self._submit_arrived(ref, params)
        # Reserved before the waits below (a voice phrase check, a finished inbox run's conversion): a Stop
        # that lands in one holds this input, which then never lifts that Stop.
        with in_flight(live, key[-1], self.actor.subject):
            return await self._submit_arrived(ref, params, live, live.hold_stops)

    async def _submit_arrived(self, ref, params, live=None, stops=None):
        if self._voice_stop_replay(ref, params) or await self._typed_voice_stop(ref, params):
            self._record_voice_stop(ref, params)
            return {'voice_stopped': True}
        from dataclasses import replace
        target = params.get('interrupt_admission_id')
        submission = self.submission(ref, {k: v for k, v in params.items() if k != 'interrupt_admission_id'})
        if target is not None:
            if not isinstance(target, str) or not target or params.get('queued'):
                raise AuthorityRefusal('invalid_params')
            submission = replace(submission, interrupt_admission_id=target)
        explicit_attachments = 'attachments' in params
        staged_key = (ref.session_id, submission.request_id)
        # A plain send's first success records its attachment choice (even none), so its retry
        # replays that choice instead of picking up images staged after it.
        records_staged = (not explicit_attachments and not self.explicit_attachments_client()
                          and staged_key not in self._admitted_staged)
        consumed_staged = list(submission.payload.get('attachments') or ()) if records_staged else []
        self.authority.authorize(self.actor, ref, 'session:submit')
        from gateway.session_inbox import continue_if_inbox
        await continue_if_inbox(self, ref)  # a finished inbox run becomes this client's chat, once
        from gateway.session_cron_fork import note_reply_client
        note_reply_client(self, ref, submission.request_id)  # any other job's chat forks the reply, if this client may
        # The interactive WS is the one surface a restart's after-turn wait admits (#139041). The
        # person's new input resumes the queue their Stop held (``session_queue_hold``).
        # A session closed and restored during those waits is a new ``LiveSession`` with its own Stop count.
        receipt = await self.authority.submit(
            self.actor, submission, queue_while_restarting=self._operator is True, resumes_hold=True,
            stops=stops if self.authority.sessions.get(ref.session_id) is live else None)
        if explicit_attachments:
            self.staged_images.pop(ref.session_id, None)
        elif records_staged:
            current = self.staged_images.get(ref.session_id)
            if consumed_staged and current:
                del current[:len(consumed_staged)]
                if not current:
                    self.staged_images.pop(ref.session_id, None)
            self._admitted_staged[staged_key] = consumed_staged
            while len(self._admitted_staged) > 64:
                self._admitted_staged.pop(next(iter(self._admitted_staged)))
        return asdict(receipt)

    def _voice_stop_key(self, ref, params):
        request_id = params.get('submission_id') or params.get('input_id')
        if not isinstance(request_id, str) or not request_id:
            return None
        return (self.actor.subject, ref.profile_id, ref.session_id, request_id)

    def _voice_stop_replay(self, ref, params):
        """A retry of a stop this owner already consumed (its reply was lost; Ink offers Alt+K on the
        same submission id). Voice is off by then, so the phrase check alone would admit ``stop`` as a
        turn: the request identity answers it again, as an admission's replay would."""
        key = self._voice_stop_key(ref, params)
        if key is None or key not in getattr(self.authority, '_consumed_voice_stops', {}):
            return False
        if ref.session_id not in self.subscriptions:
            return False  # submission() refuses it as permission_denied
        self.authority.authorize(self.actor, ref, 'session:submit')
        return True

    def _record_voice_stop(self, ref, params):
        from collections import OrderedDict
        key = self._voice_stop_key(ref, params)
        if key is None:
            return
        consumed = self.authority.__dict__.setdefault('_consumed_voice_stops', OrderedDict())
        consumed[key] = True
        consumed.move_to_end(key)
        while len(consumed) > 256:
            consumed.popitem(last=False)

    async def _typed_voice_stop(self, ref, params):
        """TUI-26: a bare stop phrase typed while the session's voice chat is on ends the chat
        (the sidecar's ``methods_prompt._consume_typed_stop_phrase``, its typed twin of the spoken
        stop) and is never admitted. Only a submitter attached to the session may end it, and only
        on a LOCAL session: a messaging lane's own ``/voice`` mode belongs to that chat, so a
        viewer's typed text there is admitted untouched."""
        text = params.get('text')
        if not isinstance(text, str):
            return False
        if ref.session_id not in self.subscriptions:
            return False  # submission() refuses it as permission_denied
        self.authority.authorize(self.actor, ref, 'session:submit')
        live = self.authority.sessions.get(ref.session_id)
        source = getattr(live, 'source', None)
        if source is None or source.platform != Platform.LOCAL:
            return False
        from gateway.session_config import local_voice_enabled
        if not local_voice_enabled(ref.session_id):
            return False
        from tui_gateway import server
        return await asyncio.to_thread(server._consume_typed_stop_phrase, text, ref.session_id, emit=False)

    def submission(self, ref, params, *, use_staged_images=True):
        """The admission a ``prompt.submit``-shaped request asks for (``prompt.replace_queued`` too)."""
        if ref.session_id not in self.subscriptions:
            raise AuthorityRefusal('permission_denied', **SUBSCRIPTION_REQUIRED)
        forbidden = set(params) - {'session_id', 'text', 'submission_id', 'input_id', 'queued', 'attachments', 'finite', 'unattended',
                                   'hermes_launched', 'surface', 'voice_context', 'interrupted', 'voice_turn', 'voice_aside', 'hud_origin',
                                   'display_kind', 'title_preview', 'reply_to',
                                   'turn_author', 'api_text', 'goal_resume', 'model_override', 'clarify_batch', 'observe_computer',
                                   'automatic'}
        if forbidden or (params.get('observe_computer') and not self.native_owner):
            raise AuthorityRefusal('invalid_params')
        request_id = params.get('submission_id') or params.get('input_id')
        if not isinstance(request_id, str) or not request_id:
            raise AuthorityRefusal('invalid_params')
        from gateway.session_finite import admit_finite
        from gateway.session_display import submit_display_fields
        from gateway.session_surface import submit_surface_fields
        from gateway.session_cli_turn import submit_cli_turn_fields
        payload = {'text': params.get('text'), **admit_finite(params, submitter=(self, ref)), **submit_surface_fields(params),
                   **submit_display_fields(params), **submit_cli_turn_fields(params)}
        if 'attachments' in params:
            payload['attachments'] = params['attachments']
        elif use_staged_images and not self.explicit_attachments_client():
            if (ref.session_id, request_id) in self._admitted_staged:
                if (replayed := self._admitted_staged[(ref.session_id, request_id)]):
                    payload['attachments'] = list(replayed)
            elif (staged := self.staged_images.get(ref.session_id)):
                payload['attachments'] = list(staged)
        if self.client is not None and not params.get('automatic'):
            # The owner stamps the turn with the connection's announced label; the wire cannot.
            payload['client'] = self.client
        return Submission(request_id, ref, payload, 'queue')

    async def mutate(self, ref, params):
        from gateway.session_mutations import mutate_session
        from persistence.core.errors import MUTATION_GUARD_REFUSALS, busy_refusal
        try:
            result = await mutate_session(self.authority, self.actor, ref, params)
        except MUTATION_GUARD_REFUSALS as exc:
            # A live turn lease / compression lock is the same retryable busy verdict a
            # running admission gets (REST maps it to 409), not an internal error.
            raise busy_refusal(exc) from exc
        except AuthorityRefusal as exc:
            if exc.reason in {'revision_conflict', 'stale_generation'}:
                # The fresh fences ride on the refusal, so the client retries once without a re-read.
                row = await asyncio.to_thread(authority_persistence(self.authority).sessions.get, ref.session_id)
                if row is not None:
                    exc.revision, exc.execution_generation = row.runtime_revision, row.runtime_generation
            raise
        # The branching viewer navigates straight into its new child; attach it
        # here (create parity) so the first submit is not refused as a stranger.
        child = result.get('branched_session_id') if isinstance(result, dict) else None
        if child and child not in self.subscriptions:
            await self.resume(SessionRef(ref.profile_id, child), {})
        return result

    async def receipt(self, ref, params):
        receipt = await self.authority.receipt(self.actor, ref, params.get('admission_id'))
        out = asdict(receipt)
        from gateway.session_queued_controls import interrupted_steer_evidence
        evidence = await interrupted_steer_evidence(self.authority, receipt)
        if evidence is not None:
            out['steer_evidence'] = evidence
        if params.get('include_result') is True and receipt.status == 'terminal':
            # The exact structured result the turn committed with settlement (`finish_result`):
            # a finite viewer reads its ledger (tokens, cost, model, exit reason) from here, the same
            # dict the in-process one-shot wrote from `run_conversation`.
            from gateway.session_results import admission_result
            # A full disk ended it unsaved: the result settlement will store. Snapshot it BEFORE the
            # storage read, since a settlement landing in between clears ``shown`` after the read missed.
            live = self.authority.sessions.get(ref.session_id)
            pending = None
            if live is not None:
                with live.event_stream.lock:
                    pending = live.shown.get(receipt.admission_id, (None, None))[1]
            saved = admission_result(authority_persistence(self.authority), receipt.admission_id) or pending
            if saved is not None:
                out['result'] = saved['result']
                out['usage'] = saved.get('usage') or {}
        return out

    async def cancel(self, ref, params):
        admission_id = params.get('admission_id')
        input_id = params.get('input_id')
        admission_ids = params.get('admission_ids')
        input_ids = params.get('input_ids')
        if admission_ids is not None or input_ids is not None:
            if admission_id is not None or input_id is not None:
                raise AuthorityRefusal('invalid_params')
            if not admission_ids and not input_ids:
                raise AuthorityRefusal('invalid_params')
            from gateway.session_input_cancel import cancel_batch
            return await cancel_batch(self, ref, list(input_ids or ()), list(admission_ids or ()))
        if (admission_id is None) == (input_id is None):
            raise AuthorityRefusal('invalid_params')
        if admission_id is None:
            from gateway.session_input_cancel import resolve_or_tombstone_input
            admission_id, tombstone = await resolve_or_tombstone_input(
                self.authority, self.actor, ref, input_id,
            )
            if tombstone is not None:
                return asdict(tombstone)
        receipt = await self.authority.receipt(self.actor, ref, admission_id)
        # A transferred steer also reads started (as its receiving claim): only its own claim is stopped here;
        # the transfer is refused below and settles with that claim.
        if receipt.status == 'started' and (await asyncio.to_thread(
                authority_persistence(self.authority).admissions.get, admission_id=admission_id)).status == 'started':
            # Stopped in this RPC: an editor that exits right after its cancel never sends a follow-up
            # interrupt. A stale generation means the turn already settled.
            try:
                await self.interrupt(ref, {'execution_generation': receipt.execution_generation})
            except AuthorityRefusal as exc:
                if exc.reason != 'stale_generation':
                    raise
            return asdict(await self.authority.receipt(self.actor, ref, admission_id))
        if receipt.status != 'queued':
            return asdict(await self.authority.cancel_queued(self.actor, ref, admission_id))
        # Queued at this read, claimed by the drain before the cancel commit: Stop that exact claim (as
        # API and ACP do) instead of refusing while the withdrawn prompt runs.
        row = await self.authority.cancel_or_claimed(self.actor, ref, admission_id)
        if row is not None:
            await self.interrupt(ref, {'execution_generation': row['generation']})
        return asdict(await self.authority.receipt(self.actor, ref, admission_id))

    async def resolve_unknown(self, ref, params):
        if set(params) != {'session_id', 'admission_id', 'execution_generation'}:
            raise AuthorityRefusal('invalid_params')
        return asdict(await self.authority.resolve_unknown(
            self.actor, ref, params['admission_id'], params['execution_generation']))

    async def interrupt(self, ref, params):
        interrupted_at = time.time()
        from gateway.session_managed_worker import interrupt_managed
        from gateway.session_queue_hold import hold, store_hold
        generation = params.get('execution_generation')
        hold_queue = params.get('hold_queue') is True
        store_task = None

        def arm_hold(_stopped=None):  # also on_stopped: the hold is armed whether or not it landed
            nonlocal store_task
            queued = hold(self.authority, ref, generation)
            if queued is not None:
                # Start the ordered hold write as a tracked mutation in the same loop step as hold()
                # so caller cancellation or wait_for_hold_stop errors never drop the durable hold.
                from gateway.session_runtime_workers import track_mutation
                store_task = track_mutation(self.authority, store_hold(self.authority, ref, queued))

        if interrupt_managed(self.authority, self.actor, ref, generation):
            handle = self.authority._handle(ref)
            if hold_queue:
                arm_hold()
        elif hold_queue:
            try:
                handle = await self.authority.interrupt(self.actor, ref, generation, on_stopped=arm_hold)
            except BaseException:
                if store_task is not None:
                    await asyncio.shield(store_task)
                raise
        else:
            handle = await self.authority.interrupt(self.actor, ref, generation)
        result = asdict(handle)
        if store_task is not None and not await asyncio.shield(store_task):
            result['hold_stored'] = False
        # A person can also stop without parking anything (explicit false). Send now, rewind and
        # other internal interrupts omit the flag. Idle replays can still match the last generation.
        if isinstance(params.get('hold_queue'), bool) and (
                (handle.execution_state == 'running' and handle.execution_generation == generation)
                or self.authority.sessions[ref.session_id].returned_generation == generation is not None):
            from gateway.session_control_actions import pause_interrupted_goal
            await pause_interrupted_goal(self.authority, ref, interrupted_at)
        return result

    def _resolve_response(self, frame):
        from gateway.session_presence import seen
        from gateway.session_server_requests import may_settle, resolve
        asked, settler = [], []

        def entitled(session_id, events):
            asked.append(session_id)
            # The same rule ``clarify.lock`` applies to the same request id (attached + respond). A
            # response frame names no profile: a host-scoped socket answers a sibling's request as the
            # sibling connection that attached it.
            connection = next((connection for connection in (self, *self._siblings.values())
                               if may_settle(connection.authority, connection.actor, session_id, events)), None)
            settler.append(connection)
            return connection is not None
        # A person's answer is their input on this connection, for the profile that asked.
        if not resolve(frame, session_ok=entitled, answered=lambda session_id: seen(settler[-1], session_id),
                       transport=self.transport):
            import logging
            what = 'a server request this connection may not settle' if asked else 'unknown server request'
            logging.getLogger(__name__).debug('dropping response for %s id=%r', what, frame.get('id'))

    async def respond(self, ref, params):
        base = {"session_id", "execution_generation", "prompt_id", "choice"}
        if set(params) not in (base, base | {"include"}):
            raise AuthorityRefusal("invalid_params")
        answer = {"choice": params["choice"], **({"include": params["include"]} if "include" in params else {})}
        return await self.authority.respond(self.actor, ref, params["execution_generation"], params["prompt_id"], answer)

    async def respond_clarify(self, ref, params):
        if set(params) != {"session_id", "execution_generation", "prompt_id", "answer"}:
            raise AuthorityRefusal("invalid_params")
        return await self.authority.respond(self.actor, ref, params["execution_generation"],
            params["prompt_id"], {"answer": params["answer"]}, kind="clarify")

    async def close(self):
        from gateway.session_llm_oneshot import forget
        forget(self)  # nobody is left to read its one-shot replies: cancel them before any await
        if not (self._siblings or self.subscriptions or self.handed_back):
            self._release()  # nothing to detach: no await, so a cancel cannot land here
            return
        # Detach awaits a worker (owner-scope preparation); a caller cancelled there must not leave
        # live sessions holding this subscriber, so the teardown keeps going as its own task.
        teardown = asyncio.ensure_future(self._teardown())
        _TEARDOWNS.add(teardown)
        teardown.add_done_callback(_TEARDOWNS.discard)
        try:
            await asyncio.shield(teardown)
        except asyncio.CancelledError:
            teardown.add_done_callback(_log_abandoned_teardown)
            raise

    async def _teardown(self):
        try:
            for sibling in list(self._siblings.values()):
                try:
                    await sibling.close()
                except Exception:  # one sibling must not keep the others (or this socket) attached
                    logging.getLogger(__name__).warning('sibling connection teardown failed', exc_info=True)
            self._siblings.clear()
            # Deletion may already have evicted a subscribed session; its membership died
            # with it, and one retired ID must not leave the others (or the transport) attached.
            # A sibling's teardown runs under the primary socket's scope: detach as this owner, as dispatch does.
            if self.subscriptions or self.handed_back:
                from gateway.session_authorities import async_owner_scope
                async with async_owner_scope(self.authority):
                    for session_id, subscription in list(self.subscriptions.items()):
                        live = self.authority.sessions.get(session_id)
                        if live is not None and subscription in live.subscribers:
                            if set(live.subscribers) == {subscription}:
                                await self._stop_orphaned_oneshot(SessionRef(self.authority.profile_id, session_id), subscription)
                            await self.authority.detach(self.actor, subscription, orphaned=True)
                    # Kept in the background by this client: losing it orphans them too, unless another viewer holds one.
                    from gateway.session_viewer_close import arm_detached_orphan_close
                    for session_id in self.handed_back:
                        await arm_detached_orphan_close(self.authority, session_id)
        finally:
            self._release()

    async def _stop_orphaned_oneshot(self, ref, subscription):
        """A one-shot run's only client dropped without a Stop (SIGKILL, crash): it never reattaches,
        so stop the running turn as its Ctrl+C would. Interactive sessions keep running detached."""
        try:
            live = self.authority.sessions.get(ref.session_id)
            source = getattr(live, 'source', None)
            if getattr(source, 'platform', None) != Platform.LOCAL:
                return
            persistence = getattr(self.authority, 'persistence', None)
            if persistence is None:
                return
            try:
                policy = await asyncio.to_thread(lambda: persistence.bindings.receipt(ref.session_id).policy)
            except AuthorityRefusal as exc:
                if exc.reason == 'storage_unavailable':
                    return
                raise
            if policy.get('source') != 'oneshot':
                return
            # Recheck after awaiting the receipt read: a new viewer may have attached meanwhile.
            live = self.authority.sessions.get(ref.session_id)
            if live is None or set(live.subscribers) != {subscription}:
                return
            handle = self.authority._handle(ref)
            if handle.execution_state == 'running':
                await self.interrupt(ref, {'execution_generation': handle.execution_generation})
                logger.info('client_gone session=%s source=oneshot action=interrupt', ref.session_id)
        except Exception:  # a failed stop must not keep this socket's sessions attached
            logger.warning('client_gone stop failed session=%s', ref.session_id, exc_info=True)

    def _release(self):
        from gateway.session_local_migration import unbind_native_transport
        unbind_native_transport(self.authority, self.actor)
        self.subscriptions.clear()
        getattr(self, 'staged_images', {}).clear()
        getattr(self, '_admitted_staged', {}).clear()
        self.authority.events.pop(self.actor.transport_id, None)
