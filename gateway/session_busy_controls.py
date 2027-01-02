"""Session-scoped busy preferences and controls of the existing execution only."""
import asyncio
import logging
import time
import uuid
from contextlib import nullcontext
from functools import partial
from pathlib import Path

from gateway.session_operator import is_viewer_input
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)

_COMPACTION_POLL_S = 0.25


def dismiss_job_suggestions(authority, ref, cause=None) -> int:
    """New input from the person while this session's running turn shows a job suggestion card (a local
    viewer's turn-end card, which cannot outlive its turn): withdraw it so the turn ends now and the input
    runs next. Nothing is saved, nothing typed is lost; required approvals, and a messaging chat's card
    kept across turns (never a viewer prompt), stay open. A managed worker's card waits in the worker's
    own gate, so the withdrawal is sent there. *cause* is what a local card's waiter hears."""
    from agent.managed_worker import DISMISS_SUGGESTION
    from approval.schedule_card import DISMISSED_BY_INPUT, dismiss_optional_cards
    controls = getattr(authority.sessions.get(ref.session_id), 'controls', None)
    remote = getattr(controls, 'remote_responders', {})
    shown: dict = {}
    sent = 0
    for prompt_id, entry in list(getattr(controls, 'pending', {}).items()):
        if not (isinstance(entry, tuple) and entry and entry[0]):
            continue
        if entry[1].get('kind') == 'clarify':  # a question holds its (unhashable) entry, not an approval route
            continue
        if (respond := remote.get(prompt_id)) is None:
            shown.setdefault(entry[0], set()).add(prompt_id)
        elif entry[1].get('optional'):
            try:
                respond('approval', prompt_id, DISMISS_SUGGESTION)
                sent += 1
            except AuthorityRefusal as exc:  # the worker is going or handed off: the input is committed either way
                logger.info('job suggestion %s was not withdrawn from its worker: %s', prompt_id, exc.reason)
    return sent + sum(dismiss_optional_cards(route, ids, cause or DISMISSED_BY_INPUT) for route, ids in shown.items())


def dismiss_if_input_waits(authority, ref) -> int:
    """A job suggestion just opened: withdraw it when the person's message is already queued behind this
    turn. That message's own commit found no card to dismiss. Called once the card is registered, so input
    committed after this read finds it there. The queue is only read. Reads storage: never on the loop or
    under the stream lock."""
    if any(row['status'] == 'queued' and is_viewer_input(row) for row in authority._pending_rows(ref)):
        from approval.schedule_card import INPUT_CAME_FIRST
        return dismiss_job_suggestions(authority, ref, INPUT_CAME_FIRST)
    return 0


async def accept_person_input(authority, actor, request, row, *, stops, kept, resumed=True):
    """Only a new commit can lift a Stop or interrupt. Never cancel a successor after upload. The
    view follows the commit's own decision: ``kept`` when the store kept its hold (an ``unknown`` turn
    or worker fences the FIFO, ``resumes_hold``). ``stops`` is the view's Stop count when the write
    was enqueued: a Stop since then is newer than this input, so its hold stands (its own write
    stores it after this commit). A viewer's own input also dismisses a waiting job suggestion, by the
    rule ``dismiss_if_input_waits`` reads: a hosted room's task shares this path but waits its turn.
    Only ``resumed`` input (``resumes_hold``) touches the hold."""
    ref = request.ref
    if is_viewer_input(row):
        dismiss_job_suggestions(authority, ref)
    if resumed:
        await resume_and_interrupt(authority, actor, ref, request.interrupt_admission_id, stops=stops, kept=kept)


async def resume_and_interrupt(authority, actor, ref, interrupt_admission_id, *, stops, kept):
    """A write that resumed the queue committed: lift the view's hold by the rules of
    ``accept_person_input``, then interrupt *interrupt_admission_id* only while it still runs."""
    from gateway.session_queue_hold import lift
    live = authority.sessions[ref.session_id]
    # A kept hold stays in the view too: an unread view still reads it before the head's preflight.
    # Otherwise even an empty view counts the lift, so a read in flight is discarded.
    if not kept and live.hold_stops == stops:
        lift(live)
    if not _still_runs(authority, ref, live, interrupt_admission_id):
        return
    from gateway.run_compression_hold import compression_active_for_decision
    if await compression_active_for_decision(authority.runner, live.route) is False:
        await _interrupt_running(authority, actor, ref, live, interrupt_admission_id)
        return
    # Cutting the turn now would throw its summary away and the next turn would write it again.
    from gateway.session_runtime_workers import track_mutation
    track_mutation(authority, _interrupt_after_compaction(authority, actor, ref, live, interrupt_admission_id))


def _still_runs(authority, ref, live, admission_id):
    return bool(admission_id and not authority.runner._draining and authority.sessions.get(ref.session_id) is live
                and live.event_stream.execution.get('admission_id') == admission_id)


async def _interrupt_after_compaction(authority, actor, ref, live, admission_id):
    """Interrupt *admission_id* once its summary is saved. Stop does not come here: it ends both at once."""
    from gateway.run_compression_hold import compression_active_for_decision
    while _still_runs(authority, ref, live, admission_id):
        if await compression_active_for_decision(authority.runner, live.route) is False:
            await _interrupt_running(authority, actor, ref, live, admission_id)
            return
        await asyncio.sleep(_COMPACTION_POLL_S)


async def _interrupt_running(authority, actor, ref, live, admission_id):
    from gateway.session_managed_worker import interrupt_managed
    if not _still_runs(authority, ref, live, admission_id):
        return
    generation = live.event_stream.execution['execution_generation']
    try:
        if not interrupt_managed(authority, actor, ref, generation):
            await authority.interrupt(actor, ref, generation)
    except AuthorityRefusal as exc:
        if exc.reason != 'stale_generation':
            raise


def handlers(connection):
    return {
        'config.get': partial(busy_config, connection),
        'config.set': partial(busy_config, connection, write=True),
        'session.steer': partial(correct, connection, verb='steer'),
        'session.redirect': partial(correct, connection, verb='redirect'),
    }


def authorize(connection, ref, params, capability):
    connection.authority.authorize(connection.actor, ref, capability)
    # The contract's ``profile`` is nullable; null means this owner, as an omitted key does.
    if params.get('profile') is not None:
        from hermes_cli.profiles import profile_matches_home
        profile = params['profile']
        if not isinstance(profile, str):
            raise AuthorityRefusal('invalid_params')
        if profile and not profile_matches_home(profile, Path(connection.authority.profile_id)):
            raise AuthorityRefusal('profile_mismatch')


async def busy_config(connection, ref, params, *, write=False):
    if write and params.get('key') == 'model':
        # The legacy picker verb. On the owner a model pick is ``session.mutate`` operation=model
        # (revision-fenced, retry-idempotent, selection-guarded); a config write would bypass all
        # three. Refused before authorization or any read: nothing is written or deferred.
        raise AuthorityRefusal('use_session_mutation_model')
    allowed = {'session_id', 'profile', 'key'} | ({'value'} if write else set())
    if params.get('key') == 'verbose' and not set(params) - allowed and ref.session_id:
        return verbose_config(connection, ref, params, write)
    if params.get('key') == 'show_reasoning' and not set(params) - allowed and ref.session_id:
        return show_reasoning_config(connection, ref, params, write)
    if params.get('key') == 'service_tier' and write and not set(params) - allowed and ref.session_id:
        return service_tier_config(connection, ref, params)
    if params.get('key') == 'yolo' and not set(params) - allowed and ref.session_id:
        return await yolo_config(connection, ref, params, write)
    if (set(params) - allowed or not ref.session_id or params.get('key') != 'busy'
            or (write and params.get('value') not in ('interrupt', 'steer', 'queue'))):
        raise AuthorityRefusal('invalid_params')
    authorize(connection, ref, params, 'session:control' if write else 'session:read')
    authority = connection.authority
    live = authority.sessions[ref.session_id]
    if write:
        # UI negotiation is not a settings write and must not rebuild frozen
        # launch policy, toolsets, history, or the retained AIAgent.
        live.busy_input_mode = params['value']
    value = getattr(live, 'busy_input_mode', None)
    if value is None:
        from gateway.session_policy import policy_for_source
        policy = policy_for_source(authority.runner, live.source)
        # Main's TUI defaulted to ``queue`` (``ui-tui/src/app/useConfigSync.ts`` TUI_BUSY_DEFAULT): in a
        # full-screen composer the next prompt is authored while the agent streams, and an unintended
        # interrupt loses work. Only an explicit ``display.busy_input_mode`` overrides it; every other
        # surface keeps the framework default ``interrupt``.
        fallback = 'queue' if policy is not None and getattr(policy, 'source', None) == 'tui' else 'interrupt'
        display = (policy.config().get('display') or {}) if policy else {}
        value = (display.get('busy_input_mode') or fallback if policy else
                 authority.runner._effective_busy_input_mode(live.source))
        if value not in ('interrupt', 'steer', 'queue'):
            value = fallback
    return {'key': 'busy', 'value': value, 'scope': 'session'}


_VERBOSE_CYCLE = ('off', 'new', 'all', 'verbose')


def verbose_config(connection, ref, params, write):
    """Session-scoped /verbose: the tool-progress mode the next tool events of
    this session render with (read by TurnRunner), like busy never a settings write."""
    value = params.get('value')
    if write and value not in (*_VERBOSE_CYCLE, 'cycle'):
        raise AuthorityRefusal('invalid_params')
    authorize(connection, ref, params, 'session:control' if write else 'session:read')
    live = connection.authority.sessions[ref.session_id]
    current = getattr(live, 'tool_progress_mode', None) or 'all'
    if write:
        live.tool_progress_mode = current = (
            _VERBOSE_CYCLE[(_VERBOSE_CYCLE.index(current) + 1) % 4] if value == 'cycle' else value)
    return {'key': 'verbose', 'value': current, 'scope': 'session'}


def show_reasoning_config(connection, ref, params, write):
    """Session-scoped reasoning display (the classic CLI's ``/reasoning show|hide`` and verbose
    reasoning): whether a local-viewer turn of this session streams ``reasoning.delta``. Unset, it
    reports the launch default the turn uses. Never a settings write."""
    value = params.get('value')
    word = str(value).strip().lower()
    if write and word not in _YOLO_WORDS:
        raise AuthorityRefusal('invalid_params')
    authorize(connection, ref, params, 'session:control' if write else 'session:read')
    live = connection.authority.sessions[ref.session_id]
    if write:
        live.show_reasoning = _YOLO_WORDS[word]
    shown = getattr(live, 'show_reasoning', None)
    if shown is None:
        from gateway.local_viewer_events import launch_shows_reasoning
        from gateway.session_policy import policy_for_source
        shown = launch_shows_reasoning(policy_for_source(connection.authority.runner, live.source),
                                       connection.authority)
    return {'key': 'show_reasoning', 'value': '1' if shown is True else '0', 'scope': 'session'}


def service_tier_config(connection, ref, params):
    """Session-scoped ``/fast`` (the classic CLI's tier pick, ``normal`` clears to normal): the
    session's service-tier override the next turn's agent reads (``current_service_tier``), never a
    settings write. ``--global`` persistence stays the client's own config.yaml write."""
    from agent.fast_mode import parse_exact_service_tier
    try:
        tier = parse_exact_service_tier(params.get('value')) if isinstance(params.get('value'), str) else None
    except ValueError:
        tier = None
    if tier is None:
        raise AuthorityRefusal('invalid_params')
    authorize(connection, ref, params, 'session:control')
    live = connection.authority.sessions[ref.session_id]
    connection.authority.runner._set_session_service_tier_override(live.route, tier or None)
    from gateway.session_local import publish_local_session_info, service_tier_fast
    publish_local_session_info(
        connection.authority,
        ref,
        {'service_tier': tier or '', 'fast': service_tier_fast(connection.authority, ref, tier or '')},
    )
    return {'key': 'service_tier', 'value': tier or 'normal', 'scope': 'session'}


_YOLO_WORDS = {'1': True, 'on': True, 'true': True, '0': False, 'off': False, 'false': False}


async def yolo_config(connection, ref, params, write):
    """Session-scoped /yolo (TUI slash + Shift+Tab, Desktop toggle): this session's approval bypass,
    never HERMES_YOLO_MODE or approvals.mode. A ``--yolo`` launch is seeded first, so revoking it
    here is not re-enabled by the next turn's launch seeding. The write goes through the shared
    ``approval.yolo.toggle_session_yolo`` contract on the route's persisted copy
    (``SessionEntry.yolo``, restored by ``restore_gateway_yolo``), like the messaging
    ``/yolo``: persisted before the live flip, so an OFF here is not revived by the next turn."""
    value = params.get('value')
    if write and value is not None and str(value).strip().lower() not in _YOLO_WORDS:
        raise AuthorityRefusal('invalid_params')
    authorize(connection, ref, params, 'session:control' if write else 'session:read')
    from gateway.session_approval_mode import publish_session_yolo
    from gateway.session_policy import policy_for_source
    from approval.yolo import gateway_yolo_enabled, restore_gateway_yolo, toggle_session_yolo
    live = connection.authority.sessions[ref.session_id]
    runner = connection.authority.runner
    policy = policy_for_source(runner, live.source)
    store = getattr(runner, 'session_store', None)
    entry = await runner.async_session_store.lookup_by_session_key(live.route) if store is not None else None
    stored, launch = getattr(entry, 'yolo', None), bool(policy is not None and policy.yolo)
    enabled = gateway_yolo_enabled(live.route, stored, launch=launch)
    if write:
        restore_gateway_yolo(live.route, stored, launch=launch)
        enabled = not enabled if value is None else _YOLO_WORDS[str(value).strip().lower()]
        persist = (lambda on: store.set_session_yolo(live.route, on)) if store is not None else None
        # Off the loop: the persist is a routing-store write (thread-safe), as in the messaging /yolo.
        await asyncio.to_thread(toggle_session_yolo, live.route, enabled, persist=persist)
        await asyncio.to_thread(publish_session_yolo, runner, live.route)
    return {'key': 'yolo', 'value': '1' if enabled else '0', 'scope': 'session'}


def adopts_owner_agent(authority, ref):
    """The claimed turn runs an in-process owner agent, which adopt_agent hands latched steers to;
    a cron job or a managed worker has no steer seam, so a latch there would be acknowledged and lost."""
    from gateway.session_managed_worker import managed_policy
    from gateway.session_policy import policy_for_source
    try:
        policy = policy_for_source(authority.runner, authority.sessions[ref.session_id].source)
        return not (policy is not None and policy.source == 'cron') and managed_policy(authority, ref) is None
    except AuthorityRefusal:
        return False


def person_input_joined(authority, ref, *, client=None):
    """An accepted ``session.steer``/``session.redirect``/``prompt.steer_queued`` joined the running
    turn: its event no longer answers only a Hermes producer, so ``turn_origin()`` reads ``None``
    for the rest of it. When *client* is supplied, ``turn_client()`` reflects it as well."""
    from gateway.session_detached import running_key
    live = authority.sessions.get(ref.session_id)
    if live is None:
        return
    runner = authority.runner
    peek = getattr(runner, '_peek_session_state', None)
    state = peek(running_key(runner, live.route, ref.session_id)) if peek else None
    running = state.turn.running_event() if state is not None else None
    if running is not None:
        running.clear_turn_origin()
        if client is not None:
            setter = getattr(running, 'set_turn_client', None)
            if callable(setter):
                setter(client)


def deliver_latched_steers(authority, session_id, agent, steers):
    """Deliver latched ``(text, voice, client)`` steers to *agent* under ``live.event_stream.lock``."""
    from gateway.session_contract import SessionRef
    ref = SessionRef(authority.profile_id, session_id)
    for text, voice, client in steers:
        agent.steer(text, **({'voice': voice} if voice else {}))
        person_input_joined(authority, ref, client=client)


def notify_person_joined(authority, ref, connection):
    """Call :func:`person_input_joined`, forwarding *connection*'s client label only when present."""
    client = getattr(connection, 'client', None)
    if client is not None:
        person_input_joined(authority, ref, client=client)
    else:
        person_input_joined(authority, ref)


def steer_media_text(text, paths, mimes):
    """*text* with an agent-readable note per media file a ``/steer`` carries. A mid-turn steer is
    delivered as a text user row (``prompt_builder.steer_user_row``), so media rides the same path
    fallback a text-mode inbound turn gets: images point at ``vision_analyze``, audio files and videos
    reuse the inbound path notes (``GatewayInboundMixin._prepend_inbound_media_file_notes``)."""
    from gateway.run_inbound import GatewayInboundMixin
    images = [path for path, mime in zip(paths, mimes) if mime.startswith('image/')]
    audio = [path for path, mime in zip(paths, mimes) if mime.startswith('audio/')]
    video = [path for path, mime in zip(paths, mimes) if mime.startswith('video/')]
    notes = GatewayInboundMixin._prepend_inbound_media_file_notes('', audio, video).strip()
    image_notes = '\n\n'.join(
        f"[The user attached an image with this message. It is saved at: {path}. Its content is not "
        f"inlined here: look at it yourself with vision_analyze using image_url: {path} instead of asking "
        f"the user to describe it.]" for path in images)
    return '\n\n'.join(part for part in (image_notes, notes, text.strip()) if part)


async def steer_attachments(authority, attachments):
    """Explicit ``session.steer`` ``attachments`` ([{path, mime}] staged in the image cache, the
    ``prompt.submit`` shape) -> ``(paths, mimes)`` of immutable retained copies, under the same
    validation and capture ``prompt.submit`` admission uses. Never reads composer-staged images.

    No admission row ever holds these copies, and their agent reads them after this returns (a
    background reviewer, a side agent, a steered turn), so they are held against every release for
    main's media age before the capture lease ends; the sweep's orphan pass collects them after."""
    from gateway.run import _profile_runtime_scope
    from gateway.session_ingress_media import admit_attachments, capture_lease, hold_unadmitted_media
    # The upload was staged in the chat's own profile, which need not be the one this gateway started in.
    scope = _profile_runtime_scope(Path(authority.profile_id)) if authority is not None else nullcontext()
    with scope, capture_lease(authority):
        committed = (await asyncio.to_thread(admit_attachments, attachments))['attachments_v1']
        hold_unadmitted_media(reference['path'] for reference in committed['media'])
    return [reference['path'] for reference in committed['media']], list(committed['media_types'])


async def correct(connection, ref, params, *, verb):
    interrupted_at = time.time()
    attachments = params.get('attachments')
    if (set(params) - {'session_id', 'profile', 'text', 'execution_generation', 'voice_aside', 'attachments'}
            or not isinstance(params.get('text'), str)
            or (not params['text'].strip() and not attachments)
            or (attachments is not None and verb != 'steer')
            or type(params.get('execution_generation')) is not int):
        raise AuthorityRefusal('invalid_params')
    from agent.voice_turn_route import parse_voice_aside
    try:
        voice = parse_voice_aside(params.get('voice_aside'))  # said aloud, per the client that heard it
    except ValueError:
        raise AuthorityRefusal('invalid_params') from None
    spoken = {'voice': voice} if voice else {}
    authorize(connection, ref, params, 'session:control')
    # TUI-26: text typed during a running turn in Ink's interrupt/steer busy modes arrives here, not
    # at prompt.submit. A bare stop phrase in a LOCAL voice chat ends the chat and reaches no agent,
    # whatever generation is running.
    voice_stop = getattr(connection, '_typed_voice_stop', None)
    if voice_stop is not None and await voice_stop(ref, params):
        return {'voice_stopped': True}
    authority = connection.authority
    generation = params['execution_generation']
    from gateway.session_control_actions import has_running_goal, pause_interrupted_goal
    yield_goal = verb == 'steer' and not voice and await asyncio.to_thread(has_running_goal, authority, ref)
    delivered_text = params['text']
    if attachments is not None:
        # Captured before delivery: the agent reads bytes no later staging-file change can alter.
        delivered_text = steer_media_text(params['text'], *await steer_attachments(authority, attachments))
    def apply():
        # A viewer's optional card waits after the last steer drain. No agent took
        # this text: let the client submit it as the next prompt, exactly once.
        if dismiss_job_suggestions(authority, ref):
            return {'status': 'rejected', 'text': params['text'], 'execution_generation': generation,
                    'authority_epoch': authority.epoch, 'delivered': False}
        # Managed workers have a separate control channel, not a cached owner
        # agent. Refuse explicitly instead of acknowledging undeliverable text.
        if ref.session_id in getattr(authority, '_managed_workers', {}):
            raise AuthorityRefusal('unsupported_control')
        # Accepted for this exact claim before its turn built an agent: steer_agent latches it for
        # the agent this generation adopts, never a later one.
        client = getattr(connection, 'client', None) if verb == 'steer' else None
        agent, latched = authority.steer_agent(
            ref, generation, delivered_text if verb == 'steer' else None, voice,
            **({'client': client} if client is not None else {}),
        )
        if latched:
            notify_person_joined(authority, ref, connection)
            return {'status': 'queued', 'text': params['text'], 'execution_generation': generation,
                    'authority_epoch': authority.epoch}
        # A claim can outlive the agent that carried it (a reaped turn the client still believes is
        # running), and a redirect in the build window has no agent to queue behind. Nothing live can
        # take the text, so answer 'rejected' — the wire contract's "not corrected, queue it as the
        # next prompt" (desktop SessionRedirectResponse, tui_gateway's idle-steer reply). Raising here
        # made clients discard the message (#141644). ``delivered: False`` is the confirmation a
        # client may re-admit on: the live-agent 'rejected' below can follow delivery.
        if agent is None:
            return {'status': 'rejected', 'text': params['text'], 'execution_generation': generation,
                    'authority_epoch': authority.epoch, 'delivered': False}
        method = getattr(agent, verb, None)
        if not callable(method):
            raise AuthorityRefusal('execution_not_ready')
        # During a request, discard the unfinished draft. Between requests redirect refuses;
        # preserve steer delivery in that gap. During tools redirect already steers and yields.
        redirect = getattr(agent, 'redirect', None) if yield_goal else None
        # The row this becomes carries the id, so the client knows its own bubble by it, never by the words.
        from agent.interrupt_control import InterruptControlMixin
        named = {'submission': uuid.uuid4().hex} if isinstance(agent, InterruptControlMixin) else {}
        accepted = (callable(redirect) and redirect(delivered_text, **named)) or method(
            delivered_text, **spoken, **named)
        if accepted:
            notify_person_joined(authority, ref, connection)
        return {'status': ({'steer': 'queued', 'redirect': 'redirected'}[verb] if accepted else 'rejected'),
                'text': params['text'], 'execution_generation': generation,
                'authority_epoch': authority.epoch,
                **({'submission_id': named['submission']} if accepted and named else {})}

    result = await authority.with_running_generation_async(ref.session_id, generation, apply)
    if result['status'] in ('queued', 'redirected') and not voice:
        await pause_interrupted_goal(authority, ref, interrupted_at)
    return result
