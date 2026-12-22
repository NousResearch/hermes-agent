"""The approval notifier a gateway turn registers, and the transport its background children keep.

A background ``delegate_task`` child outlives the turn that dispatched it, and that turn's ``finally``
unregisters the session's notifier (#133514). ``approval.notify_lease.acquire`` takes
``background_notify`` at dispatch, so the child's later approval still reaches the chat it came from:
a native card on messaging, or a canonical control on the original local session.

``background_notify.tell`` sends one plain line to the same chat: what became of jobs a card allowed
(``tools/cronjob_turn_proposals.py::_tell_user``). A destination the connector refused gets no such line.
"""
import logging
from typing import Any

from approval.notify_lease import current
from gateway.session_authorities import require_serving
from gateway.session_finite import is_finite_turn
from gateway.session_ingress import viewer_turn
from gateway.session_prompt_hooks import control_opened
from gateway.turn_context import TurnContext

logger = logging.getLogger(__name__)


async def _send_line(ctx, text: str) -> None:
    """One display-only line to the chat of *ctx*: no turn, no transcript row."""
    from gateway.bot_peer_notices import automatic_notices_allowed  # health: allow PLC0415 -- loads with the gateway
    from gateway.run import _interim_metadata, _redact_approval_command  # health: allow PLC0415 -- run imports us
    adapter = ctx._status_adapter
    if adapter is None or not automatic_notices_allowed(ctx.source):
        return
    try:
        result = await adapter.send(ctx._status_chat_id, _redact_approval_command(text),
                                    metadata=_interim_metadata(ctx._status_thread_metadata))
        if not result.success:
            logger.warning("Job outcome line was not delivered to the chat: %s", result.error)
    except Exception:  # health: allow BLE001 -- the jobs are settled either way, and the model's note says so
        logger.warning("Job outcome line was not delivered to the chat", exc_info=True)


def _local_transport(owner, live, route):
    authority, session_id, generation = owner

    def notify(data):
        with live.event_stream.lock:
            require_serving(authority)
            lease = current(route)
            if (authority.sessions.get(session_id) is not live or live.route != route
                    or lease is None or lease.callback is not notify):
                raise RuntimeError('No approval channel for this background task')
            live.controls.register(session_id, route, generation, data, dispatch=(lease, authority.epoch),
                                   timeout_s=data.get('timeout_s'))
            control_opened(authority, session_id, live.controls, data['request_id'])

    return notify


def approval_transport(turn):
    from gateway.run_turn_progress import local_viewer_turn
    from gateway.session_context import NON_MESSAGING_SESSION_SURFACES
    from gateway.run_turn_runner import TurnRunner, _ExecApprovalDeclined
    # The closure below must not keep the finished turn alive: capture what it needs, not the turn.
    ctx, runner = turn._ctx, getattr(turn, "_runner", None)
    origin = TurnContext(
        session_key=ctx.session_key, session_id=ctx.session_id, source=ctx.source,
        _loop_for_step=ctx._loop_for_step, _status_chat_id=ctx._status_chat_id,
        _status_thread_metadata=dict(ctx._status_thread_metadata or {}),
        _status_adapter_pinned=ctx._status_adapter_pinned,
        _status_adapter_resolver=ctx._status_adapter_resolver,
        _run_still_current=lambda: True,
    )
    # No ``TurnRunner.__init__``: it binds the turn's canonical owner (authority + generation), which a
    # background prompt must never use. ``_render_approval_sync`` reads only ``_ctx`` and ``_schedule``,
    # and its timeout notice follows this context, so it fires even after a newer turn has started.
    presenter: Any = TurnRunner.__new__(TurnRunner)
    presenter._runner, presenter._ctx = runner, origin

    def notify_turn(data):
        turn._approval_notify_sync(data)

    refused = False

    def background_notify(data):
        nonlocal refused
        if origin._status_adapter is None:
            raise RuntimeError("Approval notification unavailable: no chat can show this prompt")
        try:
            presenter._render_approval_sync(data, background=True)
        except _ExecApprovalDeclined:
            refused = True
            raise

    def tell(text):
        if not refused:
            presenter._schedule(_send_line(origin, text), "Job outcome line scheduling error")
    background_notify.tell = tell  # ty: ignore[unresolved-attribute]  # read by tools/cronjob_turn_proposals.py

    generation, route = getattr(ctx, "run_generation", None), ctx.session_key or ""

    def after_reply(callback) -> bool:
        """Run *callback* once this turn's reply is delivered (the adapter's post-delivery slot, the one
        a usage-limit offer uses), so a card raised for the finished turn lands under its answer."""
        register = getattr(origin._status_adapter, "register_post_delivery_callback", None)
        if not route or not callable(register):
            return False
        register(route, callback, generation=generation)
        return True

    notify: Any = notify_turn
    platform = getattr(getattr(ctx.source, "platform", None), "value", "")
    if platform == 'local' and turn._approval_owner is not None:
        authority, session_id, _ = turn._approval_owner
        live = viewer_turn.get()
        if live is not None and authority.sessions.get(session_id) is live and not is_finite_turn():
            notify.background_notify = _local_transport(turn._approval_owner, live, ctx.session_key)
    elif str(platform or "") not in NON_MESSAGING_SESSION_SURFACES and not local_viewer_turn(turn):
        notify.background_notify = background_notify
        notify.after_reply = after_reply  # ty: ignore[missing-attribute]  # read by tools/cronjob_turn_proposals.py
    return notify
