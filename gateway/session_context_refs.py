"""``@`` references of one turn: expanded once, in the session's workspace, on the text the model reads.

The inbound prepare step, the classic CLI's API-only text (``cli_turn_v1.api_text``: voice prefix,
model-switch and skills notes) and managed workers (``--safe-mode`` / ``--ignore-user-config``,
which never pass the inbound step) all expand here. A local session's refusal is the turn's reply:
its adapter delivers through settlement, so a side ``send`` would never reach the viewer.
"""
import asyncio
import dataclasses
import logging
import os
from contextlib import suppress
from contextvars import ContextVar
from functools import partial
from pathlib import Path

from gateway.config import Platform

logger = logging.getLogger(__name__)

# The ``@app:`` proposal (``account_pin.PinProposal``) of the expansion awaited under ``_staged``.
_app_pins: ContextVar = ContextVar("turn_app_pins", default=None)


async def _staged(awaitable):
    """``(result, proposal)``: what *awaitable* returned and the ``@app:`` choices its accepted
    expansion staged. Nothing is committed: the turn may still be refused after this step."""
    token = _app_pins.set(None)
    try:
        return await awaitable, _app_pins.get()
    finally:
        _app_pins.reset(token)


def commit_app_pins(proposal, session_id, profile=None):
    """Apply a turn's staged ``@app:`` choices once it is about to run, to the session it runs in
    (a compression rotation or a follow-up may have moved it since the expansion)."""
    if proposal is None:
        return
    from tools.connectors import account_pin
    rebound = {k: v for k, v in (("session_id", session_id), ("profile", profile)) if v}
    account_pin.commit(dataclasses.replace(proposal, **rebound) if rebound else proposal)


async def proxy_pin_refusal(proposal, session_id):
    """A text-only proxy cannot enforce a local pin, including one from an earlier turn."""
    from tools.connectors import account_pin
    try:
        pinned = proposal is not None or await asyncio.to_thread(account_pin.pins_for, session_id)
    except account_pin.PinStoreError:
        return account_pin.UNREADABLE_MESSAGE
    if pinned:
        return ("This proxy cannot enforce @app: account choices. Nothing was sent. "
                "Open the chat on the machine running the agent to use the selected account.")
    return None


def _failed(text):
    """``(text, refusal)`` for an expansion that raised (the caller logged it): the text as typed,
    unless it names an ``@app:`` account, whose choice must never be silently dropped (the turn
    would run unpinned)."""
    try:
        from agent.context_references import parse_context_references
        names_app = any(ref.kind == "app" for ref in parse_context_references(text, plugins=False))
    except Exception:
        logger.warning("@app: reference check failed; matching the literal prefix", exc_info=True)
        names_app = "@app:" in text
    return text, ("@app: the account choice could not be checked, so this message was not run; "
                  "send it again" if names_app else None)


async def expand_references(text, *, cwd, context_length, plugins=True, own_home=None, session_id=None):
    """``(text, refusal)``: the expanded text, or the refusal when the injection was refused. A failed
    expansion leaves the text as typed (refused when it names an ``@app:`` account). ``own_home``
    refuses other profiles' files. ``@app:`` choices are staged for ``_staged``, never committed here."""
    from agent.i18n import t
    try:
        from agent.context_references import preprocess_context_references_async
        expand = partial(preprocess_context_references_async, cwd=cwd, context_length=context_length, allowed_root=cwd,
                         own_home=own_home, session_id=session_id, commit_app_pins=False)
        result = await (expand(text) if plugins else expand(text, plugins=False))
    except Exception:
        logger.warning("@ context reference expansion failed", exc_info=True)
        return _failed(text)
    if result.blocked:
        return text, "\n".join(result.warnings) or t("gateway.notify.context_injection_refused")
    _app_pins.set(getattr(result, "app_pins", None))
    return (result.message if result.expanded else text), None


def _inbound_cwd(runner, source):
    from gateway.session_policy import policy_for_source
    try:
        from terminal_backends.terminal_scope import terminal_env
    except ImportError:
        terminal_env = os.environ.get
    # A local session's references resolve in ITS workspace: this runs before the turn binds
    # the policy scope, so TERMINAL_CWD is still the daemon's own.
    if (policy := policy_for_source(runner, source)) is not None:
        return policy.cwd
    return terminal_env("TERMINAL_CWD", os.path.expanduser("~"))


async def inbound_references(runner, source, session_key, text):
    """``expand_references`` for an inbound turn: a local session's policy cwd, else the terminal cwd.
    A turn confined to its own profile (the ``session_search`` rule) cannot attach another profile's
    files (#157590). A local session's policy is not bound yet here, so its frozen one is judged."""
    try:
        from gateway.session_policy import policy_for_source
        from hermes_constants import get_hermes_home
        from tools.session_search_tool import _cross_profile_reads_confined
        cwd = _inbound_cwd(runner, source)
        own_home = get_hermes_home() if _cross_profile_reads_confined(policy_for_source(runner, source)) else None
        context_length = await runner._inbound_model_context_length(source, session_key)
    except Exception:
        logger.warning("@ context reference expansion failed", exc_info=True)
        return _failed(text)
    return await expand_references(text, cwd=cwd, context_length=context_length, own_home=own_home)


async def turn_references(runner, event, source, session_key, text):
    """An inbound turn's text with the references of the text the model reads expanded; None when
    refused. The classic CLI's committed ``api_text`` replaces ``text`` at the turn
    (``TurnRunner._prepare_turn_message``), so ITS references are expanded and rebound for this
    execution, and the returned text, the stored user row, is ``text`` with the same attached
    context, as a typed turn stores it: later turns still read the content. A refused local turn
    leaves its refusal on ``event`` for the prepare step to answer with. An accepted turn's ``@app:``
    choices wait on ``event._gateway_app_pins`` until the agent run commits them
    (``TurnRunner``): a turn refused after this step never changes the session's accounts."""
    from gateway.session_cli_turn import cli_turn, rebind_api_text
    event._gateway_app_pins = None
    # Process output, proactive payloads and synthetic goal continuations are context,
    # not instructions to read files or change the user’s connector account.
    if (getattr(event, "internal", False) or not getattr(event, "allow_gateway_control", True)
            or getattr(event, "inherit_channel_pin", False)):
        return text
    api_text = cli_turn(event.message_id).get('api_text')
    target = text if api_text is None else api_text
    if "@" not in target:
        return text
    if source.platform == Platform.LOCAL:
        (expanded, refusal), proposal = await _staged(inbound_references(runner, source, session_key, target))
        if refusal is not None:
            event._gateway_turn_refusal = refusal
            return None
    else:
        expanded, proposal = await _staged(runner._expand_inbound_context_references(source, session_key, target))
        if expanded is None:
            return None
    event._gateway_app_pins = proposal
    if api_text is None:
        return expanded
    rebind_api_text(event.message_id, expanded)
    # The expansion appends its context after the message, so that tail belongs to the stored row too.
    head = api_text.lstrip()
    tail = expanded[len(head):] if expanded.startswith(head) else ""
    return f"{text}{tail}".strip() if tail else text


async def authored_reference_context(runner, event, source, session_key):
    """What the sender's own references attach to the turn: ``""`` when there are none, None when the
    injection was refused. Only ``event.text`` is read for references. Everything the prepare step
    puts around it (the sender label, channel history, media and document notes, transcripts, the
    quoted reply) is other people's or generated text, so a reference inside it stays literal."""
    authored = event.text or ""
    expanded = await turn_references(runner, event, source, session_key, authored)
    if expanded is None:
        return None
    # The expansion appends its warnings and attached context after the (stripped) message.
    head = authored.lstrip()
    return expanded[len(head):] if expanded != authored and expanded.startswith(head) else ""


async def managed_turn_text(authority, row, policy):
    """``(text, refusal)`` for a managed worker's admitted text, expanded against the session's
    workspace. Built-in kinds only for a bypass session, which loads no plugins; the context length
    is the frozen policy's, never the profile file a bypass session must not read. ``None`` text means
    the admitted text as committed. ``@app:`` choices are only staged (``_staged``): the worker
    commits them just before the turn starts (``execute_managed``)."""
    text = (row.get('payload') or {}).get('text')
    if not isinstance(text, str) or "@" not in text:
        return None, None
    try:
        from agent.model_metadata import get_model_context_length_async
        own_home = _managed_own_home(authority, policy)
        model_config = policy.config(authority).get('model') or {}
        pinned = model_config.get('context_length') if isinstance(model_config, dict) else None
        with suppress(TypeError, ValueError):
            pinned = int(pinned) if pinned is not None else None
        context_length = await get_model_context_length_async(
            policy.current_model(authority) or '', base_url=policy.base_url or '', api_key='',
            provider=policy.provider or '', config_context_length=pinned if isinstance(pinned, int) else None)
    except Exception:
        logger.warning("@ context reference expansion failed", exc_info=True)
        return _failed(text)
    return await expand_references(text, cwd=policy.cwd, context_length=context_length,
                                   plugins=not policy.ignore_user_config, own_home=own_home)


def _managed_own_home(authority, policy):
    """The owning profile's home when its managed turn is confined (#157590), else None. Judged with
    the owner's scope bound (its home only: no secrets, no terminal policy): nothing binds it this
    early, and the launch home would read as the default profile."""
    from agent.runtime_scope import bind_state, scope_for_profile
    from tools.session_search_tool import _cross_profile_reads_confined
    owner = Path(str(authority.profile_id))
    with bind_state(scope_for_profile(owner), secrets={}, terminal=False):
        return owner if _cross_profile_reads_confined(policy) else None


def refused_turn_result(row, refusal):
    """A turn that never ran because its references were refused: the refusal is its answer, and a
    finite (``chat -q`` / ``-z``) prompt fails with it, as ``execute_admission`` settles a notice."""
    if row['payload'].get('finite') is True:
        return {'final_response': '', 'messages': [], 'failed': True, 'completed': False, 'error': refusal}
    return {'final_response': refusal, 'messages': []}
