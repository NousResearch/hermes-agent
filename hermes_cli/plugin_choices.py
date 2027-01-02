"""``PluginContext.ask_choice``: a plugin slash command asks its user to pick one option.

The surface that dispatches the command binds an asker around the handler call (:func:`bind_asker`).
Each asker is that surface's existing clarify prompt, so no surface grows a new kind of card:

* a messaging chat: ``adapter.send_clarify`` (buttons on Telegram, Discord and Slack, the numbered
  list answered by a typed reply elsewhere): ``gateway/plugin_command_choice.py``;
* a local session on the gateway (classic CLI, Ink TUI, Desktop): the ``clarify`` server request to
  its attached viewers (same module);
* the in-process classic CLI and the legacy ``hermes serve`` backend: their own clarify picker.

An asker takes ``(question, labels)`` and returns the label the user picked, or None; values are
mapped back here, so a surface never sees them. With no asker bound (a hook, a cron job, a handler
on an event loop, where blocking would stall the loop that must deliver the answer) the call
returns None and the handler falls back to its own text usage.
"""
from __future__ import annotations

import asyncio
import functools
import hashlib
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator, Optional

from tools.context import asking_for_dispatched_call, is_interrupted

logger = logging.getLogger(__name__)

Asker = Callable[[str, list], Optional[str]]
Choice = str | dict

_ASKER: ContextVar[Optional[Asker]] = ContextVar("plugin_choice_asker", default=None)
# Set while Hermes serves a ``ctx`` call made on the plugin host's event loop, which Hermes cannot see.
hosted_caller_on_loop: ContextVar[bool] = ContextVar("plugin_hosted_caller_on_loop", default=False)


@contextmanager
def bind_asker(asker: Asker) -> Iterator[None]:
    """Make *asker* answer ``ask_choice`` for the calls in this context (and the executor thread a
    sync handler runs on: callers carry the context over)."""
    token = _ASKER.set(asker)
    try:
        yield
    finally:
        _ASKER.reset(token)


def asker_bound() -> bool:
    return _ASKER.get() is not None


def clarify_asker(callback: Callable[[list], dict]) -> Asker:
    """An asker over a clarify-tool callback (``questions -> {answers: {qid: raw}, outcome}``): the
    classic CLI's clarify panel, the legacy backend's ``clarify`` server request."""
    def ask(question: str, labels: list) -> Optional[str]:
        reply = callback([{"qid": "q0", "question": question, "choices": labels, "multi_select": False}])
        answer = ((reply or {}).get("answers") or {}).get("q0")
        return answer if isinstance(answer, str) else None
    return ask


def _options(choices: list[Choice]) -> list[tuple[str, str, str]]:
    """``[(value, plain label, label shown)]``: a string is all three; a dict's description rides on the shown
    label only, so a typed plain label still picks it."""
    options = []
    for choice in choices:
        if isinstance(choice, str):
            options.append((choice, choice, choice))
            continue
        value = str(choice["value"])
        label = str(choice.get("label") or value)
        description = str(choice.get("description") or "").strip()
        options.append((value, label, f"{label} — {description}" if description else label))
    return options


def running_on_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def refuses_event_loop(call: str) -> bool:
    """Whether *call* was made on a running event loop, which must stay free to deliver the answer (logged)."""
    if running_on_loop():
        logger.warning("%s blocks until the user answers, so it cannot run on an event loop; "
                       "call it from sync code or through asyncio.to_thread", call)
        return True
    return False


@contextmanager
def _question_of_running_call() -> Iterator[Optional[Callable]]:
    """While a plugin's question is open it belongs to the running tool call, whatever thread asks: yields the
    approval callback of the thread that runs the call, and the question closes when the call ends."""
    from approval.prompt import callback_accepts
    with asking_for_dispatched_call() as callback:
        if callback is not None and callback_accepts(callback, "settled"):
            # The panel closes with the call. update_wrapper keeps the mark an automated answerer carries.
            callback = functools.update_wrapper(functools.partial(callback, settled=is_interrupted), callback)
        yield callback


def ask_for_plugin_tool_call(question: Callable[[Optional[Callable]], Optional[str]]) -> Optional[str]:
    """Put an ``approvals.tools`` ask rule's *question* about a tool call a plugin makes itself
    (``tool_policy_block(ask_through=)``): the block text, or None when a person allowed the call."""
    if hosted_caller_on_loop.get() or refuses_event_loop("a tool call that an approvals.tools rule asks about"):
        return ("BLOCKED: an approvals.tools ask rule matches this call, and a plugin cannot wait for the answer on an "
                "event loop. The plugin has to make the call through asyncio.to_thread.")
    with _question_of_running_call() as callback:
        refusal = None if is_interrupted() else question(callback)
        return "BLOCKED: the tool call was stopped before this call was approved." if is_interrupted() else refusal


def request_approval(plugin_id: str, action: str, reason: str, rule_key: str = "") -> bool:
    """``PluginContext.request_approval``: a plugin asks mid-call through the gate dangerous commands use, for
    something it learns only then and can go on without (a sandbox about to make a folder writable). *rule_key*
    names what a session or always answer covers, for this plugin only (default: *action* with *reason*). False,
    without asking, when approvals are off or nobody is there to answer, and once the call that asks has ended."""
    # Loading the gate reads the profile's config and allowlist, which importing this module must not do.
    from approval.context import get_current_session_key
    from approval.gate import _run_approval_gate, is_approval_bypass_active, is_approved
    if refuses_event_loop("request_approval"):
        return False
    rule = rule_key or hashlib.sha256(f"{action}\0{reason}".encode("utf-8", "surrogatepass")).hexdigest()[:12]
    # Its own prefix, apart from pre_tool_call rules (``plugin_rule:``); the length keeps a ":" in an id or a rule
    # from reading as another plugin's grant.
    grant = f"plugin_approval:{len(plugin_id)}:{plugin_id}:{rule}"
    if is_approval_bypass_active() and not is_approved(get_current_session_key(), grant):
        return False
    with _question_of_running_call() as callback:
        if is_interrupted():
            return False
        result = _run_approval_gate(
            pattern_key=grant, description=f"plugin {plugin_id} asks while its tool runs",
            # The line every surface always shows, so it names who asks and for what.
            display_target=f"{plugin_id}: {reason} [{action}]", approval_callback=callback, require_human=True,
            fail_closed_when_no_human=True, autoapprove_log_prefix=f"plugin {plugin_id} request_approval",
            no_human_block_message=f"BLOCKED: plugin {plugin_id} asked for approval ({reason}) and nobody is present.")
        return result.get("approved") is True and not is_interrupted()


def ask_choice(question: str, choices: list[Choice]) -> Optional[str]:
    """Ask the user who ran the current slash command to pick one of *choices*; the picked choice's
    value, or None when nothing can ask here, the user cancels or types something else, or the
    clarify timeout passes. A typed value or label (any case) also counts as that choice."""
    asker = _ASKER.get()
    options = _options(choices)
    if asker is None or not options:
        return None
    if running_on_loop():
        logger.warning("ask_choice needs a sync slash-command handler: an async one would block the "
                       "event loop that delivers the answer; returning None")
        return None
    picked = asker(str(question), [shown for _value, _label, shown in options])
    typed = (picked or "").strip().casefold()
    return next((value for value, label, shown in options
                 if typed and typed in (shown.casefold(), label.casefold(), value.casefold())), None)
