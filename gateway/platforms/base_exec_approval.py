"""Shared wording for the exec-approval prompt every messaging surface renders.

The button card (``BasePlatformAdapter._format_exec_approval``) and the plain-text
``/approve`` fallback (``gateway.run._format_exec_approval_fallback``) must tell the user
the same three things: what Hermes wants to run, why it was flagged, and that silence means
the command does NOT run once ``approvals.timeout`` elapses. Keeping the text here means one
edit changes every platform; adapters only wrap these strings in their own markup.

The ``EA_*`` / ``APPROVAL_TIMED_OUT_NOTICE`` module constants are the English source of truth
(catalog keys ``gateway.exec_approval.*``); anything that renders the prompt calls the sibling
accessors (``ea_header_text()`` …) so the active ``display.language`` is honoured at render time.

No imports from ``gateway.platforms.base`` or ``gateway.run`` — both import this module.

A new scheduled job (approval ``kind`` ``schedule``) or an edit of one (``schedule_edit``) asks the
same question about a job instead of a command. The runner binds the kind for the render (``with_approval_kind`` / ``approval_kind_scope``),
so every accessor here and every adapter header that reads its words through ``ea_t`` switches to the
``schedule_*`` sibling keys without a new parameter on each adapter's ``send_exec_approval``.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from contextvars import ContextVar
from typing import Any, Awaitable, Callable, Iterator, Optional, TypeVar

from agent.i18n import t
from approval.heredoc_preview import elide_heredoc_bodies

_T = TypeVar("_T")

# The approval kind of the prompt being rendered; ``command`` (the default) keeps every string unchanged.
_APPROVAL_KIND: ContextVar[str] = ContextVar("hermes_approval_kind", default="command")

_SCHEDULE_KEYS = (
        "gateway.exec_approval.header", "gateway.exec_approval.action_once",
        "gateway.exec_approval.action_session", "gateway.exec_approval.action_always",
        "gateway.exec_approval.deadline", "gateway.exec_approval.timed_out_notice",
        "gateway.exec_approval.timed_out_card_body", "gateway.exec_approval.text_body",
        "gateway.exec_approval.text_choice_once", "gateway.exec_approval.text_choice_session",
        "gateway.exec_approval.text_choice_always", "gateway.exec_approval.truncated_full_above",
        "gateway.exec_approval.truncated_deny_only", "platform.discord.approval.question",
        "platform.discord.approval.requested_command_label", "platform.slack.approval.fallback_text",
        "platform.matrix.approval.typed_hint_once", "platform.matrix.approval.typed_hint_session",
        "platform.matrix.approval.typed_hint_always", "platform.feishu.approval.action_session",
        "platform.feishu.approval.action_always", "platform.telegram.approval.action_once",
        "platform.telegram.approval.action_session", "platform.telegram.approval.action_always")
# An edit of an existing job reads its own ``schedule_edit_*`` words where they differ (header,
# deadline, timeout, the "change it" choice); the rest (Allow, the body layout) is the schedule card's.
_SCHEDULE_EDIT_OWN = frozenset({
    "gateway.exec_approval.header", "gateway.exec_approval.deadline", "gateway.exec_approval.timed_out_notice",
    "gateway.exec_approval.text_choice_once", "platform.discord.approval.question",
    "platform.slack.approval.fallback_text", "platform.matrix.approval.typed_hint_once"})


# A card proposing several jobs speaks of them in the plural where the words count jobs (header,
# deadline, timeout, "create them"); the buttons and body layout are the schedule card's.
_SCHEDULE_BATCH_OWN = frozenset({
    "gateway.exec_approval.header", "gateway.exec_approval.deadline", "gateway.exec_approval.timed_out_notice",
    "gateway.exec_approval.text_choice_once", "platform.discord.approval.question",
    "platform.slack.approval.fallback_text", "platform.matrix.approval.typed_hint_once"})


# A paid job reads its own words where they name what is at stake; the buttons and body layout are the schedule card's.
_SPEND_OWN = _SCHEDULE_EDIT_OWN | {"platform.discord.approval.requested_command_label"}


def _sibling(key: str, prefix: str) -> str:
    stem, _, leaf = key.rpartition(".")
    return f"{stem}.{prefix}_{leaf}"


# kind -> {catalog key: the key that kind renders instead}. A kind missing here renders as a command.
_KIND_KEYS: dict[str, dict[str, str]] = {
    "schedule": {key: _sibling(key, "schedule") for key in _SCHEDULE_KEYS},
    "schedule_edit": {key: _sibling(key, "schedule_edit" if key in _SCHEDULE_EDIT_OWN else "schedule")
                      for key in _SCHEDULE_KEYS},
    # Render-only: a "schedule" card whose prompt lists several jobs (``approval_kind_of``).
    "schedule_batch": {key: _sibling(key, "schedule_batch" if key in _SCHEDULE_BATCH_OWN else "schedule")
                       for key in _SCHEDULE_KEYS},
    "spend": {key: _sibling(key, "spend" if key in _SPEND_OWN else "schedule") for key in _SCHEDULE_KEYS},
    # Render-only: a guarded file write (``approval_kind_of``). Command words, but its body is a diff.
    "file_write": {},
    # Render-only: an MCP server's permission form (``prose``). Command words, but its body is a question.
    "mcp_form": {},
}
_FILE_WRITE_PATTERNS = frozenset({"protected_instruction_file", "ssh_config_write", "shell_rc_write"})
# Kinds whose body is a job description (no command fence, nothing "flagged").
SCHEDULE_KINDS = frozenset({"schedule", "schedule_edit", "schedule_batch"})
# Every kind whose body is its description, a paid job (``spend``) included.
PROSE_KINDS = SCHEDULE_KINDS | {"spend"}


def approval_kind_of(approval_data: dict) -> str:
    """The card kind ``approval_data`` renders as; an absent or unknown ``kind`` is a command, and a
    schedule card listing several jobs is ``schedule_batch`` (its words are plural)."""
    kind = approval_data.get("kind")
    if kind == "schedule" and len(approval_data.get("jobs") or ()) > 1:
        return "schedule_batch"
    if not kind and approval_data.get("pattern_key") in _FILE_WRITE_PATTERNS:
        return "file_write"
    if not kind and approval_data.get("prose"):
        return "mcp_form"
    return kind if kind in _KIND_KEYS else "command"


def approval_kind() -> str:
    """The kind bound for the prompt being rendered (``command`` outside any binding)."""
    return _APPROVAL_KIND.get()


def is_schedule_kind(kind: Optional[str] = None) -> bool:
    """True for a new-job or job-edit card (*kind*, default the bound kind): its body is the job."""
    return (kind or _APPROVAL_KIND.get()) in SCHEDULE_KINDS


def is_prose_kind(kind: Optional[str] = None) -> bool:
    """True for a card (*kind*, default the bound kind) whose body is its description: nothing was "flagged"."""
    return (kind or _APPROVAL_KIND.get()) in PROSE_KINDS


def ea_key(key: str, kind: Optional[str] = None) -> str:
    """The catalog key ``kind`` (default: the bound kind) renders in place of ``key``."""
    return _KIND_KEYS.get(kind or _APPROVAL_KIND.get(), {}).get(key, key)


def ea_t(key: str, kind: Optional[str] = None, **kwargs: Any) -> str:
    """``t(key)`` for the bound approval kind: a schedule card reads its ``schedule_*`` sibling."""
    return t(ea_key(key, kind), **kwargs)


@contextmanager
def approval_kind_scope(kind: str) -> Iterator[None]:
    """Bind ``kind`` for a synchronous render (the plain-text ``/approve`` prompt)."""
    token = _APPROVAL_KIND.set(kind)
    try:
        yield
    finally:
        _APPROVAL_KIND.reset(token)


async def with_approval_kind(kind: str, awaitable: Awaitable[_T]) -> _T:
    """Await ``awaitable`` with ``kind`` bound: the adapter's card is rendered inside it, on the loop."""
    with approval_kind_scope(kind):
        return await awaitable

@dataclass
class ExecApprovalPrompt:
    """One exec-approval prompt, ready for a platform to render natively (see
    ``BasePlatformAdapter.send_exec_approval``). ``actions`` rows are ``(label, choice, style)``
    with ``choice`` in ``once`` / ``session`` / ``always`` / ``deny`` — the vocabulary
    ``approval.gate.resolve_gateway_approval`` accepts — and ``style`` in ``primary`` /
    ``danger`` / ``""``."""
    chat_id: str
    session_key: str
    text: str
    actions: list[tuple[str, str, str]]
    command: str
    description: str
    smart_denied: bool
    metadata: Optional[dict[str, Any]] = None
    request_id: Optional[str] = None  # the ``approval.gate`` request this card answers (and only that one)
    # The card kind it was rendered as: a click handler runs outside the send's binding and rebuilds the
    # resolved card under ``approval_kind_scope(kind)``, kept beside the adapter's other per-card data.
    kind: str = "command"
    # The waiting request, taken before the card is sent: it can end while the send is in flight.
    pending: Any = field(init=False, default=None)

    def __post_init__(self) -> None:
        from approval import gate  # health: allow PLC0415 -- approval.gate reaches this module through gateway

        with gate._lock:
            self.pending = gate._entry_for_request(self.session_key, self.request_id)

    @property
    def preview_source(self) -> str:
        """What a card that cannot hold all of ``command`` cuts instead: copied heredoc text shortened, so the
        commands after it stay in view. Only a command: other kinds are prose, and an example is part of it."""
        return elide_heredoc_bodies(self.command) if self.kind == "command" else self.command

    @property
    def choices(self) -> list[str]:
        return [choice for _, choice, _ in self.actions]

    def watch(self, adapter: Any, chat_id: str, message_id: Optional[str], live: Callable[[], bool]) -> None:
        """After delivery, on the adapter's loop: retire this card once its request ends without a tap."""
        from gateway.run_turn_runner_approval_settle import watch_card  # health: allow PLC0415 -- it imports this module

        watch_card(adapter, self, chat_id, message_id, live)


# request_id -> the pending approval behind a live card (``ExecApprovalPrompt.watch``).
WATCHED_REQUESTS: dict[str, Any] = {}


def _answered_text(entry: Any) -> str:
    """The decision on a request; a job card that kept only some of its jobs names them, as ``/approve 1,3`` does."""
    rows = [job for job in entry.data.get("jobs") or () if isinstance(job, dict)]
    kept = [f'"{job.get("name") or ""}"' for job in rows if entry.include is None or int(job.get("index", 0)) in entry.include]
    label = t(f"platform.telegram.approval.resolved_{entry.result if kept or not rows else 'deny'}")
    if entry.result == "deny" or not kept or len(kept) == len(rows):
        return label
    return f"{label} — " + t("gateway.approve.kept_some_jobs", kept=len(kept), total=len(rows), names=", ".join(kept))


def approval_expired_text(key: str, *, request_id: Optional[str] = None, **kwargs: Any) -> str:
    """``t(key)`` (a platform's "expired: the command was not run"), or the kind-neutral expiry line on a
    schedule card, which ran no command. When ``request_id`` was answered elsewhere: that answer."""
    entry = WATCHED_REQUESTS.get(request_id or "")
    if entry is not None and entry.result is not None and not entry.cancelled:
        return _answered_text(entry)
    return t("gateway.approval_expired") if is_prose_kind() else t(key, **kwargs)


# Bare strings; adapters add their own bold/HTML around them.
EA_HEADER_TEXT = "Hermes wants to run a command that needs your OK"
EA_REASON_LABEL_TEXT = "Why it was flagged"

# Timeout notice posted when nobody answered the prompt (``{window}`` = "5 minutes").
APPROVAL_TIMED_OUT_NOTICE = (
    "⌛ Approval timed out after {window} — the command was NOT run. "
    "Ask me to try again if you still want it, or raise approvals.timeout in config.yaml.")


def ea_header_text() -> str:
    """Localized ``EA_HEADER_TEXT``."""
    return ea_t("gateway.exec_approval.header")


def ea_reason_label_text() -> str:
    """Localized ``EA_REASON_LABEL_TEXT``."""
    return t("gateway.exec_approval.reason_label")


def ea_smart_deny_line_text() -> str:
    """Localized smart-deny sentence (bare; adapters add their own line breaks/markup)."""
    return t("gateway.exec_approval.smart_deny_line")


def ea_default_reason_text() -> str:
    """Localized default "why it was flagged" reason when the approval carries none."""
    return t("gateway.exec_approval.default_reason")


def ea_action_labels() -> dict[str, str]:
    """Localized ``choice -> button label`` for the four approval tiers."""
    return {
        "once": ea_t("gateway.exec_approval.action_once"),
        "session": ea_t("gateway.exec_approval.action_session"),
        "always": ea_t("gateway.exec_approval.action_always"),
        "deny": t("gateway.exec_approval.action_deny"),
    }


def approval_timed_out_notice(window: str) -> str:
    """Localized ``APPROVAL_TIMED_OUT_NOTICE`` for an already-formatted ``window``."""
    return ea_t("gateway.exec_approval.timed_out_notice", window=window)


def approval_timeout_seconds() -> int:
    """The configured ``approvals.timeout`` (default 300s); module attribute so tests can pin it."""
    from approval.context import _get_approval_timeout
    return _get_approval_timeout()


def format_approval_window(seconds: int) -> str:
    """Human wording for a timeout (300 → "5 minutes"); one formatter shared with the CLI notice and
    the tool result's ``user_summary`` — see ``approval.context.format_approval_window``."""
    from approval.context import format_approval_window as _shared
    return _shared(seconds)


def format_approval_deadline_line(timeout_s: int) -> str:
    """The last line of every approval prompt: doing nothing is a safe no."""
    return ea_t("gateway.exec_approval.deadline", window=format_approval_window(timeout_s))


def format_approval_timed_out_notice(timeout_s: int) -> str:
    return approval_timed_out_notice(format_approval_window(timeout_s))


def code_fence(command: str) -> str:
    """A backtick fence longer than any backtick run in ``command``, so the command cannot close it."""
    return "`" * max(3, max((len(run) for run in re.findall(r"`+", command)), default=0) + 1)


def ea_fenced_t(key: str, body: str, **fields: Any) -> str:
    """``ea_t(key, **fields)`` with the catalog's triple-backtick fences widened to ``code_fence(body)``, so a
    model-written body holding its own backtick run cannot close them. Fields fill after the swap."""
    text = ea_t(key, **{name: f"\x00{name}\x00" for name in fields}).replace("```", code_fence(body))
    for name, value in fields.items():
        text = text.replace(f"\x00{name}\x00", str(value))
    return text


def fit_fenced(command: str, fit) -> tuple[str, str]:
    """``(shown, fence)``: the fence is sized from the text actually shown, not the whole ``command``, so
    a long backtick run the cut drops cannot inflate the card past the platform cap. ``fit(fence)``
    returns the longest prefix of ``command`` that fits beside ``fence``. A wider fence only shortens
    that prefix, so the smallest fence its own prefix cannot close is found by bisection."""
    lo, hi = 3, len(code_fence(command))
    while lo < hi:
        mid = (lo + hi) // 2
        if len(code_fence(fit("`" * mid))) <= mid:
            hi = mid
        else:
            lo = mid + 1
    shown = fit("`" * lo)
    return shown, code_fence(shown)


# Shortest preview a hard-capped card keeps beside the cut notice; a longer reason is shortened to leave it.
_EA_MIN_PREVIEW = 120


def exec_approval_cmd_budget(adapter: Any, description: str, smart_denied: bool) -> int:
    """Preview units left once everything else on the card is counted against ``adapter._EA_CARD_CAP``
    (``message_len_fn`` units, after ``_ea_escape``); uncapped adapters use the fixed ``_EA_CMD_BUDGET``."""
    if not adapter._EA_CARD_CAP:
        return adapter._EA_CMD_BUDGET
    fixed = adapter.message_len_fn(
        adapter._EA_HEADER + adapter._EA_CODE_OPEN + adapter._EA_CODE_CLOSE + adapter._EA_REASON_LABEL
        + adapter._ea_escape(description) + "..." + adapter._ea_deadline_line()
        + (adapter._EA_SMART_DENY_LINE if smart_denied else ""))
    return max(0, adapter._EA_CARD_CAP - fixed)


def audience_suffix(adapter: Any, audience: str) -> str:
    """Who may answer, as its own line after the deadline line (``approval_actor.audience_line``)."""
    return adapter._EA_DEADLINE_PREFIX + adapter._ea_escape(audience) if audience else ""


def render_exec_approval(adapter: Any, command: str, description: str, smart_denied: bool,
                         full_command_shown: bool, audience: str = "") -> tuple[str, bool]:
    """``(card text, truncated)`` for ``adapter``'s markup. A preview that cannot hold the whole command
    says so in the card: where the full command was sent just before it (``full_command_shown``), or
    that only Deny is offered because it could not be (#62359). *audience* names who may answer."""
    if is_prose_kind():
        return _render_schedule_approval(adapter, command, smart_denied, full_command_shown, audience)
    text, truncated, _ = _render_card(adapter, command, description, smart_denied, full_command_shown, audience)
    return text, truncated


def _render_card(adapter: Any, command: str, description: str, smart_denied: bool,
                 full_command_shown: bool, audience: str = "") -> tuple[str, bool, str]:
    """Return the fitted reason separately: the command may itself contain the reason."""
    if adapter._EA_REASON_BUDGET:
        description = adapter._ea_fit(str(description or ""), adapter._EA_REASON_BUDGET)
    key = "truncated_full_above" if full_command_shown else "truncated_deny_only"
    cut_notice = "\n\n" + adapter._ea_escape(t(f"gateway.exec_approval.{key}", total=len(command)))
    capped = bool(adapter._EA_CARD_CAP)
    # The audience line rides outside the adapter's own budget hook, so it is taken off a capped budget here.
    who = audience_suffix(adapter, audience)
    who_len = adapter.message_len_fn(who) if capped and who else 0
    if capped:  # the reason gives way first: the deadline line and the cut notice always stay on the card
        room = adapter._exec_approval_cmd_budget("", smart_denied) - who_len - adapter.message_len_fn(cut_notice)
        description = adapter._ea_fit(str(description or ""), max(0, room - _EA_MIN_PREVIEW - len("...")))
    # A ``` inside the shown preview would close a markdown fence early; a longer fence holds it, and its
    # extra backticks come out of the preview budget.
    base = adapter._exec_approval_cmd_budget(description, smart_denied) - who_len
    # Only a command: a file's text, a form or a job is prose, and an example in it is part of what is asked.
    elided = elide_heredoc_bodies(command) if approval_kind() == "command" else command

    def fit(fence: str) -> str:
        budget = base - 2 * (len(fence) - 3)
        preview = adapter._ea_fit(command, budget)
        if preview == command:
            return preview
        # The notice shares the cap the budget was sized for; a tiny fixed budget keeps half its preview.
        left = budget - adapter.message_len_fn(cut_notice)
        return adapter._ea_fit(elided, max(left, 0) if capped else max(left, budget // 2))

    preview, fence = fit_fenced(command, fit)
    truncated = preview != command
    notice = cut_notice if truncated else ""
    code_open, code_close = (part.replace("```", fence, 1) for part in (adapter._EA_CODE_OPEN, adapter._EA_CODE_CLOSE))
    text = (f"{adapter._EA_HEADER}"
            f"{code_open}{adapter._ea_escape(preview)}{code_close}"
            f"{adapter._EA_REASON_LABEL}{adapter._ea_escape(description)}{notice}"
            f"{adapter._ea_deadline_line()}{who}")
    return (text + adapter._EA_SMART_DENY_LINE if smart_denied else text), truncated, description


def with_why(description: str, why: str) -> str:
    """The flagged reason with the optional ``why`` line (which policy asked) as its tail."""
    return f"{description}\n{why}" if why else description


def card_reason_with_why(adapter: Any, command: str, description: str, why: str, smart_denied: bool,
                         audience: str = "") -> str:
    """The card's reason, carrying ``why`` only when the card still shows the whole command and the
    whole line. The explanation is budgeted last: it never costs command preview (a cut preview can
    leave the card Deny-only), the flagged reason or the *audience* line. Adapters that render their
    own card (no shared ``_EA_HEADER`` on the class) get the line as the reason's tail."""
    full = with_why(description, why)
    if not why or getattr(type(adapter), "_EA_HEADER", None) is None:
        return full
    _, truncated, fitted = _render_card(adapter, command, full, smart_denied, True, audience)
    return full if not truncated and fitted == full else description


def _render_schedule_approval(adapter: Any, body: str, smart_denied: bool,
                              full_shown: bool, audience: str = "") -> tuple[str, bool]:
    """A schedule card: the header, then the job description in the same fence a command preview uses (the
    job's name and prompt are model-written: outside a fence, markup could hide or relabel part of the plan),
    and no "why it was flagged" label: nothing was flagged, every new job asks. Cut like a command preview,
    with the same notice, when it does not fit the adapter's budget."""
    key = "truncated_full_above" if full_shown else "truncated_deny_only"
    cut_notice = "\n\n" + adapter._ea_escape(ea_t(f"gateway.exec_approval.{key}", total=len(body)))
    who = audience_suffix(adapter, audience)
    room = adapter._exec_approval_cmd_budget("", smart_denied) - (adapter.message_len_fn(who) if who else 0)

    def fit(fence: str) -> str:
        budget = room - 2 * (len(fence) - 3)
        shown = adapter._ea_fit(body, budget, suffix="")
        if shown == body:
            return shown
        return adapter._ea_fit(body, max(0, budget - adapter.message_len_fn(cut_notice) - len("...")))

    shown, fence = fit_fenced(body, fit)
    truncated = shown != body
    code_open, code_close = (part.replace("```", fence, 1) for part in (adapter._EA_CODE_OPEN, adapter._EA_CODE_CLOSE))
    # A job is prose, not shell: drop a language tag the adapter's command fence carries (Discord's ```bash).
    code_open = re.sub(r"(`{3,})[^\s`]+", r"\1", code_open, count=1)
    # No reason line follows the fence here, so its trailing break would double the deadline's own gap.
    text = (f"{adapter._EA_HEADER}{code_open}{adapter._ea_escape(shown)}{code_close.rstrip(chr(10))}"
            f"{cut_notice if truncated else ''}{adapter._ea_deadline_line()}{who}")
    return (text + adapter._EA_SMART_DENY_LINE if smart_denied else text), truncated


async def card_shows_whole_command(adapter: Any, chat_id: str, session_key: str, request_id: Optional[str],
                                   command: str, metadata: Optional[dict], truncated: bool) -> bool:
    """Lift a request's Deny-only mark once the user can read the whole command: on the card itself, or
    (for a truncated preview) in a full-command send ahead of it. The request was created Deny-only, so a
    tap that lands before this, or during the send, can only deny it; on any failure (or a raise) the
    mark stays."""
    from approval.gate import restrict_gateway_approval_card_to_deny
    if truncated:
        restrict_gateway_approval_card_to_deny(session_key, request_id)  # a re-render starts Deny-only too
        if not await send_full_command(adapter, chat_id, command, metadata):
            return False
    restrict_gateway_approval_card_to_deny(session_key, request_id, restricted=False)
    return True


def send_cannot_prove_whole(adapter: Any, chat_id: str, content: str) -> bool:
    """True when ``adapter.send(chat_id, content)`` can lose the tail and still report success."""
    # ``send`` reports success even when a chunk cap (Discord's, Telegram's) swapped the tail for a notice;
    # count chunks in the chat's own units (Telegram splits by UTF-16) so the count matches ``send``.
    cap = getattr(adapter, "MAX_SPLIT_MESSAGES", 0)
    if cap and len(adapter.truncate_message(adapter.format_message(content), adapter.MAX_MESSAGE_LENGTH,
                                            len_fn=adapter.message_len_fn_for_chat(chat_id))) > cap:
        return True
    # A send that cannot report a lost chunk (the relay: its connector splits, and the wire result has no
    # partial field) proves delivery only when the content fits one message.
    return not getattr(adapter, "reports_partial_delivery", True) and adapter.message_len_fn_for_chat(chat_id)(
        adapter.format_message(content)) > adapter.max_message_length_for_chat(chat_id)


async def send_full_command(adapter: Any, chat_id: str, command: str, metadata: Optional[dict]) -> bool:
    """Send the whole command as a fenced block (the adapter's ``send`` splits it to fit) before a
    card whose preview is truncated. False when it cannot be shown verbatim and whole, or a chunk failed."""
    if "```" in command:  # it would close the fence early and the rest would render as markdown
        if approval_kind() == "command":  # a command is copied and compared by the character: never altered
            return False
        # A job, a file's text or an MCP form is prose, often with a fenced example. Most formatters and
        # the splitter know only the ``` fence, not a longer one, so its own runs are split by an invisible
        # U+200C (WhatsApp strips U+200B).
        command = re.sub(r"`{3,}", lambda run: "\u200c".join(run.group()), command)
    content = f"```\n{command}\n```"
    # More fences than ours once formatted: this platform dropped the split, so the block would close early.
    if adapter.format_message(content).count("```") > 2 or send_cannot_prove_whole(adapter, chat_id, content):
        return False
    # A mid-turn send: unmarked, a stream-is-the-message adapter seals the live response with it.
    result = await adapter.send(chat_id, content, metadata={**(metadata or {}), "_interim_send": True})
    raw = getattr(result, "raw_response", None)
    clipped = isinstance(raw, dict) and bool(raw.get("warnings") or raw.get("partial_overflow"))
    return bool(getattr(result, "success", False)) and not clipped
