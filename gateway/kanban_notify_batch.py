"""Batch the Kanban wakes that reach one local (Desktop/TUI/CLI) chat into one turn.

Cards that finish close together used to wake a local chat once per card: N user bubbles and N
agent turns. Local waking subscriptions (``platform == "local"``, delivery mode ``wake`` or
``notify+wake``) are debounced per destination instead:

- ``BatchGate`` (collection, worker thread): the collector PEEKS these subscriptions, never claims
  them, and the gate holds a destination while its newest event is younger than the window
  (bounded by a hard cap so a steady trickle cannot starve it) or while the chat runs a turn
  (bounded by a busy cap; a wake admitted mid-turn would only wait in the FIFO). Nothing is held
  in memory across ticks: an unclaimed cursor IS the pending state, so a restart loses nothing.
- ``deliver_claimed`` (event loop): claimed deliveries for one destination become ONE wake (two
  when warning notifications split diagnostic from result entries); each member keeps its own
  route recheck, passive pings, cursor and failure accounting.

Every other platform and ``notify``-only subscriptions keep their per-card delivery and timing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any, Iterable, Optional

from agent.i18n import t

from gateway.kanban_watchers_common import logger
from gateway.kanban_watchers_notifier import (
    _KanbanNotification,
    _WakePayload,
    _first_line,
    _payload,
    _safe_review_reason,
    run_wakes,
)
from gateway.wake import _RECEIPT_CHARS

DEFAULT_WINDOW_SECONDS = 20
_WAKING_MODES = frozenset({"wake", "notify+wake"})
_ICONS = {
    "completed": "✔", "review_requested": "👀", "changes_requested": "🛑", "blocked": "⏸",
    "block_loop_detected": "🛑", "gave_up": "⛔", "crashed": "✖", "timed_out": "⏱",
}
# Kinds whose one-line result is the reason the card stopped, not a handoff summary.
_REASON_KINDS = frozenset({"blocked", "changes_requested", "block_loop_detected"})
_TITLE_CHARS = 80
_RESULT_CHARS = 120


def batch_window(kanban_cfg: dict) -> int:
    """``kanban.local_notify_batch_seconds`` as whole seconds; ``0`` disables batching."""
    raw = kanban_cfg.get("local_notify_batch_seconds", DEFAULT_WINDOW_SECONDS)
    try:
        return max(0, int(raw))
    except (TypeError, ValueError, OverflowError):  # OverflowError: YAML .inf / -.inf
        logger.warning("kanban notifier: kanban.local_notify_batch_seconds=%r is not a number; using %d",
                       raw, DEFAULT_WINDOW_SECONDS)
        return DEFAULT_WINDOW_SECONDS


@dataclass(frozen=True)
class BatchPolicy:
    """When a destination's pending events wait for more company."""

    window: int
    busy_cap: int = 600

    @property
    def hard_cap(self) -> int:
        return max(120, 6 * self.window)

    def hold(self, created_at: Iterable[int], *, busy: bool, now: float) -> bool:
        ages = [now - stamp for stamp in created_at]
        newest, oldest = min(ages), max(ages)
        if newest < self.window and oldest < self.hard_cap:
            return True
        return busy and oldest < self.busy_cap


def batchable(sub: dict) -> bool:
    return (sub.get("platform") or "").lower() == "local" and (sub.get("delivery_mode") or "") in _WAKING_MODES


def destination_key(sub: dict) -> tuple:
    return ((sub.get("platform") or "").lower(), str(sub.get("chat_id") or ""),
            sub.get("thread_id") or "", sub.get("notifier_profile") or "")


def busy_local_sessions(runner: Any) -> frozenset[str]:
    """Local session ids whose FIFO drain is alive (running or about to run a turn).

    Read on the event loop: the drain task is created and finished there. A drain exits as soon
    as its FIFO is empty or paused, so a live one means a wake admitted now would only queue."""
    registry = getattr(runner, "session_authorities", None)
    authorities = list(registry) if registry is not None else [getattr(runner, "session_authority", None)]
    return frozenset(
        session_id
        for authority in authorities if authority is not None
        for session_id, live in list(authority.sessions.items())
        if live.task is not None and not live.task.done()
    )


@dataclass
class _Pending:
    subs: list = field(default_factory=list)
    created_at: list = field(default_factory=list)


class BatchGate:
    """One tick's batching decision; ``note`` runs per board, ``released`` once after all boards."""

    def __init__(self, policy: BatchPolicy, busy_chats: frozenset[str], now: float) -> None:
        self.policy = policy
        self.busy_chats = busy_chats
        self.now = now
        self._pending: dict[tuple, _Pending] = {}

    def wants(self, sub: dict) -> bool:
        return batchable(sub)

    def note(self, slug: str, sub: dict, events: list, upto: int) -> None:
        """Record one peeked subscription; ``upto`` is the peeked cursor its claim must not pass."""
        pending = self._pending.setdefault(destination_key(sub), _Pending())
        pending.subs.append((slug, sub, upto))
        pending.created_at.extend(ev.created_at for ev in events)

    def released(self) -> list[tuple[str, dict, int]]:
        """``(board, subscription, upto)`` to claim now; held destinations stay untouched. The claim
        stops at the peeked ``upto``: an event landing after the hold decision waits its own window."""
        out = []
        for key, pending in self._pending.items():
            busy = key[1] in self.busy_chats
            if self.policy.hold(pending.created_at, busy=busy, now=self.now):
                logger.debug("kanban notifier: holding %d local subscription(s) for a batch (busy=%s)",
                             len(pending.subs), busy)
                continue
            out.extend(pending.subs)
        return out


# --- Delivery (event loop) ---


def _group_deliveries(deliveries: list[dict], batching: bool) -> list[list[dict]]:
    """Deliveries in tick order, the batchable ones of one destination grouped together."""
    groups: dict[Any, list[dict]] = {}
    for index, d in enumerate(deliveries):
        key = destination_key(d["sub"]) if batching and batchable(d["sub"]) else index
        groups.setdefault(key, []).append(d)
    return list(groups.values())


async def deliver_claimed(runner: Any, deliveries: list[dict], *, batching: bool, platform_cls: Any,
                          sub_fail_counts: dict) -> None:
    for group in _group_deliveries(deliveries, batching):
        members = [_KanbanNotification(runner, d, platform_cls=platform_cls, sub_fail_counts=sub_fail_counts)
                   for d in group]
        if len(members) == 1:
            await members[0].deliver()
        else:
            await _deliver_batch(members)


async def _deliver_batch(members: list[_KanbanNotification]) -> None:
    """One destination's claimed deliveries: per-member pings and settlement, shared wakes."""
    ready = []
    for member in members:
        payloads = await member.prepare()
        if payloads is None:
            continue
        if payloads:
            ready.append((member, payloads))
        else:
            await member.finish(payloads)
    if len(ready) <= 1:
        for member, payloads in ready:
            await member.finish(payloads)
        return
    lead = ready[0][0]
    wakes: list[_BatchWake] = []

    async def compose() -> None:
        async with lead._owner_scope():
            wakes.extend(_combined_wakes(ready))

    # Composed inside run_wakes: every member is already claimed, so a routing change at this
    # scope entry or a failure composing the text must rewind/count them, never strand them.
    if not await run_wakes([member for member, _payloads in ready], compose):
        return
    owed = {member: 0 for member, _payloads in ready}
    for wake in wakes:
        for member in wake.members:
            owed[member] += 1
    for wake in wakes:
        send = partial(lead.wake_text, wake.text, diagnostic=wake.diagnostic, display_text=wake.display_text)
        # The FIFO can admit the diagnostic wake and refuse the result one: rewind only the
        # subscriptions still owed a wake, so a retry never replays an admitted card. A member in
        # both wakes keeps its single cursor until both land, like a lone split subscription.
        if not await run_wakes(list(owed), send):
            return
        for member in wake.members:
            owed[member] -= 1
            if not owed[member]:
                del owed[member]
                await member.settle()


@dataclass(frozen=True)
class _BatchWake:
    text: str
    diagnostic: bool
    display_text: str
    members: tuple[_KanbanNotification, ...]


def _combined_wakes(ready: list[tuple[_KanbanNotification, list[_WakePayload]]]) -> list[_BatchWake]:
    """One wake per group (diagnostic entries first when split) with the members it carries."""
    groups: dict[Optional[bool], list] = {}
    for member, payloads in ready:
        for payload in payloads:
            groups.setdefault(payload.diagnostic if member.split_wakes else None, []).append((member, payload))
    wakes = []
    for key in sorted(groups, key=lambda k: k is not True):
        entries = groups[key]
        diagnostic = all(payload.diagnostic for _member, payload in entries)
        members = tuple(dict.fromkeys(member for member, _payload in entries))
        if len(entries) == 1:
            synth = entries[0][1].synth
            wakes.append(_BatchWake(synth, diagnostic, synth.partition("\n")[0], members))
            continue
        lines = sorted((_BatchLine.of(member, payload) for member, payload in entries), key=lambda line: line.order)
        wakes.append(_BatchWake(_batch_text(lines), diagnostic, _batch_receipt(lines), members))
    return wakes


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _short_result(ev: Any, task: Any) -> str:
    """One line saying how the card ended: its handoff, the reason it stopped, else its status."""
    if ev.kind in ("completed", "review_requested"):
        summary = _payload(ev, "summary")
        if summary is None and ev.kind == "completed" and task is not None and task.result:
            summary = task.result
        if summary:
            return _clip(_first_line(str(summary), 1000), _RESULT_CHARS)
    if ev.kind in _REASON_KINDS:
        reason = _safe_review_reason(_payload(ev, "reason"), 1000)
        if reason:
            return _clip(t(f"gateway.kanban.wake.batch_{ev.kind}", reason=reason), _RESULT_CHARS)
    return _clip(t(f"gateway.kanban.wake.{ev.kind}"), _RESULT_CHARS)


@dataclass(frozen=True)
class _BatchLine:
    order: tuple
    icon: str
    task_id: str
    text: str

    @classmethod
    def of(cls, member: _KanbanNotification, payload: _WakePayload) -> _BatchLine:
        # The last wake event of the card in this batch says how it stands now.
        ev = [ev for ev in payload.events if ev.kind in payload.kinds][-1]
        task = member.task
        details = [member.board_slug] if member.board_slug else []
        if task is not None and task.assignee:
            details.append(t("gateway.kanban.wake.batch_assignee", assignee=task.assignee))
        detail_text = (t("gateway.kanban.wake.batch_details",
                         details=t("gateway.kanban.wake.batch_detail_joiner").join(details)) if details else "")
        icon = _ICONS[ev.kind]
        text = t("gateway.kanban.wake.batch_line", icon=icon, task_id=member.task_id,
                 title=_clip(task.title if task is not None else member.task_id, _TITLE_CHARS),
                 result=_short_result(ev, task), details=detail_text)
        return cls((ev.created_at, ev.id), icon, member.task_id, text)


def _batch_text(lines: list[_BatchLine]) -> str:
    header = t("gateway.kanban.wake.batch_header", count=len(lines))
    return header + "\n" + "\n".join(line.text for line in lines) + "\n\n" + t("gateway.kanban.wake.guidance")


def _batch_receipt(lines: list[_BatchLine]) -> str:
    """The one-line card; drops trailing tasks behind ``…`` to fit the receipt."""
    joiner = t("gateway.kanban.wake.batch_joiner")
    items = [f"{line.icon} {line.task_id}" for line in lines]
    receipt = ""
    for shown in range(len(items), 0, -1):
        listed = joiner.join(items[:shown] + (["…"] if shown < len(items) else []))
        receipt = t("gateway.kanban.wake.batch_receipt", count=len(lines), items=listed)
        if len(receipt) <= _RECEIPT_CHARS:
            break
    return receipt[:_RECEIPT_CHARS]
