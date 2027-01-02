"""The one compaction cut: a pure function of a transcript snapshot, a ``CompactionPolicy`` and a per-row price
that returns a ``CutPlanFact``. ``ContextCompressor._find_tail_cut_by_tokens`` is a thin call into
:func:`plan_compaction_cut`, so production and the planner can never cut differently.

Kept in its own module, re-exported by ``agent.compaction.policy``: a process updated in place may already hold
its pre-update ``policy`` in ``sys.modules`` without these names (or with an older planner signature), so every
caller imports them from here, a module no older release had, which such a process loads fresh from disk. It
imports only leaf modules at load time (``_tail_limits``, ``cut_plan``, ``session_rules.turns``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, Any

from agent.compaction._tail_limits import (
    TAIL_MAX_THRESHOLD_FRACTION,
    lean_trigger_limit,
    min_tail_rows,
    tail_soft_ceiling,
)
from agent.compaction.cut_plan import (
    align_boundary_backward,
    align_boundary_forward,
    find_last_assistant_idx,
    find_last_user_idx,
    is_real_user_turn,
    real_user_indices_desc,
    walk_tail_budget,
)
from session_rules import turns as _turns

if TYPE_CHECKING:
    from agent.compaction.policy import CompactionPolicy

# Wire overhead one empty row costs in the tail walk (``_estimate_msg_budget_tokens({})``).
ROW_OVERHEAD_TOKENS = 10

Row = dict[str, Any]
Pricer = Callable[[int], int]
IsSummary = Callable[[Any], bool]


def _require_int(owner: object, name: str, value: object, lo: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{type(owner).__name__}.{name} must be int, got {type(value).__name__}")
    if value < lo:
        raise ValueError(f"{type(owner).__name__}.{name} must be >= {lo}, got {value}")


@dataclass(frozen=True, slots=True)
class CutPlanFact:
    """Where one transcript snapshot is cut: head ``[0, head_end)``, summarized middle
    ``[head_end, tail_start)``, verbatim tail ``[tail_start, n_messages)``. Pure data, no row references."""

    n_messages: int
    head_end: int
    tail_start: int
    min_tail: int = 0  # rows the tail keeps whatever their price
    soft_ceiling: int = 0  # token ceiling for optional tail rows
    split_active_turn: bool = False  # an oversized active turn was cut mid-turn instead of anchoring its request

    def __post_init__(self) -> None:
        for name in ("n_messages", "head_end", "tail_start", "min_tail", "soft_ceiling"):
            _require_int(self, name, getattr(self, name), 0)
        if not isinstance(self.split_active_turn, bool):
            raise TypeError("CutPlanFact.split_active_turn must be bool")
        if not self.head_end <= self.tail_start <= self.n_messages:
            raise ValueError(
                f"CutPlanFact needs 0 <= head_end <= tail_start <= n_messages, got "
                f"{self.head_end}, {self.tail_start}, {self.n_messages}"
            )

    @property
    def middle_range(self) -> range:
        return range(self.head_end, self.tail_start)

    @property
    def middle_count(self) -> int:
        return self.tail_start - self.head_end

    @property
    def is_empty(self) -> bool:
        return self.tail_start == self.head_end


def plan_head_end(messages: Sequence[Row], protect_first_n: int) -> int:
    """First compressible index: the system prompt plus *protect_first_n* rows, pushed past orphan tool results;
    ``len(messages)`` when the protected head covers the whole transcript."""
    n = len(messages)
    head = (1 if messages and messages[0].get("role") == "system" else 0) + max(0, protect_first_n)
    return n if head >= n else align_boundary_forward(messages, head)


def _newest_summary(messages: Sequence[Row], head_end: int, is_summary: IsSummary) -> int:
    return next((i for i in range(len(messages) - 1, head_end - 1, -1) if is_summary(messages[i])), -1)


def _walk_price(messages: Sequence[Row], head_end: int, price: Pricer, is_summary: IsSummary) -> Pricer:
    """The tail walk's price, in which rows at or before the newest handoff cost nothing.

    The handoff scan folds every row up to the newest in-transcript handoff into the summary window (the tail starts
    past it), so none of them can stay in the protected tail. Charging them let the handoff row alone break the soft
    ceiling: the walk stopped on it, the window held only that handoff, and compress() returned the
    ``empty_post_handoff_window`` no-op at every trigger while the session grew past its window."""
    newest = _newest_summary(messages, head_end, is_summary)
    return price if newest < 0 else (lambda i: 0 if i <= newest else price(i))


def _turn_pair_end(messages: Sequence[Row], user_idx: int) -> int:
    """Index after the turn pair (user -> assistant -> tools) at *user_idx*; ``user_idx + 1`` when no reply yet."""
    idx = user_idx + 1
    if idx >= len(messages) or messages[idx].get("role") != "assistant":
        return idx
    return align_boundary_forward(messages, idx + 1)


def _user_anchored_cut(messages: Sequence[Row], cut: int, head_end: int) -> int:
    """Keep the latest actionable user turn in the tail (#10896); when the ``head_end + 1`` clamp would strand it
    without its reply, push past the whole turn pair so the completed pair is summarized together (#22523). A user
    row is already a clean boundary, so the cut is not re-aligned backward into the preceding tool group."""
    last_user = find_last_user_idx(messages, head_end)
    if last_user < 0 or last_user >= cut:
        return cut
    adjusted = max(last_user, head_end + 1)
    return max(_turn_pair_end(messages, last_user), head_end + 1) if adjusted > last_user else adjusted


def _users_anchored_cut(messages: Sequence[Row], cut: int, head_end: int, n_users: int) -> int:
    """Keep the last *n_users* actionable user turns in the tail (#70250); only real user turns take a slot
    (#69291), and no backward re-alignment, which would split the preceding tool group (#22566)."""
    users = real_user_indices_desc(messages, head_end)
    if not users:
        return cut
    nth = users[min(n_users, len(users)) - 1]
    return cut if nth >= cut else max(nth, head_end + 1)


def _reply_anchor_cuts(messages: Sequence[Row], cut: int, head_end: int, is_summary: IsSummary) -> list[int]:
    """Aligned ``new_cut`` of each reply-turn anchor before *cut*, earliest anchor first."""
    # Circular at module level: transcript_anchors -> model_metadata -> error_classifier -> policy -> here.
    from agent.compaction.transcript_anchors import _reply_turn_start_candidates

    last_asst = find_last_assistant_idx(messages, head_end, is_summary=is_summary)
    if last_asst < 0:
        return []
    anchors = _reply_turn_start_candidates(
        list(messages), last_asst, is_summary, lower_bound=head_end, is_real_user=is_real_user_turn,
    )
    cuts: list[int] = []
    for anchor in anchors:
        if anchor >= cut:
            break
        cuts.append(max(align_boundary_backward(messages, anchor), head_end + 1))
    return cuts


def _assistant_anchored_cut(
    messages: Sequence[Row], cut: int, head_end: int, price: Pricer, *,
    allow_split_turn: bool, soft_ceiling: int, is_summary: IsSummary,
) -> int:
    """Keep the latest visible assistant reply in the tail (#29824), unless (under *allow_split_turn*) the reply
    turn's tool-call span is over the soft ceiling: the next later visible row of the reply is tried (#131412)."""
    cuts = _reply_anchor_cuts(messages, cut, head_end, is_summary)
    # Every candidate's span is [new_cut, cut), so one prefix-sum pass answers both "holds a tool call?" and
    # "over the ceiling?" for all of them. Summing each span afresh priced a single long tool-heavy reply once
    # per candidate (#181213); starting the pass at head_end + 1 also priced the whole head ahead of a short
    # reply, so it starts at the earliest candidate instead (PR #181397 review). The prefixes are built only
    # when a candidate reaches the check, and rows are priced only when some span holds a tool call, as before.
    base = min(cuts, default=cut)
    tool_prefix: list[int] | None = None
    price_prefix: list[int] | None = None
    for new_cut in cuts:
        if new_cut < cut and allow_split_turn:
            if tool_prefix is None:
                tool_prefix = list(accumulate(
                    (1 if messages[i].get("tool_calls") else 0 for i in range(base, cut)), initial=0,
                ))
            first = new_cut - base
            if tool_prefix[-1] > tool_prefix[first]:
                if price_prefix is None:
                    price_prefix = list(accumulate((price(i) for i in range(base, cut)), initial=0))
                if price_prefix[-1] - price_prefix[first] > soft_ceiling:
                    continue
        return new_cut
    return cut


def is_delegation_result(message: Row) -> bool:
    """An async-delegation completion row (one child, or the gateway's joined batch)."""
    if message.get("role") != "user":
        return False
    # At call time, as before the planner moved here: the provenance module is only needed once a row is a user row.
    from session_rules.user_provenance import is_delegation_text

    content = message.get("content")
    return message.get("display_kind") == "async_delegation_complete" or (isinstance(content, str) and (
        # The gateway joins results that finish separately into one row under its own header.
        is_delegation_text(content) or " background subagent delegations completed for this session" in content[:160]))


def _unread_results_cut(messages: Sequence[Row], head_end: int, cut: int, price: Pricer, budget: int) -> int:
    """Cut pulled back to the oldest async-delegation result that arrived after the model's last turn.

    Such a row was in no request the model answered, so summarizing it hands the parent a paraphrase of a result it
    never read. The over-ceiling guards keep the cut inside a run of large unread results (several parallel children
    finishing together), so the older ones were summarized while only the newest stayed verbatim. The resulting tail
    is bounded by *budget*, so the oldest results of a pile larger than that are still summarized and compaction
    keeps making progress."""
    last_asst = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "assistant"), -1)
    unread = [i for i in range(max(last_asst, head_end) + 1, min(cut, len(messages))) if is_delegation_result(messages[i])]
    if not unread:
        return cut
    keep, tail_tokens = cut, sum(map(price, range(cut, len(messages))))
    # Newest-first: extend back to the next older unread result while the whole resulting tail fits the budget.
    for idx in reversed(unread):
        tail_tokens += sum(map(price, range(idx, keep)))
        if tail_tokens > budget:
            break
        keep = idx
    return keep


def progress_floor(messages: Sequence[Row], head_end: int, cut: int, is_summary: IsSummary) -> int:
    """Lowest cut that leaves the summary window a row the handoff scan keeps.

    The scan drops standalone handoff rows from the window, so when every row before the cut (and up to the newest
    handoff) is a handoff, the planned window is empty and compress() no-ops with ``empty_post_handoff_window``. The
    floor then moves past the group after the newest handoff, unless that would take the newest row or the active
    user request out of the tail; those cases keep the ``head_end + 1`` floor. ``_compress_window``'s assistant/tool
    bridge before the active request obeys the same floor, so the two never disagree."""
    floor = head_end + 1
    newest = _newest_summary(messages, head_end, is_summary)
    if newest < 0 or not all(map(is_summary, messages[head_end:max(cut, newest + 1)])):
        return floor
    raised = align_boundary_forward(messages, newest + 2)
    last_user = find_last_user_idx(messages, newest + 1)
    return floor if raised >= len(messages) or 0 <= last_user < raised else raised


def plan_compaction_cut(
    messages: Sequence[Row],
    policy: CompactionPolicy,
    *,
    price: Pricer,
    head_end: int | None = None,
    protect_first_n: int | None = None,
    lean: bool = True,
    allow_split_turn: bool = True,
    min_tail_user_messages: int = 1,
    row_overhead: int = ROW_OVERHEAD_TOKENS,
    is_summary: IsSummary = _turns._is_context_summary_message,
) -> CutPlanFact:
    """Cut *messages* by *policy*: a pure function of the snapshot, the policy and the per-row *price*.

    *price* is the raw per-row tail price; the budget walk charges nothing for rows at or before the newest
    in-transcript handoff, the anchor, split and unread-result gates charge every row. *head_end* is the first
    compressible index (default: :func:`plan_head_end` over *protect_first_n*, itself defaulting to
    ``policy.protect_first_n``); *lean* applies the lean trigger share to optional tail rows. The tail walk keeps
    ``min_tail_rows`` rows, accepts optional rows up to the soft ceiling, never splits an ``assistant(tool_calls)``
    from its results, keeps the latest user turn (or, under *allow_split_turn*, cuts inside an oversized active
    turn, #80449), the latest visible assistant reply, unread delegation results within the lean share of the
    trigger, the last *min_tail_user_messages* user turns, and always leaves the newest row in the tail.
    """
    # Circular at module level: attempt -> context_compressor -> policy -> here.
    from agent.compaction.attempt import _is_text_only_content

    n = len(messages)
    if head_end is None:
        head_end = plan_head_end(messages, policy.protect_first_n if protect_first_n is None else protect_first_n)
    if head_end >= n:
        return CutPlanFact(n_messages=n, head_end=n, tail_start=n)
    budget = policy.tail_budget
    min_tail = min_tail_rows(n, head_end, policy.protect_last_n)
    soft = tail_soft_ceiling(budget, policy.context_length)
    optional = lean_trigger_limit(soft, policy.threshold) if lean else soft
    walk_price = _walk_price(messages, head_end, price, is_summary)
    # The continuity floor wins when even the wire overhead of empty rows exceeds the ceiling.
    walk_floor = 0 if soft >= min_tail * row_overhead else min_tail
    cut, accumulated = walk_tail_budget(messages, head_end, optional, walk_floor, cut_at_break=False, price=walk_price)
    if cut <= head_end and 0 < accumulated <= soft:
        # The whole transcript fits the soft ceiling: re-cut by the raw budget so a worthwhile middle exists (#40803).
        cut, _ = walk_tail_budget(messages, head_end, budget, min_tail, cut_at_break=True, price=walk_price)
    # The newest row never leaves the tail: when it alone exceeds the ceiling the walk accepts nothing, and aligning
    # from ``n - 1`` keeps its group whole (atomic groups may exceed the ceiling).
    cut = min(cut, n - max(walk_floor, 1))
    if cut <= head_end:  # small conversations: a cut after the head so compaction still removes something
        cut = max(n - min_tail, head_end + 1)
    cut = align_boundary_backward(messages, cut)
    last_user = find_last_user_idx(messages, head_end)
    user_cut = _user_anchored_cut(messages, cut, head_end)
    # ``user_cut < cut`` means the latest real user turn lies inside the compressible region. The bounded exception
    # (#80449): a text-only, normally sized request whose turn grew tool-call bodies past the soft ceiling rides the
    # handoff instead of pinning the whole turn; measured with the walk's own accounting (#84371).
    split = (
        allow_split_turn
        and user_cut < cut
        and _is_text_only_content(messages[last_user].get("content"))
        and price(last_user) <= soft
        and any(messages[i].get("tool_calls") for i in range(last_user, cut))
        and walk_tail_budget(messages, user_cut, soft, 0, cut_at_break=False, price=price)[0] > user_cut
    )
    if not split:
        # Under the split, pulling back to an older visible reply would undo the bounded exception.
        cut = _assistant_anchored_cut(
            messages, user_cut, head_end, price,
            allow_split_turn=allow_split_turn, soft_ceiling=soft, is_summary=is_summary,
        )
    cut = _unread_results_cut(messages, head_end, cut, price, int(policy.threshold * TAIL_MAX_THRESHOLD_FRACTION))
    if min_tail_user_messages > 1:
        # The N-user promise is a user-facing setting and outranks the budget, even under the split. n == 1 is not
        # re-run here: after the assistant anchor it could re-trigger the forward turn-pair push.
        cut = _users_anchored_cut(messages, cut, head_end, min_tail_user_messages)
    # The progress floor claims at least one non-handoff row; re-align FORWARD only, so a raised cut cannot split a
    # tool group (backward would give the floor's row back).
    cut = min(n, align_boundary_forward(messages, max(cut, progress_floor(messages, head_end, cut, is_summary))))
    return CutPlanFact(
        n_messages=n, head_end=head_end, tail_start=cut, min_tail=min_tail, soft_ceiling=soft, split_active_turn=split,
    )
