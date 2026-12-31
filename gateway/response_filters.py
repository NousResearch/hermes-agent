"""Gateway response filtering helpers.

These decide whether a completed agent turn should be delivered to the chat,
not what should be persisted in conversation history.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Optional

from agent.i18n import t
from agent.turn_explainers import TurnExplainersMixin

# Only these machinery kinds may vanish on a bare silence marker.
from session_rules.display_kinds import (
    INTERNAL_NOTIFICATION_DISPLAY_KIND,
    MACHINERY_DISPLAY_KINDS,
    NOTICE_PRESENTATION,
    NOTICE_PRODUCERS,
    PRESENTATION_KEY,
    PRODUCER_NOTICE_DISPLAY_KINDS,
    USER_PRESENTATION,
    identity_producer,
)

# Exact whole-response markers meaning "the agent intentionally chose not to
# reply". Keep small and explicit; arbitrary empty output remains an
# error/empty-response path, not silence. A lane that does not think in English
# translates the sentinel rather than dropping it, and the whole control token
# then reaches the user as content, so the translated forms are carried here
# too. zh-Hans is the only non-English locale this project ships documentation
# for, which is where the list stops.
LIVE_GATEWAY_SILENT_MARKERS = frozenset({
    "[SILENT]", "SILENT", "NO_REPLY", "NO REPLY",
    "[静默]", "静默", "[沉默]", "沉默",
    # Not a rendering of the sentinel word: a cron lane drifted to this label
    # (``[审核]``, "reviewed/audited") as its whole response and the token reached
    # the user's chat as content. A lone bracketed label IS the sentinel's shape,
    # so the observed drift is carried too — same whole-response rule as above.
    "[审核]", "审核",
})

# Bracketed markers drive the autonomous lane's prefix rule ("[SILENT] nothing
# new this tick"). Derived from the set above so a new marker cannot be added to
# one rule and forgotten in the other.
_BRACKETED_SILENCE_MARKERS = tuple(
    sorted(m for m in LIVE_GATEWAY_SILENT_MARKERS if m.startswith("["))
)

# Loop exit the agent stamps when a machinery turn ends with the model adding nothing
# (agent/turn_empty_response.py NOTIFICATION_NO_REPLY_EXIT mirrors this; agent/ cannot import gateway/).
NOTIFICATION_NO_REPLY_EXIT = "notification_no_reply"
# What a gateway producer's card may name (a liveness tick names internal_notification for its CLI
# receipt). Closed, and kept apart from the silence set above so a kind added there never becomes
# nameable; never a client-chosen presentation such as ``hidden``.
PRODUCER_CARD_KINDS = frozenset({INTERNAL_NOTIFICATION_DISPLAY_KIND, *PRODUCER_NOTICE_DISPLAY_KINDS, "plugin_card"})

# Longer than any marker could plausibly be, even with stray punctuation.
_MARKER_LENGTH_CAP = 64


def storage_failure_reply(result: dict, reason: str, error: str) -> str:
    """Chat copy for a turn whose session storage failed. Once a tool may have run (the agent's structured
    ``tools_may_have_run``, never parsed from ``error``) the copy asks the user to check before repeating
    anything instead of the plain resend advice."""
    if result.get("tools_may_have_run") is True:
        return TurnExplainersMixin._format_turn_completion_explanation(
            "session_persistence_failed", reason.partition(":")[2] or None, tools_may_have_run=True)
    if reason.endswith(":disk") or "disk" in error:
        return t("gateway.errors.session_storage_unavailable_disk")
    return t("gateway.errors.session_storage_unavailable")


def _strip_format_characters(text: str) -> str:
    """Drop Unicode *format* characters (category ``Cf``): zero-width space/joiners,
    BOM, bidi marks, soft hyphen.

    ``str.split()`` only breaks on whitespace, and ``Cf`` is not whitespace
    (``"\\u200b".isspace()`` is False), so an invisible character a model pastes
    into the sentinel survived canonicalization: ``[\\u200bSILENT]`` stopped
    matching and the whole control token was delivered to the chat as content.
    Only ``Cf`` is dropped — a whitespace or punctuation character still fails the
    match, and a response left empty by this is the empty-response path, not silence.
    """
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def _strip_bracket_padding(text: str) -> str:
    """Drop whitespace hugging the *inside* of square brackets: ``[ SILENT ]`` -> ``[SILENT]``.

    Collapsing runs of whitespace (below) keeps the single space a model writes between the
    bracket and the token, so ``[ SILENT ]``, ``[SILENT ]`` and ``[ SILENT]`` canonicalized to
    themselves, matched no marker, and the whole control token was delivered as content
    (job 8bf097dcd9d2, 2026-10-10, hex ``5b2053494c454e54205d``). Padding is a rendering
    artifact of the token, not prose, so it goes — but only the whitespace directly inside the
    brackets: the space between a marker and the note after it (``[SILENT] nothing new``) and
    any bracketed word that is not a marker are untouched, so prose stays prose.
    """
    return re.sub(r"\s+\]", "]", re.sub(r"\[\s+", "[", text))


def _canonical_silence_candidate(text: str) -> str:
    return _strip_bracket_padding(" ".join(_strip_format_characters(text).strip().upper().split()))


def _is_edge_punctuation(ch: str) -> bool:
    # Square brackets stay structural so malformed ``[SILENT`` cannot become ``SILENT``.
    return ch not in "[]" and unicodedata.category(ch).startswith("P")


def _strip_edge_silence_punctuation(text: str) -> str:
    """Strip stray edge punctuation (``.NO_REPLY``, ``*NO_REPLY*``) without erasing marker structure."""
    start, end = 0, len(text)
    while start < end and _is_edge_punctuation(text[start]):
        start += 1
    while end > start and _is_edge_punctuation(text[end - 1]):
        end -= 1
    return text[start:end].strip()


def _canonical_silence_candidates(text: Any) -> tuple[str, ...]:
    """Canonical forms of a short marker-sized response; ``()`` when not a candidate at all."""
    stripped = text.strip() if isinstance(text, str) else ""
    if not 0 < len(stripped) <= _MARKER_LENGTH_CAP:
        return ()
    depunctuated = _strip_edge_silence_punctuation(stripped)
    forms = (stripped,) if depunctuated == stripped else (stripped, depunctuated)
    return tuple(_canonical_silence_candidate(f) for f in forms)


def is_intentional_silence_response(response: Any) -> bool:
    """True only when ``response`` is exactly a silence marker.

    Prose that merely mentions ``NO_REPLY`` must be delivered normally. A blank
    response is not silence either — that is the empty-response failure path.
    """
    return any(c in LIVE_GATEWAY_SILENT_MARKERS for c in _canonical_silence_candidates(response))


def _split_trailing_line(text: str) -> tuple[str, str]:
    """``(head, last line)`` of ``text`` with trailing blank space ignored; head is ``""`` when
    there is only one line."""
    head, _, tail = text.rstrip().rpartition("\n")
    return head.rstrip(), tail


def strip_trailing_silence_marker(response: Any) -> Any:
    """Drop a silence marker that closes a real reply on its own line.

    ``"Here is the answer.\\n\\nNO_REPLY"`` delivers ``"Here is the answer."``: the model
    answered, then also said it has nothing more to add, and the token is not meant for the
    reader. A bare marker is returned unchanged (that is the silence verdict, decided by
    :func:`is_intentional_silence_response`), and a marker inside a line is prose.
    """
    if not isinstance(response, str):
        return response
    head, tail = _split_trailing_line(response)
    return head if head.strip() and is_intentional_silence_response(tail) else response


def ends_with_partial_silence_marker(text: Any) -> bool:
    """True while a streamed reply's last line could still become a trailing silence marker
    (``"answer\\n\\nNO_RE"``), so a stream preview never shows a marker it later retracts."""
    if not isinstance(text, str):
        return False
    head, tail = _split_trailing_line(text)
    return bool(head.strip()) and is_partial_silence_marker(tail)


class SilenceMarkerStreamHold:
    """Delta gate for a live reply stream that may be, or end in, a silence marker.

    :meth:`feed` returns the part of the reply that is safe to show (or speak) now: nothing
    while the whole reply could still become a bare marker, everything but the last line while
    that line could still become a closing one. :meth:`finish` releases what the completed reply
    delivers, so a held line that never became a marker (``"NO problem"``) still arrives in full.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._sent = 0

    def feed(self, delta: str) -> str:
        buf = self._buf = self._buf + delta
        if is_partial_silence_marker(buf):
            return ""
        if ends_with_partial_silence_marker(buf):
            return self._release(len(_split_trailing_line(buf)[0]))
        return self._release(len(buf))

    def finish(self) -> str:
        if is_intentional_silence_response(self._buf):
            return ""
        return self._release(len(strip_trailing_silence_marker(self._buf)))

    def _release(self, upto: int) -> str:
        if upto <= self._sent:
            return ""
        out, self._sent = self._buf[self._sent:upto], upto
        return out


def _strip_code_wrap(text: str) -> str:
    """Peel a whole-value markdown code fence, then symmetric inline backtick runs."""
    t = text.strip()
    if t.startswith("```") and t.endswith("```") and len(t) >= 6:
        inner = t[3:-3]
        # Everything up to the first newline is the fence info string (```, ```text, ...).
        if "\n" in inner:
            inner = inner.split("\n", 1)[1]
        t = inner.strip()
    while len(t) >= 2 and t[0] == "`" and t[-1] == "`":
        t = t.strip("`").strip()
    return t


def _strip_leading_code_span(text: str) -> str:
    """Content of a leading inline code span (any backtick-run length), e.g. the
    `[SILENT]` in "`[SILENT]` note"; ``text`` unchanged when there is none. A span that crosses
    a line is a fenced block, not an inline marker, so a code block opening with the marker is
    content."""
    if not text.startswith("`"):
        return text
    run = len(text) - len(text.lstrip("`"))
    close = text.find("`" * run, run)
    return text[run:close].strip() if close != -1 and "\n" not in text[run:close] else text


# One bracketed token and nothing else: ``[`` + any non-space run + optional ``]``. Anything with
# a second word fails this shape, so a damaged marker followed by prose is always delivered.
_DAMAGED_MARKER_SHAPE = re.compile(r"\[\s*([^\s\[\]]*)\s*(\]?)")
_SILENT_LETTERS = "silent"


def _within_one_edit(a: str, b: str) -> bool:
    """Optimal-string-alignment distance <= 1: one dropped, extra, replaced or swapped letter."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diffs = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        return len(diffs) <= 1 or (
            len(diffs) == 2 and diffs[1] == diffs[0] + 1
            and a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]]
        )
    short, long = sorted((a, b), key=len)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def _is_damaged_silent_marker(text: str) -> bool:
    """A whole reply that is ``[SILENT]`` damaged in transit or by the model's own typing.

    Replaying 265 real cron replies (PR #158289 thread) found ``[`` (a provider cut-off),
    ``[SLENT]``, ``[SLIENT]``, ``[ SILENT ]`` and ``[<U+200B>SILENT]`` all delivered to the
    user's chat as the whole message. After invisible characters, NFKC, case, code wrapping and
    edge emphasis are removed, the reply is silence iff it is one bracketed token whose letters
    are within one edit of ``silent`` (closing bracket optional), or an unclosed truncation of
    the marker (``[``, ``[S``, ``[SIL``). ``[URGENT]``, ``[SILVER]`` and ``[SLENT] extra words``
    are not that shape and are delivered.
    """
    form = unicodedata.normalize("NFKC", _strip_format_characters(text)).casefold()
    form = _strip_edge_silence_punctuation(_strip_code_wrap(form))
    if len(form) > _MARKER_LENGTH_CAP or not (shape := _DAMAGED_MARKER_SHAPE.fullmatch(form)):
        return False
    letters, closed = shape.groups()
    truncated = not closed and _SILENT_LETTERS.startswith(letters)
    return truncated or _within_one_edit(letters, _SILENT_LETTERS)


def is_silent_task_result(result: Any, response: Any) -> bool:
    """A finished background turn's answer that is only a marker or opens with the bracketed tag
    (``[SILENT] nothing new``). The tag must open the text as written: quoted, in a code span, or later in
    a sentence it is content. An unfinished, failed, partial or interrupted turn is never silent."""
    if not isinstance(response, str) or not isinstance(result, dict) or result.get("completed") is not True:
        return False
    if any(result.get(key) for key in ("failed", "partial", "interrupted", "error")):
        return False
    text = _canonical_silence_candidate(response)
    return text in LIVE_GATEWAY_SILENT_MARKERS or text.startswith(_BRACKETED_SILENCE_MARKERS)


def is_autonomous_silence_response(response: Any) -> bool:
    """Loose silence matcher for autonomous lanes (cron, webhook).

    Models reliably bracket ``[SILENT]`` with a short note, so unlike the
    interactive EXACT rule this also suppresses when a marker sits on its own
    first/last line or the bracketed sentinel opens the response (``[SILENT] No
    changes detected``).  A token buried mid-sentence is still delivered, and so
    is anything with more than one token; a whole reply that is a damaged
    ``[SILENT]`` (:func:`_is_damaged_silent_marker`) is silence.
    Shares :data:`LIVE_GATEWAY_SILENT_MARKERS` so the two sets cannot drift.
    """
    stripped = _strip_format_characters(response).strip() if isinstance(response, str) else ""
    if not stripped:
        return False
    lines = [ln for ln in stripped.splitlines() if ln.strip()]
    # Models often wrap the literal marker in code formatting (`[SILENT]`, a fenced block);
    # only symmetric whole-value / own-line wrapping is peeled, so a mid-body mention still delivers.
    candidates = (stripped, lines[0], lines[-1])
    # Bracketed form only for the prefix rule, so a bare "Silent retry succeeded" is NOT swallowed.
    # Same de-punctuating forms as the interactive rule, so ``【静默】`` / ``静默。`` cannot
    # be suppressed in chat yet delivered by cron.
    return (
        _canonical_silence_candidate(_strip_leading_code_span(stripped)).startswith(_BRACKETED_SILENCE_MARKERS)
        or _is_damaged_silent_marker(stripped)
        or any(
            is_intentional_silence_response(c) or is_intentional_silence_response(_strip_code_wrap(c))
            for c in candidates
        )
    )


# ---------------------------------------------------------------------------
# Wake-lane silence stated in prose
# ---------------------------------------------------------------------------
# A wake turn (webhook route → autonomous agent run, nobody waiting on the reply)
# is told to answer with the silence marker when it has nothing to report. It
# often says so in words instead — "Staying quiet — nothing new to report" — and
# the marker check above cannot see that, because there is no marker to find: the
# whole reply is prose. Hundreds of such announcements were delivered as
# messages.
#
# The guard is mechanical and asymmetric on purpose: an announcement of silence
# is silence ONLY when the reply holds nothing a reader must act on. Actionable
# content always wins — an approval id, a question aimed at the reader, or a
# stated need-you / blocked / failed status — and then any marker is stripped and
# the reply is still delivered. Nothing actionable is ever dropped.
_SILENCE_INTENT_RE = re.compile(
    r"\b(?:nothing (?:new|further|else|changed|to report|to flag|to add)\b"
    r"|no new (?:information|news|updates?|events?)\b"
    r"|(?:stay|staying|stayed|remain|remaining|remained|keep|keeping|kept)"
    r" (?:quiet|silent|still)\b"
    r"|all quiet\b"
    r"|nothing (?:for|to tell) (?:you|them)\b)",
    re.IGNORECASE,
)

# What a reader must act on. An approval id is the load-bearing case: the only
# thing a person can do with one is paste it back, so dropping it strands the
# request it names. ``ap_`` is matched loosely — the id's alphabet is not ours.
_ACTIONABLE_APPROVAL_ID_RE = re.compile(r"\bap_[0-9a-z]{4,}\b", re.IGNORECASE)
# A question put to the reader: an interrogative, or the ask shapes a report uses
# to hand a decision back ("your call", "let me know", "should I ...").
_ACTIONABLE_QUESTION_RE = re.compile(
    r"\?|\byour (?:call|decision|approval|input)\b|\blet me know\b"
    r"|\bplease (?:confirm|approve|decide|choose|reply)\b|\breply with\b"
    r"|\bshould i\b|\bdo you want\b|\bcan you\b|\bwhich (?:one|option)\b",
    re.IGNORECASE,
)
# A stated status that means the run needs someone: it stopped, or it is blocked.
# ``no failures`` / ``not blocked`` is the absence of that status, not the status,
# so a negation immediately before the word disqualifies the match.
_ACTIONABLE_STATUS_RE = re.compile(
    r"\b(?:needs? (?:you|your)\b|your approval\b|waiting (?:on|for) you\b"
    r"|blocked\b|blocking\b|stuck\b|failed\b|failing\b|failure\b|errored\b"
    r"|crashed\b|refused\b|cannot proceed\b|can't proceed\b"
    r"|could not proceed\b|timed out\b|timeout\b|denied\b)",
    re.IGNORECASE,
)
# A reply that reports an EVENT is reporting something that happened — "the
# nightly backup completed cleanly", "found an error in the parser log". That is
# the news a subscription exists for, so prose silence never suppresses it even
# when no number and no approval id appear. Negation is honoured for the same
# reason as above ("no errors found" reports nothing), and the verb list is
# deliberately short: a word this regex does not know keeps the reply suppressed,
# which is the failure mode the guard was built for.
_REPORTED_EVENT_RE = re.compile(
    r"\b(?:completed|complete\b|finished|deployed|released|merged|shipped"
    r"|created|deleted|removed|added|updated|upgraded|restarted|rotated|rebooted"
    r"|pushed|sent|scheduled|published|reported|withdrawn|cancelled"
    r"|opened|closed|filed|closed|reopened|escalated"
    r"|errors?|issues?|exceptions?|traceback|warnings?|degraded"
    r"|detected|found|spotted|fixed|resolved|passed|failed over"
    r"|re-?ran|executed|retried|exhausted|uploaded|synced|installed|revoked|granted)",
    re.IGNORECASE,
)
# A reply that carries a number is reporting a fact — "3 deals filtered, nothing
# new to report", "memory pressure 61%". Digits are the cheapest mechanical tell,
# and being wrong here only means a quiet tick is delivered (the status quo),
# while being wrong the other way loses the number the reader asked for.
_REPORTED_QUANTITY_RE = re.compile(r"\d")
_NEGATION_BEFORE_RE = re.compile(
    r"(?:\bno|\bnot|\bzero|\b0|\bwithout|\bnever)\W+(?:\w+\W+){0,2}$", re.IGNORECASE
)


def _unnegated_match(pattern: re.Pattern[str], text: str) -> bool:
    """True when *pattern* matches *text* somewhere no negation sits right before it."""
    return any(
        not _NEGATION_BEFORE_RE.search(text[:match.start()]) for match in pattern.finditer(text)
    )


def has_actionable_content(response: Any) -> bool:
    """True when *response* holds something a reader must act on.

    Mechanical and generous by design: an approval id, a question put to the
    reader, or an explicit needs-you / blocked / failed status. Any one of them
    means a wake lane must deliver the reply rather than read it as silence.
    """
    if not isinstance(response, str) or not response.strip():
        return False
    return bool(
        _ACTIONABLE_APPROVAL_ID_RE.search(response)
        or _ACTIONABLE_QUESTION_RE.search(response)
        or _unnegated_match(_ACTIONABLE_STATUS_RE, response)
    )


def announces_silence(response: Any) -> bool:
    """True when the text of *response* itself says there is nothing to report.

    The marker's meaning written in words. It is only ever half a verdict:
    :func:`is_wake_silence_response` pairs it with :func:`has_actionable_content`,
    so an announcement can never suppress an actionable reply.
    """
    return isinstance(response, str) and bool(_SILENCE_INTENT_RE.search(response))


def carries_silence_marker(response: Any) -> bool:
    """True when a silence marker appears in *response* anywhere but mid-sentence.

    :func:`is_autonomous_silence_response` asks whether the reply IS a marker (or
    opens, or closes, with one); this also sees a marker that trails a real message
    on the same line, which is how a marked-but-actionable wake reply carries it.
    A marker inside a sentence stays prose and is not counted.
    """
    if not isinstance(response, str) or not response.strip():
        return False
    if is_autonomous_silence_response(response):
        return True
    stripped = _strip_format_characters(response).strip()
    if any(is_intentional_silence_response(ln) for ln in stripped.splitlines()):
        return True
    flat = " ".join(stripped.upper().split())
    return any(marker in flat for marker in _BRACKETED_SILENCE_MARKERS)


def _peel_edge_markers(text: str) -> str:
    """Drop bracketed sentinels hugging either end of *text*, with the space they leave."""
    changed = True
    while changed:
        changed = False
        text = text.strip()
        for marker in _BRACKETED_SILENCE_MARKERS:
            if text.startswith(marker):
                text, changed = text[len(marker):], True
            elif text.endswith(marker):
                text, changed = text[: -len(marker)], True
    return text.strip()


def strip_silence_markers(response: Any) -> Any:
    """*response* without the silence markers it carries; other words untouched.

    Used when a reply is marked silent but carries something actionable: the
    marker is a control token for the lane, never for the reader, so it goes and
    the rest of the reply is delivered. Only a marker that OWNS its line is
    dropped, and a bracketed sentinel is peeled only from an edge of the text: a
    marker inside a sentence is prose (``Expected [SILENT] but found an error``),
    and cutting it out of the middle would edit the sentence the reader needs.
    """
    if not isinstance(response, str) or not response.strip():
        return response
    lines = [ln for ln in response.splitlines() if not is_intentional_silence_response(ln.strip())]
    text = re.sub(r"\n{3,}", "\n\n", _peel_edge_markers("\n".join(lines))).strip()
    return text or response


def reports_an_event(response: Any) -> bool:
    """True when *response* reports something that happened, or a number.

    The second half of "never suppress what the subscription exists for". A wake
    reply that mentions a completed backup, a found error, a merged PR or a count
    is news even with no approval id, no question and no failing status; prose
    silence must not eat it. Negation is honoured — ``no errors found`` reports
    nothing.
    """
    if not isinstance(response, str) or not response.strip():
        return False
    return bool(
        _REPORTED_QUANTITY_RE.search(response) or _unnegated_match(_REPORTED_EVENT_RE, response)
    )


def is_wake_silence_response(response: Any) -> bool:
    """Whether a wake-lane reply is silence and must not be delivered.

    Two shapes, and they are graded because their evidence is not equal.

    A **marker** is the agent declaring the turn silent, with the prompt asking for
    exactly that; only something a reader must act on overrides it. **Prose that
    announces silence** is a weaker signal — a sentence, not a control token — so
    it also yields to a report of anything that happened or any number, which
    would otherwise let "nothing new, but I merged the PR" vanish.
    """
    if not isinstance(response, str) or not response.strip():
        return False
    if has_actionable_content(response):
        return False
    if is_autonomous_silence_response(response):
        return True
    return announces_silence(response) and not reports_an_event(response)


def wake_lane_delivery(response: Any) -> Optional[Any]:
    """The text to deliver for *response* on the wake lane, or ``None`` for silence.

    The one seam the webhook adapter calls, so the two halves of the guard cannot
    drift: a reply that is silence is dropped, a reply that is marked silent while
    carrying actionable content is delivered with the marker stripped, and a reply
    that carries no marker at all is returned untouched.
    """
    if not isinstance(response, str):
        return response
    if is_wake_silence_response(response):
        return None
    return strip_silence_markers(response) if carries_silence_marker(response) else response


def is_intentional_silence_agent_result(agent_result: dict | None, response: Any) -> bool:
    """Silence markers suppress delivery only for successful agent turns.

    The loop's quiet exit on a runtime-notification turn (``notification_no_reply``:
    the model was handed a completion/delegation notice and added nothing) counts as
    intentional silence too, and only ever with no text to deliver;
    ``silence_allowed`` still gates it by turn kind at the delivery seam, so a human
    turn that somehow carried the reason gets a visible fallback instead of a drop.
    """
    if not (isinstance(agent_result, dict) and not agent_result.get("failed")):
        return False
    if is_intentional_silence_response(response):
        return True
    return agent_result.get("turn_exit_reason") == NOTIFICATION_NO_REPLY_EXIT and not (
        isinstance(response, str) and response.strip()
    )


def display_kind_for_event(event: Any) -> str | None:
    """The persisted user-row kind for a gateway turn: only self-injected events are machinery.

    A scheduled heartbeat prompt is self-injected too (``_heartbeat_session_id`` is stamped only
    by the gateway poller, never inferred from inbound text), but it deliberately stays
    non-internal so authorization and the emergency stop still apply to it.
    """
    from gateway.session_display import admission_display
    if kind := admission_display(event).get("kind"):
        # A canonical admission committed hidden (Desktop widget intent): never a user bubble.
        return kind
    if getattr(event, "internal", False) and _producer_card(event):
        return event.metadata["display_kind"]
    if getattr(event, "internal", False) or getattr(event, "_heartbeat_session_id", None):
        return INTERNAL_NOTIFICATION_DISPLAY_KIND
    return None


def _producer_card(event: Any) -> dict:
    metadata = getattr(event, "metadata", None) or {}
    text = metadata.get("display_text")
    if (getattr(event, "internal", False) and metadata.get("display_kind") in PRODUCER_NOTICE_DISPLAY_KINDS
            and isinstance(text, str) and text.strip()):
        return {"display_text": text, **({"work_succeeded": True} if metadata.get("completion_succeeded") is True else {})}
    return {}


def _presentation(event: Any) -> dict:
    """The presentation of a generic ``internal_notification`` row: ``notice`` only when its producer
    declared a background result, through what survives the admission rebuild: the turn origin it
    named (``TURN_ORIGINS``), its admission identity (``NOTICE_PRODUCERS``), or a Bot Chat delivery's
    stored ``presentation`` (cron). Every other internal event (API ingress, a peer DM, a plugin's
    message, a goal, a webhook) runs a person's words: ``user``, so a missed producer never hides them."""
    if display_kind_for_event(event) != INTERNAL_NOTIFICATION_DISPLAY_KIND:
        return {}
    declared = (getattr(event, "metadata", None) or {}).get(PRESENTATION_KEY)
    turn_origin = getattr(event, "turn_origin", None)
    origin = turn_origin() if callable(turn_origin) else None
    if declared is None and ((isinstance(origin, str) and origin)
                             or identity_producer(getattr(event, "message_id", None)) in NOTICE_PRODUCERS):
        declared = NOTICE_PRESENTATION
    return {PRESENTATION_KEY: NOTICE_PRESENTATION if declared == NOTICE_PRESENTATION else USER_PRESENTATION}


def display_metadata_for_event(event: Any) -> dict:
    """``{"display_text": ...}`` for an internal event whose producer named an async-result card, plus the
    ``title_preview`` (titler-only) a canonical admission committed for this exact event."""
    from gateway.session_display import admission_display
    display = admission_display(event)
    preview = display.get("title_preview")
    return {**_producer_card(event), **_presentation(event), **({"title_preview": preview} if preview else {}),
            **({"reply_to": display["reply_to"]} if display.get("reply_to") else {})}


def persisted_user_metadata_for_event(event: Any) -> dict:
    """The user row's display metadata: ``display_metadata_for_event`` plus the canonical admission's
    ``submission_id``, which lets a client match a send whose ack it never received to its stored row."""
    from gateway.session_display import admission_submission
    return {**display_metadata_for_event(event), **admission_submission(event)}


def is_machinery_display_kind(display_kind: Any) -> bool:
    """Only a machinery turn may vanish on a bare silence marker; a human turn gets a visible fallback.

    The caller passes the current turn's persisted display kind instead of inferring it from the
    transcript: the inbound user row is not persisted yet, and a previous internal row must never
    authorize silence on a human turn.
    """
    return display_kind in MACHINERY_DISPLAY_KINDS


def silence_allowed(
    display_kind: Any, reply_expected: Optional[bool] = None, *,
    allow_silence: Optional[bool] = None, agent_result: Optional[dict] = None,
) -> bool:
    """Keep existing exemptions; room opt-in additionally requires a healthy completed result.

    Marker recognition stays with the caller. Extra health restrictions apply only to the new
    room permission, preserving the established internal/unaddressed semantics.
    """
    if is_machinery_display_kind(display_kind) or reply_expected is False:
        return True
    return (allow_silence is True and isinstance(agent_result, dict)
            and not any(agent_result.get(k) for k in ("failed", "partial", "interrupted", "error"))
            and agent_result.get("completed") is not False)


def reply_expected_metadata(reply_expected: Optional[bool]) -> dict:
    """The persisted user row's ``reply_expected`` key, only when the adapter knew; crash recovery
    reads it back to judge a silence marker as the live turn did."""
    return {} if reply_expected is None else {"reply_expected": reply_expected}


def is_partial_silence_marker(text: Any) -> bool:
    """True while streamed ``text`` could still resolve to a silence marker.

    A buffer whose canonical form is a non-empty *prefix* of a marker (``"NO"`` on
    the way to ``"NO_REPLY"``, or an exact marker not yet terminated by stream-end)
    is held back so a raw marker is never shown and then retracted.  Divergence
    from every marker, or exceeding the cap, resumes normal streaming.
    """
    return any(
        c and any(marker.startswith(c) for marker in LIVE_GATEWAY_SILENT_MARKERS)
        for c in _canonical_silence_candidates(text)
    )
