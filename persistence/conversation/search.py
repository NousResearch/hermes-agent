"""Message search over one scope's transcripts, and the recovery of the index that serves it.

The query is the text a user typed, in the store's search syntax: words (implicitly ANDed), ``"quoted phrases"``, uppercase ``AND`` / ``OR`` / ``NOT`` (tightest first: adjacent terms, ``NOT``, ``AND``, ``OR``) and ``prefix*``. The backend sanitizes it before matching: text past ``MAX_SEARCH_QUERY_CHARS`` is cut, balanced quoted phrases are kept as written and a stray quote is whitespace, the characters ``+ { } ( ) : ^ @ / # & | ~ [ ] < > , ; ! ? $ = \\ '`` and the backtick are whitespace (``%`` too unless the text holds CJK), repeated ``*`` collapse and a leading ``*`` is dropped, full stops at the end are dropped, one leading and one trailing operator word of any case are dropped, and a word joined by ``.``, ``_`` or ``-`` (``chat-send``, ``P2.2``, ``my-app.config.ts``) becomes a quoted phrase. Blank text, or text that sanitizes to nothing, matches nothing; so does text the sanitized syntax still rejects (``a OR NOT b``, ``-quick``, ``quick. fox``, a NUL), with no retry.

Which rows match, by route:

- A word matches whole words of a message's content, tool name or tool-call JSON, case-insensitively and without Latin diacritics (``cafe`` matches ``Café``); ``_`` splits words. Tool content counts only up to its first ``FTS_TOOL_CONTENT_PREFIX_CHARS`` characters. Structured content is searched as its stored ``\\x00json:`` JSON text, so a CJK string inside it is searchable only by its ``\\uXXXX`` escape.
- When that finds nothing (and the query holds no CJK and no ``tool`` role filter), a query whose words all have three or more characters is retried with each word as a case-folded substring of the content or tool name of rows that are not tool rows and not in ``cron`` or ``subagent`` sessions or delegate children (``cat`` then matches ``concatenate``); when that also finds nothing, an implicit-AND query of two or more units without ``OR`` / ``NOT`` is retried with its units ORed. Each retry keeps the filters, sort, limit and offset, so an offset past the end of a smaller result reaches the next retry.
- A ``tool`` role filter reads the stored rows by substring: words of one ``OR`` group must all appear (``AND`` ignored, ``NOT`` excludes the next word, quotes and ``*`` stripped from each word), matched ASCII-case-insensitively against content, tool name and tool-call JSON, where structured content never matches (its stored text starts with NUL).
- CJK text: with three or more CJK characters in every CJK word and no filter reaching rows the substring index skips (``tool`` role, ``cron`` / ``subagent`` source), the words match as case-folded substrings of non-tool rows outside ``cron`` / ``subagent`` sessions and delegate children, combined by the operators (a word under three characters matches every row); otherwise any one word appearing as a substring of content, tool name or tool-call JSON matches (operators ignored, trailing ``*`` dropped; case folded for ASCII letters, and for full-width letters in all-upper or all-lower case).
- When the CJK substring match finds nothing, text without a quoted CJK word, a quoted phrase, ``OR`` or ``NOT`` is retried by its pairs of neighbouring CJK characters: a row the substring index covers matches when its content holds more than half of the pairs of each CJK word (words end at spaces, other scripts and punctuation) and it holds all of the text's other words (``数据库迁移`` finds ``数据库的迁移``); the first 16 pairs and words count. A ``compacted_in_session`` search has no such retry.

A backend may use substring search on the stored messages while a derived index is stale, corrupt or rebuilding. During a rebuild it orders and pages the whole result together so messages remain findable as indexing advances. Which rows match, their order and their snippets on those routes are the backend's, and the word and substring rules above hold for a healthy index.

Filters apply on every route: rewound rows (neither active nor compaction-archived) are hidden unless ``include_inactive``; ``display_kind == "hidden"`` rows never match; ``source_filter`` keeps sessions of those sources (an empty sequence keeps none), ``exclude_sources`` drops them, a non-empty ``role_filter`` keeps those roles; ``after_ts`` (inclusive) and ``before_ts`` (exclusive) bound the owning session's ``started_at``; ``session_ids`` keeps rows of those sessions (an empty sequence keeps none); ``sender_scope`` keeps rows of sessions it admits (:class:`SenderScope`). ``compacted_in_session`` keeps only the rows of that session that left its live transcript, in place of the rewound-row filter: compaction-archived rows, and a superseded original (``MessageStorageState.superseded``: a rewound row with an active or archived copy of the same ``message_uid`` holding different content), where a tool result demoted at compaction keeps its only full text; several such rows of one ``message_uid`` with equal content and tool calls count once (the earliest archived, else the earliest rewound); a sequence of sessions returns each one's own page (``limit``, ``offset`` and the zero-result retries apply per session), joined in the given order.

Order: ``NEWEST`` / ``OLDEST`` order by message timestamp; equal timestamps are ordered by relevance on the word and substring routes, by message id in the same direction on the ``tool`` role route, and not at all on the CJK any-word route. ``RELEVANCE`` order is the backend's. The ``tool`` role route orders newest first for ``RELEVANCE``; the CJK any-word route puts rows holding more of the distinct words (without full-width punctuation) not preceded by ``NOT`` first for ``RELEVANCE``, then newest first, and orders newest first for both date sorts; the retry by character pairs (never made for ``compacted_in_session``) puts rows holding more pairs first for ``RELEVANCE``, then newest first, and follows the date sorts. ``limit`` and ``offset`` are applied after ordering (a negative limit is no limit, a negative offset is zero). ``spread`` (:class:`SessionSpread`) thins the ordered hits before ``limit``, so one session's many hits cannot keep the others off the page; it never changes which route or retry answers, and takes no ``offset`` (``ValueError``).

A hit carries the row id, session id, role, snippet, timestamp, tool name, the session's source, model and start time, and ``context``: the previous row, the row itself and the next row of its session by (timestamp, id), whatever their visibility, each as role and text (structured parts flattened, cut to 200 characters). A word or substring route snippet is an excerpt of the matched field with each match between ``>>>`` and ``<<<`` and ``...`` where text was cut; the composition of the excerpt is the backend's. An any-word, by-pairs or ``tool`` role snippet is 120 characters of content starting 40 characters before the first case-sensitive occurrence of the first matching word (from the start when it does not occur), without markers. ``fields`` projects the hit to the named fields (``id``, ``session_id``, ``role``, ``snippet``, ``timestamp``, ``tool_name``, ``source``, ``model``, ``session_started``, ``context``); the others are ``None`` (``()`` for context) and context is not read unless named.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Collection, Iterable, Optional, Protocol, Sequence, TypeVar, runtime_checkable

from ..core.identity import MessageId, SessionId

__all__ = [
    "FTS_TOOL_CONTENT_PREFIX_CHARS",
    "MAX_SEARCH_QUERY_CHARS",
    "SEARCH_RESULT_FIELDS",
    "SearchContext",
    "SearchHit",
    "SearchIndexRebuildStatus",
    "SearchSort",
    "SenderScope",
    "SessionSearch",
    "SessionSpread",
]

#: Longest query text honoured; the rest is cut before sanitizing.
MAX_SEARCH_QUERY_CHARS = 2_048
#: Characters of a tool row's content the word index covers.
FTS_TOOL_CONTENT_PREFIX_CHARS = 8_192
#: The hit fields ``fields`` may name, in their canonical order.
SEARCH_RESULT_FIELDS = ("id", "session_id", "role", "snippet", "timestamp", "tool_name", "source", "model", "session_started", "context")


@dataclass(frozen=True, slots=True)
class SenderScope:
    """Recall limited to one sender's sessions, judged by each session's stored origin columns.

    A session is in scope when its stored ``source`` equals ``source``, its stored ``user_id``
    equals ``user_id``, and either its stored ``chat_id`` equals ``chat_id`` or (``include_dms``)
    its stored ``chat_type`` is ``"dm"``. A blank ``user_id`` admits nothing, and so does a
    session with no stored ``user_id``: an unattributed row is never in anyone's scope.
    """

    source: str
    user_id: str
    chat_id: str
    include_dms: bool = False

    def admits(self, source: Optional[str], user_id: Optional[str], chat_id: Optional[str],
               chat_type: Optional[str]) -> bool:
        """Whether a session with these stored columns is in scope (the predicate the store applies)."""
        if not self.user_id or not user_id or user_id != self.user_id or source != self.source:
            return False
        return chat_id == self.chat_id or (self.include_dms and chat_type == "dm")


_Hit = TypeVar("_Hit")


@dataclass(frozen=True, slots=True)
class SessionSpread:
    """A page over many sessions: the first ``per_session`` hits of each, and hits of ``last_sources`` sessions only in
    the room the other sessions leave. The page keeps the search's order."""

    per_session: int
    last_sources: tuple[str, ...] = ()

    def page(self, hits: Iterable[_Hit], limit: int, owner: Callable[[_Hit], tuple[Optional[str], Optional[str]]]) -> list[_Hit]:
        """The page of the ordered ``hits``; ``owner`` gives a hit's ``(session id, source)``. Stops reading once full."""
        taken: dict[Optional[str], int] = {}
        first: list[tuple[int, _Hit]] = []
        last: list[tuple[int, _Hit]] = []
        for position, hit in enumerate(hits):
            if 0 <= limit <= len(first):
                break
            session_id, source = owner(hit)
            taken[session_id] = count = taken.get(session_id, 0) + 1
            if count <= self.per_session:
                (last if source in self.last_sources else first).append((position, hit))
        room = len(last) if limit < 0 else limit - len(first)
        return [hit for _, hit in sorted(first + last[:room], key=lambda placed: placed[0])]


class SearchSort(Enum):
    """Hit order: the backend's relevance, or message timestamp newest or oldest first."""

    RELEVANCE = "relevance"
    NEWEST = "newest"
    OLDEST = "oldest"


@dataclass(frozen=True, slots=True)
class SearchContext:
    """One row of a hit's context window: its role and its text cut to 200 characters."""

    role: str
    content: str


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One matching row; a field ``fields`` did not name is ``None`` (``context`` is ``()``). Times are epoch-second floats."""

    message_id: Optional[MessageId] = None
    session_id: Optional[SessionId] = None
    role: Optional[str] = None
    snippet: Optional[str] = None
    timestamp: Optional[float] = None
    tool_name: Optional[str] = None
    source: Optional[str] = None
    model: Optional[str] = None
    session_started: Optional[float] = None
    context: tuple[SearchContext, ...] = ()


@dataclass(frozen=True, slots=True)
class SearchIndexRebuildStatus:
    """Progress of a pending deferred index rebuild: ``total`` rows to cover (positive), ``indexed`` as the stored progress reads (not clamped)."""

    total: int
    indexed: int

    def __post_init__(self) -> None:
        if self.total <= 0:
            raise ValueError("SearchIndexRebuildStatus.total must be positive; no rebuild is pending otherwise")

    @property
    def percent(self) -> int:
        """``min(100, int(100 * indexed / total))``."""
        return min(100, int(100 * self.indexed / self.total))


@runtime_checkable
class SessionSearch(Protocol):
    """Message search over one scope plus the recovery of its index (module docstring: query syntax, routes, filters, order, hit shape)."""

    def rebuild_search_index(self) -> int:
        """Rebuild every search index of the store from the stored rows; returns the number rebuilt. Two processes never rebuild one store at once: admission waits a bounded time and returns 0 without touching the index when denied, and 0 also when another process holds the store open. Each index rebuilds in its own commit; one that fails is logged and not counted, so a read-only store returns 0. A pending deferred rebuild stays pending. A corrupt or replaced store raises ``CorruptStoreError`` / ``StoreReplaced``."""
        ...

    def retry_deferred_search_recovery(self) -> bool:
        """One non-blocking attempt to finish the index recovery this handle deferred at open; True only when the index was rebuilt and serves again. False when nothing was deferred, inside the backoff window (restarted when the set of other processes holding the store changes), when admission is denied, on a read-only or quarantined store, or when the attempt fails. Never raises."""
        ...

    def search_messages(self, query: str, *, source_filter: Optional[Sequence[str]] = None, exclude_sources: Optional[Sequence[str]] = None, role_filter: Optional[Sequence[str]] = None, limit: int = 20, offset: int = 0, sort: SearchSort = SearchSort.RELEVANCE, include_inactive: bool = False, fields: Optional[Collection[str]] = None, after_ts: Optional[int] = None, before_ts: Optional[int] = None, session_ids: Optional[Sequence[str]] = None, compacted_in_session: str | Sequence[str] | None = None, sender_scope: Optional[SenderScope] = None, spread: Optional[SessionSpread] = None) -> tuple[SearchHit, ...]:
        """The hits of ``query`` under the filters, ordered by ``sort`` and paged by ``limit`` / ``offset`` (module docstring). ``fields`` given as a string raises ``TypeError`` and naming an unknown field ``ValueError``, both before the query is read; a query matching nothing returns ``()``."""
        ...

    def any_term_query(self, query: str) -> Optional[str]:
        """``query`` as this store's any-term retry (its sanitizer, then every unit ORed), or ``None`` when relaxation does not apply: fewer than two units, or an explicit ``OR`` / ``NOT``. Pure: reads no rows."""
        ...

    def search_index_rebuild_status(self) -> Optional[SearchIndexRebuildStatus]:
        """Progress of the deferred rebuild, or ``None`` when none is pending; read without waiting on writers, and served by a read-only store."""
        ...
