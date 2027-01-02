"""One-line ``session_search`` stub: the shape ``_dispatch`` infers, and the limit it actually uses."""


def _clipped(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 3] + "..."


# Same ceiling ``_is_summary_stub`` uses. Query text is collapsed to one line first.
_SESSION_SEARCH_STUB_MAX = 399
_SESSION_SEARCH_QUERY_MAX = 60
# Modes whose dispatch reaches ``_clamp_int(limit, ..., 1, 10)``. Read and scroll return first.
_SESSION_SEARCH_LIMIT_MODES = frozenset({"browse", "discover", "search"})


def _session_search_mode(args: dict) -> str:
    """The shape ``session_search`` infers. There is no ``mode`` argument.

    Matches ``tools.session_search_tool._dispatch``: an anchor scrolls, a session with no
    query reads, no query browses, and a query with a session searches inside it.
    """
    session_id = args.get("session_id")
    has_session = isinstance(session_id, str) and bool(session_id.strip())
    query = args.get("query")
    has_query = isinstance(query, str) and bool(query.strip())
    if has_session and args.get("around_message_id") is not None:
        return "scroll"
    if has_session and not has_query:
        return "read"
    if not has_query:
        return "browse"
    return "search" if has_session else "discover"


def _session_search_limit(args: dict, has_query: bool) -> int:
    """The limit dispatch actually uses: default 3 with a query and 10 without, clamped to 1–10."""
    default = 3 if has_query else 10
    raw = args.get("limit")
    try:
        value = default if raw is None else int(raw)
    except (TypeError, ValueError):
        value = default
    return max(1, min(value, 10))


def sum_session_search(name, args, content, content_len, _line_count) -> str:
    """One-line session_search stub: shape, query, and the session pointer when the call had one.

    ``limit`` is included only for browse, discover, and search, and only as the clamped
    value the tool uses. Read and scroll ignore limit, so the stub omits it.
    """
    from agent.compaction.stubs import _result_failure_suffix

    mode = _session_search_mode(args)
    query = args.get("query")
    has_query = isinstance(query, str) and bool(query.strip())
    query_text = " ".join(query.split()) if has_query else "?"
    if len(query_text) > _SESSION_SEARCH_QUERY_MAX:
        query_text = query_text[: _SESSION_SEARCH_QUERY_MAX - 3] + "..."
    head = f"[{name}] mode={mode} query='{query_text}'"
    if mode in _SESSION_SEARCH_LIMIT_MODES:
        head += f" limit={_session_search_limit(args, has_query)}"
    session_id = args.get("session_id")
    if isinstance(session_id, str) and session_id.strip():
        pointer = " ".join(session_id.split())
        head += f" session_id={pointer[:64]}"
    anchor = args.get("around_message_id")
    if anchor is not None:
        head += f" around_message_id={' '.join(str(anchor).split())[:20]}"
    failure = _result_failure_suffix(content)
    tail = f" ({content_len:,} chars result){failure}"
    if len(tail) >= _SESSION_SEARCH_STUB_MAX:
        tail = f" ({content_len:,} chars result)"
    room = _SESSION_SEARCH_STUB_MAX - len(tail)
    if len(head) > room:
        head = head[:max(room, 0)]
    return head + tail
