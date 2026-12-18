"""``message.recall_source.open`` on the sidecar (``methods_session`` split; the owner's twin is
``gateway/session_recall_sources.py``). Bodies close over server.py globals through ``method_ctx.bind_module``."""

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()
method = _registry.method


@method("message.recall_source.open")
def _(rid, params: dict) -> dict:
    """Reopen one record recall supplied to a stored reply (``gateway/session_recall_sources.py``, the owner's
    twin): the ref is read from this session's row, and the session's own memory manager re-checks access."""
    from gateway.session_recall_sources import _parse, _receipt_item, _reopen
    from persistence.core.errors import AuthorityRefusal
    session, err = _sess_nowait(params, rid)  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
    if err:
        return err
    try:
        row_id, index = _parse({k: v for k, v in params.items() if k != "session_id"})
    except AuthorityRefusal:
        return _err(rid, 4001, "row_id and index must be non-negative integers")
    with _session_db(session) as db, _persistence_for(db) as persistence:
        if persistence is None:
            return _db_unavailable_error(rid, code=5007)
        item = _receipt_item(persistence, _submit_row_target_key(session), row_id, index)
    if item is None:
        return _err(rid, 4040, "no such supplied source on this reply")
    label = {"provider": str(item.get("provider") or ""), "source": str(item.get("source") or ""),
             "recorded_at": item.get("recorded_at") if isinstance(item.get("recorded_at"), str) else None}
    opened = _reopen(session.get("agent"), item)
    if opened is None:
        return _ok(rid, {"state": "unavailable", **label})
    return _ok(rid, {"state": "open", **label, "text": opened.text.strip()})


def register(server) -> None:
    """Publish this module's helpers onto ``server`` (rebound to its globals) and install handlers."""
    bind_module(globals(), server, skip=("_",))
