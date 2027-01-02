"""Idempotent boot repairs of session rows written before a column was stamped at write time."""


def backfill_legacy_session_owners(store):
    """Stamp this store's own profile onto pre-ownership NULL rows (#94724).

    The owner is the only writer while it holds the profile, so the offline REST backfill is
    refused for as long as it runs; doing it here is what migrates an upgraded install. Idempotent
    and never overwrites an owner, so every start runs it. A store outside the profile tree has
    no derivable owner and keeps NULL. *store* is the profile's storage interface handle.
    """
    import logging
    from persistence_assembly import store_location
    stamp = store.sessions.store_owner()
    if not stamp:
        return 0
    try:
        stamped = store.sessions.backfill_session_owners(stamp=stamp)
    except Exception:
        logging.getLogger(__name__).warning('Legacy session owner backfill failed for %s', store_location(store.scope),
                                            exc_info=True)
        return 0
    if stamped:
        logging.getLogger(__name__).info('Stamped %d legacy session row(s) with owner profile %r', stamped, stamp)
    return stamped


def backfill_compression_created_sources(store):
    """List conversations compressed before write-time stamping under their surface again: a chain
    root without a created_source takes its nearest stamped continuation's. Idempotent and never
    overwrites a known value, so every start runs it, like the owner backfill above."""
    import logging
    from persistence_assembly import store_location
    try:
        stamped = store.lineage.stamp_legacy_compression_chains()
    except Exception:
        logging.getLogger(__name__).warning('Compression created_source repair failed for %s',
                                            store_location(store.scope), exc_info=True)
        return 0
    if stamped:
        logging.getLogger(__name__).info('Stamped created_source on %d compressed session row(s)', stamped)
    return stamped


def _named(value):
    """Whether a stored origin value is a non-blank string: an identity that can name a lane."""
    return isinstance(value, str) and bool(value.strip())


def _names_chat(origin):
    """Whether a row's raw origin dict names a chat to route to: a non-blank ``chat_id`` or
    ``thread_id``. Read from the stored values, never through ``SessionSource.from_dict`` -- that
    turns a missing or null ``chat_id`` into the string ``'None'``, which would mint a fake lane."""
    return _named(origin.get('chat_id')) or _named(origin.get('thread_id'))


def backfill_route_evidence_keys(store):
    """Restore the messaging route a keyless minted-shaped row's own origin_json proves.
    Idempotent; never fabricates a route; never stamps a local-surface, automation-label or client-label row.

    The key is built with the store's own vocabulary (``session_rules.route_entries``' Platform,
    SessionSource and ``build_session_key`` -- the triple the publish path uses, which reads no
    bridge mapping files), so the recovered key is the lane's stored layout, never the transcript id."""
    import logging
    import re
    from persistence_assembly import store_location
    stamp = store.sessions.store_owner()
    if not stamp:
        return 0  # outside the profile tree no namespace is derivable; nothing to recover into
    try:
        from gateway.session_persistence import owner_rule
        from gateway.session_route_recovery import _messaging_platform
        from persistence.authority.vocabulary import NOT_CLIENT_LABELS
        from persistence.conversation.sessions import SessionWindow
        from session_rules.legacy_local import client_label
        from session_rules.route_entries import Platform, SessionSource, build_session_key
        # A client app's own label (mobile, ios) stays out of every key write, so its keyless
        # adoption (client_history_row) keeps working. Relay lanes re-key themselves at the next
        # real inbound; webhook names are sinks, never chats.
        rule = owner_rule()
        stamped = 0
        # The whole store, not an MRU window: the candidates are the deep rows an upgraded install
        # brings, and a bounded window would silently miss them.
        for entry in store.sessions.search_sessions(window=SessionWindow(limit=None)):
            row = entry.session
            if row.session_key is not None and row.session_key.strip() != '':
                continue
            if re.fullmatch(r'[0-9]{8}_[0-9]{6}_[0-9a-f]{6}', row.session_id) is None:
                continue
            if (_messaging_platform(row.source) is None or row.source in NOT_CLIENT_LABELS
                    or row.source.endswith('webhook') or row.source == 'relay'
                    or client_label(row.source, rule)):
                continue
            origin = row.origin
            if not isinstance(origin, dict) or not _names_chat(origin):
                continue  # no authoritative evidence: the next real message re-keys the lane itself
            try:
                platform = Platform(origin['platform'])
            except (KeyError, TypeError, ValueError):
                continue  # an origin whose platform the store's own vocabulary cannot name
            source = SessionSource(
                platform=platform,
                chat_id=origin['chat_id'] if _named(origin.get('chat_id')) else '',
                chat_type=origin.get('chat_type') or 'dm',
                thread_id=origin.get('thread_id') if _named(origin.get('thread_id')) else None,
                user_id=origin.get('user_id') or None,
                scope_id=origin.get('scope_id') or origin.get('guild_id'),
            )
            route = build_session_key(source, profile=None if stamp == 'default' else stamp)
            holder = store.sessions.title_by_id_or_key(session_key=route)
            if holder is not None and holder.session_id != row.session_id:
                continue  # the chat moved on: recovering this transcript must not hijack the lane
            store.routing.record_session_peer(
                row.session_id, source=platform.value, user_id=row.user_id or source.user_id or None,
                session_key=route, chat_id=source.chat_id or None, chat_type=source.chat_type,
                thread_id=source.thread_id or None)
            stamped += 1
    except Exception:
        logging.getLogger(__name__).warning('Route-key recovery failed for %s',
                                            store_location(store.scope), exc_info=True)
        return 0
    if stamped:
        logging.getLogger(__name__).info('Stamped %d recovered route key(s)', stamped)
    return stamped
