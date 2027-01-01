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
