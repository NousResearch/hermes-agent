"""CLI-only management for the opt-in session topic projection."""
from contextlib import suppress


def _topic_store(cli, agent):
    """The topic-capable facade for this CLI surface, or None.

    Classic-CLI ``_session_db`` is a read-only ``GatewaySessionStore``: reads work
    (``get_session`` / ``get_session_model_config_value`` are in ``_READS``), but
    topic mutations would hit its refusal path. Mutations therefore run through the
    agent's storage handle (a real writer on the TUI/gateway agent surfaces); with
    neither a writer nor a legacy SessionDB writer available, list/status still read
    and the mutating verbs report that the owner surface must make the change.
    """
    from agent.session_topics import _topic_store as _agent_topic_store

    store = _agent_topic_store(agent) if agent is not None else None
    if store is not None:
        return store
    db = getattr(cli, "_session_db", None)
    if db is not None and all(
        hasattr(db, name) for name in
        ("get_topics", "get_active_topic", "ensure_session_topic", "activate_topic_for_messages")
    ):
        from agent.session_topics import _LegacyTopicStore

        return _LegacyTopicStore(db)
    return None


def _session_exists(db, session_id) -> bool:
    """The session row check across the two store shapes the CLI holds."""
    get_session = getattr(db, "get_session", None)
    if callable(get_session):
        return bool(get_session(session_id))
    sessions = getattr(db, "sessions", None)
    read = getattr(sessions, "get", None)
    if callable(read):
        with suppress(Exception):
            return read(session_id) is not None
    return False


def _session_config_value(db, session_id, key):
    """``sessions.get_model_config_value`` when the store shape exposes it, else None."""
    read = getattr(getattr(db, "get_session_model_config_value", None) or
                   getattr(getattr(db, "sessions", None), "get_model_config_value", None),
                   "__call__", None)
    if read is None:
        return None
    with suppress(Exception):
        return read(session_id, key, None)
    return None


def handle_session_topic_command(cli, cmd_original: str) -> None:
    """Manage topic sub-contexts without changing Telegram's /topic routing."""
    from agent.session_topics import (
        TOPIC_SESSION_CONFIG_KEY, _sync_context_engine_topic, normalize_topic_title,
    )
    from hermes_cli.cli_commands_mixin import _cp, _command_arg, _db_unavailable_line

    db = getattr(cli, "_session_db", None)
    session_id = getattr(cli, "session_id", None)
    agent = getattr(cli, "agent", None)
    if db is None or not session_id:
        return _cp(_db_unavailable_line())
    if agent is not None:
        with suppress(Exception):
            agent._ensure_db_session()
    if not _session_exists(db, session_id):
        return _cp("  Session topics are available after the session has started.")

    arg = _command_arg(cmd_original).strip()
    parts = arg.split(None, 1)
    action = parts[0].lower() if parts else "list"
    value = parts[1].strip() if len(parts) > 1 else ""

    topics_store = _topic_store(cli, agent)

    def _set_enabled(enabled: bool) -> None:
        if topics_store is not None:
            topics_store.patch_session_model_config(session_id, {TOPIC_SESSION_CONFIG_KEY: enabled})
        elif db is not None:
            patch = getattr(db, "patch_session_model_config", None)
            if callable(patch):
                patch(session_id, {TOPIC_SESSION_CONFIG_KEY: enabled})
        if agent is not None:
            agent._session_init_model_config[TOPIC_SESSION_CONFIG_KEY] = enabled
            agent._topic_segmentation_enabled = enabled
            if not enabled:
                agent._active_topic_id = None
            _sync_context_engine_topic(agent)

    def _mutating_unavailable() -> None:
        _cp("  Session topic changes need the session owner (TUI/gateway) or a writer store.")

    if action in {"on", "enable"}:
        if topics_store is None:
            return _mutating_unavailable()
        _set_enabled(True)
        return _cp("  Session topic segmentation enabled.")
    if action in {"off", "disable"}:
        if topics_store is None:
            return _mutating_unavailable()
        _set_enabled(False)
        return _cp("  Session topic segmentation disabled; stored topics were kept.")
    if action == "new":
        title = normalize_topic_title(value)
        if not title:
            return _cp("  Usage: /session-topic new <name>")
        if topics_store is None:
            return _mutating_unavailable()
        _set_enabled(True)
        topic_id = topics_store.activate_topic_for_messages(session_id, title=title, message_ids=[])["id"]
        if agent is not None:
            agent._active_topic_id = int(topic_id)
            _sync_context_engine_topic(agent)
        return _cp(f"  Created and activated topic {topic_id}: {title}")
    if action == "switch":
        if not value.isdigit() or int(value) <= 0:
            return _cp("  Usage: /session-topic switch <id>")
        if topics_store is None:
            return _mutating_unavailable()
        topic_id = int(value)
        try:
            topics_store.activate_topic_for_messages(session_id, topic_id=topic_id, message_ids=[])
        except LookupError:
            return _cp(f"  Topic {topic_id} does not belong to this session.")
        _set_enabled(True)
        if agent is not None:
            agent._active_topic_id = topic_id
            _sync_context_engine_topic(agent)
        topic = next((item for item in topics_store.get_topics(session_id) if item["id"] == topic_id), None)
        return _cp(f"  Activated topic {topic_id}: {(topic or {}).get('title', '')}")
    if action not in {"", "list", "status"}:
        return _cp("  Usage: /session-topic [on|off|list|new <name>|switch <id>]")

    override = _session_config_value(db, session_id, TOPIC_SESSION_CONFIG_KEY)
    enabled = (
        bool(getattr(agent, "_topic_segmentation_enabled", False))
        if agent is not None else override is True
    )
    topics = topics_store.get_topics(session_id) if topics_store is not None else []
    _cp(f"  Session topics: {'enabled' if enabled else 'disabled'}")
    if not topics:
        return _cp("  No topics yet; the first enabled turn creates one.")
    for topic in topics:
        marker = "*" if topic["state"] == "active" else " "
        _cp(f"  {marker} {topic['id']}: {topic['title']} "
            f"({topic.get('message_count', 0)} messages)")
