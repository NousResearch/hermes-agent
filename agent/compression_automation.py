"""Carry automation at a compression boundary without opening worker storage."""


def carry_compression_automation(agent, old_session_id):
    # In-process state, not a sidecar: the bot-to-bot chain moves on every store (#137027).
    from agent.bot_chain import carry_chain
    carry_chain(old_session_id, agent.session_id)
    from agent.prompt_cache_lifecycle import carry_missed_route
    carry_missed_route(old_session_id, agent.session_id)  # a keep-alive miss ends warming for the conversation
    from agent.prompt_cache_lifecycle.tier import carry_cache_tier
    carry_cache_tier(old_session_id, agent.session_id)  # and a 5m -> 1h upgrade stays
    from agent.runtime_session_store import RuntimeSessionStore
    if isinstance(agent._session_db, RuntimeSessionStore):
        # The owner moved these exact sidecars atomically with child publication.
        return
    from agent.conversation_compression import _swallow
    with _swallow('Could not migrate goal on compression: %s'):
        from hermes_cli.goals import migrate_goal_to_session
        migrate_goal_to_session(old_session_id, agent.session_id, reason='compression')
    with _swallow('Could not migrate heartbeat on compression: %s'):
        from hermes_cli.heartbeat import migrate_heartbeat_to_session
        migrate_heartbeat_to_session(old_session_id, agent.session_id)
    with _swallow('Could not migrate wake on compression: %s'):
        from hermes_cli.wake import migrate_wake_to_session
        migrate_wake_to_session(old_session_id, agent.session_id)
    with _swallow('Could not migrate loop on compression: %s'):
        from hermes_cli.loops import migrate_loop_to_session
        migrate_loop_to_session(old_session_id, agent.session_id, reason='compression')
