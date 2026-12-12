"""Union of known application objects, including optional and retired families.

Extra objects can be local extensions, not evidence of a later release.
Never apply this inventory to SDK-owned DBs.
"""

from hermes_upgrade.detect.shapes import BOARD, EXECUTIONS, MEMORY, METRICS, SHARED, STATE
from hermes_upgrade.detect.stores import CORE, LADDERS

_HOSTED = """
    hosted_rooms hosted_room_events hosted_room_links hosted_room_owed_revokes hosted_room_peer_reservations
    hosted_room_policy_capacity hosted_room_policy_cursors hosted_room_policy_events
    hosted_room_policy_publications hosted_room_policy_threads hosted_room_policy_transcript
    hosted_room_policy_transcript_state hosted_room_policy_watermarks hosted_room_remote_runs
    hosted_room_retired_ids hosted_room_revoked_grants
    idx_hosted_room_events_cursor idx_hosted_room_events_kind
    idx_hosted_room_policy_events_active idx_hosted_room_policy_pending idx_hosted_room_user_thread
    hosted_room_legacy_imports hosted_room_gateway_handoffs hosted_room_driver_leases hosted_room_driver_tasks
    idx_hosted_room_driver_tasks_status hosted_room_replicas hosted_room_replica_events
    hosted_room_router_claims
    hosted_room_attachment_blobs hosted_room_attachments idx_hosted_room_attachments_room_state
    idx_hosted_room_attachments_expiry idx_hosted_room_attachments_event hosted_room_work_records_source
    hosted_room_work_records_invalid hosted_room_work_records_pending hosted_room_work_records_target
"""
_EXTRA = {
    SHARED: _HOSTED,
    STATE: _HOSTED
    + """
        schema_version async_delegations compression_locks gateway_routing session_model_usage
        idx_async_delegations_delivery idx_compression_locks_expires idx_messages_active_null
        idx_messages_assistant_calls_by_session idx_messages_platform_msg_id idx_messages_session
        idx_messages_session_active idx_messages_session_id
        idx_session_model_usage_model idx_session_model_usage_session
        idx_sessions_gateway_peer idx_sessions_handoff_state idx_sessions_parent
        idx_sessions_session_key idx_sessions_source idx_sessions_source_id idx_sessions_started
        idx_sessions_system_prompt_hash idx_sessions_title_unique delivery_obligations telegram_dm_topic_mode
        telegram_dm_topic_bindings idx_telegram_dm_topic_bindings_session idx_telegram_dm_topic_bindings_user
    """,
    BOARD: """
        task_attachments task_comments task_links idx_attachments_task idx_comments_task idx_events_run
        idx_events_task idx_links_child idx_links_parent idx_notify_task idx_runs_status idx_runs_task
        idx_tasks_assignee_status idx_tasks_idempotency idx_tasks_session_id idx_tasks_status idx_tasks_tenant
    """,
    EXECUTIONS: "idx_cron_incidents_job idx_cron_incidents_state idx_executions_job_claimed "
    "idx_executions_status_claimed",
    METRICS: "counter_aggregates_v1",
    MEMORY: "facts_ad facts_ai facts_au idx_entities_name idx_facts_category idx_facts_trust",
    "projects.db": "idx_project_folders_path",
}


def _names(kind: str) -> set[str]:
    names = set(_EXTRA.get(kind, "").split())
    declarations = [s for _, s in CORE.values()] if kind == STATE else LADDERS.get(kind, {}).values()
    for spec in declarations:
        names.update(field.split(".")[0].split(":")[0] for field in spec.split())
    for family in {
        STATE: ("messages_fts", "messages_fts_trigram", "messages_fts_cjk"),
        MEMORY: ("facts_fts",),
    }.get(kind, ()):
        names.update(
            family + suffix
            for suffix in (
                "",
                "_content",
                "_data",
                "_idx",
                "_docsize",
                "_config",
                "_src",
                "_insert",
                "_delete",
                "_update",
            )
        )
    return names


KNOWN = {k: _names(k) for k in (STATE, SHARED, *LADDERS)}


def unrecognised(kind: str, sql: dict[str, str]) -> tuple[str, ...]:
    extras = sql.keys() - KNOWN[kind]
    if kind in (STATE, SHARED):
        extras = {
            n
            for n in extras
            if not n.startswith(("fts_v22_trash_", "trg_work_", "trg_hosted_room_work_records_"))
        }
    return tuple(sorted(extras))


def future(kind: str, sql: dict[str, str]) -> bool:
    """Object names alone cannot prove a later release."""
    return False
