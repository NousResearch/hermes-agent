"""SQLite manifest. Only application stamps, never SQLite's schema cookie.

Keys of each ladder are the first writers, in DATA order. Missing optional
families are not a negative marker for their enclosing store.
"""

import sqlite3
from collections.abc import Iterator

from hermes_upgrade.detect.shapes import (
    BASE,
    BOARD,
    DELIVERIES,
    EXECUTIONS,
    MEMORY,
    METRICS,
    NOTEPAD,
    RESPONSES,
    RUNS,
    SHARED,
    STATE,
    VERIFY,
    Shape,
    dated,
    number,
)
from hermes_upgrade.engine.versions import index_of

# state-schema.md, state-declared-schema. Require physical deltas even when
# the stamp changed. The 0.21.4 trigger and 1.0.0 trigger changed in place.
CORE = {
    BASE: (25, "sessions.id sessions.system_prompt_hash messages.id system_prompts state_meta"),
    "0.20.1": (25, "sessions.title_source sessions.last_read_at"),
    "0.20.2": (
        26,
        "sessions.hidden sessions.git_metadata_generation gateway_hygiene_state "
        "session_turn_leases idx_session_turn_leases_expires",
    ),
    "0.20.6": (26, "messages._compressed_summary"),
    "0.21.0": (26, "gateway_heartbeats"),
    "0.21.1": (
        30,
        "sessions.tool_names sessions.compression_recovery_deadline conversation_generations "
        "idx_sessions_effective_activity",
    ),
    "0.21.2": (
        30,
        "messages.display_order messages.display_identity idx_messages_display_page "
        "idx_messages_display_identity idx_messages_display_backfill messages_display_order_insert "
        "messages_display_identity_update messages_display_identity_delete "
        "messages_display_visibility_update",
    ),
    "0.21.4": (30, "sessions.transport_profile"),
    "0.21.5": (30, "idx_sessions_tool_names"),
    "0.21.6": (
        31,
        "messages.message_uid messages.absorbed_message_uids messages.tool_call_uid "
        "messages.tool_call_uids sessions.created_source sessions.auto_archived "
        "sessions.compression_overload_streak idx_messages_session_uid messages_message_uid_insert",
    ),
    "0.22.1": (
        31,
        "sessions.runtime_revision sessions.runtime_generation async_delegations.owner_execution_id "
        "runtime_epoch session_admissions worker_executions worker_receipts "
        "session_admissions_pending idx_worker_executions_session_status "
        "sessions_runtime_ledger_delete_guard",
    ),
    "0.22.3": (
        32,
        "sessions.transcript_revision idx_session_admissions_cron_request "
        "idx_sessions_local_created_started messages_transcript_revision_update",
    ),
    "0.23.1": (33, "messages_display_revision_update"),
    "0.23.2": (33, "sessions.prompt_cache_clock resumable_subagents"),
    "0.23.6": (
        34,
        "idx_sessions_model_config_key_live sessions_list_revision_insert "
        "sessions_list_revision_delete sessions_list_revision_update",
    ),
    "1.0.0": (
        35,
        "sessions.project_id idx_sessions_project_id idx_state_meta_local_lineage "
        "idx_state_meta_local_policy_target idx_state_meta_local_target",
    ),
}

# gateway.md: authority and policy open separately. A transcript stamp is
# per room, not evidence that a sibling's projection was replayed.
AUTHORITY = {
    "0.21.0": "hosted_rooms.room_id hosted_room_events idx_hosted_room_events_cursor",
    "0.22.7": "idx_hosted_room_events_kind",
    "0.23.1": "hosted_room_owed_revokes",
}
POLICY = {
    "0.21.0": "hosted_room_policy_transcript_state.schema_version",
    "0.22.1": "idx_hosted_room_user_thread",
    "0.22.6": "hosted_room_policy_capacity",
}
TRANSCRIPT = {"0.21.0": 1, "0.22.1": 4, "0.23.1": 5}

# kanban.md, cron.md and other-stores.md: a CHECK change is as significant
# as an ADD COLUMN. Empty files created by _connect have no tables to date.
LADDERS = {
    BOARD: {
        BASE: "tasks.id task_events.id kanban_notify_subs.last_event_id",
        "0.20.1": "kanban_notify_subs.delivery_mode kanban_notify_subs.user_id_alt",
        "0.21.1": "tasks.completion_contract kanban_notify_subs.last_ping_event_id",
        "0.21.4": "tasks.worker_started_at task_runs.worker_started_at",
        "1.0.0": "tasks.scheduled_until idx_events_non_heartbeat",
    },
    EXECUTIONS: {
        BASE: "executions.id executions.status",
        "0.20.6": "cron_incidents",
        "0.21.1": "executions.handoff_pending executions.scheduled_instant idx_executions_occurrence",
        "0.21.2": "executions.delivery_outcome",
        "0.21.4": "cron_incidents.alerted_at",
        "0.21.6": "executions.progress_at",
        "0.22.6": "executions:'missed'",
    },
    NOTEPAD: {"0.20.1": "cron_notepad.job_id cron_notepad.key cron_notepad.value cron_notepad.updated_at"},
    DELIVERIES: {
        "0.21.1": "deliveries.for_failure delivery_tombstones.terminal_status",
        "0.21.4": "deliveries:'suppressed' delivery_tombstones:'suppressed'",
    },
    METRICS: {
        BASE: "counter_aggregates.metric_name package_outbox telemetry_state",
        "0.20.1": "counter_aggregates.os_family counter_aggregates.architecture "
        "counter_aggregates.install_method",
        "0.21.1": "consent_marks send_consent_windows package_outbox.sent_at package_outbox.send_state "
        "package_outbox.send_attempts package_outbox.next_attempt_at package_outbox.last_error "
        "package_outbox.sent_install_id package_outbox.claim_token",
    },
    RESPONSES: {
        BASE: "responses.response_id conversations.name",
        "0.22.1": "response_admissions response_keys.settled_at response_keys.response_id "
        "response_output_order response_keys_settled response_keys_response",
    },
    RUNS: {"0.21.0": "run_idempotency.run_id run_idempotency.acknowledged_at run_idempotency_run_id"},
    VERIFY: {BASE: "meta verification_events verification_state idx_verification_events_session_root"},
    MEMORY: {BASE: "facts.hrr_vector entities fact_entities memory_banks"},
    "projects.db": {BASE: "projects.slug project_folders project_meta discovered_repos"},
    "gateway/discord_message_recovery.db": {
        BASE: "discord_messages discord_recovery_cursors discord_recovery_scans"
    },
    "retaindb_queue.db": {BASE: "pending.messages_json pending.user_id"},
}


class AmbiguousStamp(ValueError):
    """Rows that claim to stamp the same datum disagree."""


class BadStamp(ValueError):
    """A present stamp is not a supported numeric value."""


def _stamp(rows: Iterator[tuple]) -> int | None:
    values = set()
    for (raw,) in rows:
        parsed = number(raw)
        # Equal parsed stamps agree; malformed rows must not mask a valid one.
        values.add((int, parsed) if parsed is not None else (type(raw), raw))
    if len(values) > 1:
        raise AmbiguousStamp
    kind, value = next(iter(values), (None, None))
    if kind is not None and kind is not int:
        raise BadStamp
    return value


class Schema:
    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self.sql = {
            name: sql.lower()
            for name, sql in db.execute(
                "SELECT name,sql FROM sqlite_schema WHERE sql IS NOT NULL AND name NOT GLOB 'sqlite_*'"
            )
        }
        self.columns = {}

    def info(self, table: str) -> dict:
        if table not in self.columns:
            self.columns[table] = {
                r[1]: r for r in self.db.execute("SELECT * FROM pragma_table_info(?)", (table,))
            }
        return self.columns[table]

    def pk(self, table: str) -> list[str]:
        return [v for _, v in sorted((r[5], r[1]) for r in self.info(table).values() if r[5])]

    def has(self, fields: str) -> bool:
        for field in fields.split():
            table, _, token = field.partition(":")
            name, _, column = table.partition(".")
            if (
                name not in self.sql
                or token not in self.sql[name]
                or (column and column not in self.info(name))
            ):
                return False
        return True

    def value(self, table: str, key: str) -> int | None:
        if table not in self.sql:
            return None
        return _stamp(self.db.execute(f"SELECT value FROM {table} WHERE key=?", (key,)))

    def main_stamp(self, kind: str) -> int | None:
        """The primary numeric stamp, independent of ancillary state or hosted projections."""
        if kind == STATE and "schema_version" in self.sql:
            return _stamp(self.db.execute("SELECT version FROM schema_version"))
        if kind in (METRICS, VERIFY):
            return self.value("telemetry_state" if kind == METRICS else "meta", "schema_version")
        return None

    @staticmethod
    def stamp_level(kind: str, stamp: int) -> str | None:
        """The first release independently proved by a supported primary stamp."""
        if kind == STATE:
            return next((target for target, (value, _) in CORE.items() if stamp == value), None)
        if kind == METRICS and stamp == 2:
            return '0.20.1'
        return BASE if stamp == 1 and kind in (METRICS, VERIFY) else None

    def core(self) -> Shape:
        stamp = self.main_stamp(STATE)
        if (stamp or 0) > 35:
            return Shape(status="newer")
        if stamp is not None and stamp < 25:
            return Shape(status="older")
        level = None
        for target, (required, fields) in CORE.items():
            if (stamp is not None and stamp < required) or not self.has(fields):
                break
            if (
                target == "0.21.4"
                and "new.role is not old.role" not in self.sql["messages_display_identity_update"]
            ):
                break
            if target == "1.0.0" and "project_id" not in self.sql["sessions_list_revision_update"]:
                break
            level = target
        return dated(level, CORE) if level else Shape()

    def ancillary_stamps(self, path: str) -> Iterator[tuple[str, Shape]]:
        """Record each unusable or future keyed stamp without replacing the main evidence."""
        for name in ("fts_storage_version", "telegram_dm_topic_schema_version"):
            key = f"{path}#state_meta.{name}"
            try:
                value = self.value("state_meta", name)
            except AmbiguousStamp:
                yield key, Shape(status="ambiguous-stamp")
            except (BadStamp, sqlite3.Error):
                yield key, Shape()
            else:
                if value is not None and value > 3:
                    yield key, Shape(status="newer")

    def old_board(self) -> bool:
        tasks = self.info("tasks")
        if any(
            a in tasks and b not in tasks
            for a, b in [
                ("spawn_failures", "consecutive_failures"),
                ("last_spawn_error", "last_failure_error"),
            ]
        ):
            return True
        for table in ("task_events", "task_comments", "task_runs", "kanban_notify_subs"):
            key = "last_event_id" if table == "kanban_notify_subs" else "id"
            col = self.info(table).get(key)
            if col and col[2].upper() == "TEXT" and (key != "id" or col[5]):
                return True
        return False

    def ordinary(self, kind: str) -> Shape:
        if not self.sql:
            return Shape(status="undated")
        if kind == BOARD and self.old_board():
            return Shape(status="older")
        if kind == MEMORY and self.has("facts entities fact_entities") and not self.has("facts.hrr_vector"):
            return Shape(status="older")
        if kind == NOTEPAD and self.pk("cron_notepad") != ["job_id", "key"]:
            return Shape()
        if kind in (METRICS, VERIFY):
            stamp = self.value("telemetry_state" if kind == METRICS else "meta", "schema_version")
            if stamp is not None and stamp > (2 if kind == METRICS else 1):
                return Shape(status="newer")
            if stamp is not None and stamp < 1:
                return Shape()
            if kind == METRICS and stamp is not None:
                pk = ["period_start", "metric_name", "hermes_version"]
                if stamp == 2:
                    pk.extend(["os_family", "architecture", "install_method"])
                if self.pk("counter_aggregates") != [*pk, "dimensions_json"]:
                    return Shape()
        ladder = LADDERS[kind]
        level = None
        for release, fields in ladder.items():
            if not self.has(fields):
                break
            level = release
        return dated(level, ladder) if level else Shape()

    @staticmethod
    def authority_changes(path: str) -> dict[str, str]:
        changes = dict(AUTHORITY)
        if path == SHARED:
            changes["0.21.4"] = "hosted_room_legacy_imports.source"
        return changes

    def work_level(self) -> str | None:
        # gateway.md rooms-work-authority-v3: pending tables survive the
        # cutover. Check the installed body, not the absence of pending.
        work = "hosted_room_work_records_source"
        if not self.has(f"{work}.producer_gateway_id {work}.producer_epoch"):
            return None
        body = self.sql.get("trg_work_authority_transition_v3", "")
        if (
            work in body
            and "historical" in body
            and "hosted_room_work_records_pending" not in body
            and "trg_work_authority_transition_v2" not in self.sql
        ):
            return "1.0.1"
        return "0.22.1"

    def hosted(self, path: str, *, check_missing: bool = False) -> Iterator[tuple[str, Shape]]:
        """Date per-room transcripts; with unknown DDL, require a stamp for materialized rooms."""
        if level := self.work_level():
            yield f"{path}:hosted_room_work_records_source", dated(level, ("0.22.1", "1.0.1"))
        if path == STATE and "delivery_obligations" in self.sql:
            # Gateway sweeps are independent of core state migrations. A
            # current session schema says nothing about a dormant ledger.
            level = "0.20.6" if self.has("delivery_obligations.adapter_profile") else BASE
            yield "state.db:delivery_obligations", dated(level, (BASE, "0.20.6"))
        if self.has("hosted_rooms.room_id"):
            changes = self.authority_changes(path)
            levels = [release for release, fields in changes.items() if self.has(fields)]
            if levels:
                yield f"{path}:hosted_rooms", dated(max(levels, key=index_of), sorted(changes, key=index_of))
        policy = "hosted_room_policy_transcript_state"
        materialized = set()
        transcript = 'hosted_room_policy_transcript'
        if (check_missing or policy in self.sql) and self.has(f'{transcript}.room_id'):
            materialized = {room for (room,) in self.db.execute(
                f'SELECT DISTINCT room_id FROM {transcript}'
            ) if isinstance(room, str) and room}
        rooms = {}
        if policy in self.sql:
            if not self.sql[policy].startswith('create table ') or not self.has(
                f"{policy}.room_id {policy}.schema_version"
            ):
                for room in sorted(materialized):
                    yield f'{path}#{room}', Shape(status='unusable-stamp-structure')
                if not materialized:
                    yield f'{path}#{policy}', Shape(status='unusable-stamp-structure')
                return
            for room, raw in self.db.execute(f"SELECT room_id,schema_version FROM {policy}"):
                if isinstance(room, str) and room:
                    rooms.setdefault(room, []).append((raw,))
        if check_missing:
            for room in sorted(materialized - rooms.keys()):
                yield f'{path}#{room}', Shape(status='unrecognised')
        for room, versions in rooms.items():
            key = f"{path}#{room}"
            try:
                stamp = _stamp(iter(versions))
            except AmbiguousStamp:
                yield key, Shape(status="ambiguous-stamp")
                continue
            except BadStamp:
                yield key, Shape()
                continue
            if stamp is not None and stamp > 5:
                yield key, Shape(status="newer")
            elif stamp in TRANSCRIPT.values() and self.has("hosted_room_policy_transcript"):
                yield key, dated(next(r for r, n in TRANSCRIPT.items() if stamp == n), TRANSCRIPT)
            else:
                yield key, Shape()

    def main(self, path: str) -> Shape:
        core = self.core() if path == STATE else Shape()
        if core.status in ("older", "newer"):
            return core
        if not self.has("hosted_rooms.room_id"):
            return core
        # Retain the legacy physical-path evidence for existing bindings. The
        # authority-only row above excludes both core and independently opened children.
        changes = self.authority_changes(path)
        if "hosted_room_policy_transcript_state" in self.sql:
            changes.update(POLICY)
        levels = [r for r, fields in changes.items() if self.has(fields)]
        if level := self.work_level():
            levels.append(level)
            changes["0.22.1"] = "hosted_room_work_records_source"
            changes["1.0.1"] = "trg_work_authority_transition_v3"
        if core.level:
            levels.append(core.level)
        if not levels:
            return Shape()
        return dated(max(levels, key=index_of), sorted(set(core.milestones) | changes.keys(), key=index_of))
