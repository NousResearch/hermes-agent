# Actual settle calls

Union of tagged direct release calls recorded during real passes plus profile/cleanup traces of disposable settled-stage reopens. SOURCE positions are function/decorator starting lines. Missing alternative names are not failed conversions. Internal exceptions caught entirely by the release are not visible at the driver boundary.

## 0.20.0 (v2026.8.3)

- agent.verification_evidence:_connect — `v2026.8.3:agent/verification_evidence.py:63`
- cron.executions:_connect — `v2026.8.3:cron/executions.py:27`
- gateway.platforms.api_server:ResponseStore.__init__ — `v2026.8.3:gateway/platforms/api_server.py:780`
- gateway.platforms.api_server:ResponseStore.close — `v2026.8.3:gateway/platforms/api_server.py:924`
- hermes_cli.config:migrate_config — `v2026.8.3:hermes_cli/config.py:2150`
- hermes_cli.kanban_db:connect — `v2026.8.3:hermes_cli/kanban_db.py:2149`
- hermes_cli.kanban_db:init_db — `v2026.8.3:hermes_cli/kanban_db.py:2296`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v2026.8.3:hermes_cli/observability/shared_metrics.py:46`
- hermes_cli.projects_db:connect — `v2026.8.3:hermes_cli/projects_db.py:155`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v2026.8.3:hermes_cli/sqlite_safe_read.py:154`
- hermes_state:SessionDB.__init__ — `v2026.8.3:hermes_state.py:1906`
- hermes_state:SessionDB.close — `v2026.8.3:hermes_state.py:2716`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v2026.8.3:hermes_state_search.py:270`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v2026.8.3:hermes_state_search.py:82`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v2026.8.3:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v2026.8.3:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: cron.delivery_queue:_connect, cron.delivery_queue:_transaction, cron.incidents:_connect, cron.notepad:_connect, gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint, gateway.platforms.api_server_response_store:ResponseStore, gateway.platforms.api_server_run_idempotency:RunIdempotencyStore, hermes_cli.left_core_migration.migrate:_pending, hermes_cli.left_core_migration:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: hosted rooms: surface absent
Escaped exceptions: none recorded

## 0.20.1 (v2026.8.13)

- agent.verification_evidence:_connect — `v2026.8.13:agent/verification_evidence.py:63`
- cron.executions:_connect — `v2026.8.13:cron/executions.py:27`
- cron.notepad:_connect — `v2026.8.13:cron/notepad.py:41`
- gateway.platforms.api_server:ResponseStore.__init__ — `v2026.8.13:gateway/platforms/api_server.py:829`
- gateway.platforms.api_server:ResponseStore.close — `v2026.8.13:gateway/platforms/api_server.py:973`
- hermes_cli.config:migrate_config — `v2026.8.13:hermes_cli/config.py:2217`
- hermes_cli.kanban_db:connect — `v2026.8.13:hermes_cli/kanban_db.py:2307`
- hermes_cli.kanban_db:init_db — `v2026.8.13:hermes_cli/kanban_db.py:2464`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v2026.8.13:hermes_cli/observability/shared_metrics.py:50`
- hermes_cli.projects_db:connect — `v2026.8.13:hermes_cli/projects_db.py:155`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v2026.8.13:hermes_cli/sqlite_safe_read.py:154`
- hermes_state:SessionDB.__init__ — `v2026.8.13:hermes_state.py:2797`
- hermes_state:SessionDB.close — `v2026.8.13:hermes_state.py:3916`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v2026.8.13:hermes_state_search.py:345`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v2026.8.13:hermes_state_search.py:96`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v2026.8.13:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v2026.8.13:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: cron.delivery_queue:_connect, cron.delivery_queue:_transaction, cron.incidents:_connect, gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint, gateway.platforms.api_server_response_store:ResponseStore, gateway.platforms.api_server_run_idempotency:RunIdempotencyStore, hermes_cli.left_core_migration.migrate:_pending, hermes_cli.left_core_migration:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: hosted rooms: surface absent
Escaped exceptions: none recorded

## 0.20.2 (v2026.8.16)

- agent.verification_evidence:_connect — `v2026.8.16:agent/verification_evidence.py:67`
- cron.executions:_connect — `v2026.8.16:cron/executions.py:30`
- cron.notepad:_connect — `v2026.8.16:cron/notepad.py:41`
- gateway.platforms.api_server:ResponseStore.__init__ — `v2026.8.16:gateway/platforms/api_server.py:829`
- gateway.platforms.api_server:ResponseStore.close — `v2026.8.16:gateway/platforms/api_server.py:973`
- hermes_cli.config:migrate_config — `v2026.8.16:hermes_cli/config.py:2255`
- hermes_cli.kanban_db:connect — `v2026.8.16:hermes_cli/kanban_db.py:2327`
- hermes_cli.kanban_db:init_db — `v2026.8.16:hermes_cli/kanban_db.py:2501`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v2026.8.16:hermes_cli/observability/shared_metrics.py:50`
- hermes_cli.projects_db:connect — `v2026.8.16:hermes_cli/projects_db.py:155`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v2026.8.16:hermes_cli/sqlite_safe_read.py:154`
- hermes_state:SessionDB.__del__ — `v2026.8.16:hermes_state.py:4367`
- hermes_state:SessionDB.__init__ — `v2026.8.16:hermes_state.py:3191`
- hermes_state:SessionDB.close — `v2026.8.16:hermes_state.py:4318`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v2026.8.16:hermes_state_search.py:345`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v2026.8.16:hermes_state_search.py:96`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v2026.8.16:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v2026.8.16:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: cron.delivery_queue:_connect, cron.delivery_queue:_transaction, cron.incidents:_connect, gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint, gateway.platforms.api_server_response_store:ResponseStore, gateway.platforms.api_server_run_idempotency:RunIdempotencyStore, hermes_cli.left_core_migration.migrate:_pending, hermes_cli.left_core_migration:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: hosted rooms: surface absent
Escaped exceptions: none recorded

## 0.20.3 (v2026.8.16.2)

- agent.verification_evidence:_connect — `v2026.8.16.2:agent/verification_evidence.py:67`
- cron.executions:_connect — `v2026.8.16.2:cron/executions.py:30`
- cron.notepad:_connect — `v2026.8.16.2:cron/notepad.py:41`
- gateway.platforms.api_server:ResponseStore.__init__ — `v2026.8.16.2:gateway/platforms/api_server.py:829`
- gateway.platforms.api_server:ResponseStore.close — `v2026.8.16.2:gateway/platforms/api_server.py:973`
- hermes_cli.config:migrate_config — `v2026.8.16.2:hermes_cli/config.py:2255`
- hermes_cli.kanban_db:connect — `v2026.8.16.2:hermes_cli/kanban_db.py:2327`
- hermes_cli.kanban_db:init_db — `v2026.8.16.2:hermes_cli/kanban_db.py:2501`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v2026.8.16.2:hermes_cli/observability/shared_metrics.py:50`
- hermes_cli.projects_db:connect — `v2026.8.16.2:hermes_cli/projects_db.py:155`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v2026.8.16.2:hermes_cli/sqlite_safe_read.py:154`
- hermes_state:SessionDB.__del__ — `v2026.8.16.2:hermes_state.py:4433`
- hermes_state:SessionDB.__init__ — `v2026.8.16.2:hermes_state.py:3222`
- hermes_state:SessionDB.close — `v2026.8.16.2:hermes_state.py:4387`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v2026.8.16.2:hermes_state_search.py:345`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v2026.8.16.2:hermes_state_search.py:96`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v2026.8.16.2:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v2026.8.16.2:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: cron.delivery_queue:_connect, cron.delivery_queue:_transaction, cron.incidents:_connect, gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint, gateway.platforms.api_server_response_store:ResponseStore, gateway.platforms.api_server_run_idempotency:RunIdempotencyStore, hermes_cli.left_core_migration.migrate:_pending, hermes_cli.left_core_migration:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: hosted rooms: surface absent
Escaped exceptions: none recorded

## 0.20.4 (v2026.8.18)

- agent.verification_evidence:_connect — `v2026.8.18:agent/verification_evidence.py:67`
- cron.executions:_connect — `v2026.8.18:cron/executions.py:30`
- cron.notepad:_connect — `v2026.8.18:cron/notepad.py:41`
- gateway.platforms.api_server:ResponseStore.__init__ — `v2026.8.18:gateway/platforms/api_server.py:829`
- gateway.platforms.api_server:ResponseStore.close — `v2026.8.18:gateway/platforms/api_server.py:973`
- hermes_cli.config:migrate_config — `v2026.8.18:hermes_cli/config.py:2263`
- hermes_cli.kanban_db:connect — `v2026.8.18:hermes_cli/kanban_db.py:2327`
- hermes_cli.kanban_db:init_db — `v2026.8.18:hermes_cli/kanban_db.py:2501`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v2026.8.18:hermes_cli/observability/shared_metrics.py:50`
- hermes_cli.projects_db:connect — `v2026.8.18:hermes_cli/projects_db.py:155`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v2026.8.18:hermes_cli/sqlite_safe_read.py:154`
- hermes_state:SessionDB.__del__ — `v2026.8.18:hermes_state.py:4433`
- hermes_state:SessionDB.__init__ — `v2026.8.18:hermes_state.py:3222`
- hermes_state:SessionDB.close — `v2026.8.18:hermes_state.py:4387`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v2026.8.18:hermes_state_search.py:345`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v2026.8.18:hermes_state_search.py:96`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v2026.8.18:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v2026.8.18:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: cron.delivery_queue:_connect, cron.delivery_queue:_transaction, cron.incidents:_connect, gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint, gateway.platforms.api_server_response_store:ResponseStore, gateway.platforms.api_server_run_idempotency:RunIdempotencyStore, hermes_cli.left_core_migration.migrate:_pending, hermes_cli.left_core_migration:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: hosted rooms: surface absent
Escaped exceptions: none recorded

## 0.20.5 (v2026.8.19)

- agent.verification_evidence:_connect — `v2026.8.19:agent/verification_evidence.py:67`
- cron.executions:_connect — `v2026.8.19:cron/executions.py:30`
- cron.notepad:_connect — `v2026.8.19:cron/notepad.py:41`
- gateway.platforms.api_server:ResponseStore.__init__ — `v2026.8.19:gateway/platforms/api_server.py:837`
- gateway.platforms.api_server:ResponseStore.close — `v2026.8.19:gateway/platforms/api_server.py:981`
- hermes_cli.config:migrate_config — `v2026.8.19:hermes_cli/config.py:2295`
- hermes_cli.kanban_db:connect — `v2026.8.19:hermes_cli/kanban_db.py:2327`
- hermes_cli.kanban_db:init_db — `v2026.8.19:hermes_cli/kanban_db.py:2501`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v2026.8.19:hermes_cli/observability/shared_metrics.py:50`
- hermes_cli.projects_db:connect — `v2026.8.19:hermes_cli/projects_db.py:155`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v2026.8.19:hermes_cli/sqlite_safe_read.py:154`
- hermes_state:SessionDB.__del__ — `v2026.8.19:hermes_state.py:4433`
- hermes_state:SessionDB.__init__ — `v2026.8.19:hermes_state.py:3222`
- hermes_state:SessionDB.close — `v2026.8.19:hermes_state.py:4387`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v2026.8.19:hermes_state_search.py:345`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v2026.8.19:hermes_state_search.py:96`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v2026.8.19:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v2026.8.19:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: cron.delivery_queue:_connect, cron.delivery_queue:_transaction, cron.incidents:_connect, gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint, gateway.platforms.api_server_response_store:ResponseStore, gateway.platforms.api_server_run_idempotency:RunIdempotencyStore, hermes_cli.left_core_migration.migrate:_pending, hermes_cli.left_core_migration:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: hosted rooms: surface absent
Escaped exceptions: none recorded

## 0.20.6 (v2026.8.27)

- agent.verification_evidence:_connect — `v2026.8.27:agent/verification_evidence.py:67`
- cron.executions:_connect — `v2026.8.27:cron/executions.py:30`
- cron.incidents:_connect — `v2026.8.27:cron/incidents.py:55`
- cron.notepad:_connect — `v2026.8.27:cron/notepad.py:41`
- gateway.platforms.api_server:ResponseStore.__init__ — `v2026.8.27:gateway/platforms/api_server.py:957`
- gateway.platforms.api_server:ResponseStore.close — `v2026.8.27:gateway/platforms/api_server.py:1101`
- hermes_cli.config:migrate_config — `v2026.8.27:hermes_cli/config.py:2340`
- hermes_cli.kanban_db:connect — `v2026.8.27:hermes_cli/kanban_db.py:2327`
- hermes_cli.kanban_db:init_db — `v2026.8.27:hermes_cli/kanban_db.py:2501`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v2026.8.27:hermes_cli/observability/shared_metrics.py:50`
- hermes_cli.projects_db:connect — `v2026.8.27:hermes_cli/projects_db.py:155`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v2026.8.27:hermes_cli/sqlite_safe_read.py:154`
- hermes_state:SessionDB.__del__ — `v2026.8.27:hermes_state.py:5489`
- hermes_state:SessionDB.__init__ — `v2026.8.27:hermes_state.py:4174`
- hermes_state:SessionDB.close — `v2026.8.27:hermes_state.py:5443`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v2026.8.27:hermes_state_search.py:346`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v2026.8.27:hermes_state_search.py:97`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v2026.8.27:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v2026.8.27:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: cron.delivery_queue:_connect, cron.delivery_queue:_transaction, gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint, gateway.platforms.api_server_response_store:ResponseStore, gateway.platforms.api_server_run_idempotency:RunIdempotencyStore, hermes_cli.left_core_migration.migrate:_pending, hermes_cli.left_core_migration:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: hosted rooms: surface absent
Escaped exceptions: none recorded

## 0.21.0 (v2026.8.31)

- agent.verification_evidence:_connect — `v2026.8.31:agent/verification_evidence.py:67`
- cron.executions:_connect — `v2026.8.31:cron/executions.py:30`
- cron.incidents:_connect — `v2026.8.31:cron/incidents.py:55`
- cron.notepad:_connect — `v2026.8.31:cron/notepad.py:41`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v2026.8.31:gateway/hosted_room_policy_checkpoint.py:43`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v2026.8.31:gateway/hosted_room_policy_checkpoint.py:440`
- gateway.hosted_rooms:_connect — `v2026.8.31:gateway/hosted_rooms.py:1114`
- gateway.platforms.api_server:ResponseStore.__init__ — `v2026.8.31:gateway/platforms/api_server.py:962`
- gateway.platforms.api_server:ResponseStore.close — `v2026.8.31:gateway/platforms/api_server.py:1106`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v2026.8.31:gateway/platforms/api_server_run_idempotency.py:34`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v2026.8.31:gateway/platforms/api_server_run_idempotency.py:374`
- hermes_cli.config:migrate_config — `v2026.8.31:hermes_cli/config.py:2532`
- hermes_cli.kanban_db:connect — `v2026.8.31:hermes_cli/kanban_db.py:2338`
- hermes_cli.kanban_db:init_db — `v2026.8.31:hermes_cli/kanban_db.py:2512`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v2026.8.31:hermes_cli/observability/shared_metrics.py:50`
- hermes_cli.projects_db:connect — `v2026.8.31:hermes_cli/projects_db.py:155`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v2026.8.31:hermes_cli/sqlite_safe_read.py:154`
- hermes_state:SessionDB.__del__ — `v2026.8.31:hermes_state.py:6190`
- hermes_state:SessionDB.__init__ — `v2026.8.31:hermes_state.py:4807`
- hermes_state:SessionDB.close — `v2026.8.31:hermes_state.py:6144`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v2026.8.31:hermes_state_search.py:348`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v2026.8.31:hermes_state_search.py:99`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v2026.8.31:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v2026.8.31:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: cron.delivery_queue:_connect, cron.delivery_queue:_transaction, gateway.platforms.api_server_response_store:ResponseStore, hermes_cli.left_core_migration.migrate:_pending, hermes_cli.left_core_migration:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: none recorded

## 0.21.1 (v2026.9.7)

- agent.verification_evidence:_connect — `v2026.9.7:agent/verification_evidence.py:114`
- cron.delivery_queue:_transaction — `v2026.9.7:cron/delivery_queue.py:80`
- cron.executions:_connect — `v2026.9.7:cron/executions.py:36`
- cron.incidents:_connect — `v2026.9.7:cron/incidents.py:55`
- cron.notepad:_connect — `v2026.9.7:cron/notepad.py:37`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v2026.9.7:gateway/hosted_room_policy_checkpoint.py:106`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v2026.9.7:gateway/hosted_room_policy_checkpoint.py:279`
- gateway.hosted_rooms_common:connect — `v2026.9.7:gateway/hosted_rooms_common.py:105`
- gateway.platforms.api_server:ResponseStore.__init__ — `v2026.9.7:gateway/platforms/api_server.py:661`
- gateway.platforms.api_server:ResponseStore.close — `v2026.9.7:gateway/platforms/api_server.py:749`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v2026.9.7:gateway/platforms/api_server_run_idempotency.py:63`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v2026.9.7:gateway/platforms/api_server_run_idempotency.py:225`
- hermes_cli.config:migrate_config — `v2026.9.7:hermes_cli/config.py:1308`
- hermes_cli.kanban_db_connect:connect — `v2026.9.7:hermes_cli/kanban_db_connect.py:667`
- hermes_cli.kanban_db_connect:init_db — `v2026.9.7:hermes_cli/kanban_db_connect.py:753`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v2026.9.7:hermes_cli/observability/shared_metrics.py:176`
- hermes_cli.projects_db:connect — `v2026.9.7:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v2026.9.7:hermes_cli/sqlite_safe_read.py:96`
- hermes_state:SessionDB.__del__ — `v2026.9.7:hermes_state.py:1177`
- hermes_state:SessionDB.__init__ — `v2026.9.7:hermes_state.py:420`
- hermes_state:SessionDB.close — `v2026.9.7:hermes_state.py:1125`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v2026.9.7:hermes_state_search.py:191`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v2026.9.7:hermes_state_search.py:186`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v2026.9.7:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v2026.9.7:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: cron.delivery_queue:_connect, gateway.platforms.api_server_response_store:ResponseStore, hermes_cli.left_core_migration.migrate:_pending, hermes_cli.left_core_migration:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: none recorded

## 0.21.2 (v2026.9.11)

- agent.verification_evidence:_connect — `v2026.9.11:agent/verification_evidence.py:122`
- cron.delivery_queue:_transaction — `v2026.9.11:cron/delivery_queue.py:80`
- cron.executions:_connect — `v2026.9.11:cron/executions.py:36`
- cron.incidents:_connect — `v2026.9.11:cron/incidents.py:55`
- cron.notepad:_connect — `v2026.9.11:cron/notepad.py:37`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v2026.9.11:gateway/hosted_room_policy_checkpoint.py:106`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v2026.9.11:gateway/hosted_room_policy_checkpoint.py:279`
- gateway.hosted_rooms_common:connect — `v2026.9.11:gateway/hosted_rooms_common.py:105`
- gateway.platforms.api_server:ResponseStore.__init__ — `v2026.9.11:gateway/platforms/api_server.py:682`
- gateway.platforms.api_server:ResponseStore.close — `v2026.9.11:gateway/platforms/api_server.py:770`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v2026.9.11:gateway/platforms/api_server_run_idempotency.py:63`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v2026.9.11:gateway/platforms/api_server_run_idempotency.py:225`
- hermes_cli.config:migrate_config — `v2026.9.11:hermes_cli/config.py:1282`
- hermes_cli.kanban_db_connect:connect — `v2026.9.11:hermes_cli/kanban_db_connect.py:667`
- hermes_cli.kanban_db_connect:init_db — `v2026.9.11:hermes_cli/kanban_db_connect.py:753`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v2026.9.11:hermes_cli/observability/shared_metrics.py:176`
- hermes_cli.projects_db:connect — `v2026.9.11:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v2026.9.11:hermes_cli/sqlite_safe_read.py:96`
- hermes_state:SessionDB.__del__ — `v2026.9.11:hermes_state.py:1351`
- hermes_state:SessionDB.__init__ — `v2026.9.11:hermes_state.py:430`
- hermes_state:SessionDB.close — `v2026.9.11:hermes_state.py:1288`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v2026.9.11:hermes_state_search.py:193`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v2026.9.11:hermes_state_search.py:188`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v2026.9.11:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v2026.9.11:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: cron.delivery_queue:_connect, gateway.platforms.api_server_response_store:ResponseStore, hermes_cli.left_core_migration.migrate:_pending, hermes_cli.left_core_migration:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: none recorded

## 0.21.3 (v2026.9.14)

- agent.verification_evidence:_connect — `v2026.9.14:agent/verification_evidence.py:121`
- cron.delivery_queue:_connect — `v2026.9.14:cron/delivery_queue.py:112`
- cron.executions:_connect — `v2026.9.14:cron/executions.py:35`
- cron.incidents:_connect — `v2026.9.14:cron/incidents.py:54`
- cron.notepad:_connect — `v2026.9.14:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v2026.9.14:gateway/hosted_room_policy_checkpoint.py:106`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v2026.9.14:gateway/hosted_room_policy_checkpoint.py:282`
- gateway.hosted_rooms_common:connect — `v2026.9.14:gateway/hosted_rooms_common.py:105`
- gateway.platforms.api_server:ResponseStore.__init__ — `v2026.9.14:gateway/platforms/api_server.py:682`
- gateway.platforms.api_server:ResponseStore.close — `v2026.9.14:gateway/platforms/api_server.py:770`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v2026.9.14:gateway/platforms/api_server_run_idempotency.py:65`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v2026.9.14:gateway/platforms/api_server_run_idempotency.py:227`
- hermes_cli.config:migrate_config — `v2026.9.14:hermes_cli/config.py:1296`
- hermes_cli.kanban_db_connect:connect — `v2026.9.14:hermes_cli/kanban_db_connect.py:667`
- hermes_cli.kanban_db_connect:init_db — `v2026.9.14:hermes_cli/kanban_db_connect.py:753`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v2026.9.14:hermes_cli/observability/shared_metrics.py:176`
- hermes_cli.projects_db:connect — `v2026.9.14:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v2026.9.14:hermes_cli/sqlite_safe_read.py:96`
- hermes_state:SessionDB.__del__ — `v2026.9.14:hermes_state.py:1428`
- hermes_state:SessionDB.__init__ — `v2026.9.14:hermes_state.py:486`
- hermes_state:SessionDB.close — `v2026.9.14:hermes_state.py:1364`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v2026.9.14:hermes_state_search.py:201`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v2026.9.14:hermes_state_search.py:196`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v2026.9.14:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v2026.9.14:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: gateway.platforms.api_server_response_store:ResponseStore, hermes_cli.left_core_migration.migrate:_pending, hermes_cli.left_core_migration:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: none recorded

## 0.21.4 (v2026.9.21)

- agent.verification_evidence:_connect — `v2026.9.21:agent/verification_evidence.py:130`
- cron.delivery_queue:_connect — `v2026.9.21:cron/delivery_queue.py:137`
- cron.executions:_connect — `v2026.9.21:cron/executions.py:40`
- cron.incidents:_connect — `v2026.9.21:cron/incidents.py:58`
- cron.notepad:_connect — `v2026.9.21:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v2026.9.21:gateway/hosted_room_policy_checkpoint.py:106`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v2026.9.21:gateway/hosted_room_policy_checkpoint.py:282`
- gateway.hosted_rooms:_connect — `v2026.9.21:gateway/hosted_rooms.py:440`
- gateway.platforms.api_server:ResponseStore.__init__ — `v2026.9.21:gateway/platforms/api_server.py:709`
- gateway.platforms.api_server:ResponseStore.close — `v2026.9.21:gateway/platforms/api_server.py:797`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v2026.9.21:gateway/platforms/api_server_run_idempotency.py:65`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v2026.9.21:gateway/platforms/api_server_run_idempotency.py:227`
- hermes_cli.config:migrate_config — `v2026.9.21:hermes_cli/config.py:1332`
- hermes_cli.kanban_db_connect:connect — `v2026.9.21:hermes_cli/kanban_db_connect.py:668`
- hermes_cli.kanban_db_connect:init_db — `v2026.9.21:hermes_cli/kanban_db_connect.py:755`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v2026.9.21:hermes_cli/observability/shared_metrics.py:176`
- hermes_cli.projects_db:connect — `v2026.9.21:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v2026.9.21:hermes_cli/sqlite_safe_read.py:96`
- hermes_state:SessionDB.__del__ — `v2026.9.21:hermes_state.py:1502`
- hermes_state:SessionDB.__init__ — `v2026.9.21:hermes_state.py:537`
- hermes_state:SessionDB.close — `v2026.9.21:hermes_state.py:1437`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v2026.9.21:hermes_state_search.py:210`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v2026.9.21:hermes_state_search.py:205`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v2026.9.21:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v2026.9.21:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: gateway.platforms.api_server_response_store:ResponseStore, hermes_cli.left_core_migration.migrate:_pending, hermes_cli.left_core_migration:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: 
`0.20.0__0.21.4.log`
```
  File "<frozen importlib._bootstrap>", line 690, in _load_unlocked
  File "<frozen importlib._bootstrap_external>", line 940, in exec_module
  File "<frozen importlib._bootstrap>", line 241, in _call_with_frames_removed
  File "/src/gateway/platforms/api_server.py", line 142, in <module>
    from gateway.platforms.tcp_site import start_tcp_site
  File "/src/gateway/platforms/tcp_site.py", line 11, in <module>
    from aiohttp import web
ModuleNotFoundError: No module named 'aiohttp'
```
`0.20.1__0.21.4.log`
```
  File "<frozen importlib._bootstrap>", line 690, in _load_unlocked
  File "<frozen importlib._bootstrap_external>", line 940, in exec_module
  File "<frozen importlib._bootstrap>", line 241, in _call_with_frames_removed
  File "/src/gateway/platforms/api_server.py", line 142, in <module>
    from gateway.platforms.tcp_site import start_tcp_site
  File "/src/gateway/platforms/tcp_site.py", line 11, in <module>
    from aiohttp import web
ModuleNotFoundError: No module named 'aiohttp'
```
`0.20.2__0.21.4.log`
```
  File "<frozen importlib._bootstrap>", line 690, in _load_unlocked
  File "<frozen importlib._bootstrap_external>", line 940, in exec_module
  File "<frozen importlib._bootstrap>", line 241, in _call_with_frames_removed
  File "/src/gateway/platforms/api_server.py", line 142, in <module>
    from gateway.platforms.tcp_site import start_tcp_site
  File "/src/gateway/platforms/tcp_site.py", line 11, in <module>
    from aiohttp import web
ModuleNotFoundError: No module named 'aiohttp'
```
`0.20.3__0.21.4.log`
```
  File "<frozen importlib._bootstrap>", line 690, in _load_unlocked
  File "<frozen importlib._bootstrap_external>", line 940, in exec_module
  File "<frozen importlib._bootstrap>", line 241, in _call_with_frames_removed
  File "/src/gateway/platforms/api_server.py", line 142, in <module>
    from gateway.platforms.tcp_site import start_tcp_site
  File "/src/gateway/platforms/tcp_site.py", line 11, in <module>
    from aiohttp import web
ModuleNotFoundError: No module named 'aiohttp'
```
`0.20.4__0.21.4.log`
```
  File "<frozen importlib._bootstrap>", line 690, in _load_unlocked
  File "<frozen importlib._bootstrap_external>", line 940, in exec_module
  File "<frozen importlib._bootstrap>", line 241, in _call_with_frames_removed
  File "/src/gateway/platforms/api_server.py", line 142, in <module>
    from gateway.platforms.tcp_site import start_tcp_site
  File "/src/gateway/platforms/tcp_site.py", line 11, in <module>
    from aiohttp import web
ModuleNotFoundError: No module named 'aiohttp'
```
`0.20.5__0.21.4.log`
```
  File "<frozen importlib._bootstrap>", line 690, in _load_unlocked
  File "<frozen importlib._bootstrap_external>", line 940, in exec_module
  File "<frozen importlib._bootstrap>", line 241, in _call_with_frames_removed
  File "/src/gateway/platforms/api_server.py", line 142, in <module>
    from gateway.platforms.tcp_site import start_tcp_site
  File "/src/gateway/platforms/tcp_site.py", line 11, in <module>
    from aiohttp import web
ModuleNotFoundError: No module named 'aiohttp'
```
`0.20.6__0.21.4.log`
```
  File "<frozen importlib._bootstrap>", line 690, in _load_unlocked
  File "<frozen importlib._bootstrap_external>", line 940, in exec_module
  File "<frozen importlib._bootstrap>", line 241, in _call_with_frames_removed
  File "/src/gateway/platforms/api_server.py", line 142, in <module>
    from gateway.platforms.tcp_site import start_tcp_site
  File "/src/gateway/platforms/tcp_site.py", line 11, in <module>
    from aiohttp import web
ModuleNotFoundError: No module named 'aiohttp'
```
`0.21.0__0.21.4.log`
```
  File "<frozen importlib._bootstrap>", line 690, in _load_unlocked
  File "<frozen importlib._bootstrap_external>", line 940, in exec_module
  File "<frozen importlib._bootstrap>", line 241, in _call_with_frames_removed
  File "/src/gateway/platforms/api_server.py", line 142, in <module>
    from gateway.platforms.tcp_site import start_tcp_site
  File "/src/gateway/platforms/tcp_site.py", line 11, in <module>
    from aiohttp import web
ModuleNotFoundError: No module named 'aiohttp'
```
`0.21.1__0.21.4.log`
```
  File "<frozen importlib._bootstrap>", line 690, in _load_unlocked
  File "<frozen importlib._bootstrap_external>", line 940, in exec_module
  File "<frozen importlib._bootstrap>", line 241, in _call_with_frames_removed
  File "/src/gateway/platforms/api_server.py", line 142, in <module>
    from gateway.platforms.tcp_site import start_tcp_site
  File "/src/gateway/platforms/tcp_site.py", line 11, in <module>
    from aiohttp import web
ModuleNotFoundError: No module named 'aiohttp'
```
`0.21.2__0.21.4.log`
```
  File "<frozen importlib._bootstrap>", line 690, in _load_unlocked
  File "<frozen importlib._bootstrap_external>", line 940, in exec_module
  File "<frozen importlib._bootstrap>", line 241, in _call_with_frames_removed
  File "/src/gateway/platforms/api_server.py", line 142, in <module>
    from gateway.platforms.tcp_site import start_tcp_site
  File "/src/gateway/platforms/tcp_site.py", line 11, in <module>
    from aiohttp import web
ModuleNotFoundError: No module named 'aiohttp'
```
`0.21.3__0.21.4.log`
```
  File "<frozen importlib._bootstrap>", line 690, in _load_unlocked
  File "<frozen importlib._bootstrap_external>", line 940, in exec_module
  File "<frozen importlib._bootstrap>", line 241, in _call_with_frames_removed
  File "/src/gateway/platforms/api_server.py", line 142, in <module>
    from gateway.platforms.tcp_site import start_tcp_site
  File "/src/gateway/platforms/tcp_site.py", line 11, in <module>
    from aiohttp import web
ModuleNotFoundError: No module named 'aiohttp'
```
`0.21.4__0.21.4.log`
```
  File "<frozen importlib._bootstrap>", line 690, in _load_unlocked
  File "<frozen importlib._bootstrap_external>", line 940, in exec_module
  File "<frozen importlib._bootstrap>", line 241, in _call_with_frames_removed
  File "/src/gateway/platforms/api_server.py", line 142, in <module>
    from gateway.platforms.tcp_site import start_tcp_site
  File "/src/gateway/platforms/tcp_site.py", line 11, in <module>
    from aiohttp import web
ModuleNotFoundError: No module named 'aiohttp'
```

## 0.21.5 (v2026.9.24)

- agent.verification_evidence:_connect — `v2026.9.24:agent/verification_evidence.py:130`
- cron.delivery_queue:_connect — `v2026.9.24:cron/delivery_queue.py:137`
- cron.executions:_connect — `v2026.9.24:cron/executions.py:40`
- cron.incidents:_connect — `v2026.9.24:cron/incidents.py:58`
- cron.notepad:_connect — `v2026.9.24:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v2026.9.24:gateway/hosted_room_policy_checkpoint.py:106`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v2026.9.24:gateway/hosted_room_policy_checkpoint.py:282`
- gateway.hosted_rooms:_connect — `v2026.9.24:gateway/hosted_rooms.py:440`
- gateway.platforms.api_server:ResponseStore.__init__ — `v2026.9.24:gateway/platforms/api_server.py:710`
- gateway.platforms.api_server:ResponseStore.close — `v2026.9.24:gateway/platforms/api_server.py:798`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v2026.9.24:gateway/platforms/api_server_run_idempotency.py:65`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v2026.9.24:gateway/platforms/api_server_run_idempotency.py:227`
- hermes_cli.config:migrate_config — `v2026.9.24:hermes_cli/config.py:1308`
- hermes_cli.kanban_db_connect:connect — `v2026.9.24:hermes_cli/kanban_db_connect.py:668`
- hermes_cli.kanban_db_connect:init_db — `v2026.9.24:hermes_cli/kanban_db_connect.py:755`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v2026.9.24:hermes_cli/observability/shared_metrics.py:176`
- hermes_cli.projects_db:connect — `v2026.9.24:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v2026.9.24:hermes_cli/sqlite_safe_read.py:96`
- hermes_state:SessionDB.__del__ — `v2026.9.24:hermes_state.py:1540`
- hermes_state:SessionDB.__init__ — `v2026.9.24:hermes_state.py:547`
- hermes_state:SessionDB.close — `v2026.9.24:hermes_state.py:1475`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v2026.9.24:hermes_state_search.py:210`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v2026.9.24:hermes_state_search.py:205`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v2026.9.24:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v2026.9.24:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: gateway.platforms.api_server_response_store:ResponseStore, hermes_cli.left_core_migration.migrate:_pending, hermes_cli.left_core_migration:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: 
`0.21.5__0.21.5.log`
```
  File "<frozen importlib._bootstrap>", line 690, in _load_unlocked
  File "<frozen importlib._bootstrap_external>", line 940, in exec_module
  File "<frozen importlib._bootstrap>", line 241, in _call_with_frames_removed
  File "/src/gateway/platforms/api_server.py", line 143, in <module>
    from gateway.platforms.tcp_site import start_tcp_site
  File "/src/gateway/platforms/tcp_site.py", line 11, in <module>
    from aiohttp import web
ModuleNotFoundError: No module named 'aiohttp'
```

## 0.21.6 (v0.21.6)

- agent.verification_evidence:_connect — `v0.21.6:agent/verification_evidence.py:130`
- cron.delivery_queue:_connect — `v0.21.6:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.21.6:cron/executions.py:44`
- cron.incidents:_connect — `v0.21.6:cron/incidents.py:63`
- cron.notepad:_connect — `v0.21.6:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.21.6:gateway/hosted_room_policy_checkpoint.py:106`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.21.6:gateway/hosted_room_policy_checkpoint.py:282`
- gateway.hosted_rooms:_connect — `v0.21.6:gateway/hosted_rooms.py:440`
- gateway.platforms.api_server:ResponseStore.__init__ — `v0.21.6:gateway/platforms/api_server.py:699`
- gateway.platforms.api_server:ResponseStore.close — `v0.21.6:gateway/platforms/api_server.py:787`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.21.6:gateway/platforms/api_server_run_idempotency.py:65`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.21.6:gateway/platforms/api_server_run_idempotency.py:227`
- hermes_cli.config:migrate_config — `v0.21.6:hermes_cli/config.py:1294`
- hermes_cli.kanban_db_connect:connect — `v0.21.6:hermes_cli/kanban_db_connect.py:716`
- hermes_cli.kanban_db_connect:init_db — `v0.21.6:hermes_cli/kanban_db_connect.py:804`
- hermes_cli.left_core_migration:_pending — `v0.21.6:hermes_cli/left_core_migration.py:255`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.21.6:hermes_cli/observability/shared_metrics.py:188`
- hermes_cli.projects_db:connect — `v0.21.6:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.21.6:hermes_cli/sqlite_safe_read.py:112`
- hermes_state:SessionDB.__del__ — `v0.21.6:hermes_state.py:1573`
- hermes_state:SessionDB.__init__ — `v0.21.6:hermes_state.py:580`
- hermes_state:SessionDB.close — `v0.21.6:hermes_state.py:1508`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v0.21.6:hermes_state_search.py:235`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v0.21.6:hermes_state_search.py:230`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.21.6:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.21.6:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: gateway.platforms.api_server_response_store:ResponseStore, hermes_cli.left_core_migration.migrate:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: none recorded

## 0.21.7 (v0.21.7)

- agent.verification_evidence:_connect — `v0.21.7:agent/verification_evidence.py:130`
- cron.delivery_queue:_connect — `v0.21.7:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.21.7:cron/executions.py:44`
- cron.incidents:_connect — `v0.21.7:cron/incidents.py:63`
- cron.notepad:_connect — `v0.21.7:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.21.7:gateway/hosted_room_policy_checkpoint.py:106`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.21.7:gateway/hosted_room_policy_checkpoint.py:282`
- gateway.hosted_rooms:_connect — `v0.21.7:gateway/hosted_rooms.py:440`
- gateway.platforms.api_server:ResponseStore.__init__ — `v0.21.7:gateway/platforms/api_server.py:699`
- gateway.platforms.api_server:ResponseStore.close — `v0.21.7:gateway/platforms/api_server.py:787`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.21.7:gateway/platforms/api_server_run_idempotency.py:65`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.21.7:gateway/platforms/api_server_run_idempotency.py:227`
- hermes_cli.config:migrate_config — `v0.21.7:hermes_cli/config.py:1294`
- hermes_cli.kanban_db_connect:connect — `v0.21.7:hermes_cli/kanban_db_connect.py:716`
- hermes_cli.kanban_db_connect:init_db — `v0.21.7:hermes_cli/kanban_db_connect.py:804`
- hermes_cli.left_core_migration:_pending — `v0.21.7:hermes_cli/left_core_migration.py:277`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.21.7:hermes_cli/observability/shared_metrics.py:188`
- hermes_cli.projects_db:connect — `v0.21.7:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.21.7:hermes_cli/sqlite_safe_read.py:112`
- hermes_state:SessionDB.__del__ — `v0.21.7:hermes_state.py:1573`
- hermes_state:SessionDB.__init__ — `v0.21.7:hermes_state.py:580`
- hermes_state:SessionDB.close — `v0.21.7:hermes_state.py:1508`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v0.21.7:hermes_state_search.py:235`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v0.21.7:hermes_state_search.py:230`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.21.7:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.21.7:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: gateway.platforms.api_server_response_store:ResponseStore, hermes_cli.left_core_migration.migrate:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: none recorded

## 0.22.0 (v0.22.0)

- agent.verification_evidence:_connect — `v0.22.0:agent/verification_evidence.py:130`
- cron.delivery_queue:_connect — `v0.22.0:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.22.0:cron/executions.py:44`
- cron.incidents:_connect — `v0.22.0:cron/incidents.py:63`
- cron.notepad:_connect — `v0.22.0:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.22.0:gateway/hosted_room_policy_checkpoint.py:106`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.22.0:gateway/hosted_room_policy_checkpoint.py:282`
- gateway.hosted_rooms:_connect — `v0.22.0:gateway/hosted_rooms.py:440`
- gateway.platforms.api_server:ResponseStore.__init__ — `v0.22.0:gateway/platforms/api_server.py:699`
- gateway.platforms.api_server:ResponseStore.close — `v0.22.0:gateway/platforms/api_server.py:787`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.22.0:gateway/platforms/api_server_run_idempotency.py:65`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.22.0:gateway/platforms/api_server_run_idempotency.py:227`
- hermes_cli.config:migrate_config — `v0.22.0:hermes_cli/config.py:1289`
- hermes_cli.kanban_db_connect:connect — `v0.22.0:hermes_cli/kanban_db_connect.py:716`
- hermes_cli.kanban_db_connect:init_db — `v0.22.0:hermes_cli/kanban_db_connect.py:804`
- hermes_cli.left_core_migration:_pending — `v0.22.0:hermes_cli/left_core_migration.py:344`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.22.0:hermes_cli/observability/shared_metrics.py:189`
- hermes_cli.projects_db:connect — `v0.22.0:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.22.0:hermes_cli/sqlite_safe_read.py:112`
- hermes_state:SessionDB.__del__ — `v0.22.0:hermes_state.py:1572`
- hermes_state:SessionDB.__init__ — `v0.22.0:hermes_state.py:579`
- hermes_state:SessionDB.close — `v0.22.0:hermes_state.py:1507`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v0.22.0:hermes_state_search.py:235`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v0.22.0:hermes_state_search.py:230`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.22.0:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.22.0:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: gateway.platforms.api_server_response_store:ResponseStore, hermes_cli.left_core_migration.migrate:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: none recorded

## 0.22.2 (v0.22.2)

- agent.verification_evidence:_connect — `v0.22.2:agent/verification_evidence.py:130`
- cron.delivery_queue:_connect — `v0.22.2:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.22.2:cron/executions.py:44`
- cron.incidents:_connect — `v0.22.2:cron/incidents.py:63`
- cron.notepad:_connect — `v0.22.2:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.22.2:gateway/hosted_room_policy_checkpoint.py:106`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.22.2:gateway/hosted_room_policy_checkpoint.py:282`
- gateway.hosted_rooms:_connect — `v0.22.2:gateway/hosted_rooms.py:440`
- gateway.platforms.api_server:ResponseStore.__init__ — `v0.22.2:gateway/platforms/api_server.py:699`
- gateway.platforms.api_server:ResponseStore.close — `v0.22.2:gateway/platforms/api_server.py:787`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.22.2:gateway/platforms/api_server_run_idempotency.py:65`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.22.2:gateway/platforms/api_server_run_idempotency.py:227`
- hermes_cli.config:migrate_config — `v0.22.2:hermes_cli/config.py:1289`
- hermes_cli.kanban_db_connect:connect — `v0.22.2:hermes_cli/kanban_db_connect.py:716`
- hermes_cli.kanban_db_connect:init_db — `v0.22.2:hermes_cli/kanban_db_connect.py:804`
- hermes_cli.left_core_migration:_pending — `v0.22.2:hermes_cli/left_core_migration.py:344`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.22.2:hermes_cli/observability/shared_metrics.py:189`
- hermes_cli.projects_db:connect — `v0.22.2:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.22.2:hermes_cli/sqlite_safe_read.py:112`
- hermes_state:SessionDB.__del__ — `v0.22.2:hermes_state.py:1572`
- hermes_state:SessionDB.__init__ — `v0.22.2:hermes_state.py:579`
- hermes_state:SessionDB.close — `v0.22.2:hermes_state.py:1507`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v0.22.2:hermes_state_search.py:235`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v0.22.2:hermes_state_search.py:230`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.22.2:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.22.2:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: gateway.platforms.api_server_response_store:ResponseStore, hermes_cli.left_core_migration.migrate:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: none recorded

## 0.22.1 (v0.22.1)

- agent.verification_evidence:_connect — `v0.22.1:agent/verification_evidence.py:130`
- cron.delivery_queue:_connect — `v0.22.1:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.22.1:cron/executions.py:44`
- cron.incidents:_connect — `v0.22.1:cron/incidents.py:63`
- cron.notepad:_connect — `v0.22.1:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.22.1:gateway/hosted_room_policy_checkpoint.py:111`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.22.1:gateway/hosted_room_policy_checkpoint.py:277`
- gateway.hosted_rooms:_connect — `v0.22.1:gateway/hosted_rooms.py:446`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v0.22.1:gateway/platforms/api_server_response_store.py:39`
- gateway.platforms.api_server_response_store:ResponseStore.close — `v0.22.1:gateway/platforms/api_server_response_store.py:294`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.22.1:gateway/platforms/api_server_run_idempotency.py:65`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.22.1:gateway/platforms/api_server_run_idempotency.py:233`
- hermes_cli.config:migrate_config — `v0.22.1:hermes_cli/config.py:1289`
- hermes_cli.kanban_db_connect:connect — `v0.22.1:hermes_cli/kanban_db_connect.py:716`
- hermes_cli.kanban_db_connect:init_db — `v0.22.1:hermes_cli/kanban_db_connect.py:804`
- hermes_cli.left_core_migration:_pending — `v0.22.1:hermes_cli/left_core_migration.py:344`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.22.1:hermes_cli/observability/shared_metrics.py:189`
- hermes_cli.projects_db:connect — `v0.22.1:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.22.1:hermes_cli/sqlite_safe_read.py:112`
- hermes_state:SessionDB.__del__ — `v0.22.1:hermes_state.py:1572`
- hermes_state:SessionDB.__init__ — `v0.22.1:hermes_state.py:579`
- hermes_state:SessionDB.close — `v0.22.1:hermes_state.py:1507`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v0.22.1:hermes_state_search.py:235`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v0.22.1:hermes_state_search.py:230`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.22.1:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.22.1:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: hermes_cli.left_core_migration.migrate:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: none recorded

## 0.22.3 (v0.22.3)

- agent.verification_evidence:_connect — `v0.22.3:agent/verification_evidence.py:130`
- cron.delivery_queue:_connect — `v0.22.3:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.22.3:cron/executions.py:44`
- cron.incidents:_connect — `v0.22.3:cron/incidents.py:63`
- cron.notepad:_connect — `v0.22.3:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.22.3:gateway/hosted_room_policy_checkpoint.py:111`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.22.3:gateway/hosted_room_policy_checkpoint.py:277`
- gateway.hosted_rooms:_connect — `v0.22.3:gateway/hosted_rooms.py:446`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v0.22.3:gateway/platforms/api_server_response_store.py:39`
- gateway.platforms.api_server_response_store:ResponseStore.close — `v0.22.3:gateway/platforms/api_server_response_store.py:294`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.22.3:gateway/platforms/api_server_run_idempotency.py:65`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.22.3:gateway/platforms/api_server_run_idempotency.py:233`
- hermes_cli.config:migrate_config — `v0.22.3:hermes_cli/config.py:1289`
- hermes_cli.kanban_db_connect:connect — `v0.22.3:hermes_cli/kanban_db_connect.py:716`
- hermes_cli.kanban_db_connect:init_db — `v0.22.3:hermes_cli/kanban_db_connect.py:804`
- hermes_cli.left_core_migration:_pending — `v0.22.3:hermes_cli/left_core_migration.py:344`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.22.3:hermes_cli/observability/shared_metrics.py:189`
- hermes_cli.projects_db:connect — `v0.22.3:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.22.3:hermes_cli/sqlite_safe_read.py:112`
- hermes_state:SessionDB.__del__ — `v0.22.3:hermes_state.py:1586`
- hermes_state:SessionDB.__init__ — `v0.22.3:hermes_state.py:582`
- hermes_state:SessionDB.close — `v0.22.3:hermes_state.py:1521`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v0.22.3:hermes_state_search.py:236`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v0.22.3:hermes_state_search.py:231`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.22.3:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.22.3:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: hermes_cli.left_core_migration.migrate:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: none recorded

## 0.22.4 (v0.22.4)

- agent.verification_evidence:_connect — `v0.22.4:agent/verification_evidence.py:130`
- cron.delivery_queue:_connect — `v0.22.4:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.22.4:cron/executions.py:44`
- cron.incidents:_connect — `v0.22.4:cron/incidents.py:63`
- cron.notepad:_connect — `v0.22.4:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.22.4:gateway/hosted_room_policy_checkpoint.py:111`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.22.4:gateway/hosted_room_policy_checkpoint.py:277`
- gateway.hosted_rooms:_connect — `v0.22.4:gateway/hosted_rooms.py:446`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v0.22.4:gateway/platforms/api_server_response_store.py:39`
- gateway.platforms.api_server_response_store:ResponseStore.close — `v0.22.4:gateway/platforms/api_server_response_store.py:294`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.22.4:gateway/platforms/api_server_run_idempotency.py:65`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.22.4:gateway/platforms/api_server_run_idempotency.py:233`
- hermes_cli.config:migrate_config — `v0.22.4:hermes_cli/config.py:1289`
- hermes_cli.kanban_db_connect:connect — `v0.22.4:hermes_cli/kanban_db_connect.py:716`
- hermes_cli.kanban_db_connect:init_db — `v0.22.4:hermes_cli/kanban_db_connect.py:804`
- hermes_cli.left_core_migration:_pending — `v0.22.4:hermes_cli/left_core_migration.py:344`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.22.4:hermes_cli/observability/shared_metrics.py:189`
- hermes_cli.projects_db:connect — `v0.22.4:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.22.4:hermes_cli/sqlite_safe_read.py:112`
- hermes_state:SessionDB.__del__ — `v0.22.4:hermes_state.py:1586`
- hermes_state:SessionDB.__init__ — `v0.22.4:hermes_state.py:582`
- hermes_state:SessionDB.close — `v0.22.4:hermes_state.py:1521`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v0.22.4:hermes_state_search.py:236`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v0.22.4:hermes_state_search.py:231`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.22.4:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.22.4:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: hermes_cli.left_core_migration.migrate:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: none recorded

## 0.22.5 (v0.22.5)

- agent.verification_evidence:_connect — `v0.22.5:agent/verification_evidence.py:130`
- cron.delivery_queue:_connect — `v0.22.5:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.22.5:cron/executions.py:44`
- cron.incidents:_connect — `v0.22.5:cron/incidents.py:63`
- cron.notepad:_connect — `v0.22.5:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.22.5:gateway/hosted_room_policy_checkpoint.py:111`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.22.5:gateway/hosted_room_policy_checkpoint.py:277`
- gateway.hosted_rooms:_connect — `v0.22.5:gateway/hosted_rooms.py:446`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v0.22.5:gateway/platforms/api_server_response_store.py:39`
- gateway.platforms.api_server_response_store:ResponseStore.close — `v0.22.5:gateway/platforms/api_server_response_store.py:294`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.22.5:gateway/platforms/api_server_run_idempotency.py:65`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.22.5:gateway/platforms/api_server_run_idempotency.py:233`
- hermes_cli.config:migrate_config — `v0.22.5:hermes_cli/config.py:1289`
- hermes_cli.kanban_db_connect:connect — `v0.22.5:hermes_cli/kanban_db_connect.py:716`
- hermes_cli.kanban_db_connect:init_db — `v0.22.5:hermes_cli/kanban_db_connect.py:804`
- hermes_cli.left_core_migration:_pending — `v0.22.5:hermes_cli/left_core_migration.py:435`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.22.5:hermes_cli/observability/shared_metrics.py:189`
- hermes_cli.projects_db:connect — `v0.22.5:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.22.5:hermes_cli/sqlite_safe_read.py:112`
- hermes_state:SessionDB.__del__ — `v0.22.5:hermes_state.py:1586`
- hermes_state:SessionDB.__init__ — `v0.22.5:hermes_state.py:582`
- hermes_state:SessionDB.close — `v0.22.5:hermes_state.py:1521`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v0.22.5:hermes_state_search.py:236`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v0.22.5:hermes_state_search.py:231`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.22.5:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.22.5:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: hermes_cli.left_core_migration.migrate:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: none recorded

## 0.22.6 (v0.22.6)

- agent.verification_evidence:_connect — `v0.22.6:agent/verification_evidence.py:135`
- cron.delivery_queue:_connect — `v0.22.6:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.22.6:cron/executions.py:50`
- cron.incidents:_connect — `v0.22.6:cron/incidents.py:63`
- cron.notepad:_connect — `v0.22.6:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.22.6:gateway/hosted_room_policy_checkpoint.py:116`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.22.6:gateway/hosted_room_policy_checkpoint.py:300`
- gateway.hosted_rooms:_connect — `v0.22.6:gateway/hosted_rooms.py:446`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v0.22.6:gateway/platforms/api_server_response_store.py:52`
- gateway.platforms.api_server_response_store:_locked.<locals>._call — `v0.22.6:gateway/platforms/api_server_response_store.py:27`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.22.6:gateway/platforms/api_server_run_idempotency.py:65`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.22.6:gateway/platforms/api_server_run_idempotency.py:233`
- hermes_cli.config:migrate_config — `v0.22.6:hermes_cli/config.py:1175`
- hermes_cli.kanban_db_connect:connect — `v0.22.6:hermes_cli/kanban_db_connect.py:715`
- hermes_cli.kanban_db_connect:init_db — `v0.22.6:hermes_cli/kanban_db_connect.py:803`
- hermes_cli.left_core_migration:_pending — `v0.22.6:hermes_cli/left_core_migration.py:939`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.22.6:hermes_cli/observability/shared_metrics.py:209`
- hermes_cli.projects_db:connect — `v0.22.6:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.22.6:hermes_cli/sqlite_safe_read.py:112`
- hermes_state:SessionDB.__del__ — `v0.22.6:hermes_state.py:1588`
- hermes_state:SessionDB.__init__ — `v0.22.6:hermes_state.py:584`
- hermes_state:SessionDB.close — `v0.22.6:hermes_state.py:1523`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v0.22.6:hermes_state_search.py:330`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v0.22.6:hermes_state_search.py:325`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.22.6:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.22.6:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: hermes_cli.left_core_migration.migrate:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: none recorded

## 0.22.7 (v0.22.7)

- agent.verification_evidence:_connect — `v0.22.7:agent/verification_evidence.py:135`
- cron.delivery_queue:_connect — `v0.22.7:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.22.7:cron/executions.py:50`
- cron.incidents:_connect — `v0.22.7:cron/incidents.py:63`
- cron.notepad:_connect — `v0.22.7:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.22.7:gateway/hosted_room_policy_checkpoint.py:116`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.22.7:gateway/hosted_room_policy_checkpoint.py:302`
- gateway.hosted_rooms:_connect — `v0.22.7:gateway/hosted_rooms.py:452`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v0.22.7:gateway/platforms/api_server_response_store.py:52`
- gateway.platforms.api_server_response_store:_locked.<locals>._call — `v0.22.7:gateway/platforms/api_server_response_store.py:27`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.22.7:gateway/platforms/api_server_run_idempotency.py:65`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.22.7:gateway/platforms/api_server_run_idempotency.py:233`
- hermes_cli.config:migrate_config — `v0.22.7:hermes_cli/config.py:1175`
- hermes_cli.kanban_db_connect:connect — `v0.22.7:hermes_cli/kanban_db_connect.py:715`
- hermes_cli.kanban_db_connect:init_db — `v0.22.7:hermes_cli/kanban_db_connect.py:803`
- hermes_cli.left_core_migration:_pending — `v0.22.7:hermes_cli/left_core_migration.py:939`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.22.7:hermes_cli/observability/shared_metrics.py:209`
- hermes_cli.projects_db:connect — `v0.22.7:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.22.7:hermes_cli/sqlite_safe_read.py:112`
- hermes_state:SessionDB.__del__ — `v0.22.7:hermes_state.py:1588`
- hermes_state:SessionDB.__init__ — `v0.22.7:hermes_state.py:584`
- hermes_state:SessionDB.close — `v0.22.7:hermes_state.py:1523`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v0.22.7:hermes_state_search.py:330`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v0.22.7:hermes_state_search.py:325`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.22.7:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.22.7:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: hermes_cli.left_core_migration.migrate:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: unsupported room event: room.continued
Escaped exceptions: none recorded

## 0.23.0 (v0.23.0)

- agent.verification_evidence:_connect — `v0.23.0:agent/verification_evidence.py:135`
- cron.delivery_queue:_connect — `v0.23.0:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.23.0:cron/executions.py:50`
- cron.incidents:_connect — `v0.23.0:cron/incidents.py:63`
- cron.notepad:_connect — `v0.23.0:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.23.0:gateway/hosted_room_policy_checkpoint.py:118`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.23.0:gateway/hosted_room_policy_checkpoint.py:332`
- gateway.hosted_rooms:_connect — `v0.23.0:gateway/hosted_rooms.py:453`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v0.23.0:gateway/platforms/api_server_response_store.py:52`
- gateway.platforms.api_server_response_store:_locked.<locals>._call — `v0.23.0:gateway/platforms/api_server_response_store.py:27`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.23.0:gateway/platforms/api_server_run_idempotency.py:65`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.23.0:gateway/platforms/api_server_run_idempotency.py:233`
- hermes_cli.config:migrate_config — `v0.23.0:hermes_cli/config.py:1175`
- hermes_cli.kanban_db_connect:connect — `v0.23.0:hermes_cli/kanban_db_connect.py:715`
- hermes_cli.kanban_db_connect:init_db — `v0.23.0:hermes_cli/kanban_db_connect.py:803`
- hermes_cli.left_core_migration:_pending — `v0.23.0:hermes_cli/left_core_migration.py:939`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.23.0:hermes_cli/observability/shared_metrics.py:209`
- hermes_cli.projects_db:connect — `v0.23.0:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.23.0:hermes_cli/sqlite_safe_read.py:112`
- hermes_state:SessionDB.__del__ — `v0.23.0:hermes_state.py:1588`
- hermes_state:SessionDB.__init__ — `v0.23.0:hermes_state.py:584`
- hermes_state:SessionDB.close — `v0.23.0:hermes_state.py:1523`
- hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status — `v0.23.0:hermes_state_search.py:330`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v0.23.0:hermes_state_search.py:325`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.23.0:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.23.0:plugins/platforms/discord/recovery.py:35`

Unavailable alternatives: hermes_cli.left_core_migration.migrate:_pending, hermes_state_delegate_children:delegate_descendant_ids
Seed skips: none recorded
Escaped exceptions: none recorded

## 0.23.1 (v0.23.1)

- agent.verification_evidence:_connect — `v0.23.1:agent/verification_evidence.py:135`
- cron.delivery_queue:_connect — `v0.23.1:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.23.1:cron/executions.py:50`
- cron.incidents:_connect — `v0.23.1:cron/incidents.py:63`
- cron.notepad:_connect — `v0.23.1:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.23.1:gateway/hosted_room_policy_checkpoint.py:118`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.23.1:gateway/hosted_room_policy_checkpoint.py:342`
- gateway.hosted_rooms:_connect — `v0.23.1:gateway/hosted_rooms.py:477`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v0.23.1:gateway/platforms/api_server_response_store.py:52`
- gateway.platforms.api_server_response_store:_locked.<locals>._call — `v0.23.1:gateway/platforms/api_server_response_store.py:27`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.23.1:gateway/platforms/api_server_run_idempotency.py:69`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.23.1:gateway/platforms/api_server_run_idempotency.py:262`
- hermes_cli.config:migrate_config — `v0.23.1:hermes_cli/config.py:1175`
- hermes_cli.kanban_db_connect:connect — `v0.23.1:hermes_cli/kanban_db_connect.py:715`
- hermes_cli.kanban_db_connect:init_db — `v0.23.1:hermes_cli/kanban_db_connect.py:803`
- hermes_cli.left_core_migration:_pending — `v0.23.1:hermes_cli/left_core_migration.py:1083`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.23.1:hermes_cli/observability/shared_metrics.py:209`
- hermes_cli.projects_db:connect — `v0.23.1:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.23.1:hermes_cli/sqlite_safe_read.py:112`
- hermes_state:SessionDB.__del__ — `v0.23.1:hermes_state.py:1592`
- hermes_state:SessionDB.__init__ — `v0.23.1:hermes_state.py:584`
- hermes_state:SessionDB.close — `v0.23.1:hermes_state.py:1527`
- hermes_state_delegate_children:delegate_descendant_ids — `v0.23.1:hermes_state_delegate_children.py:13`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v0.23.1:hermes_state_search.py:325`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.23.1:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.23.1:plugins/platforms/discord/recovery.py:35`
- tui_gateway.session_notifications:_kb_reclaim_stray_subs — `v0.23.1:tui_gateway/session_notifications.py:482`

Unavailable alternatives: hermes_cli.left_core_migration.migrate:_pending, hermes_state:SessionDB.fts_cjk_rebuild_status
Seed skips: none recorded
Escaped exceptions: none recorded

## 0.23.2 (v0.23.2)

- agent.verification_evidence:_connect — `v0.23.2:agent/verification_evidence.py:137`
- cron.delivery_queue:_connect — `v0.23.2:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.23.2:cron/executions.py:50`
- cron.incidents:_connect — `v0.23.2:cron/incidents.py:63`
- cron.notepad:_connect — `v0.23.2:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.23.2:gateway/hosted_room_policy_checkpoint.py:145`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.23.2:gateway/hosted_room_policy_checkpoint.py:371`
- gateway.hosted_rooms:_connect — `v0.23.2:gateway/hosted_rooms.py:477`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v0.23.2:gateway/platforms/api_server_response_store.py:52`
- gateway.platforms.api_server_response_store:_locked.<locals>._call — `v0.23.2:gateway/platforms/api_server_response_store.py:27`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.23.2:gateway/platforms/api_server_run_idempotency.py:69`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.23.2:gateway/platforms/api_server_run_idempotency.py:262`
- hermes_cli.config:migrate_config — `v0.23.2:hermes_cli/config.py:1178`
- hermes_cli.kanban_db_connect:connect — `v0.23.2:hermes_cli/kanban_db_connect.py:715`
- hermes_cli.kanban_db_connect:init_db — `v0.23.2:hermes_cli/kanban_db_connect.py:803`
- hermes_cli.left_core_migration:_pending — `v0.23.2:hermes_cli/left_core_migration.py:1081`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.23.2:hermes_cli/observability/shared_metrics.py:209`
- hermes_cli.projects_db:connect — `v0.23.2:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.23.2:hermes_cli/sqlite_safe_read.py:150`
- hermes_state:SessionDB.__del__ — `v0.23.2:hermes_state.py:1600`
- hermes_state:SessionDB.__init__ — `v0.23.2:hermes_state.py:596`
- hermes_state:SessionDB.close — `v0.23.2:hermes_state.py:1535`
- hermes_state_delegate_children:delegate_descendant_ids — `v0.23.2:hermes_state_delegate_children.py:13`
- hermes_state_search:SessionSearchMixin.fts_rebuild_status — `v0.23.2:hermes_state_search.py:325`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.23.2:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.23.2:plugins/platforms/discord/recovery.py:35`
- tui_gateway.session_notifications:_kb_reclaim_stray_subs — `v0.23.2:tui_gateway/session_notifications.py:505`

Unavailable alternatives: hermes_cli.left_core_migration.migrate:_pending, hermes_state:SessionDB.fts_cjk_rebuild_status
Seed skips: none recorded
Escaped exceptions: none recorded

## 0.23.3 (v0.23.3)

- agent.verification_evidence:_connect — `v0.23.3:agent/verification_evidence.py:137`
- cron.delivery_queue:_connect — `v0.23.3:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.23.3:cron/executions.py:50`
- cron.incidents:_connect — `v0.23.3:cron/incidents.py:63`
- cron.notepad:_connect — `v0.23.3:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.23.3:gateway/hosted_room_policy_checkpoint.py:23`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.23.3:gateway/hosted_room_policy_checkpoint.py:30`
- gateway.hosted_rooms:list_rooms — `v0.23.3:gateway/hosted_rooms.py:844`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v0.23.3:gateway/platforms/api_server_response_store.py:52`
- gateway.platforms.api_server_response_store:_locked.<locals>._call — `v0.23.3:gateway/platforms/api_server_response_store.py:27`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.23.3:gateway/platforms/api_server_run_idempotency.py:69`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.23.3:gateway/platforms/api_server_run_idempotency.py:262`
- hermes_cli.config:migrate_config — `v0.23.3:hermes_cli/config.py:1178`
- hermes_cli.kanban_db_connect:connect — `v0.23.3:hermes_cli/kanban_db_connect.py:715`
- hermes_cli.kanban_db_connect:init_db — `v0.23.3:hermes_cli/kanban_db_connect.py:803`
- hermes_cli.left_core_migration:_pending — `v0.23.3:hermes_cli/left_core_migration.py:1081`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.23.3:hermes_cli/observability/shared_metrics.py:209`
- hermes_cli.projects_db:connect — `v0.23.3:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.23.3:hermes_cli/sqlite_safe_read.py:150`
- persistence.sqlite._holder:StoreHolder.__del__ — `v0.23.3:persistence/sqlite/_holder.py:1398`
- persistence.sqlite._holder:StoreHolder.__init__ — `v0.23.3:persistence/sqlite/_holder.py:299`
- persistence.sqlite._holder:StoreHolder.close — `v0.23.3:persistence/sqlite/_holder.py:1333`
- persistence.sqlite.conversation._store.search:fts_rebuild_status — `v0.23.3:persistence/sqlite/conversation/_store/search.py:230`
- persistence.sqlite.conversation._store.sessions:delegate_descendant_ids — `v0.23.3:persistence/sqlite/conversation/_store/sessions.py:1480`
- persistence_assembly:Persistence.__enter__ — `v0.23.3:persistence_assembly.py:95`
- persistence_assembly:Persistence.__exit__ — `v0.23.3:persistence_assembly.py:98`
- persistence_assembly:open_persistence — `v0.23.3:persistence_assembly.py:204`
- persistence_assembly:profile_scope — `v0.23.3:persistence_assembly.py:102`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.23.3:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.23.3:plugins/platforms/discord/recovery.py:35`
- tui_gateway.session_notifications:_kb_reclaim_stray_subs — `v0.23.3:tui_gateway/session_notifications.py:506`

Unavailable alternatives: hermes_cli.left_core_migration.migrate:_pending, persistence.sqlite.conversation._store.search:fts_cjk_rebuild_status
Seed skips: none recorded
Escaped exceptions: none recorded

## 0.23.4 (v0.23.4)

- agent.verification_evidence:_connect — `v0.23.4:agent/verification_evidence.py:137`
- cron.delivery_queue:_connect — `v0.23.4:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.23.4:cron/executions.py:50`
- cron.incidents:_connect — `v0.23.4:cron/incidents.py:63`
- cron.notepad:_connect — `v0.23.4:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.23.4:gateway/hosted_room_policy_checkpoint.py:23`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.23.4:gateway/hosted_room_policy_checkpoint.py:30`
- gateway.hosted_rooms:list_rooms — `v0.23.4:gateway/hosted_rooms.py:844`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v0.23.4:gateway/platforms/api_server_response_store.py:52`
- gateway.platforms.api_server_response_store:_locked.<locals>._call — `v0.23.4:gateway/platforms/api_server_response_store.py:27`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.23.4:gateway/platforms/api_server_run_idempotency.py:69`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.23.4:gateway/platforms/api_server_run_idempotency.py:262`
- hermes_cli.config:migrate_config — `v0.23.4:hermes_cli/config.py:1178`
- hermes_cli.kanban_db_connect:connect — `v0.23.4:hermes_cli/kanban_db_connect.py:715`
- hermes_cli.kanban_db_connect:init_db — `v0.23.4:hermes_cli/kanban_db_connect.py:803`
- hermes_cli.left_core_migration:_pending — `v0.23.4:hermes_cli/left_core_migration.py:1081`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.23.4:hermes_cli/observability/shared_metrics.py:209`
- hermes_cli.projects_db:connect — `v0.23.4:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.23.4:hermes_cli/sqlite_safe_read.py:150`
- persistence.sqlite._holder:StoreHolder.__del__ — `v0.23.4:persistence/sqlite/_holder.py:1398`
- persistence.sqlite._holder:StoreHolder.__init__ — `v0.23.4:persistence/sqlite/_holder.py:299`
- persistence.sqlite._holder:StoreHolder.close — `v0.23.4:persistence/sqlite/_holder.py:1333`
- persistence.sqlite.conversation._store.search:fts_rebuild_status — `v0.23.4:persistence/sqlite/conversation/_store/search.py:230`
- persistence.sqlite.conversation._store.sessions:delegate_descendant_ids — `v0.23.4:persistence/sqlite/conversation/_store/sessions.py:1480`
- persistence_assembly:Persistence.__enter__ — `v0.23.4:persistence_assembly.py:95`
- persistence_assembly:Persistence.__exit__ — `v0.23.4:persistence_assembly.py:98`
- persistence_assembly:open_persistence — `v0.23.4:persistence_assembly.py:204`
- persistence_assembly:profile_scope — `v0.23.4:persistence_assembly.py:102`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.23.4:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.23.4:plugins/platforms/discord/recovery.py:33`
- tui_gateway.session_notifications:_kb_reclaim_stray_subs — `v0.23.4:tui_gateway/session_notifications.py:506`

Unavailable alternatives: hermes_cli.left_core_migration.migrate:_pending, persistence.sqlite.conversation._store.search:fts_cjk_rebuild_status
Seed skips: none recorded
Escaped exceptions: none recorded

## 0.23.5 (v0.23.5)

- agent.verification_evidence:_connect — `v0.23.5:agent/verification_evidence.py:137`
- cron.delivery_queue:_connect — `v0.23.5:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.23.5:cron/executions.py:50`
- cron.incidents:_connect — `v0.23.5:cron/incidents.py:63`
- cron.notepad:_connect — `v0.23.5:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.23.5:gateway/hosted_room_policy_checkpoint.py:23`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.23.5:gateway/hosted_room_policy_checkpoint.py:30`
- gateway.hosted_rooms:list_rooms — `v0.23.5:gateway/hosted_rooms.py:844`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v0.23.5:gateway/platforms/api_server_response_store.py:52`
- gateway.platforms.api_server_response_store:_locked.<locals>._call — `v0.23.5:gateway/platforms/api_server_response_store.py:27`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.23.5:gateway/platforms/api_server_run_idempotency.py:69`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.23.5:gateway/platforms/api_server_run_idempotency.py:262`
- hermes_cli.config:migrate_config — `v0.23.5:hermes_cli/config.py:1178`
- hermes_cli.kanban_db_connect:connect — `v0.23.5:hermes_cli/kanban_db_connect.py:715`
- hermes_cli.kanban_db_connect:init_db — `v0.23.5:hermes_cli/kanban_db_connect.py:803`
- hermes_cli.left_core_migration:_pending — `v0.23.5:hermes_cli/left_core_migration.py:1197`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.23.5:hermes_cli/observability/shared_metrics.py:209`
- hermes_cli.projects_db:connect — `v0.23.5:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.23.5:hermes_cli/sqlite_safe_read.py:150`
- persistence.sqlite._holder:StoreHolder.__del__ — `v0.23.5:persistence/sqlite/_holder.py:1398`
- persistence.sqlite._holder:StoreHolder.__init__ — `v0.23.5:persistence/sqlite/_holder.py:299`
- persistence.sqlite._holder:StoreHolder.close — `v0.23.5:persistence/sqlite/_holder.py:1333`
- persistence.sqlite.conversation._store.search:fts_rebuild_status — `v0.23.5:persistence/sqlite/conversation/_store/search.py:248`
- persistence.sqlite.conversation._store.sessions:delegate_descendant_ids — `v0.23.5:persistence/sqlite/conversation/_store/sessions.py:1499`
- persistence_assembly:Persistence.__enter__ — `v0.23.5:persistence_assembly.py:95`
- persistence_assembly:Persistence.__exit__ — `v0.23.5:persistence_assembly.py:98`
- persistence_assembly:open_persistence — `v0.23.5:persistence_assembly.py:204`
- persistence_assembly:profile_scope — `v0.23.5:persistence_assembly.py:102`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.23.5:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.23.5:plugins/platforms/discord/recovery.py:33`
- tui_gateway.session_notifications:_kb_reclaim_stray_subs — `v0.23.5:tui_gateway/session_notifications.py:506`

Unavailable alternatives: hermes_cli.left_core_migration.migrate:_pending, persistence.sqlite.conversation._store.search:fts_cjk_rebuild_status
Seed skips: none recorded
Escaped exceptions: none recorded

## 0.23.6 (v0.23.6)

- agent.verification_evidence:_connect — `v0.23.6:agent/verification_evidence.py:137`
- cron.delivery_queue:_connect — `v0.23.6:cron/delivery_queue.py:139`
- cron.executions:_connect — `v0.23.6:cron/executions.py:56`
- cron.incidents:_connect — `v0.23.6:cron/incidents.py:63`
- cron.notepad:_connect — `v0.23.6:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v0.23.6:gateway/hosted_room_policy_checkpoint.py:23`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v0.23.6:gateway/hosted_room_policy_checkpoint.py:30`
- gateway.hosted_rooms:list_rooms — `v0.23.6:gateway/hosted_rooms.py:844`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v0.23.6:gateway/platforms/api_server_response_store.py:52`
- gateway.platforms.api_server_response_store:_locked.<locals>._call — `v0.23.6:gateway/platforms/api_server_response_store.py:27`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v0.23.6:gateway/platforms/api_server_run_idempotency.py:69`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v0.23.6:gateway/platforms/api_server_run_idempotency.py:262`
- hermes_cli.config:migrate_config — `v0.23.6:hermes_cli/config.py:1170`
- hermes_cli.kanban_db_connect:connect — `v0.23.6:hermes_cli/kanban_db_connect.py:715`
- hermes_cli.kanban_db_connect:init_db — `v0.23.6:hermes_cli/kanban_db_connect.py:803`
- hermes_cli.left_core_migration.migrate:_pending — `v0.23.6:hermes_cli/left_core_migration/migrate.py:246`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v0.23.6:hermes_cli/observability/shared_metrics.py:209`
- hermes_cli.projects_db:connect — `v0.23.6:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v0.23.6:hermes_cli/sqlite_safe_read.py:150`
- persistence.sqlite._holder:StoreHolder.__del__ — `v0.23.6:persistence/sqlite/_holder.py:1398`
- persistence.sqlite._holder:StoreHolder.__init__ — `v0.23.6:persistence/sqlite/_holder.py:299`
- persistence.sqlite._holder:StoreHolder.close — `v0.23.6:persistence/sqlite/_holder.py:1333`
- persistence.sqlite.conversation._store.search:fts_rebuild_status — `v0.23.6:persistence/sqlite/conversation/_store/search.py:248`
- persistence.sqlite.conversation._store.sessions:delegate_descendant_ids — `v0.23.6:persistence/sqlite/conversation/_store/sessions.py:1505`
- persistence_assembly:Persistence.__enter__ — `v0.23.6:persistence_assembly.py:109`
- persistence_assembly:Persistence.__exit__ — `v0.23.6:persistence_assembly.py:112`
- persistence_assembly:open_persistence — `v0.23.6:persistence_assembly.py:218`
- persistence_assembly:profile_scope — `v0.23.6:persistence_assembly.py:116`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v0.23.6:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v0.23.6:plugins/platforms/discord/recovery.py:33`
- tui_gateway.session_notifications:_kb_reclaim_stray_subs — `v0.23.6:tui_gateway/session_notifications.py:506`

Unavailable alternatives: persistence.sqlite.conversation._store.search:fts_cjk_rebuild_status
Seed skips: none recorded
Escaped exceptions: none recorded

## 1.0.0 (v1.0.0)

- agent.verification_evidence:_connect — `v1.0.0:agent/verification_evidence.py:137`
- cron.delivery_queue:_connect — `v1.0.0:cron/delivery_queue.py:139`
- cron.executions:_connect — `v1.0.0:cron/executions.py:56`
- cron.incidents:_connect — `v1.0.0:cron/incidents.py:63`
- cron.notepad:_connect — `v1.0.0:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v1.0.0:gateway/hosted_room_policy_checkpoint.py:23`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v1.0.0:gateway/hosted_room_policy_checkpoint.py:30`
- gateway.hosted_rooms:list_rooms — `v1.0.0:gateway/hosted_rooms.py:845`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v1.0.0:gateway/platforms/api_server_response_store.py:51`
- gateway.platforms.api_server_response_store:_locked.<locals>._call — `v1.0.0:gateway/platforms/api_server_response_store.py:26`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v1.0.0:gateway/platforms/api_server_run_idempotency.py:69`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v1.0.0:gateway/platforms/api_server_run_idempotency.py:264`
- hermes_cli.config:migrate_config — `v1.0.0:hermes_cli/config.py:1171`
- hermes_cli.kanban_db_connect:connect — `v1.0.0:hermes_cli/kanban_db_connect.py:737`
- hermes_cli.kanban_db_connect:init_db — `v1.0.0:hermes_cli/kanban_db_connect.py:828`
- hermes_cli.left_core_migration.migrate:_pending — `v1.0.0:hermes_cli/left_core_migration/migrate.py:273`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v1.0.0:hermes_cli/observability/shared_metrics.py:209`
- hermes_cli.projects_db:connect — `v1.0.0:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v1.0.0:hermes_cli/sqlite_safe_read.py:150`
- persistence.sqlite._holder:StoreHolder.__del__ — `v1.0.0:persistence/sqlite/_holder.py:1521`
- persistence.sqlite._holder:StoreHolder.__init__ — `v1.0.0:persistence/sqlite/_holder.py:312`
- persistence.sqlite._holder:StoreHolder.close — `v1.0.0:persistence/sqlite/_holder.py:1455`
- persistence.sqlite.conversation._store.search:fts_rebuild_status — `v1.0.0:persistence/sqlite/conversation/_store/search.py:249`
- persistence.sqlite.conversation._store.sessions:delegate_descendant_ids — `v1.0.0:persistence/sqlite/conversation/_store/sessions.py:1552`
- persistence_assembly:Persistence.__enter__ — `v1.0.0:persistence_assembly.py:110`
- persistence_assembly:Persistence.__exit__ — `v1.0.0:persistence_assembly.py:113`
- persistence_assembly:open_persistence — `v1.0.0:persistence_assembly.py:221`
- persistence_assembly:profile_scope — `v1.0.0:persistence_assembly.py:117`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v1.0.0:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v1.0.0:plugins/platforms/discord/recovery.py:33`
- tui_gateway.session_notifications:_kb_reclaim_stray_subs — `v1.0.0:tui_gateway/session_notifications.py:506`

Unavailable alternatives: persistence.sqlite.conversation._store.search:fts_cjk_rebuild_status
Seed skips: none recorded
Escaped exceptions: none recorded

## 1.0.1 (v1.0.1)

- agent.verification_evidence:_connect — `v1.0.1:agent/verification_evidence.py:137`
- cron.delivery_queue:_connect — `v1.0.1:cron/delivery_queue.py:139`
- cron.executions:_connect — `v1.0.1:cron/executions.py:56`
- cron.incidents:_connect — `v1.0.1:cron/incidents.py:63`
- cron.notepad:_connect — `v1.0.1:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v1.0.1:gateway/hosted_room_policy_checkpoint.py:23`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v1.0.1:gateway/hosted_room_policy_checkpoint.py:30`
- gateway.hosted_rooms:list_rooms — `v1.0.1:gateway/hosted_rooms.py:398`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v1.0.1:gateway/platforms/api_server_response_store.py:51`
- gateway.platforms.api_server_response_store:_locked.<locals>._call — `v1.0.1:gateway/platforms/api_server_response_store.py:26`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v1.0.1:gateway/platforms/api_server_run_idempotency.py:69`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v1.0.1:gateway/platforms/api_server_run_idempotency.py:264`
- hermes_cli.config:migrate_config — `v1.0.1:hermes_cli/config.py:1172`
- hermes_cli.kanban_db_connect:connect — `v1.0.1:hermes_cli/kanban_db_connect.py:737`
- hermes_cli.kanban_db_connect:init_db — `v1.0.1:hermes_cli/kanban_db_connect.py:828`
- hermes_cli.left_core_migration.migrate:_pending — `v1.0.1:hermes_cli/left_core_migration/migrate.py:271`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v1.0.1:hermes_cli/observability/shared_metrics.py:209`
- hermes_cli.projects_db:connect — `v1.0.1:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v1.0.1:hermes_cli/sqlite_safe_read.py:150`
- persistence.sqlite._holder:StoreHolder.__del__ — `v1.0.1:persistence/sqlite/_holder.py:1524`
- persistence.sqlite._holder:StoreHolder.__init__ — `v1.0.1:persistence/sqlite/_holder.py:312`
- persistence.sqlite._holder:StoreHolder.close — `v1.0.1:persistence/sqlite/_holder.py:1458`
- persistence.sqlite.conversation._store.search:fts_rebuild_status — `v1.0.1:persistence/sqlite/conversation/_store/search.py:249`
- persistence.sqlite.conversation._store.sessions:delegate_descendant_ids — `v1.0.1:persistence/sqlite/conversation/_store/sessions.py:1552`
- persistence_assembly:Persistence.__enter__ — `v1.0.1:persistence_assembly.py:123`
- persistence_assembly:Persistence.__exit__ — `v1.0.1:persistence_assembly.py:126`
- persistence_assembly:open_persistence — `v1.0.1:persistence_assembly.py:236`
- persistence_assembly:profile_scope — `v1.0.1:persistence_assembly.py:130`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v1.0.1:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v1.0.1:plugins/platforms/discord/recovery.py:33`
- tui_gateway.session_notifications:_kb_reclaim_stray_subs — `v1.0.1:tui_gateway/session_notifications.py:506`

Unavailable alternatives: persistence.sqlite.conversation._store.search:fts_cjk_rebuild_status
Seed skips: none recorded
Escaped exceptions: none recorded

## 1.0.2 (v1.0.2)

- agent.verification_evidence:_connect — `v1.0.2:agent/verification_evidence.py:137`
- cron.delivery_queue:_connect — `v1.0.2:cron/delivery_queue.py:139`
- cron.executions:_connect — `v1.0.2:cron/executions.py:56`
- cron.incidents:_connect — `v1.0.2:cron/incidents.py:63`
- cron.notepad:_connect — `v1.0.2:cron/notepad.py:36`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__ — `v1.0.2:gateway/hosted_room_policy_checkpoint.py:23`
- gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync — `v1.0.2:gateway/hosted_room_policy_checkpoint.py:30`
- gateway.hosted_rooms:list_rooms — `v1.0.2:gateway/hosted_rooms.py:398`
- gateway.platforms.api_server_response_store:ResponseStore.__init__ — `v1.0.2:gateway/platforms/api_server_response_store.py:51`
- gateway.platforms.api_server_response_store:_locked.<locals>._call — `v1.0.2:gateway/platforms/api_server_response_store.py:26`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__ — `v1.0.2:gateway/platforms/api_server_run_idempotency.py:69`
- gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.close — `v1.0.2:gateway/platforms/api_server_run_idempotency.py:264`
- hermes_cli.config:migrate_config — `v1.0.2:hermes_cli/config.py:1160`
- hermes_cli.kanban_db_connect:connect — `v1.0.2:hermes_cli/kanban_db_connect.py:737`
- hermes_cli.kanban_db_connect:init_db — `v1.0.2:hermes_cli/kanban_db_connect.py:828`
- hermes_cli.left_core_migration.migrate:_pending — `v1.0.2:hermes_cli/left_core_migration/migrate.py:271`
- hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__ — `v1.0.2:hermes_cli/observability/shared_metrics.py:209`
- hermes_cli.projects_db:connect — `v1.0.2:hermes_cli/projects_db.py:114`
- hermes_cli.sqlite_safe_read:_TrackingMixin.close — `v1.0.2:hermes_cli/sqlite_safe_read.py:150`
- persistence.sqlite._holder:StoreHolder.__del__ — `v1.0.2:persistence/sqlite/_holder.py:1524`
- persistence.sqlite._holder:StoreHolder.__init__ — `v1.0.2:persistence/sqlite/_holder.py:312`
- persistence.sqlite._holder:StoreHolder.close — `v1.0.2:persistence/sqlite/_holder.py:1458`
- persistence.sqlite.conversation._store.search:fts_rebuild_status — `v1.0.2:persistence/sqlite/conversation/_store/search.py:249`
- persistence.sqlite.conversation._store.sessions:delegate_descendant_ids — `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:1552`
- persistence_assembly:Persistence.__enter__ — `v1.0.2:persistence_assembly.py:123`
- persistence_assembly:Persistence.__exit__ — `v1.0.2:persistence_assembly.py:126`
- persistence_assembly:open_persistence — `v1.0.2:persistence_assembly.py:236`
- persistence_assembly:profile_scope — `v1.0.2:persistence_assembly.py:130`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__ — `v1.0.2:plugins/platforms/discord/recovery.py:25`
- plugins.platforms.discord.recovery:DiscordRecoveryStore.call — `v1.0.2:plugins/platforms/discord/recovery.py:33`
- tui_gateway.session_notifications:_kb_reclaim_stray_subs — `v1.0.2:tui_gateway/session_notifications.py:506`

Unavailable alternatives: persistence.sqlite.conversation._store.search:fts_cjk_rebuild_status
Seed skips: none recorded
Escaped exceptions: none recorded
