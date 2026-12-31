---
title: Advanced settings
description: Look up configuration defaults for session recovery, automation, tools, gateways and diagnostics.
---

# Advanced settings

Looking for the basics? Start with [configuration](../user-guide/configuration.mdx). For a setting below, check your active agent first. For example:

```bash
hermes config get cron.output_retention
hermes config set cron.output_retention 100
```

The second command changes the number of saved output files per job. Use `hermes config unset cron.output_retention` to return to the inherited value. These tables show the **built-in defaults**, before overrides. Empty strings and `null` often let a platform or provider choose a value. A default does not enable the parent feature or install a plugin.

## Turn limits and recovery

| Setting | Default | When to use it |
|---|---|---|
| `agent.build_wait_timeout` | `600` | Seconds a submitted prompt waits for the agent to finish starting, including tool discovery. |
| `agent.empty_response_guard.enabled` | `true` | Limit repeated charges when the provider returns an empty answer: stop when a retry is unlikely to help, and retry once instead of three times when the request sent 50,000 input tokens or more. |
| `agent.environment_hint` | `""` | Describe an unusual local toolchain to the model. `HERMES_ENVIRONMENT_HINT` takes precedence. Never put credentials here. |
| `agent.environment_probe` | `true` | Check local Python tooling for problems worth mentioning in the prompt. |
| `agent.gateway_startup_restore_drain_timeout` | `30` | Seconds to wait for restored turns before opening inbound traffic. Zero waits indefinitely. |
| `agent.gateway_startup_warmup_timeout` | `20` | Longest time, in seconds, that a message sent during startup waits for warm-up. Clients can connect before warm-up ends. Zero skips warm-up. |
| `agent.gateway_timeout_warning` | `900` | Warn once after this many inactive seconds without interrupting the turn. Zero disables the warning. |
| `agent.intent_ack_continuation` | `"auto"` | Nudge a model that promises an action but calls no tool. `auto` follows the API mode. |
| `agent.parallel_tool_call_guidance` | `true` | Include guidance about batching independent tool calls. This does not change which tools can run together. |
| `agent.reasoning_echo` | `false` | Compatibility entry, **not** the route switch. For a proxy that needs reasoning padding, set `reasoning_echo` on the model or fallback entry. |
| `agent.sanitizer_heal_escalation_threshold` | `3` | Number of transcript repairs in ten minutes that triggers a diagnostic notice. Zero disables escalation. |
| `agent.task_completion_guidance` | `true` | Include guidance to complete requested work and report blockers. |
| `compression.abort_on_summary_failure` | `false` | Keep the existing context when summarization fails rather than continuing with a lossy fallback. |
| `compression.max_attempts` | `3` | Maximum compression attempts in a cycle, from 1 to 10. |
| `sessions.auto_archive_days` | `3` | Days of inactivity before hiding a chat when `sessions.auto_archive` is enabled. This does not delete it. |
| `sessions.fts_optimize_notice` | `"advise"` | How to report search-index maintenance: `advise`, `require` or `off`. |
| `sessions.show_subagents` | `false` | Include delegated runs in supported session lists. Turn it on to investigate a worker's history. |

## Scheduled and delegated work

| Setting | Default | When to use it |
|---|---|---|
| `cron.output_retention` | `50` | Markdown output files retained per job, newest first. Nonpositive disables pruning; execution history is separate. |
| `cron.session_db_timeout_seconds` | `10` | Seconds allowed per post-run cleanup operation. Zero removes the timeout. |
| `delegation.inherit_mcp_toolsets` | `true` | Keep parental MCP toolsets when an integration narrows the child's tool list. |
| `delegation.max_summary_chars` | `24000` | Static limit on returned summary characters. Zero removes this limit, not the parent's context budget. |
| `delegation.subagent_auto_approve` | `false` | Let the noninteractive worker callback approve commands without asking. Leave off for untrusted work. |
| `kanban.notify_in_gateway` | `true` | Poll and deliver board subscriptions. This is separate from dispatching work. |
| `kanban.worker_log_backup_count` | `1` | Rotated log copies per worker. Zero keeps no previous copy. |
| `kanban.worker_log_rotate_bytes` | `2097152` | Rotate a worker log above this size in bytes (2 MiB by default). |
| `bot_mode.turn_wait_seconds` | `120` | Seconds a delivery can wait for the receiving agent's current turn before reporting `target_busy`. |

## Desktop, files and computer control

| Setting | Default | When to use it |
|---|---|---|
| `attachments.storage` | `"hermes-home"` | Stage uploads under the agent home. Choose `workspace` for `.hermes/attachments` inside the workspace so restricted workers can read files. Consider who can access that folder. |
| `desktop.auto_continue.enabled` | `true` | On recovery, allow a recent interrupted turn to resubmit its prompt. Disable if you prefer to review partial work first. |
| `desktop.auto_continue.freshness_minutes` | `15` | Maximum age of an interruption eligible for automatic continuation, in minutes. |
| `desktop.auto_continue.max_attempts` | `2` | Limit automatic attempts for the same interrupted turn to avoid a crash loop. |
| `desktop.disable_gpu` | `"auto"` | Control hardware acceleration at launch. `true` disables GPU use; `auto` lets Hermes choose. |
| `desktop.password_store` | `"auto"` | Select the Linux desktop password store at startup. Ignored on other systems. |
| `desktop.renderer_accessibility` | `true` | Expose the renderer accessibility tree. Disabling can interfere with assistive software. |
| `computer_use.ax_max_elements` | `200` | Bound the number of accessibility elements in a capture. |
| `computer_use.capture_after_mode` | `"som"` | For a follow-up capture, `som` shows numbered elements and `vision` returns pixels alone. |
| `computer_use.max_image_dimension` | `1456` | Limit the longest screenshot edge in pixels. Zero disables resizing. |
| `updates.refresh_cua_driver` | `true` | Allow the updater to refresh the computer-control driver on supported installs. |

## Terminal and message display

| Setting | Default | When to use it |
|---|---|---|
| `display.battery` | `false` | Show battery status when a battery is available. |
| `display.busy_steer_ack_enabled` | `true` | Acknowledge a steering message sent while a turn is busy. |
| `display.cli_refresh_interval` | `1.0` | Classic CLI refresh interval in seconds. |
| `display.ephemeral_system_ttl` | `0` | Delete short-lived system notices after this many seconds on supported platforms. Zero leaves them in place. |
| `display.friendly_tool_labels` | `true` | Use readable names for known tools in progress updates. |
| `display.inline_diffs` | `true` | Show inline previews of file edits. |
| `display.persist_prompts` | `true` | Keep a one-line record of resolved approval and clarification prompts in scrollback. |
| `display.persistent_output` | `true` | Preserve terminal output in scrollback. Disable if your emulator has problems replaying it. |
| `display.persistent_output_max_lines` | `200` | Line limit for replaying persistent output. |
| `display.platforms.slack.streaming` | `false` | Override streaming for Slack rather than changing every platform. |
| `display.reasoning_full` | `false` | Show full available reasoning instead of a shortened preview where supported. |
| `display.resume_exchanges` | `10` | Maximum user and assistant pairs in a resume recap. |
| `display.resume_max_assistant_chars` | `200` | Character limit for earlier assistant replies in the recap. |
| `display.resume_max_assistant_lines` | `3` | Line limit for earlier assistant replies in the recap. |
| `display.resume_max_user_chars` | `300` | Character limit per user message in the recap. |
| `display.resume_skip_tool_only` | `true` | Omit tool-only exchanges from the recap, not the saved history. |
| `display.tui_agents_nudge` | `true` | Show a one-time hint about watching delegated work with `/agents`. |
| `display.tui_auto_resume_recent` | `false` | Resume a recent conversation automatically on TUI startup. |
| `display.tui_native` | `false` | Use native terminal scrollback without mouse tracking in the TUI. Try `hermes --native` for one launch. |
| `display.turn_completion_explainer` | `true` | Explain why a turn ended without a normal text reply. |
| `display.user_message_preview.first_lines` | `2` | Lines retained at the beginning of a shortened user message. |
| `display.user_message_preview.last_lines` | `2` | Lines retained at the end of a shortened user message. |
| `paste_collapse_char_threshold` | `10000` | A terminal paste with this many characters becomes a file reference instead of staying as text in the input. `0` turns this check off. |
| `paste_collapse_threshold` | `50` | The same check by number of lines. `0` turns it off. |
| `paste_collapse_threshold_fallback` | `50` | The line check for terminals without bracketed paste. `0` turns it off. |

## Messaging and gateway behavior

| Setting | Default | When to use it |
|---|---|---|
| `discord.approval_mentions` | `false` | Mention allowed users when requesting approval in shared channels. |
| `discord.approval_mentions_scope` | `"all"` | With mentions enabled, `participants` limits pings in Discord threads to allowlisted users who wrote the starter or one of the last 100 messages. Only admins count when approvals require an admin. Hermes mentions the full numeric allowlist outside threads, when no eligible participant matches, when history is unavailable, or when the shared two-second lookup times out. This setting does not change who can approve. |
| `discord.server_actions` | `""` | Limit server actions with a list or comma-separated names. Empty allows all actions permitted by the bot's permissions and intents. |
| `mattermost.free_response_channels` | `""` | Comma-separated channel IDs where no mention is needed. |
| `mattermost.require_mention` | `true` | Require a mention before replying in channels outside the exception list. |
| `telegram.extra.rich_messages` | `false` | Use rich message formatting on supported clients. |
| `telegram.extra.rich_drafts` | `false` | Enable experimental rich draft previews in direct messages. |
| `telegram.extra.allow_cjk_rich_messages` | `false` | Allow rich formatting for Chinese, Japanese and Korean text if your client renders it correctly. |
| `gateway.restart_loop_guard.window_seconds` | `60` | Minimum window in seconds for grouping consecutive restarts. |
| `gateway.restart_loop_guard.max_gap_seconds` | `300` | Maximum gap between chained restarts, floored by the window. Repeated restarts can suspend automatic resume, not inbound messages. |
| `gateway.scale_to_zero.idle_timeout_minutes` | `2` | Minutes of inactivity before an eligible on-demand gateway exits. Nonpositive or non-finite values use the default. |
| `dashboard.compute_host_heartbeat_secs` | `15` | Heartbeat interval in seconds for an isolated dashboard compute process. |
| `dashboard.compute_host_respawn_max` | `3` | Restart allowance for the isolated compute process. |

## Models, connections and voice

| Setting | Default | When to use it |
|---|---|---|
| `local_runtime.models_max` | `4` | Configured resident model cap for the local router. The runtime may size it for available memory. |
| `local_runtime.port` | `0` | Managed local server port. Zero selects an available port at launch. |
| `mcp.auto_reload_on_config_change` | `true` | Reload changed MCP connections in the classic CLI. If off, use `/reload mcp`. |
| `mcp_discovery_timeout` | `1.5` | Interactive startup wait in seconds for MCP discovery, not a tool execution timeout. |
| `mcp_single_query_discovery_timeout` | `15.0` | Discovery wait in seconds for a single query, so slower servers can become available before the request. |
| `moa.active_preset` | `""` | Selected mixture-of-agents preset, if any. |
| `moa.save_traces` | `false` | Save mixture-of-agents traces. Treat these files as private conversation data. |
| `moa.trace_dir` | `""` | Override the trace directory, normally `moa-traces` under the agent home. |
| `models_dev.url` | `""` | Override the models.dev metadata feed. Empty uses `https://models.dev/api.json`. |
| `wake_word.sherpa.model_dir` | `""` | Local Sherpa keyword model directory. Empty allows the default model download. |
| `x_search.reasoning_effort` | `null` | Override reasoning effort for X search. Null keeps the model default. |

## Storage and diagnostics

| Setting | Default | When to use it |
|---|---|---|
| `context.memory_trim.enabled` | `true` | Allow periodic attempts to return unused process memory to the OS. |
| `context.memory_trim.cooldown_seconds` | `60.0` | Minimum interval between normal trim attempts, in seconds. |
| `context.memory_trim.info_log_min_delta_mb` | `0.0` | Skip informational entries for smaller memory changes in MiB. |
| `context.memory_trim.log_every_n` | `1` | Log every Nth periodic trim; forced trims are separate. |
| `database.journal_size_limit` | `null` | SQLite journal size limit in bytes. Null leaves the normal database policy in effect. |
| `database.wal_autocheckpoint` | `null` | WAL page threshold for automatic checkpoints. Null leaves the normal policy in effect. |
| `doctor.live_probe_timeout` | `10` | Seconds per real service probe with `hermes doctor --live`. |
| `logging.level` | `"INFO"` | Minimum severity for `agent.log`. |
| `logging.max_size_mb` | `5` | Size per log file before rotation, in MiB. |
| `logging.backup_count` | `3` | Number of rotated log files kept. |
| `monitoring.gateway_health_export.metrics_enabled` | `true` | Include metrics when gateway health export is configured. |
| `monitoring.gateway_health_export.diagnostic_events_enabled` | `true` | Include diagnostic events in configured exports. |
| `monitoring.gateway_health_export.warning_error_events_enabled` | `true` | Include warning and error events in configured exports. |
| `monitoring.gateway_health_export.export_interval_seconds` | `60` | Seconds between metric exports. |
| `monitoring.gateway_health_export.logs_export_interval_seconds` | `5` | Seconds between log exports. |
| `monitoring.gateway_health_export.resource_attributes.deployment.environment.name` | `"production"` | Deployment label. Under `resource_attributes`, use the literal key `deployment.environment.name`. |
| `monitoring.gateway_health_export.resource_attributes.service.name` | `"hermes-gateway"` | Service label. Under `resource_attributes`, use the literal key `service.name`. |
| `telemetry.shared_metrics.endpoint` | `"https://telemetry.nousresearch.com/v1/telemetry"` | Destination for shared metrics **if enabled**. Setting an endpoint is not consent to share metrics. |

## Instruction files and vaults

| Setting | Default | When to use it |
|---|---|---|
| `security.acked_advisories` | `[]` | IDs of notices already acknowledged. This records acknowledgment, not remediation. |
| `security.protected_instruction_files` | `true` | Request approval for edits to protected instruction files through the file tools. |
| `security.protected_instruction_extra_patterns` | `[]` | Additional basename globs for protected instruction files, for example `*.mdc`. |
| `vault.bitwarden.binary_path` | `""` | Absolute path to `bw`. Empty searches `PATH`. |
| `vault.onepassword.binary_path` | `""` | Absolute path to `op`. Empty searches `PATH`. |
