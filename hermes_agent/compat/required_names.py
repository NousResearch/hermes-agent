"""Old names a supported release reaches after its updater swaps in a newer checkout.

``scripts/move/generate_shims.py`` writes a shim at the old location of each name whose module has
moved (``moves.MOVES``). Supported: release-channel releases from v0.21.6 to the current one, and
their canaries. Kinds:

- ``package``: ``<name>/__init__.py``; a fresh process imports the old package name.
- ``module``: a release imports the name where the finder is not installed: lazily, after the swap,
  under a package its updater loaded before (Python looks on the old package's ``__path__``), or
  first thing in a fresh process (a launcher's ``import hermes_bootstrap``).
- ``by-path``: a release runs or loads the file by path.
- ``exists``: a release checks that the file exists and does not load it. The file is a marker that
  raises ImportError when loaded: a process that started before the update must not get the moved
  package through its old folder.
- ``copy``: a release runs the file without the application on the path (``python -I -S``, or the
  file copied out alone), or fetches it from main by URL; the old path holds a byte copy of the moved file.
- ``hand``: the old path holds hand-written code that must run before ``hermes_agent`` is
  importable. The generator does not write it; ``--check`` fails while it is missing or is a shim.

Comments: the releases that reach the name, and one caller. Plain literals, importable on Python 3.11.

Two names are here for people, not releases: the documentation tells users to run ``python cli.py``
and to drop a provider file into ``providers/``. Moved modules on the published plugin API
(``hermes_cli/data/plugin_api.json``) are here for plugins, which import them on every release, also in a
gateway that started before the update.

``REQUIRED_TEXT``: text a release searches for in the file at the old path. The shim carries it in a
comment. The text is fixed by the releases that read it.
"""

REQUIRED_NAMES: dict[str, str] = {
    "acp_adapter": "package",  # fresh processes: -m, launchers, service units
    # An editor's ACP server outlives the update (it survives the gateway restart): its handlers
    # import these lazily, and Python looks for them on the old package's __path__.
    "acp_adapter.catalog": "module",  # v0.22.1..v0.23.1: acp_adapter/gateway_server.py:350@v0.23.1
    "acp_adapter.edit_approval": "module",  # v0.21.6..v0.23.1: acp_adapter/events.py:165@v0.23.1
    "acp_adapter.elicitation": "module",  # v0.22.1..v0.23.1: acp_adapter/gateway_server.py:1162@v0.23.1
    "acp_adapter.gateway_commands": "module",  # v0.22.3..v0.23.1: acp_adapter/gateway_server.py:42@v0.23.1
    "acp_adapter.gateway_media": "module",  # v0.22.3..v0.23.1: acp_adapter/gateway_server.py:785@v0.23.1
    "acp_adapter.gateway_session_meta": "module",  # v0.22.3..v0.23.1: acp_adapter/gateway_commands.py:38@v0.23.1
    "agent": "package",  # fresh processes: -m, launchers, service units
    "agent.secret_sources": "package",  # parent of agent.secret_sources.registry
    "cron": "package",  # fresh processes: -m, launchers, service units
    "gateway": "package",  # fresh processes: -m, launchers, service units
    "gateway.platforms": "package",  # parent of gateway.platforms._shared
    "hermes_cli": "package",  # fresh processes: -m, launchers, service units
    "hermes_cli.local_runtime": "package",  # parent of hermes_cli.local_runtime.processes
    "hermes_cli.observability": "package",  # parent of hermes_cli.observability.shared_metrics_disabled
    "plugins": "package",  # fresh processes: -m, launchers, service units
    "providers": "package",  # fresh processes: `import providers`; documented drop-in folder providers/<name>.py
    "tools": "package",  # fresh processes: -m, launchers, service units
    "tui_gateway": "package",  # fresh processes: -m, launchers, service units
    # Sessions that outlive an update import these compaction modules lazily from code they had
    # already loaded: the compaction package move (#176395) swapped the files underneath them.
    "agent.agent_init_compression_notice": "module",  # v0.22.6..canary.20261225T064627Z-v1.1.1: agent/status_output.py:35@canary.20261225T064627Z-v1.1.1
    "agent.compaction_display": "module",  # v0.21.6..canary.20261225T064627Z-v1.1.1: hermes_cli/cli_backtrack_browse.py:26@v1.1.0 (also gateway/platforms/api_server.py:310, gateway/session_transcript_rows.py, hermes_cli/web_routers/sessions.py)
    "agent.compaction_events": "module",  # v0.21.6..canary.20261225T064627Z-v1.1.1: agent/turn_preflight.py:507@v1.1.0 (also agent/codex_runtime.py:291, gateway/session_mutation_compress.py)
    "agent.context_breakdown": "module",  # v0.21.6..canary.20261226T064437Z-v1.1.1: gateway/slash_commands_status.py:223@canary.20261226T064437Z-v1.1.1 (also /context and session_usage: gateway/session_usage.py:35, gateway/session_tui_reads.py:104, tui_gateway/methods_slash.py, hermes_cli/cli_info_mixin.py)
    "agent.delegation_context": "module",  # v0.22.7..v0.23.0: tools/environments/local.py:307@v0.23.0
    "agent.compression_automation": "module",  # v2026.9.11..v1.1.0: agent/conversation_compression.py:3065@v1.1.0
    "agent.compression_lock_attestation": "module",  # v0.21.6..v1.1.0: agent/turn_api_request.py:260@v1.1.0
    "agent.compression_marker": "module",  # v0.21.6..v1.1.0: agent/context_compressor_prune.py:172@v1.1.0
    "agent.conversation_compression": "module",  # v0.21.6..canary.20261228T065539Z-v1.1.2: agent/codex_runtime.py:278@canary.20261228T065539Z-v1.1.2 (also agent/agent_init.py:1793, agent/chat_completion_helpers.py:1720, agent/compaction/_feasibility.py:21)
    "agent.conversation_compression_archive": "module",  # v0.21.6..v1.1.0: agent/conversation_compression.py:3470@v1.1.0
    "agent.conversation_compression_checkpoint": "module",  # v0.21.6..v1.1.0: agent/agent_init.py:1324@v1.1.0
    "agent.conversation_compression_deadline": "module",  # rc.1-v0.22.2..canary.20261225T064627Z-v1.1.1: gateway/run_turn_hygiene.py:283@canary.20261225T064627Z-v1.1.1 (also agent/conversation_compression.py:2809, agent/compression_facade.py:265)
    "agent.conversation_compression_feasibility": "module",  # v0.23.0..v1.1.0: agent/agent_runtime_helpers.py:1842@v1.1.0
    "agent.conversation_compression_image_shrink": "module",  # v0.21.6..v1.1.0: agent/turn_request_assembly.py:139@v1.1.0
    "agent.compaction.conversation_compression_image_shrink": "module",  # canary.20261226T064437Z-v1.1.1: agent/turn_request_assembly.py:139@canary.20261226T064437Z-v1.1.1
    "agent.compaction.context_compressor_handoff_drive": "module",  # canary.20261226T064437Z-v1.1.1: agent/conversation_loop.py:194@canary.20261226T064437Z-v1.1.1
    "agent.compaction.conversation_compression_feasibility": "module",  # canary.20261226T064437Z-v1.1.1..canary.20261226T205946Z-v1.1.1: agent/route_binding.py:210@canary.20261226T205946Z-v1.1.1 (also agent/agent_runtime_helpers.py:1843, agent/chat_completion_helpers.py:1948)
    "agent.compaction.conversation_compression_scaffolding": "module",  # canary.20261226T064437Z-v1.1.1..canary.20261226T205946Z-v1.1.1: agent/turn_context.py:1241@canary.20261226T205946Z-v1.1.1 (also agent/compaction/conversation_compression_reply_anchor.py:329)
    "agent.compaction.context_pin": "module",  # canary.20261226T205946Z-v1.1.1: agent/agent_init.py:1668@canary.20261226T205946Z-v1.1.1
    "agent.compaction.conversation_compression_reply_anchor": "module",  # canary.20261226T064437Z-v1.1.1..canary.20261226T205946Z-v1.1.1: agent/conversation_compression.py:1758@canary.20261226T205946Z-v1.1.1
    "agent.compaction.image_token_cost": "module",  # canary.20261226T205946Z-v1.1.1: agent/chat_completion_helpers.py:396@canary.20261226T205946Z-v1.1.1
    "agent.compaction.usage_anchor": "module",  # canary.20261226T205946Z-v1.1.1: agent/anthropic_thinking_replay.py:194@canary.20261226T205946Z-v1.1.1
    "agent.compaction.replay_cleanup": "module",  # main 6a312e46653..589490d613b: agent/turn_context.py:1861@589490d613b
    # Collapsed into agent.compaction.ui.display: sessions of the canaries and v1.1.2 that outlive an update
    # import these lazily from status, /context, usage, transcript and /compress code they had already loaded.
    "agent.compaction.agent_init_compression_notice": "module",  # canary.20261226T064437Z-v1.1.1..v1.1.2: agent/status_output.py:35@v1.1.2
    "agent.compaction.compaction_display": "module",  # canary.20261226T064437Z-v1.1.1..v1.1.2: gateway/platforms/api_server.py:310@v1.1.2 (also gateway/session_transcript_rows.py, hermes_cli/cli_backtrack_browse.py, hermes_cli/web_routers/sessions.py)
    "agent.compaction.compaction_events": "module",  # canary.20261226T064437Z-v1.1.1..v1.1.2: agent/codex_runtime.py:307@v1.1.2 (also agent/compaction/turn/preflight_flow.py, gateway/session_mutation_compress.py)
    "agent.compaction.context_breakdown": "module",  # canary.20261226T205946Z-v1.1.1..v1.1.2: gateway/slash_commands_status.py:223@v1.1.2 (also gateway/session_usage.py:35, gateway/session_tui_reads.py:104, tui_gateway/methods_slash.py, hermes_cli/cli_info_mixin.py)
    "agent.compaction.relay_compaction": "module",  # canary.20261226T064437Z-v1.1.1: agent/compaction/compaction_events.py:276@canary.20261226T064437Z-v1.1.1 (also :290)
    "agent.compaction.manual_compression_feedback": "module",  # canary.20261226T064437Z-v1.1.1..v1.1.2: agent/compaction/conversation_compression_manual.py:106@v1.1.2 (also gateway/session_mutation_compress.py, tui_gateway/methods_slash.py, tui_gateway/session_compression.py)
    # Collapsed into agent.compaction.modes: canary sessions that outlive an update import these lazily.
    "agent.compaction.conversation_compression_manual": "module",  # canary.20261226T064437Z-v1.1.1..canary.20261228T024322Z-v1.1.2 (v1.1.2 too): gateway/slash_commands_session.py:905@canary.20261226T064437Z-v1.1.1 (also hermes_cli/cli_session_mixin.py:1033, tui_gateway/methods_slash.py:456, agent/compaction/stubs.py:1347)
    "agent.compaction.native_compaction": "module",  # canary.20261226T064437Z-v1.1.1..canary.20261228T024322Z-v1.1.2 (v1.1.2 too): agent/chat_completion_helpers.py:1418@canary.20261226T064437Z-v1.1.1 (also agent/codex_responses_adapter.py:1002, hermes_cli/model_switch.py:1767, tui_gateway/session_compression.py:103)
    "agent.compaction.prepared_compaction": "module",  # canary.20261226T205946Z-v1.1.1..canary.20261228T024322Z-v1.1.2 (v1.1.2 too): agent/agent_init.py:1812@canary.20261226T205946Z-v1.1.1 (also run_agent.py:1011, agent/turn_tool_round.py:52, agent/compaction/attempt.py:1316)
    # Regrouped into agent.compaction.turn: canary sessions that outlive an update import these lazily
    # from compaction and turn code they had already loaded.
    "agent.compaction.compression_automation": "module",  # canary.20261226T064437Z-v1.1.1..canary.20261226T205946Z-v1.1.1: agent/compaction/conversation_compression_rotation.py:254@canary.20261226T205946Z-v1.1.1 (also agent/conversation_compression.py:3064@canary.20261226T064437Z-v1.1.1)
    "agent.compaction.session_host": "module",  # canary.20261226T205946Z-v1.1.1..canary.20261227T064431Z-v1.1.1: agent/turn_overflow.py:502@canary.20261226T205946Z-v1.1.1 (also run_agent.py:191, agent/context_engine/contract.py:358, agent/compaction/compression_facade.py:245)
    "agent.compaction.turn_context_compaction": "module",  # canary.20261226T205946Z-v1.1.1..canary.20261227T064431Z-v1.1.1: agent/turn_context.py:1572@canary.20261226T205946Z-v1.1.1 (also gateway/run_watchers_idle.py:92)
    "agent.compaction.turn_preflight": "module",  # canary.20261226T205946Z-v1.1.1..canary.20261227T064431Z-v1.1.1: agent/compaction/stubs.py:1267@canary.20261226T205946Z-v1.1.1 (also agent/compaction/turn_context_compaction.py:529)
    # Collapsed into agent.compaction.persistence (store / locks): canary sessions that outlive an update
    # import these lazily from compaction, gateway and agent code they had already loaded.
    "agent.compaction.compression_lock_attestation": "module",  # canary.20261226T064437Z-v1.1.1..canary.20261228T024322Z-v1.1.2: gateway/run_inbound.py:1454@canary.20261228T024322Z-v1.1.2
    "agent.compaction.conversation_compression_archive": "module",  # canary.20261226T064437Z-v1.1.1..canary.20261228T024322Z-v1.1.2: agent/conversation_compression.py:1133@canary.20261228T024322Z-v1.1.2 (also agent/session_persistence.py:308, agent/compaction/turn/runtime_bridge.py:597)
    "agent.compaction.conversation_compression_checkpoint": "module",  # canary.20261226T064437Z-v1.1.1..canary.20261228T024322Z-v1.1.2: agent/agent_init.py:1343@canary.20261228T024322Z-v1.1.2 (also agent/codex_runtime.py:894, agent/curator.py:1121)
    "agent.compaction.conversation_compression_deadline": "module",  # canary.20261226T064437Z-v1.1.1..canary.20261228T024322Z-v1.1.2: gateway/run_turn_hygiene.py:285@canary.20261228T024322Z-v1.1.2 (also agent/conversation_compression.py:612, agent/turn_api_request.py:286)
    "agent.compaction.conversation_compression_store": "module",  # canary.20261226T064437Z-v1.1.1..canary.20261228T024322Z-v1.1.2: agent/compaction/attempt.py:986@canary.20261228T024322Z-v1.1.2 (also agent/compaction/conversation_compression_manual.py:106@canary.20261226T205946Z-v1.1.1)
    "agent.compaction.conversation_compression_watermark": "module",  # canary.20261226T064437Z-v1.1.1..canary.20261228T024322Z-v1.1.2: agent/compaction/summary.py:499@canary.20261228T024322Z-v1.1.2
    "agent.conversation_compression_manual": "module",  # v0.21.6..v1.1.0: gateway/slash_commands_session.py:867@v1.1.0 (also CLI/TUI /compress: hermes_cli/cli_session_mixin.py:1030, tui_gateway/methods_slash.py:456)
    "agent.conversation_compression_reply_anchor": "module",  # v2026.9.24..v1.1.0: agent/conversation_compression.py:2284@v1.1.0
    "agent.conversation_compression_scaffolding": "module",  # v0.21.6..v1.1.0: agent/turn_context.py:1239@v1.1.0
    "agent.conversation_compression_store": "module",  # v0.21.6..v1.1.0: agent/conversation_compression_manual.py:106@v1.1.0
    "agent.conversation_compression_watermark": "module",  # v0.21.6..v1.1.0: agent/context_compressor.py:380@v1.1.0
    "agent.context_compressor": "module",  # v0.21.6..canary.20261228T065539Z-v1.1.2: agent/agent_runtime_helpers.py:220@v1.1.2 (also agent/chat_completion_helpers.py:2102; pinned catalog plugins import it)
    "agent.context_compressor_handoff_drive": "module",  # v0.23.6..v1.1.0: agent/conversation_loop.py:194@v1.1.0
    "agent.context_compressor_prune": "module",  # v0.21.6..v1.1.0: agent/turn_identity_projection.py:66@v1.1.0
    "agent.context_compressor_summary": "module",  # v0.21.6..v1.1.0: agent/subagents/routes.py:332@v1.1.0
    "agent.context_compressor_tail": "module",  # v0.21.6..v1.1.0: agent/context_compressor.py:4349@v1.1.0
    "agent.context_pin": "module",  # v0.21.6..canary.20261226T064437Z-v1.1.1: agent/agent_init.py:1668@canary.20261226T064437Z-v1.1.1
    "agent.context_compressor_window": "module",  # v0.21.6..v1.1.0: agent/prepared_compaction.py:752@v1.1.0
    "agent.image_token_cost": "module",  # v0.21.6..canary.20261226T064437Z-v1.1.1: agent/chat_completion_helpers.py:396@canary.20261226T064437Z-v1.1.1
    "agent.manual_compression_feedback": "module",  # v0.21.6..canary.20261225T064627Z-v1.1.1: tui_gateway/methods_slash.py:458@v1.1.0 (also agent/conversation_compression_manual.py:107, gateway/session_mutation_compress.py, tui_gateway/session_compression.py, tui_gateway/session_reaper.py)
    "agent.native_compaction": "module",  # v0.21.6..v1.1.0: agent/chat_completion_helpers.py:1418@v1.1.0
    "agent.prepared_compaction": "module",  # v0.21.6..v1.1.0: agent/agent_init.py:1812@v1.1.0
    "agent.relay_compaction": "module",  # v0.21.7..v1.1.0: agent/compaction_events.py:276@v1.1.0
    "agent.replay_cleanup": "module",  # v0.21.6..v1.1.0: agent/turn_context.py:1859@v1.1.0
    "agent.turn_context_compaction": "module",  # v0.21.6..v1.1.0: agent/turn_context.py:1572@v1.1.0
    "agent.turn_preflight": "module",  # v0.21.6..v1.1.0: agent/compaction/turn_proactive_prune.py:23@v1.1.0
    "agent.turn_preflight_gate": "module",  # v0.21.6..v1.1.0: agent/turn_preflight.py:30@v1.1.0
    "agent.turn_proactive_prune": "module",  # v0.21.6..v1.1.0: agent/turn_context_compaction.py:147@v1.1.0
    "agent.usage_anchor": "module",  # v0.21.6..canary.20261226T064437Z-v1.1.1: agent/anthropic_thinking_replay.py:194@canary.20261226T064437Z-v1.1.1
    "agent.outbound_webhooks": "module",  # v0.21.6..v0.22.6: hermes_cli/plugins.py:1261@v0.22.6
    "agent.retry_utils": "module",  # v0.22.7..v0.23.0: utils.py:259@v0.23.0
    "agent.safe_worker_policy": "module",  # v0.22.7..v0.23.0: hermes_cli/env_loader.py:536@v0.23.0
    "agent.secret_scope": "module",  # v0.22.7..v0.23.0: hermes_cli/config.py:1419@v0.23.0
    "agent.secret_sources.registry": "module",  # v0.21.6..v0.22.6: hermes_cli/plugins.py:1271@v0.22.6
    "agent.shell_hooks": "module",  # v0.21.6..v0.22.6: hermes_cli/plugins.py:1260@v0.22.6
    "agent.skill_utils": "module",  # v0.22.7..v0.23.0: hermes_cli/profiles.py:812@v0.23.0
    "agent.terminal_env_registry": "module",  # v0.22.7..v0.23.0: tools/environments/local_env_policy.py:405@v0.23.0
    "cli": "module",  # documented user command: `python cli.py` (README, /toolsets help text)
    "gateway.config": "module",  # v0.22.7..v0.23.0: hermes_cli/gateway_multiplex_mode.py:64@v0.23.0
    "gateway.config_env": "module",  # v0.21.6..v0.23.0: gateway/config.py:891@v0.23.0
    "gateway.config_loader": "module",  # v0.21.6..v0.23.0: gateway/config.py:831@v0.23.0
    "gateway.control_socket": "module",  # v0.22.7..v0.23.0: hermes_cli/update_receipt.py:1043@v0.23.0
    "gateway.drain_control": "module",  # v0.22.7..v0.23.0: gateway/host_rendezvous.py:290@v0.23.0
    "gateway.host_attach": "module",  # v0.22.7..v0.23.0: gateway/status.py:748@v0.23.0
    "gateway.host_rendezvous": "module",  # v0.22.7..v0.23.0: gateway/host_attach.py:198@v0.23.0
    "gateway.host_topology": "module",  # v0.22.7..v0.23.0: gateway/status.py:1306@v0.23.0
    "gateway.lifecycle_ledger": "module",  # v0.22.7..v0.23.0: hermes_cli/gateway_windows.py:1199@v0.23.0
    "gateway.platform_activation": "module",  # v0.22.7..v0.23.0: gateway/config_loader.py:540@v0.23.0
    "gateway.platform_registry": "module",  # v0.21.6..v0.23.0: gateway/config_loader.py:531@v0.23.0
    "gateway.platforms._shared": "module",  # v0.22.7..v0.23.0: gateway/config_loader.py:441@v0.23.0
    "gateway.profile_routing": "module",  # v0.21.6..v0.22.6: gateway/config.py:779@v0.22.6
    "gateway.run": "module",  # v0.22.7..v0.23.0: hermes_cli/gateway_migrate.py:443@v0.23.0
    "gateway.runtime_bootstrap_windows": "module",  # v0.22.7..v0.23.0: gateway/control_socket.py:514@v0.23.0
    "gateway.runtime_ownership": "module",  # v0.22.7..v0.23.0: gateway/status.py:1001@v0.23.0
    "gateway.session_context": "module",  # v0.22.7..v0.23.0: tools/environments/local.py:252@v0.23.0
    "gateway.shutdown_forensics": "module",  # v0.22.6..v0.23.0: hermes_cli/update_cmd_fleet_unit_budget.py:21@v0.23.0
    "gateway.shutdown_watchdog": "module",  # v0.22.7..v0.23.0: hermes_cli/gateway.py:449@v0.23.0
    "gateway.status": "module",  # v0.22.7..v0.23.0: hermes_cli/update_pause_record.py:820@v0.23.0
    "gateway.status_pid_records": "module",  # v0.22.7..v0.23.0: gateway/status.py:2044@v0.23.0
    "hermes_cli.active_sessions": "module",  # v0.22.7..v0.23.0: hermes_cli/process_identity.py:478@v0.23.0
    "hermes_cli.agent_plugins": "module",  # v0.21.6..v0.22.6: hermes_cli/plugins_manifest.py:515@v0.22.6
    "hermes_cli.approval_transport": "module",  # v0.21.6..v0.22.6: hermes_cli/plugins.py:1382@v0.22.6
    "hermes_cli.auth": "module",  # v0.21.6..v0.23.0: gateway/config.py:864@v0.23.0
    "hermes_cli.config_backups": "module",  # v0.22.7..v0.23.0: hermes_cli/config_effective.py:102@v0.23.0
    "hermes_cli.config_home": "module",  # v0.22.7..v0.23.0: hermes_cli/config.py:582@v0.23.0
    "hermes_cli.curses_ui": "module",  # v0.22.7..v0.23.0: hermes_cli/setup.py:262@v0.23.0
    "hermes_cli.dashboard_procs": "module",  # v0.22.7..v0.23.0: hermes_cli/update_fleet_scope.py:101@v0.23.0
    "hermes_cli.gateway": "module",  # v0.22.7..v0.23.0: hermes_cli/update_cmd_fleet.py:1008@v0.23.0
    "hermes_cli.gateway_command_errors": "module",  # v0.22.7..v0.23.0: hermes_cli/gateway.py:2536@v0.23.0
    "hermes_cli.gateway_migrate": "module",  # v0.22.7..v0.23.0: hermes_cli/update_cmd_fleet_verify.py:499@v0.23.0
    "hermes_cli.gateway_migrate_guards": "module",  # v0.22.7..v0.23.0: hermes_cli/gateway.py:587@v0.23.0
    "hermes_cli.gateway_multiplex_mode": "module",  # v0.22.7..v0.23.0: hermes_cli/gateway.py:4156@v0.23.0
    "hermes_cli.gateway_multiplex_s6": "module",  # v0.22.7..v0.23.0: hermes_cli/gateway_migrate.py:1221@v0.23.0
    "hermes_cli.gateway_multiplex_served": "module",  # v0.22.7..v0.23.0: hermes_cli/gateway.py:4143@v0.23.0
    "hermes_cli.gateway_service_owner": "module",  # v0.22.7..v0.23.0: hermes_cli/gateway.py:3359@v0.23.0
    "hermes_cli.gateway_windows": "module",  # v0.22.7..v0.23.0: hermes_cli/update_cmd_windows.py:1525@v0.23.0
    "hermes_cli.gateway_windows_legacy": "module",  # v0.22.7..v0.23.0: hermes_cli/gateway_windows.py:968@v0.23.0
    "hermes_cli.github_api": "module",  # v0.22.7..v0.23.0: hermes_cli/source_check.py:122@v0.23.0
    "hermes_cli.kanban_db": "module",  # v0.22.7..v0.23.0: agent/delegation_context.py:116@v0.23.0
    "hermes_cli.local_runtime.processes": "module",  # v0.22.7..v0.23.0: hermes_cli/_subprocess_compat.py:854@v0.23.0
    "hermes_cli.main": "module",  # v0.22.7..v0.23.0: fresh-process import, hermes_cli/update_cmd_validation.py:10
    "hermes_cli.moa_config": "module",  # v0.22.7..v0.23.0: hermes_cli/config.py:2263@v0.23.0
    "hermes_cli.observability.shared_metrics_disabled": "module",  # v0.22.7..v0.23.0: hermes_cli/config.py:3289@v0.23.0
    "hermes_cli.observability.shared_metrics_update": "module",  # v0.21.6..v0.23.0: hermes_cli/update_receipt.py:853@v0.23.0
    "hermes_cli.plugins": "module",  # v0.22.7..v0.23.0: gateway/config_loader.py:529@v0.23.0
    "hermes_cli.plugins_cmd_catalog": "module",  # v0.21.6..v0.22.6: hermes_cli/plugins_discovery.py:328@v0.22.6
    "hermes_cli.plugins_discovery": "module",  # v0.22.7..v0.23.0: hermes_cli/gateway_migrate.py:444@v0.23.0
    "hermes_cli.profiles": "module",  # v0.22.7..v0.23.0: hermes_cli/update_cmd_fleet.py:90@v0.23.0
    "hermes_cli.pt_input_extras": "module",  # v0.22.7..v0.23.0: hermes_cli/curses_ui.py:95@v0.23.0
    "hermes_cli.runtime_state": "module",  # v0.22.7..v0.23.0: hermes_cli/update_receipt.py:285@v0.23.0
    "hermes_cli.service_manager": "module",  # v0.22.7..v0.23.0: hermes_cli/gateway_migrate.py:1222@v0.23.0
    "hermes_cli.setup": "module",  # v0.22.7..v0.23.0: hermes_cli/gateway_windows.py:921@v0.23.0
    "hermes_cli.update_cmd_drain_report": "module",  # v0.22.7..v0.23.0: hermes_cli/update_cmd_fleet.py:1146@v0.23.0
    "hermes_cli.update_cmd_fleet_checkout": "module",  # v0.22.7..v0.23.0: hermes_cli/update_cmd_fleet.py:380@v0.23.0
    "hermes_cli.update_cmd_fleet_gatewayless": "module",  # v0.22.7..v0.23.0: hermes_cli/update_cmd_fleet.py:339@v0.23.0
    "hermes_cli.update_cmd_fleet_unit_budget": "module",  # v0.22.6..v0.23.0: hermes_cli/update_cmd_posix_pause.py:355@v0.22.6
    "hermes_cli.update_cmd_stale_survivors": "module",  # v0.22.7..v0.23.0: hermes_cli/update_cmd_fleet_verify.py:382@v0.23.0
    "hermes_cli.update_fleet_scope": "module",  # v0.22.7..v0.23.0: hermes_cli/update_cmd_fleet.py:729@v0.23.0
    "hermes_cli.update_lock": "module",  # v0.22.7..v0.23.0: hermes_cli/update_custody.py:177@v0.23.0
    "hermes_cli.update_restart_recovery": "module",  # v0.22.7..v0.23.0: hermes_cli/update_host_obligation.py:61@v0.23.0
    "hermes_cli.update_serve_obligations": "module",  # v0.21.6..v0.23.0: hermes_cli/update_receipt.py:660@v0.22.6
    "hermes_cli.update_stage": "module",  # v0.22.7..v0.23.0: hermes_cli/update_cmd_fleet.py:1695@v0.23.0
    "hermes_cli.version_info": "module",  # v0.22.7..v0.23.0: hermes_cli/update_cmd_fleet.py:144@v0.23.0
    "hermes_bootstrap": "hand",  # v0.21.6..v0.23.0: every launcher script and inline launch command, -I, no finder: hermes_cli/_launchers.py:68,499@v0.23.0; it repairs a killed update that moved hermes_agent/ aside
    "hermes_constants": "module",  # v0.21.6..v0.23.0: launcher --print-runtime-command, before hermes_bootstrap: hermes_cli/_launchers.py:61,492,504@v0.23.0
    "hermes_state_common": "module",  # v0.22.7..v0.23.1: the updater reads its text, see REQUIRED_TEXT
    "model_tools": "module",  # v0.22.7..v0.23.0: fresh-process import, hermes_cli/update_cmd_validation.py:10
    "run_agent": "module",  # v0.22.7..v0.23.0: fresh-process import, hermes_cli/update_cmd_validation.py:10
    # A process that outlives the update and ran no command before it imports this lazily on its next
    # terminal call. On v0.21.6..v0.23.1 utils is one file, so this file cannot reach utils.text there.
    "tools.ansi_strip": "module",  # v0.21.6..v0.23.5: tools/terminal_tool_result.py:247@v0.23.5
    # A process that outlives the update imports these lazily on its next turn, message, tool call or human
    # prompt. tools.approval and tools.clarify_gateway are also on the published plugin API.
    "tools.approval": "module",  # v0.21.6..v0.23.5: gateway/run_turn_runner.py:1081@v0.23.5; plugins: hermes_cli/data/plugin_api.json:157
    "tools.approval_context": "module",  # v0.21.6..v0.23.5: model_tools.py:846@v0.23.5
    "tools.approval_notify_lease": "module",  # v0.23.2..v0.23.5: tools/approval.py:685@v0.23.5
    "tools.approval_wrappers": "module",  # v0.23.2..v0.23.5: tools/approval_detection.py:441@v0.23.5
    "tools.approval_yolo": "module",  # v0.21.6..v0.23.5: gateway/run_turn_prepare.py:785@v0.23.5
    "tools.clarify_gateway": "module",  # v0.21.6..v0.23.5: gateway/run_inbound.py:385@v0.23.5; plugins: hermes_cli/data/plugin_api.json:166
    "tools.human_input_hooks": "module",  # v0.21.6..v0.23.5: tools/clarify_tool.py:124@v0.23.5
    "tools.self_repo_guard": "module",  # v0.21.6..v0.23.5: tools/terminal_tool_guards.py:670@v0.23.5
    "tools.slash_confirm": "module",  # v0.21.6..v0.23.5: gateway/run_inbound.py:275@v0.23.5
    "tools.write_approval": "module",  # v0.21.6..v0.23.5: tools/memory_tool.py:88@v0.23.5
    # A process that outlives the update reaches these lazily: the Bot Desktop on its next tool call or
    # prompt build, the roster on its next session, the rest on its first message_agent call (the old
    # tools/bot_mode_dm.py imports its siblings inside functions) or the hourly gateway housekeeping.
    # A process that loaded tools.bot_desktop before the update looks its other children up in the old
    # folder (its finder has no key for them): status, start, thumbnail, install and the viewer route.
    "tools.bot_delivery_status": "module",  # v0.23.3..v0.23.5: gateway/session_teammate_waits.py:24@v0.23.5
    "tools.bot_desktop": "package",  # v0.21.6..v0.23.5: hermes_cli/profiles.py:1639@v0.23.5
    "tools.bot_desktop.browser": "module",  # v0.21.6..v0.23.5: tools/bot_desktop/runtime.py:618@v0.23.5
    "tools.bot_desktop.idle_watch": "module",  # v0.22.6..v0.23.5: tools/bot_desktop/runtime.py:791@v0.23.5
    "tools.bot_desktop.install": "module",  # v0.21.6..v0.23.5: tui_gateway/methods_display.py:196@v0.23.5
    "tools.bot_desktop.lease": "module",  # v0.21.6..v0.23.5: hermes_cli/subcommands/computer_use_screen.py:13@v0.23.5
    "tools.bot_desktop.placement": "module",  # v0.21.6..v0.23.5: tools/computer_use/cua_backend.py:166@v0.23.5
    "tools.bot_desktop.resources": "module",  # v0.21.6..v0.23.5: tools/bot_desktop/runtime.py:753@v0.23.5
    "tools.bot_desktop.rfb_filter": "module",  # v0.21.6..v0.23.5: hermes_cli/web_routers/display.py:146@v0.23.5
    "tools.bot_desktop.runtime": "module",  # v0.21.6..v0.23.5: tools/environments/local.py:905@v0.23.5
    "tools.bot_desktop.sandbox_host": "module",  # v0.21.6..v0.23.5: tools/bot_desktop/runtime.py:338@v0.23.5
    "tools.bot_desktop.thumbnail": "module",  # v0.21.6..v0.23.5: tui_gateway/methods_display.py:72@v0.23.5
    "tools.bot_failure_reasons": "module",  # v0.21.6..v0.23.5: gateway/hosted_room_discussion.py:221@v0.23.5
    "tools.bot_live_delivery": "module",  # v0.21.6..v0.23.5: tools/bot_mode_dm.py:568@v0.23.5
    "tools.bot_mode_dm_chain": "module",  # v0.23.0..v0.23.5: tools/bot_mode_dm.py:303@v0.23.5
    "tools.bot_mode_dm_coordination": "module",  # v0.23.0..v0.23.5: tools/bot_mode_dm.py:293@v0.23.5
    "tools.bot_mode_dm_outcome": "module",  # v0.23.0..v0.23.5: tools/bot_mode_dm.py:678@v0.23.5
    "tools.bot_mode_probe": "module",  # v0.21.6..v0.23.5: agent/system_prompt.py:365@v0.23.5
    "tools.bot_relay": "module",  # v0.21.6..v0.23.5: gateway/run_housekeeping_disk.py:28@v0.23.5
    # A process that outlives the update runs its old per-turn browser cleanup, which imports these lazily.
    "tools.browser_session": "module",  # v0.22.7..v0.23.5: tools/browser_session_lifecycle.py:27@v0.23.5
    "tools.browser_session_cloud": "module",  # v0.22.7..v0.23.5: agent/chat_completion_helpers.py:2274@v0.23.5
    "tools.browser_supervisor": "module",  # plugins: hermes_cli/data/plugin_api.json:94
    "tools.browser_supervisor_capture": "module",  # plugins: hermes_cli/data/plugin_api.json:95
    # A process that outlives the update and built no agent before it (an editor's idle ACP server)
    # imports this lazily when it builds its next agent.
    "tools.checkpoint_manager": "module",  # v0.21.6..v0.23.2: agent/agent_init.py:1090@v0.23.2
    # A session that outlives the update imports these lazily from code it has loaded: the gateway on its next
    # turn, inbound media and process notice; an agent on its next terminal command, sudo prompt or PTY process.
    "tools.credential_files": "module",  # v0.21.6..v0.23.5: gateway/run_inbound_media.py:31@v0.23.5
    # A TUI or CLI process that outlives the update imports this lazily on its next compression.
    "tools.daemon_pool": "module",  # v0.21.6..v0.23.5: agent/conversation_compression.py:711@v0.23.5
    "tools.env_passthrough": "module",  # v0.22.7..v0.23.0: tools/environments/local.py:322@v0.23.0
    "tools.environments": "module",  # v0.22.7..v0.23.0: tools/environments/local_pythonpath.py:24@v0.23.0
    "tools.environments.base": "module",  # plugins: hermes_cli/data/plugin_api.json:147
    "tools.environments.local": "module",  # v0.21.6..v0.23.0: hermes_cli/update_cmd_posix_pause.py:527@v0.23.0
    # An agent process that outlives the update imports this lazily on its next terminal command.
    "tools.environments.sudo_password_note": "module",  # v0.23.2..v0.23.5: tools/environments/base.py:902@v0.23.5
    "tools.file_tools_paths": "module",  # v0.21.6..v0.23.5: agent/display.py:684@v0.23.5
    # A TUI, CLI or ACP process that outlives the update and built no agent before it has these callers
    # loaded: it imports the first when it builds a system prompt, the second when it compresses.
    "tools.hosted_tool_policy": "module",  # v0.23.2..v0.23.5: agent/prompt_builder.py:887@v0.23.5
    # A process that outlives the update imports this lazily the next time an API call fails.
    "tools.interpreter_shutdown": "module",  # v0.21.6..v0.23.5: agent/turn_api_error.py:108@v0.23.5
    # A process that outlives the update and had no MCP server and no tool call before it (an editor's
    # idle ACP server) imports these lazily on its next session and on its next tool call.
    "tools.mcp_elicitation_form": "module",  # v0.23.2..v0.23.5: agent/tool_executor.py:761@v0.23.5
    "tools.mcp_oauth": "module",  # v0.21.6..v0.23.5: hermes_cli/mcp_startup.py:201@v0.23.5
    # A TUI, CLI or ACP process that outlives the update imports this lazily on the first turn of each agent
    # it builds, when it restores the session's saved tool list.
    "tools.mcp_tool_agent": "module",  # v0.21.6..v0.23.5: agent/conversation_loop.py:772@v0.23.5
    "tools.mcp_tool_discovery": "module",  # v0.21.6..v0.23.5: acp_adapter/server.py:477@v0.23.5
    # A process that outlives the update imports this lazily on its next skill_view or V4A patch call. On
    # v0.21.6..v0.23.1 utils is one file, so this file cannot reach utils.path_safety there.
    "tools.path_security": "module",  # v0.21.6..v0.23.5: tools/skills_tool.py:107@v0.23.5
    "tools.plugin_guard": "module",  # v0.21.6..v0.23.1: hermes_cli/plugins_cmd.py:209@v0.23.1
    "tools.process_registry": "module",  # v0.21.6..v0.23.5: gateway/run.py:2601@v0.23.5
    "tools.process_registry_awaiting": "module",  # v0.22.3..v0.23.5: tools/process_registry.py:2536@v0.23.5
    "tools.pty_query_responder": "module",  # v0.21.6..v0.23.5: tools/process_registry.py:1478@v0.23.5
    "tools.terminal_scope": "module",  # v0.21.6..v0.23.5: tools/terminal_tool_config.py:310@v0.23.5
    "tools.terminal_tool_backends": "module",  # v0.21.6..v0.23.5: agent/prompt_builder.py:841@v0.23.5
    "tools.terminal_tool_lifecycle": "module",  # v0.21.6..v0.23.5: agent/prompt_builder.py:842@v0.23.5
    "tools.terminal_tool_macos_open": "module",  # v0.21.6..v0.23.5: tools/environments/base.py:903@v0.23.5
    "tools.terminal_tool_sudo": "module",  # v0.21.6..v0.23.5: tools/environments/base.py:904@v0.23.5
    "tools.thread_context": "module",  # v0.21.6..v0.23.5: agent/conversation_compression.py:1167@v0.23.5
    # A process that outlives the update and read no file and ran no command before it has these callers
    # loaded: its next read_file or terminal call imports the limits, its next file read the archive names.
    "tools.tool_output_limits": "module",  # v0.21.6..v0.23.5: tools/file_operations.py:515@v0.23.5
    "tools.tool_result_storage": "module",  # v0.21.6..v0.23.5: tools/file_tools.py:437@v0.23.5
    "tools.tool_search": "module",  # v0.21.6..v0.23.5: agent/inline_tool_executors.py:414@v0.23.5
    "tools.tool_search_validation": "module",  # v0.21.6..v0.23.5: tools/connectors/dispatch.py:36@v0.23.5
    "tools.tts_streaming": "module",  # v0.21.6..v0.23.5: tui_gateway/prompt_turn.py:747@v0.23.5
    "tools.url_safety": "module",  # plugins: hermes_cli/data/plugin_api.json:170
    "toolsets": "module",  # v0.22.7..v0.23.0: fresh-process import, hermes_cli/update_cmd_validation.py:10
    "hermes_cli/_launchers.py": "by-path",  # v0.21.6..v0.23.0: scripts/install.ps1:1393
    "hermes_cli/_update_takeover.py": "by-path",  # v0.21.6..v0.23.0: hermes_cli/_old_updater.py:137@v0.23.0
    "hermes_cli/backup_sqlite.py": "copy",  # v0.21.6..v0.23.0: -I -S, apps/desktop/electron/updater/state-db-preflight.ts:60
    "hermes_cli/linux_desktop_entry.py": "copy",  # v0.21.6..v0.23.0: nix/desktop.nix:204 copies it alone onto PYTHONPATH
    "hermes_cli/main.py": "by-path",  # v0.21.6..v0.23.0: hermes_cli/update_receipt.py:1063@v0.23.0
    "hermes_cli/source_check.py": "by-path",  # v0.21.6..v0.23.0: apps/desktop/electron/updater/checkout-source.ts:106@v0.23.0
    "hermes_cli/source_completion.py": "by-path",  # v0.21.6..v0.23.0: scripts/install.sh:1120
    "hermes_cli/update_completion.py": "by-path",  # v0.21.6..v0.23.0: hermes_cli/update_completion.py:85@v0.23.0
    "hermes_cli/update_finish.py": "by-path",  # v0.22.7..v0.23.0: hermes_cli/_update_takeover.py:190@v0.23.0
    "hermes_cli/update_serve_resume.py": "by-path",  # v0.22.7..v0.23.0: hermes_cli/_update_takeover.py:153@v0.23.0
    "scripts/docker_config_migrate.py": "by-path",  # v0.21.6..v0.23.0: docker/stage2-hook.sh:660@v0.23.0
    # The Bot Desktop runtime loaded before the update runs bash on the launcher path it computed then, and
    # the launcher takes the wallpaper from its own folder.
    "tools/bot_desktop/launcher.sh": "copy",  # v0.21.6..v0.23.5: tools/bot_desktop/runtime.py:37,825@v0.23.5
    "tools/bot_desktop/wallpaper.png": "copy",  # v0.21.6..v0.23.5: tools/bot_desktop/launcher.sh:64@v0.23.5
    "tools/bot_mode_dm.py": "by-path",  # v0.21.6..v0.23.5: the DM runner started by path, tools/bot_relay.py:474@v0.23.5; imported as tools.bot_mode_dm, gateway/run_housekeeping_disk.py:27@v0.23.5
    "tools/skills_sync.py": "by-path",  # v0.21.6..v0.23.0: docker/stage2-hook.sh:767
    # A release takes plugins/platforms/<name>/ for a bundled platform only when the folder holds __init__.py
    # and plugin.yaml (Platform._scan_bundled_plugin_platforms), and reads the manifest's name. Only then does
    # it load <name>/gateway_env.py by path (bundled_sibling). After the swap an updater that restarts gateways
    # itself needs the scan to strip every platform's credentials from a served profile's environment.
    "plugins/platforms/a2a/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/bluebubbles/__init__.py": "exists",  # v0.22.3..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/buzz/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/discord/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/email/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/feishu/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/google_chat/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/irc/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/line/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/matrix/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/mattermost/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/ntfy/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/photon/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/raft/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/signal/__init__.py": "exists",  # v0.22.3..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/simplex/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/slack/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/sms/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/teams/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/telegram/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/whatsapp/__init__.py": "exists",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/whatsapp_cloud/__init__.py": "exists",  # v0.22.3..rc.4-v0.23.2: gateway/config.py:286@v0.23.1
    "plugins/platforms/a2a/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/bluebubbles/plugin.yaml": "copy",  # v0.22.3..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/buzz/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/discord/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/email/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/feishu/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/google_chat/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/irc/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/line/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/matrix/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/mattermost/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/ntfy/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/photon/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/raft/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/signal/plugin.yaml": "copy",  # v0.22.3..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/simplex/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/slack/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/sms/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/teams/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/telegram/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/whatsapp/plugin.yaml": "copy",  # v0.21.6..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/whatsapp_cloud/plugin.yaml": "copy",  # v0.22.3..rc.4-v0.23.2: gateway/config.py:287@v0.23.1
    "plugins/platforms/bluebubbles/gateway_env.py": "by-path",  # v0.22.3..rc.4-v0.23.2: gateway/platform_env.py:198@v0.23.1
    "plugins/platforms/discord/gateway_env.py": "by-path",  # v0.22.3..rc.4-v0.23.2: gateway/platform_env.py:198@v0.23.1
    "plugins/platforms/email/gateway_env.py": "by-path",  # v0.22.3..rc.4-v0.23.2: gateway/platform_env.py:198@v0.23.1
    "plugins/platforms/feishu/gateway_env.py": "by-path",  # v0.22.3..rc.4-v0.23.2: gateway/platform_env.py:198@v0.23.1
    "plugins/platforms/matrix/gateway_env.py": "by-path",  # v0.22.3..rc.4-v0.23.2: gateway/platform_env.py:198@v0.23.1
    "plugins/platforms/mattermost/gateway_env.py": "by-path",  # v0.22.3..rc.4-v0.23.2: gateway/platform_env.py:198@v0.23.1
    "plugins/platforms/signal/gateway_env.py": "by-path",  # v0.22.3..rc.4-v0.23.2: gateway/platform_env.py:198@v0.23.1
    "plugins/platforms/slack/gateway_env.py": "by-path",  # v0.22.3..rc.4-v0.23.2: gateway/platform_env.py:198@v0.23.1
    "plugins/platforms/sms/gateway_env.py": "by-path",  # v0.22.3..rc.4-v0.23.2: gateway/platform_env.py:198@v0.23.1
    "plugins/platforms/telegram/gateway_env.py": "by-path",  # v0.22.3..rc.4-v0.23.2: gateway/platform_env.py:198@v0.23.1
    "plugins/platforms/whatsapp/gateway_env.py": "by-path",  # v0.22.3..rc.4-v0.23.2: gateway/platform_env.py:198@v0.23.1
    "plugins/platforms/whatsapp_cloud/gateway_env.py": "by-path",  # v0.22.3..rc.4-v0.23.2: gateway/platform_env.py:198@v0.23.1
}

REQUIRED_TEXT: dict[str, str] = {
    # v0.22.7..v0.23.1: hermes_cli/update_downgrade_guard.py:67@v0.23.1 greps the target's root
    # hermes_state*.py for the ledger table and refuses the update as a downgrade when it is absent
    "hermes_state_common": "CREATE TABLE IF NOT EXISTS session_admissions",
}
