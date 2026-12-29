"""Old module name -> current module name.

A key is added when a module moves; when the target moves again, only its value changes. A key a
supported release reaches (``required_names.py``) is never removed. Plain dicts and no imports, because
a process from an older release reads this file.

A key no release reaches is here only because a catalog-pinned plugin imports the old name; the plugin
guide lists those and the release that may remove them. A module folded into one that already existed is
such a key too, only when the target defines every name the old module published, unchanged. Path guards judge the
target by the first key that names it, so the oldest one is listed first.
"""

MOVES: dict[str, str] = {
    "tools.ansi_strip": "utils.text",
    "tools.approval": "approval.gate",
    "tools.approval_context": "approval.context",
    "tools.approval_notify_lease": "approval.notify_lease",
    "tools.approval_wrappers": "approval.detection.wrappers",
    "tools.approval_yolo": "approval.yolo",
    "tools.bot_delivery_status": "bots.delivery_status",
    "tools.bot_desktop": "bots.desktop",
    "tools.bot_desktop.browser": "browser.desktop_profile",
    "tools.bot_failure_reasons": "bots.failure_reasons",
    "tools.bot_live_delivery": "bots.live_delivery",
    "tools.bot_mode_dm": "bots.dm_delivery",
    "tools.bot_mode_dm_chain": "bots.dm_chain",
    "tools.bot_mode_dm_coordination": "bots.dm_coordination",
    "tools.bot_mode_dm_outcome": "bots.dm_outcome",
    "tools.bot_mode_probe": "bots.roster_probe",
    "tools.bot_relay": "bots.relay",
    "tools.browser_session": "browser.session",
    "tools.browser_session_cloud": "browser.session_cloud",
    "tools.browser_supervisor": "browser.supervisor",
    "tools.browser_supervisor_capture": "browser.supervisor_capture",
    "tools.checkpoint_manager": "agent.checkpoints.manager",
    "tools.environments": "terminal_backends",
    "tools.environments.base": "terminal_backends.environment",
    "tools.clarify_gateway": "approval.clarify_gateway",
    "tools.credential_files": "terminal_backends.credential_files",
    "tools.daemon_pool": "agent.daemon_pool",
    "tools.env_passthrough": "terminal_backends.env_passthrough",
    "tools.file_tools_paths": "terminal_backends.workspace_paths",
    "tools.human_input_hooks": "approval.human_input_hooks",
    "tools.interpreter_shutdown": "agent.interpreter_shutdown",
    "tools.mcp_elicitation_form": "tools.mcp.elicitation",
    "tools.mcp_oauth": "tools.mcp.auth.flows",
    "tools.mcp_tool_agent": "agent.tool_snapshot",
    "tools.mcp_tool_discovery": "tools.mcp.manager",
    "tools.path_security": "utils.path_safety",
    "tools.plugin_guard": "hermes_cli.plugins_install_scan",
    "tools.process_registry": "terminal_backends.process_registry",
    "tools.process_registry_awaiting": "agent.completion_notices.awaiting",
    "tools.pty_query_responder": "terminal_backends.pty_query_responder",
    "tools.self_repo_guard": "approval.detection.self_repo_guard",
    "tools.slash_confirm": "approval.slash_confirm",
    "tools.terminal_scope": "terminal_backends.terminal_scope",
    "tools.terminal_tool_backends": "terminal_backends.backends",
    "tools.terminal_tool_lifecycle": "terminal_backends.lifecycle",
    "tools.terminal_tool_macos_open": "terminal_backends.macos_open",
    "tools.terminal_tool_sudo": "terminal_backends.sudo",
    "tools.tts_streaming": "speech.synthesis.streaming",
    "tools.url_safety": "utils.url_safety",
    "tools.write_approval": "approval.write_approval",
    # tools/context.py holds three old modules; tools.interrupt comes first because path guards judge a
    # file by its first key. Pinned catalog plugins import the first and the last; releases reach the last two.
    "tools.interrupt": "tools.context",
    "tools.hosted_tool_policy": "tools.context",
    "tools.thread_context": "tools.context",
    # tools/results.py holds five old modules; releases reach these two. The largest comes first.
    "tools.tool_result_storage": "tools.results",
    "tools.tool_output_limits": "tools.results",
    # Releases import it in a fresh process after an update; pinned catalog plugins import it.
    "toolsets": "tools.toolsets",
    # tools/deferral.py holds both; releases import them inside functions on every tool call, and pinned catalog
    # plugins import them. tools.tool_search comes first because path guards judge a file by its first key.
    "tools.tool_search": "tools.deferral",
    "tools.tool_search_validation": "tools.deferral",
    # Pinned catalog plugins import these (plugin guide § Moved modules kept for pinned catalog plugins).
    "tools.approval_detection": "approval.detection.patterns",
    "tools.approval_floors": "approval.floors",
    "tools.approval_prompt": "approval.prompt",
    "tools.approval_smart": "approval.smart",
    "tools.async_delegation": "agent.subagents.background",
    "tools.browser_session_cdp": "browser.session_cdp",
    "tools.browser_session_lifecycle": "browser.session_lifecycle",
    "tools.delegate_tool": "agent.subagents.spawn",
    "tools.delegate_tool_config": "agent.subagents.config",
    "tools.delegate_tool_registry": "agent.subagents.registry",
    "tools.delegation_live_log": "agent.subagents.live_log",
    "tools.environments.base_output": "terminal_backends.environment_output",
    "tools.hook_output_spill": "agent.hook_output_spill",
    "tools.mcp_oauth_manager": "tools.mcp.auth.coordinator",
    "tools.mcp_tool": "tools.mcp.connection",
    "tools.mcp_tool_common": "tools.mcp.models",
    "tools.mcp_tool_config": "tools.mcp.transport",
    "tools.mcp_tool_handlers": "tools.mcp.handlers",
    "tools.mcp_tool_schema": "tools.mcp.schema",
    "tools.mcp_tool_scope": "tools.mcp.models",
    "tools.send_message_targets": "gateway.outbound.targets",
    "tools.send_message_tool": "gateway.outbound.send",
    "tools.threat_patterns": "approval.threat_patterns",
    "tools.transcription_cloud": "speech.transcription.cloud",
    "tools.transcription_tools": "speech.transcription.transcriber",
    "tools.tts_text_normalize": "speech.synthesis.text_normalize",
    "tools.tts_tool_providers": "speech.synthesis.providers",
    "tools.voice_live": "speech.voice.live",
    "tools.voice_mode": "speech.voice.mode",
    "tools.voice_mode_transcript": "speech.voice_mode_transcript",
    # Folded into session_rules.turns by the storage interface (#149567); the OpenViking and hermes-council pins import it.
    "agent.message_content": "session_rules.turns",
    # Folded into sqlite_support by the storage interface (#151855); the holographic 0.29.x pin imports it.
    "hermes_state_wal": "sqlite_support",
    # Moved into tools/builtin/files/; pinned catalog plugins (clotho, glide, hermes-reliability, stage) import these five.
    "tools.file_operations": "tools.builtin.files.operations",
    "tools.file_operations_common": "tools.builtin.files.models",
    "tools.file_operations_lint": "tools.builtin.files.lint",
    "tools.file_tools": "tools.builtin.files.tool",
    "tools.file_tools_write_guards": "tools.builtin.files.guards",
    # Moved into agent/compaction by the compaction package move; processes that outlived the update
    # import these lazily from code they had already loaded (required_names.py pins the callers).
    "agent.compression_automation": "agent.compaction.turn.runtime_bridge",
    "agent.conversation_compression_reply_anchor": "agent.compaction.transcript_anchors",
    "agent.replay_cleanup": "agent.compaction.assembly",
    "agent.context_compressor_handoff_drive": "agent.compaction.assembly",
    "agent.relay_compaction": "agent.compaction.ui.display",
    "agent.agent_init_compression_notice": "agent.compaction.ui.display",
    "agent.conversation_compression_feasibility": "agent.compaction._feasibility",
    "agent.compression_lock_attestation": "agent.compaction.persistence.locks",
    "agent.compression_marker": "agent.compaction.stubs",
    "agent.native_compaction": "agent.compaction.modes.native",
    # Same move; the pinned tldr catalog plugin imports this one.
    "agent.compaction_display": "agent.compaction.ui.display",
    # Same move; processes that outlived an update import these lazily.
    "agent.compaction_events": "agent.compaction.ui.display",
    "agent.conversation_compression_archive": "agent.compaction.persistence.store",
    "agent.conversation_compression_scaffolding": "agent.compaction._scaffolding",
    "agent.conversation_compression_store": "agent.compaction.persistence.store",
    "agent.conversation_compression_watermark": "agent.compaction.persistence.store",
    "agent.manual_compression_feedback": "agent.compaction.ui.display",
    # Same move; the pinned talaria-webui catalog plugin imports these five names.
    "agent.conversation_compression_manual": "agent.compaction.modes.manual",
    # Same move; an open process that outlived an update imports these lazily on its next turn.
    "agent.conversation_compression_checkpoint": "agent.compaction.persistence.store",
    "agent.conversation_compression_deadline": "agent.compaction.persistence.locks",
    "agent.conversation_compression_image_shrink": "agent.compaction.media",
    # Collapsed into agent.compaction.media; a canary process that outlived an update imports it lazily.
    "agent.compaction.conversation_compression_image_shrink": "agent.compaction.media",
    # Collapsed into modules no earlier release had: a process that outlived the update may hold the old
    # agent.compaction.anchors / media, so pointing these at either would hand it a copy without the names.
    # Canary processes import all but conversation_compression_anchors lazily (required_names.py pins them).
    "agent.compaction.context_pin": "agent.compaction.context_accounting",
    "agent.compaction.conversation_compression_anchors": "agent.compaction.transcript_anchors",
    "agent.compaction.conversation_compression_reply_anchor": "agent.compaction.transcript_anchors",
    "agent.compaction.image_token_cost": "agent.compaction.context_accounting",
    "agent.compaction.usage_anchor": "agent.compaction.context_accounting",
    # Collapsed into agent.compaction.assembly; a canary process that outlived an update imports it lazily.
    "agent.compaction.context_compressor_handoff_drive": "agent.compaction.assembly",
    # Same collapse; a process on main since the compaction package move imports it lazily (agent/turn_context.py).
    "agent.compaction.replay_cleanup": "agent.compaction.assembly",
    # Collapsed into agent.compaction.attempt; a canary process that outlived an update imports them lazily.
    "agent.compaction.context_compressor_durable": "agent.compaction.attempt",
    "agent.compaction.context_compressor_refill": "agent.compaction.attempt",
    # Folded behind agent.compaction.policy / session / attempt / assembly (which re-export them), into new
    # modules: a process updated in place may already hold the pre-update owners, so callers import these.
    # A canary imports the feasibility and scaffolding paths lazily (agent/route_binding.py, agent/turn_context.py).
    "agent.compaction.conversation_compression_context_engine": "agent.compaction._engine_bindings",
    "agent.compaction.conversation_compression_feasibility": "agent.compaction._feasibility",
    "agent.compaction.conversation_compression_scaffolding": "agent.compaction._scaffolding",
    "agent.compaction.in_place_config": "agent.compaction._in_place",
    "agent.context_compressor_summary": "agent.compaction.summary",
    "agent.context_compressor_tail": "agent.compaction.attempt",
    "agent.context_compressor_window": "agent.compaction.attempt",
    "agent.context_compressor_prune": "agent.compaction.stubs",
    "agent.prepared_compaction": "agent.compaction.modes.prepared",
    "agent.turn_context_compaction": "agent.compaction.turn.preflight_flow",
    "agent.turn_preflight": "agent.compaction.turn.preflight_flow",
    "agent.turn_preflight_gate": "agent.compaction.turn.preflight_flow",
    "agent.turn_proactive_prune": "agent.compaction.stubs",
    # Same move; agent.turn_preload names agent.context_pin in its warm-import table and
    # processes that outlived an update import these lazily.
    "agent.anchors": "agent.compaction.anchors",
    "agent.image_token_cost": "agent.compaction.context_accounting",
    "agent.usage_anchor": "agent.compaction.context_accounting",
    "agent.context_pin": "agent.compaction.context_accounting",
    "agent.context_breakdown": "agent.compaction.ui.display",
    # Regrouped into agent.compaction.turn; canary processes that outlived an update import some of
    # these lazily from code they had already loaded (required_names.py pins the callers).
    "agent.compaction.turn_preflight": "agent.compaction.turn.preflight_flow",
    "agent.compaction.turn_preflight_gate": "agent.compaction.turn.preflight_flow",
    "agent.compaction.turn_context_compaction": "agent.compaction.turn.preflight_flow",
    "agent.compaction.turn_compaction_guard": "agent.compaction.turn.preflight_flow",
    "agent.compaction.runtime_session_compression": "agent.compaction.turn.runtime_bridge",
    "agent.compaction.compression_facade": "agent.compaction.turn.runtime_bridge",
    "agent.compaction.compression_automation": "agent.compaction.turn.runtime_bridge",
    "agent.compaction.session_host": "agent.compaction.turn.runtime_bridge",
    # Collapsed into two modules no release or canary had: a process that outlived the update may
    # hold an earlier owner, so every path above and these point straight at the new modules.
    "agent.compaction.turn.compaction_guard": "agent.compaction.turn.preflight_flow",
    "agent.compaction.turn.context_compaction": "agent.compaction.turn.preflight_flow",
    "agent.compaction.turn.preflight": "agent.compaction.turn.preflight_flow",
    "agent.compaction.turn.preflight_gate": "agent.compaction.turn.preflight_flow",
    "agent.compaction.turn.automation": "agent.compaction.turn.runtime_bridge",
    "agent.compaction.turn.facade": "agent.compaction.turn.runtime_bridge",
    "agent.compaction.turn.runtime_session": "agent.compaction.turn.runtime_bridge",
    "agent.compaction.turn.session_host": "agent.compaction.turn.runtime_bridge",
    # The flat paths v0.21.6..v1.1.1 shipped for the same facade and worker compression APIs.
    "agent.compression_facade": "agent.compaction.turn.runtime_bridge",
    "agent.runtime_session_compression": "agent.compaction.turn.runtime_bridge",
    # The UI and telemetry modules collapsed into two modules no release or canary had: a process that
    # outlived the update may hold an earlier owner, so every path above and these point straight at them.
    # Telemetry's first key decides its lint scope (HX014 through agent/context_compressor*.py; the turn
    # wall lists agent/context_compressor_telemetry.py so the folded facade telemetry stays scanned).
    "agent.context_compressor_telemetry": "agent.compaction.ui.telemetry",
    "agent.conversation_compression_telemetry": "agent.compaction.ui.telemetry",
    "agent.compaction.context_compressor_telemetry": "agent.compaction.ui.telemetry",
    "agent.compaction.conversation_compression_telemetry": "agent.compaction.ui.telemetry",
    "agent.compaction.compaction_events": "agent.compaction.ui.display",
    "agent.compaction.compaction_display": "agent.compaction.ui.display",
    "agent.compaction.context_breakdown": "agent.compaction.ui.display",
    "agent.compaction.manual_compression_feedback": "agent.compaction.ui.display",
    "agent.compaction.agent_init_compression_notice": "agent.compaction.ui.display",
    # Folded into compaction_events before this collapse; canary.20261226T064437Z's compaction_events
    # imports it lazily when it publishes.
    "agent.compaction.relay_compaction": "agent.compaction.ui.display",
    # Collapsed into three modules no release or canary had (agent.compaction.persistence.store / locks /
    # recovery): a process that outlived the update may hold an earlier owner, so every path above and these
    # point straight at the new modules. Canary processes import the first six lazily (required_names.py).
    "agent.compaction.compression_lock_attestation": "agent.compaction.persistence.locks",
    "agent.compaction.conversation_compression_archive": "agent.compaction.persistence.store",
    "agent.compaction.conversation_compression_checkpoint": "agent.compaction.persistence.store",
    "agent.compaction.conversation_compression_deadline": "agent.compaction.persistence.locks",
    "agent.compaction.conversation_compression_store": "agent.compaction.persistence.store",
    "agent.compaction.conversation_compression_watermark": "agent.compaction.persistence.store",
    "agent.compaction.conversation_compression_fence": "agent.compaction.persistence.locks",
    "agent.compaction.conversation_compression_lease": "agent.compaction.persistence.locks",
    "agent.compaction.conversation_compression_timeout": "agent.compaction.persistence.locks",
    "agent.compaction.conversation_compression_recovery": "agent.compaction.persistence.recovery",
    # Collapsed into agent.compaction.modes, paths no release or canary shipped: a process that outlived the
    # update may hold an earlier copy, so every path above and these point straight at the new modules.
    # Canary processes import the first three lazily (required_names.py pins them).
    "agent.compaction.conversation_compression_manual": "agent.compaction.modes.manual",
    "agent.compaction.native_compaction": "agent.compaction.modes.native",
    "agent.compaction.prepared_compaction": "agent.compaction.modes.prepared",
    "agent.compaction.conversation_compression_codex": "agent.compaction.modes.native",
    # The flat path v0.21.6..canary.20261226T064437Z-v1.1.1 shipped for the Codex app-server route.
    "agent.conversation_compression_codex": "agent.compaction.modes.native",
    # Moved into agent/compaction at a path no release or canary had. Every release and canary imports it lazily
    # (required_names.py pins the callers) and pinned catalog plugins (hermes-vcc-engine, talaria-webui, tameru)
    # import it.
    "agent.conversation_compression": "agent.compaction.conversation_compression",
    # The default context engine, at a path no release or canary shipped. Every release imports the flat path
    # inside functions and pinned catalog plugins subclass ContextCompressor from it (required_names.py pins it).
    "agent.context_compressor": "agent.compaction.context_compressor",
}
