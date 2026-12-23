"""Frozen counter dimensions. No live discovery, resource or application imports."""

from .plugin_names import LATER_PLUGINS, PLUGIN_NAMES

# Copied from hermes-agent v1.0.0..v1.0.2 hermes_cli/observability/shared_metrics_contract.py:
# 56-794,869-1190; changes: flatten unions/imports, sort literals, merge identifier limits (ints)
# into each field table, omit the packaging-only model_call.count. None denotes release defaults.
# Companion shared_metrics_*.py sources: desktop_contract:6-117, desktop_frames:22-26,
# prepared_compaction:17-39, busy:35-38, group_chats:24-26. Other enums: agent/error_classifier.py:
# 37-73, tools/toolsets.py:33-260 (built-in tools/toolsets), tools/fuzzy_match.py:312-322.
#
# shared_metrics_catalog.py:24-69,123-140 and contract:166-227,271-277,326-346:
# - command: hermes_cli/commands.py:86-336 names (not aliases); aux_task: main_provider_setup.py:53-67.
# - skill_name: skills/ and optional-skills/ SKILL.md parents; display_language: locales/*.yaml stems.
# - extension name: skills + plugin stems; memory_provider/memory op provider: plugin stems (no tagged
#   plugins/memory/*/__init__.py). Keep contract extras; no user skills, installed plugins or overrides.
# - platform: hermes_cli/platforms.py:14-29, plugins/platforms/*/plugin.yaml parents and validated
#   platform entries (hermes_cli/plugin_catalog.py:35-40,225-247,327-340); adapter fields add declared
#   gateway/config.py:247-265 members. No runtime aliases, pseudo-members or live catalog additions.


# Original: the frozen vocabulary contains no whitespace-bearing members.
def _values(words: str) -> frozenset[str]:
    return frozenset(words.split())


ACTIVE_MINUTES_BUCKETS = _values("0 2h_to_6h 30m_to_2h 5m_to_30m gte_6h lt_5m")
AUX_TASKS = _values("""
approval compression curator group_router kanban_decomposer mcp memory_query_rewrite none other
profile_describer review title_generation triage_specifier tts_audio_tags vision voice_chat
""")
BEHIND_BUCKETS = _values("0 1 2 3_to_5 6_to_10 gte_11 unknown")
BUILTIN_AND_RETIRED_TOOLS = _values("""
annotate_preview browser_back browser_cdp browser_click browser_console browser_dialog browser_exec
browser_get_images browser_navigate browser_press browser_scroll browser_snapshot browser_type
browser_vault browser_vault_enter_code browser_vault_fill browser_vault_list browser_vault_save_login
browser_vault_unlock browser_vision clarify close_terminal computer_use cronjob_manage delegate_task
desktop_preview desktop_project discord discord_admin drive_preview execute_code feishu_doc_read
feishu_drive_add_comment feishu_drive_list_comment_replies feishu_drive_list_comments
feishu_drive_reply_comment focus_pane gui_tour image_generate kanban_attach kanban_attach_url
kanban_attachments kanban_block kanban_comment kanban_complete kanban_create kanban_heartbeat kanban_link
kanban_list kanban_request_changes kanban_request_review kanban_show kanban_unblock manage_catalog
manage_connections memory patch process_manage react_to_message read_file read_terminal read_window_below
search_files session_search set_theme setup_beat setup_choose show_tip skill_manage skill_view skills_list
spotify_albums spotify_devices spotify_library spotify_playback spotify_playlists spotify_queue
spotify_search start_chat terminal text_to_speech todo_list video_analyze video_generate vision_analyze
web_extract web_search write_file x_search xai_video_edit xai_video_extend yb_query_group_info
yb_query_group_members yb_search_sticker yb_send_dm yb_send_sticker
""")
BUSY_ARRIVAL_DISPOSITIONS = _values("dropped interrupted merged other queued steered")
BUSY_WAIT_BUCKETS = _values("2m_to_10m 30s_to_2m 5s_to_30s gte_10m lt_5s never")
CACHE_BREAK_CAUSES = _values("""
cache_expired compression model_switch provider_reported_miss system_prompt_rebuild toolset_change
""")
COMPRESSION_FAILURE_CLASSES = _values("""
attempt_superseded aux_model_fallback commit_fence_cancelled empty_post_handoff_window empty_transcript
exception explicit_interrupt feasibility_skip insufficient_messages lock_contended no_compressible_window
no_progress none other pool_saturated rollback session_split_failed snapshot_stale
stall_deterministic_fallback stall_interrupted summary_auth_failure summary_empty_content_failure
summary_generation_aborted summary_generation_failed summary_network_failure summary_overload_degraded
summary_overload_failure summary_truncated_failure unknown would_grow
""")
COMPRESSION_OUTCOMES = _values("failed skipped success")
COMPRESSION_TRIGGERS = _values("auto manual other overflow")
CONNECTOR_SHARES = _values("all none some")
CONTEXT_FILL_BUCKETS = _values("50_to_75 75_to_90 90_to_100 gte_100 lt_50 unknown")
CONTEXT_WINDOW_BUCKETS = _values("128k_to_256k 256k_to_1m 32k_to_128k gte_1m lt_32k unknown")
COUNT_BUCKETS = _values("0 1 2 3_to_5 6_to_10 gte_11")
CRASH_CLASSES = _values("import_error memory_error none os_error other runtime_error")
CRON_DELIVERY_KINDS = _values("local none other platform webhook")
CRON_RUN_OUTCOMES = _values("cancelled failed missed skipped success")
CURATOR_OUTCOMES = _values("failed skipped success")
CURATOR_TRIGGERS = _values("manual scheduled")
DAYS_SINCE_INSTALL_BUCKETS = _values("1d_to_7d 30d_to_90d 7d_to_30d gte_90d same_day unknown")
DELEGATION_DEPTHS = _values("1 2 3 gte_4")
DELEGATION_MODES = _values("background foreground")
DELEGATION_OUTCOMES = _values("cancelled failed partial success")
DELIVERY_FAILURE_CLASSES = _values("auth forbidden network none other rate_limited too_long")
DELIVERY_OUTCOMES = _values("failed sent")
DESKTOP_ACTION_IDS = _values("""
appearance.toggleMode composer.attach composer.cancel composer.dictate composer.focus composer.help
composer.history composer.mention composer.modelPicker composer.newline composer.queue
composer.reasoningDown composer.reasoningUp composer.send composer.sendQueued composer.slash
composer.steer composer.voice composer.voice_options conversation.scrollPageDown conversation.scrollPageUp
hud.snapToPointer ia.alias_search.artifacts ia.alias_search.cron ia.alias_search.gateways
ia.alias_search.profiles ia.alias_search.sessions ia.backtrack.artifacts ia.backtrack.capabilities
ia.backtrack.chat ia.backtrack.command-center ia.backtrack.cron ia.backtrack.other ia.backtrack.plugin
ia.backtrack.profiles ia.backtrack.settings ia.check_in.could_be_better ia.check_in.dismissed
ia.check_in.going_well ia.check_in.open_tour ia.check_in.reopened ia.check_in.try_video
ia.check_in.try_weekly ia.developer_view.accepted ia.developer_view.declined ia.developer_view.offered
ia.developer_view.previewed ia.drawer.settings ia.dwell.artifacts_30s_to5m ia.dwell.artifacts_5s_to30s
ia.dwell.artifacts_gte5m ia.dwell.artifacts_lt5s ia.dwell.capabilities_30s_to5m
ia.dwell.capabilities_5s_to30s ia.dwell.capabilities_gte5m ia.dwell.capabilities_lt5s
ia.dwell.chat_30s_to5m ia.dwell.chat_5s_to30s ia.dwell.chat_gte5m ia.dwell.chat_lt5s
ia.dwell.command-center_30s_to5m ia.dwell.command-center_5s_to30s ia.dwell.command-center_gte5m
ia.dwell.command-center_lt5s ia.dwell.cron_30s_to5m ia.dwell.cron_5s_to30s ia.dwell.cron_gte5m
ia.dwell.cron_lt5s ia.dwell.other_30s_to5m ia.dwell.other_5s_to30s ia.dwell.other_gte5m
ia.dwell.other_lt5s ia.dwell.plugin_30s_to5m ia.dwell.plugin_5s_to30s ia.dwell.plugin_gte5m
ia.dwell.plugin_lt5s ia.dwell.profiles_30s_to5m ia.dwell.profiles_5s_to30s ia.dwell.profiles_gte5m
ia.dwell.profiles_lt5s ia.dwell.settings_30s_to5m ia.dwell.settings_5s_to30s ia.dwell.settings_gte5m
ia.dwell.settings_lt5s ia.first_result.instance_ready ia.first_result.message ia.first_result.proactive
ia.first_result.task_finished ia.gateway.logs ia.gateway.offline_agent ia.gateway.popover_connecting
ia.gateway.popover_offline ia.gateway.popover_open ia.gateway.reconnect ia.gateway.system
ia.interface_mode.advanced ia.interface_mode.simple ia.new_session.agent_row ia.new_session.command
ia.new_session.default ia.new_session.dismissed ia.new_session.picker_on_new ia.new_session.picker_opened
ia.new_session.sidebar ia.new_session.specific ia.pin.agent_request ia.pin.failed ia.pin.pinned
ia.pin.pinned_request ia.pin.search_request ia.pin.unpinned ia.pin_count.one ia.pin_count.overflow
ia.pin_count.three ia.pin_count.two ia.pin_count.zero ia.profile_pin_count.one
ia.profile_pin_count.overflow ia.profile_pin_count.three ia.profile_pin_count.two
ia.profile_pin_count.zero ia.rail.artifacts ia.rail.capabilities ia.rail.chat ia.rail.cron ia.rail.plugin
ia.rail.profiles ia.search.cleared ia.search.early ia.search.empty ia.search.opened
ia.search.partial_failure ia.search.results ia.search.selected ia.search.used ia.section.agent_collapsed
ia.section.agent_expanded ia.section.pinned_collapsed ia.section.pinned_expanded ia.session.opened_agent
ia.session.opened_pinned ia.session.opened_search ia.sign_in.completed ia.sign_in.failed_busy
ia.sign_in.failed_error ia.sign_in.failed_timed_out ia.sign_in.failed_unavailable
ia.sign_in.failed_unreachable ia.sign_in.from_button ia.sign_in.from_offer ia.sign_in.shown
ia.sign_up.chat ia.sign_up.recovery ia.sign_up.sidebar ia.sign_up.splash ia.sign_up.tray
ia.splash.first_time_closed_close ia.splash.first_time_closed_escape ia.splash.first_time_closed_nav
ia.splash.first_time_closed_signup ia.splash.first_time_reopened ia.splash.first_time_shown
ia.splash.rename_dismissed_button ia.splash.rename_dismissed_escape ia.splash.rename_dismissed_nav
ia.splash.rename_reopened ia.splash.rename_shown ia.splash_row.first_time_agents
ia.splash_row.first_time_chats ia.splash_row.first_time_connections ia.splash_row.first_time_library
ia.splash_row.first_time_routines ia.splash_row.first_time_theme ia.splash_row.rename_agents
ia.splash_row.rename_chats ia.splash_row.rename_library ia.splash_row.rename_machines
ia.splash_row.rename_notifications ia.splash_row.rename_routines ia.starter_chip.clean_inbox
ia.starter_chip.morning_briefing ia.starter_chip.research_options ia.starter_chip.summarize_document
ia.starter_chips.hidden_auto ia.starter_chips.hidden_user ia.starter_chips.shown_again
ia.sticking.first_routine ia.sticking.first_skill ia.theme_pick.art_custom ia.theme_pick.art_default
ia.theme_pick.art_none ia.theme_pick.color_blue ia.theme_pick.color_cyan ia.theme_pick.color_green
ia.theme_pick.color_orange ia.theme_pick.color_pink ia.theme_pick.color_red ia.theme_pick.color_violet
ia.theme_pick.color_yellow ia.theme_pick.mode_auto ia.theme_pick.mode_dark ia.theme_pick.mode_light
ia.transition.artifacts_to_capabilities ia.transition.artifacts_to_chat
ia.transition.artifacts_to_command-center ia.transition.artifacts_to_cron ia.transition.artifacts_to_other
ia.transition.artifacts_to_plugin ia.transition.artifacts_to_profiles ia.transition.artifacts_to_settings
ia.transition.capabilities_to_artifacts ia.transition.capabilities_to_chat
ia.transition.capabilities_to_command-center ia.transition.capabilities_to_cron
ia.transition.capabilities_to_other ia.transition.capabilities_to_plugin
ia.transition.capabilities_to_profiles ia.transition.capabilities_to_settings
ia.transition.chat_to_artifacts ia.transition.chat_to_capabilities ia.transition.chat_to_command-center
ia.transition.chat_to_cron ia.transition.chat_to_other ia.transition.chat_to_plugin
ia.transition.chat_to_profiles ia.transition.chat_to_settings ia.transition.command-center_to_artifacts
ia.transition.command-center_to_capabilities ia.transition.command-center_to_chat
ia.transition.command-center_to_cron ia.transition.command-center_to_other
ia.transition.command-center_to_plugin ia.transition.command-center_to_profiles
ia.transition.command-center_to_settings ia.transition.cron_to_artifacts
ia.transition.cron_to_capabilities ia.transition.cron_to_chat ia.transition.cron_to_command-center
ia.transition.cron_to_other ia.transition.cron_to_plugin ia.transition.cron_to_profiles
ia.transition.cron_to_settings ia.transition.other_to_artifacts ia.transition.other_to_capabilities
ia.transition.other_to_chat ia.transition.other_to_command-center ia.transition.other_to_cron
ia.transition.other_to_plugin ia.transition.other_to_profiles ia.transition.other_to_settings
ia.transition.plugin_to_artifacts ia.transition.plugin_to_capabilities ia.transition.plugin_to_chat
ia.transition.plugin_to_command-center ia.transition.plugin_to_cron ia.transition.plugin_to_other
ia.transition.plugin_to_profiles ia.transition.plugin_to_settings ia.transition.profiles_to_artifacts
ia.transition.profiles_to_capabilities ia.transition.profiles_to_chat
ia.transition.profiles_to_command-center ia.transition.profiles_to_cron ia.transition.profiles_to_other
ia.transition.profiles_to_plugin ia.transition.profiles_to_settings ia.transition.settings_to_artifacts
ia.transition.settings_to_capabilities ia.transition.settings_to_chat
ia.transition.settings_to_command-center ia.transition.settings_to_cron ia.transition.settings_to_other
ia.transition.settings_to_plugin ia.transition.settings_to_profiles ia.update.failed ia.update.finished
ia.update.manual ia.update.offered ia.update.opened ia.update.started ia.update.web_later
ia.update.web_offered ia.update.web_refresh ia.view.artifacts ia.view.capabilities ia.view.chat
ia.view.command-center ia.view.cron ia.view.other ia.view.plugin ia.view.profiles ia.view.settings
keybinds.openPanel message.copy message.retry nav.agents nav.artifacts nav.capabilities nav.commandCenter
nav.commandPalette nav.cron nav.messaging nav.profiles nav.settings other profile.create profile.default
profile.next profile.prev profile.toggleAll session.archive session.focusSearch session.new session.newTab
session.newWindow session.next session.prev session.togglePin sidebar.simplified.disable
sidebar.simplified.enable_settings view.closeTab view.closeTerminal view.cycleSidebarGrouping
view.findInPage view.findNext view.findPrevious view.flipPanes view.newTerminal view.nextTerminal
view.prevTerminal view.reopenTab view.selectionToComposer view.showBrowser view.showFiles
view.showTerminal view.terminalCopy view.terminalPaste view.toggleHud view.toggleProfileRail
view.toggleReview view.toggleRightSidebar view.toggleSidebar view.toggleSimpleMode view.toggleStatusbar
view.toggleTabStrip view_plans voice.read_aloud.off voice.read_aloud.on voice.wake_word.off
voice.wake_word.on workspace.newWorktree workspace.openFolder
""")
DESKTOP_ACTION_VIAS = _values("click menu palette shortcut state")
DESKTOP_ACTIVE_MINUTES_BUCKETS = _values("0 2h_to_6h 30m_to_2h 5m_to_30m gte_6h lt_5m")
DESKTOP_CLOUD_SOURCES = _values("manual mixed none synced")
DESKTOP_CONNECTION_AUTH = _values("mixed none oauth token")
DESKTOP_CONNECTION_KINDS = _values("cloud local remote ssh")
DESKTOP_CONNECTION_OUTCOMES = _values("failed_activate failed_dial failed_sign_in ok timed_out")
DESKTOP_CONNECTION_TRIGGERS = _values("launch switch")
DESKTOP_DISLIKE_DIRECTIONS = _values("away_from_default none to_default")
DESKTOP_DISLIKE_SIGNALS = _values("""
cancelled feature_disabled quick_close rage_click setting_off_default sidebar_disabled_reason undo
""")
DESKTOP_FEATURE_AREAS = _values("""
agents appearance_art_custom appearance_art_default appearance_art_none appearance_mode_auto
appearance_mode_dark appearance_mode_light artifacts bot_mode browser_pane capabilities classic_sidebar
command_center command_palette cron extension_page file_pane find_in_page interface_mode_advanced
interface_mode_simple kanban messaging model_picker other profiles projects review_pane session_import
session_picker session_search session_switcher settings_about settings_billing settings_config_advanced
settings_config_appearance settings_config_browser settings_config_chat settings_config_memory
settings_config_model settings_config_safety settings_config_voice settings_config_workspace
settings_gateway settings_keybinds settings_keys settings_notifications settings_other settings_providers
settings_sessions settings_vault simplified_sidebar skins starmap terminal_pane voice_conversation
voice_dictation voice_read_aloud_on voice_read_aloud_played voice_wake_word_fired voice_wake_word_on
webhooks
""")
DESKTOP_FRICTION_DETAIL_VALUES = _values("""
100ms_to_250ms 1s_to_5s 250ms_to_1s api_key_missing api_key_rejected artifacts_partial_load backend_exit
backend_skew background_queue_stuck billing_banner billing_block build_discontinued client_behind
composer_queue_stuck crash credits disk_full free_plan_limit free_tier_notice gateway_auth_failed
gateway_error gte_5s gui_skew install_method killed mcp_health method_not_allowed microphone_permission
model_warning network onboarding_handoff oom other pool_slot_timeout restart_required restored_draft
rpc_out_of_sync runtime_not_ready session_compress storage_failure terminal_backend timeout tip
unclassified update_available voice_live_unavailable voice_stop_hint
""")
DESKTOP_FRICTION_KINDS = _values("""
backend_disconnect error_toast limit_card_shown notice_dismissed renderer_crash slow_frame
""")
DESKTOP_LAUNCH_MODES = _values("last_used primary unknown")
DESKTOP_LONG_FRAME_ROW_BUCKETS = _values("""
100ms_to_250ms 1s_to_5s 250ms_to_1s 50ms_to_100ms gte_5s none
""")
DESKTOP_MODES = _values("bots sessions")
DESKTOP_ONBOARDING_EVENTS = _values("abandoned completed reached")
DESKTOP_ONBOARDING_STEPS = _values("""
choose_later consent first_message free_tier_ready guide guide_skip model_pick provider_api_key
provider_local provider_oauth provider_setup sign_in
""")
DISPLAY_LANGUAGES = _values("""
af af.tui ar ar.tui de de.tui en es es.tui fr fr.tui ga ga.tui hu hu.tui it it.tui ja ja.tui ko ko.tui
other pt pt.tui ru ru.tui tr tr.tui uk uk.tui zh zh-hant zh-hant.tui zh.tui
""")
DURATION_BUCKETS = _values("1s_to_5s 2m_to_10m 30s_to_2m 5s_to_30s gte_10m lt_1s")
ENGAGEMENT_SURFACES = _values("acp cli cron desktop gateway tui")
EXECUTION_BACKENDS = _values("""
browser-use browserbase camofox cdp daytona docker extension firecrawl lightpanda local managed_modal
modal other remote singularity ssh vercel_sandbox
""")
EXECUTION_KINDS = _values("browser code terminal")
EXECUTION_OUTCOMES = _values("failed success")
EXECUTION_SURFACES = _values("""
acp api batch cli desktop gateway other python scheduled_task tui unknown
""")
EXTENSION_KINDS = _values("mcp_server plugin skill")
EXTENSION_OUTCOMES = _values("failed success")
EXTENSION_REGISTRIES = _values("""
browse-sh clawhub github hermes-index lobehub none official other skills-sh unresolved url well-known
""")
EXTENSION_SOURCES = _values("bundled catalog hub local other url")
FEATURES = _values("""
bot_mode browser cron curator delegation desktop gateway_platform kanban mcp memory plugins projects
skills_created tui voice
""")
FEATURE_DISABLED_EVENTS = _values("disabled re_enabled")
FEATURE_DISABLED_KINDS = _values("""
compression curator memory platform plugin setting skill toolset
""")
FEATURE_DISABLED_SURFACES = _values("cli_config cli_slash cli_tools dashboard desktop tui")
FILE_EDIT_MODES = _values("replace v4a whole_file")
FILE_EDIT_OUTCOMES = _values("already_applied ambiguous applied failed no_match")
FILE_EDIT_STRATEGIES = _values("""
block_anchor context_aware escape_normalized exact indentation_flexible line_trimmed none trimmed_boundary
unicode_normalized whitespace_collapsed whitespace_normalized
""")
FILE_EDIT_TOOLS = _values("patch write_file")
FRICTION_SIGNALS = _values("interrupt quick_abandon retry switch_away undo")
GATEWAY_PLATFORMS = _values("""
3ds-platform a2a a2a-async agentchat agentinbox agentline aichipmunk ando-platform artil athena atomicmail
bark beeper-platform bluebubbles bluechatbox bridge-adapter bunny_space-platform buzz call-me
carbonvoice-platform chatto-platform claw-messenger deepinfra-sandbox dial-a-hermes dingtalk discord
discord-tps dropstation email emporia emporium feishu feishu-card2 feishu-new-topic fivedive
fluxer-platform fmsg-platform gadget gfm-tables glasses-platform google_chat googlehome hermes-body
hermes-droid hermes-fleet-connector hermes-github-mentions hermes-jetstream hermes-lens hermes-linear
hermes-mobile hermes-mobile-app-connector hermes-multibot hermes-pushover-deliverables
hermes-rustpush-imessage hermes-shortcuts hermes-tag hermes-telegram-business hermes-unlimited hermes-ussd
hermes-voice-gateway hermes-xmpp-plugin homeassistant household-tiers housemate inkbox inline-platform irc
iris-chat-channel jp-chatwork kindle-scribe line margin matrix mattermost max-platform me-action
meetstream mermail microsoft365 minecraft-platform mqtt multi-telegram nextcloud-talk
nextcloud-talk-platform none nostr ntfy offgrid on-air onebot-platform openmail pethost photon plugin
pocket-platform polyglot promptli-comms pushover-hermes-plugin qqbot radio-dm-gateway raft ratcatcher
relay relay-telegram render-platform rocketchat-platform rocketchat-team-gateway rply-platform
salesforce-chatter salts-secrets sendblue session-mirror signal simplex slack sms stream-platform summon
tallyhand teams telegram twitch-assist twring ussd-platform vector-platform vk-platform watchline webhook
wecom weeny-cloud weixin whatsapp whatsapp-agent-platform whatsapp_cloud widespread worktable wow xchat
xmpp-platform yandex-alice yuanbao zalo-platform
""")
GPU_CLASSES = _values("amd apple_silicon intel none nvidia unknown")
HOSTINGS = _values("nous_cloud self_hosted")
INSTALL_AGE_BUCKETS = _values("1d_to_7d 1h_to_1d 30d_to_90d 7d_to_30d gte_90d lt_1h unknown")
INSTALL_RUN_FAILED_STAGES = _values("""
complete config gateway none other prerequisites products python_deps repository setup venv
""")
INSTALL_RUN_FAILURE_CLASSES = _values("""
commit_not_on_branch curl_missing deps_install_failed dir_not_checkout download_digest_mismatch
download_failed filesystem_error gateway_failed git_checkout_failed git_clone_failed git_extract_failed
git_fetch_failed git_missing git_reset_failed interrupted libstdcxx_missing local_changes_blocked none
other products_build_failed python_install_failed setup_failed unsupported_platform uv_unusable
""")
INSTALL_RUN_INSTALLERS = _values("install_ps1 install_sh other")
INSTALL_RUN_OUTCOMES = _values("failed success")
LIMIT_HIT_VALUES = _values("no yes")
LONG_SIZE_BUCKETS = _values("""
0 1 101_to_250 11_to_25 2 251_to_1000 26_to_100 3_to_5 6_to_10 gte_1001 gte_251
""")
LOOP_GUARD_DETECTORS = _values("""
exact_failure idempotent_no_progress identical_call_streak identical_cycle iteration_budget
same_tool_failure subagent_cap web_search_cap
""")
LOOP_GUARD_SIGNALS = _values("iteration_cap loop_detected repeated_tool_call")
MEMORY_OPS = _values("add other read remove replace search")
MEMORY_OP_FAILURE_CLASSES = _values("""
ambiguous disabled drift exception gate_refused invalid_args missing_content missing_old_text no_match
none other over_budget provider_error read_failed retry_cap scan_blocked staged stale_entry unknown
would_empty
""")
MEMORY_OP_ORIGINS = _values("background_review foreground")
MEMORY_OP_OUTCOMES = _values("failed rejected success")
MILESTONES = _values("""
first_delegation first_gateway_message first_long_session first_mcp_tool_success first_scheduled_task
first_skill_created first_skill_reused first_task_started first_task_success first_tool_success
setup_completed
""")
MODEL_CALL_ROLES = _values("auxiliary primary")
MODEL_ERROR_CLASSES = _values("""
auth auth_permanent billing content_policy_blocked context_overflow data_policy_denied format_error
guardrail_blocked image_corrupt image_too_large incomplete_response invalid_encrypted_content
llama_cpp_grammar_pattern long_context_tier model_entitlement model_not_found
multimodal_tool_content_unsupported none oauth_long_context_beta_forbidden overloaded payload_too_large
provider_policy_blocked rate_limit reasoning_configuration reasoning_mandatory region_blocked
role_alternation server_error ssl_cert_verification thinking_signature timeout unknown upstream_blocked
upstream_rate_limit
""")
MODEL_OUTCOMES = _values("cancelled failed success")
MODEL_REPLY_ISSUES = _values("empty none reasoning_only refusal truncated_length")
PLATFORM_ERROR_CLASSES = _values("auth config network none other rate_limited")
PLATFORM_HEALTH_EVENTS = _values("connect_failed connect_ok disconnect reconnect")
PREFIX_DIVERGENCE_POINTS = _values("""
assistant model none not_measured other system tool tools truncated unknown user
""")
PREPARED_COMPACTION_EVENTS = _values("""
auto_disabled compaction_failed discarded internal_error pass_cancelled pass_completed pass_failed
pass_started skipped_busy used
""")
PREPARED_COMPACTION_ORIGINS = _values("none tool_batch turn_end")
PREPARED_COMPACTION_REASONS = _values("""
agent_released aux_fallback_main compaction_aborted fresh_required head_moved host_cancelled none
other_session pass_failed_while_waiting provider_context rewound running_not_fit session_boundary
shape_changed superseded text_changed transcript_shorter wait_timeout
""")
PREPARED_COMPACTION_WAIT_BUCKETS = _values("1s_to_5s 30s_to_120s 5s_to_30s gte_120s lt_1s none")
PROCESS_EXIT_KINDS = _values("clean crash killed watchdog")
PROCESS_KINDS = _values("cli cron gateway other serve tui")
PROVIDER_SETUP_EVENTS = _values("abandoned completed failed started")
PROVIDER_SETUP_FAILURE_CLASSES = _values("auth cancelled network no_models none other")
PROVIDER_SETUP_SURFACES = _values("cli_model cli_setup dashboard desktop tui")
RAM_BUCKETS = _values("16g_to_32g 32g_to_64g 64g_to_128g 8g_to_16g gte_128g lt_8g unknown")
RELEASE_CHANNELS = _values("dev main stable unknown")
REPLY_LATENCY_BUCKETS = _values("15s_to_60s 2s_to_5s 5s_to_15s gte_60s lt_2s")
SESSION_DURATION_BUCKETS = _values("1m_to_5m 2h_to_8h 30m_to_2h 5m_to_30m gte_8h lt_1m")
SETUP_SURFACES = _values("cli desktop other")
SIZE_BUCKETS = _values("0 1 101_to_250 11_to_25 2 26_to_100 3_to_5 6_to_10 gte_251")
SKILL_LIFECYCLE_ACTIONS = _values("archived created edited installed patched restored stale")
SKILL_NAMES = _values("""
1password 3-statement-model accelerate actual-setup adversarial-ux-test agent-merge-conflict-arbiter
agentmail ai-presenter-video anatomy antigravity-cli apple-notes apple-reminders archify
architecture-diagram arxiv ascii-art ascii-video ast-grep auteur axolotl baoyu-article-illustrator
baoyu-comic baoyu-infographic bioinformatics blackbox blocked-page-recovery blogwatcher box brag brag-slim
canvas chroma claude-code claude-design cloudflare-temporary-deploy code-wiki codebase-inspection codex
comfyui competitor-news-monitor comps-analysis computer-use concept-diagrams creative-ideation custom
darwinian-evolver dcf-model decision-questionnaire design-md docker-management document-to-action-items
dogfood domain-intel draw-your-font dream-loop drug-discovery dspy dynamic-workflow email-inbox-triage
evaluating-llms-harness evm excalidraw excel-author faiss fastmcp findmy fitness-nutrition flash-attention
gif-search github gitnexus-explorer godmode google-workspace grill-me grok grounded-citations
har-derived-api-client heartmula here-now hermes-agent hermes-agent-skill-authoring
hermes-s6-container-supervision himalaya humanizer hyperframes hyperliquid imessage impeccable
inference-sh-cli inspecting-hermes-desktop-dom ip-as-logo jupyter-notebook kanban-video-orchestrator
lambda-labs lbo-model live-dashboard llama-cpp llm-wiki manim-video maps mcp-oauth-remote-gateway mcporter
meeting-action-items meme-generation memento-flashcards merger-model microsoft-office
minecraft-modpack-server modal mono-color nemo-curator neuroskill-bci node-inspect-debugger obliteratus
obsidian one-three-one-rule opencode openhands openhue osint-investigation oss-forensics p5js page-agent
parallel-cli pdf peft pinggy-tunnel pixel-art pokemon-player polymarket popular-web-designs pptx-author
pr-lens pretext product-price-monitor property-listings publish-site python-debugpy pytorch-fsdp
pytorch-lightning qmd reddit-reading requesting-code-review research-paper-writing rest-graphql-debug
rss-feeds saelens scrapling scrollcraft sdlc-review segment-anything-model serving-llms-vllm
setup-wizard-generator sherlock shop simple-english simplify-code simpo siyuan sketch slime
social-media-content-calendar solana songsee songwriting-and-ai-music spike stocks stripe-link-cli
stripe-projects subagent-driven-development system-atlas systematic-debugging teams-meeting-pipeline
telephony tensorrt-llm test-driven-development tldraw-offline torchtitan unbroker unreal-mcp unsloth
watchers web-pentest weekly-review-planning xurl youtube-content
""")
SKILL_POST_PATCH_STATES = _values("no_new_patch not_applicable reused_after_patch")
SKILL_PROVENANCES = _values("agent_created external installed local unknown")
SKILL_REUSE_STATES = _values("first_use reused")
SLASH_COMMANDS = _values("""
agents approvals approve autoprune backup bg billing blueprint branch browser btw bundles busy clear
compress config context copy cron curator debug deny diff discard fast footer goal handoff help history
image init insights journey kanban learn login loop mcp memory moa model mute new palette paste pause
personality pet plan platforms plugin plugins profile prompt queue quit reasoning redraw refine reload
restart resume retry review rewind rollback save sethome skill skills skin start status statusbar steer
stop suggestions timestamps title tools toolsets topic undo unknown update usage verbose version voice
wake whoami worktree yolo
""")
STARTUP_LATENCY_BUCKETS = _values("1s_to_2s 2s_to_5s 500ms_to_1s 5s_to_10s gte_10s lt_500ms")
STARTUP_SURFACES = _values("cli desktop_attach gateway_boot serve_boot tui")
SURFACES_USED_BUCKETS = _values("0 1 2 3 gte_4")
TASK_COST_OUTCOMES = _values("completed failed interrupted")
TASK_END_REASONS = _values("""
approval_denied completed failed guardrail_blocked iteration_limit system_aborted timed_out unknown
user_cancelled
""")
TASK_ENTRYPOINTS = _values("""
api background batch delegated gateway_message interactive one_shot other python scheduled_task unknown
""")
TASK_FAILURE_CLASSES = _values("""
auth auth_permanent billing content_policy_blocked context_compression context_overflow data_policy_denied
empty_response exception format_error guardrail_blocked image_corrupt image_too_large incomplete_response
invalid_encrypted_content llama_cpp_grammar_pattern local_error long_context_tier model_entitlement
model_not_found multimodal_tool_content_unsupported none oauth_long_context_beta_forbidden other
overloaded payload_too_large persistence provider_policy_blocked rate_limit reasoning_configuration
reasoning_mandatory region_blocked repeated_errors restart_limit role_alternation server_error
session_busy shutdown ssl_cert_verification thinking_signature timeout unknown upstream_blocked
upstream_rate_limit
""")
TASK_OUTCOMES = _values("cancelled failed success timed_out unknown")
TASK_TERMINATIONS = _values("none system_aborted timed_out unknown user_cancelled")
TERMINAL_BACKENDS = _values("""
daytona docker local managed_modal modal other singularity ssh vercel_sandbox
""")
TERMINAL_COMMAND_KINDS = _values("""
build container file_ops git network node other package_manager python shell shell_builtin test_runner
""")
TERMINAL_OUTCOMES = _values("killed nonzero ok timeout")
TOKEN_TYPES = _values("cache_read cache_write input output reasoning")
TOOLSET_NAMES = _values("""
bot_room browser catalog clarify code_execution coding computer_use connections context_engine cronjob
custom debugging delegation desktop_ui discord discord_admin feishu_doc feishu_drive file hermes-acp
hermes-api-server hermes-bluebubbles hermes-cli hermes-cron hermes-dingtalk hermes-discord hermes-email
hermes-feishu hermes-gateway hermes-matrix hermes-mattermost hermes-qqbot hermes-signal hermes-slack
hermes-sms hermes-telegram hermes-webhook hermes-wecom hermes-wecom-callback hermes-weixin hermes-whatsapp
hermes-yuanbao image_gen kanban memory onboarding project safe search session_search setup skills spotify
start_chat terminal todo tts video video_gen vision web x_search yuanbao
""")
TOOL_APPROVAL_ATTRIBUTIONS = _values("tool_call unattributed")
TOOL_APPROVAL_OUTCOMES = _values("approved cancelled denied not_required timed_out unknown")
TOOL_CALL_ISSUES = _values("""
empty_arguments invalid_json none repaired schema_mismatch unknown_tool
""")
TOOL_CATEGORIES = _values("""
browser code_execution communication computer_use connector delegation file home_automation mcp media
memory other planning project scheduler skill terminal unknown web
""")
TOOL_ERROR_CLASSES = _values("""
alias blocked connection_required connector_backend contract_violation exception interrupted
invalid_arguments none not_allowed timeout tool_error unknown
""")
TOOL_LATENCY_BUCKETS = _values("""
100ms_to_250ms 10s_to_30s 1s_to_2s 250ms_to_500ms 2s_to_5s 500ms_to_1s 5s_to_10s gte_30s lt_100ms unknown
""")
TOOL_OUTCOMES = _values("blocked cancelled failed success timed_out unknown")
TOOL_OUTPUT_SIZE_BUCKETS = _values("""
100k_to_500k 10k_to_50k 1k_to_10k 50k_to_100k gte_500k lt_1k unknown
""")
TOOL_RECOVERY_NEXT_TOOLS = _values("different none same")
TOOL_RECOVERY_OUTCOMES = _values("error gave_up no_tool_call success")
TOOL_RETRY_BUCKETS = _values("0 1 2 3_to_5 6_to_10 gte_11 unknown")
TOOL_SCHEMA_TOKEN_BUCKETS = _values("0 10k_to_20k 20k_to_40k 2k_to_5k 5k_to_10k gte_40k lt_2k")
TOOL_SEARCH_OUTCOMES = _values("connector_unavailable error hits no_hits")
TOOL_SEARCH_SCOPES = _values("both connector local")
TTFT_BUCKETS = _values("""
1s_to_2s 2s_to_5s 500ms_to_1s 5s_to_15s gte_15s lt_500ms not_streamed unknown
""")
TURNS_BEFORE_SWITCH_BUCKETS = _values("1 11_to_30 2_to_3 4_to_10 gte_31")
TURN_ACTIVITY_BUCKETS = _values("0 1 11_to_25 2 26_to_50 3_to_5 51_to_100 6_to_10 gte_101")
TURN_TOKEN_BUCKETS = _values("10k_to_50k 200k_to_1m 2k_to_10k 50k_to_200k gte_1m lt_2k unknown")
UPDATE_APPLY_MODES = _values("external git package unknown zip")
UPDATE_DURATION_BUCKETS = _values("2m_to_5m 30s_to_2m 5m_to_15m gte_15m lt_30s")
UPDATE_FAILED_STAGES = _values("""
apply build deps download none other plan restart snapshot verify
""")
UPDATE_FAILURE_CLASSES = _values("""
aborted_before_apply branch_missing branch_unsupported build_failed channel_unresolved
checkout_move_failed commit_point_refused deps_failed detached_head disk_full downgrade_refused
download_failed exception fetch_failed fleet_stale fleet_unverified gateway_pause_failed git_failed
git_in_progress git_index_locked git_timeout head_moved interrupted local_changes_blocked
local_changes_parked lock_held managed_install merge_conflict none not_git_checkout old_version_handoff
os_error other parked_branch_blocked permission_denied restart_failed stash_restore_rejected
subprocess_failed syntax_rollback target_syntax_error target_unresolved unexpected_branch unknown
venv_foreign_owner zip_failed
""")
UPDATE_KINDS = _values("cli desktop")
UPDATE_RUN_OUTCOMES = _values("failed noop partial refused success")
UPDATE_STAGES = _values("apply build deps plan restart snapshot verify")
UPDATE_STAGE_OUTCOMES = _values("failed skipped success")
VERSION_AGE_BUCKETS = _values("30d_to_90d 7d_to_30d gte_90d lt_7d unknown")
WASTE_REASONS = _values("interrupt retry undo")
YES_NO = _values("no yes")
OTHER_DISLIKE_TARGETS = _values("""
backdrop bot_activity_toasts closed_tab composer_popout_gestures free_tier_sign_in hard_to_navigate
intro_splash keybind_capture missing_chats missing_features native_notifications notification_kind
performance prefer_classic project_create provider_oauth reactions read_aloud restored_draft setting
thread_timeline tips tours vibe_hearts wake_word
""")
MCP_SERVER_FAILURES = _values("""
auth_required bootstrap_failed clone_failed config_invalid config_rejected connect_failed exception
filesystem_error git_missing missing_credentials network none other permission server_start_failed
""")
PLUGIN_FAILURES = _values("""
already_installed clone_failed deps_declined deps_failed exception filesystem_error git_missing
incompatible invalid_source manifest_invalid network non_interactive none other permission
removed_from_catalog scan_blocked
""")
SKILL_FAILURES = _values("""
ambiguous auth_rejected exception fetch_failed filesystem_error invalid_bundle invalid_name network none
not_found other permission rate_limited scan_blocked stale_index
""")
EXTENSION_KIND_FAILURE_CLASSES = {
    "skill": SKILL_FAILURES, "plugin": PLUGIN_FAILURES, "mcp_server": MCP_SERVER_FAILURES,
}
EXTENSION_FAILURE_CLASSES = SKILL_FAILURES | PLUGIN_FAILURES | MCP_SERVER_FAILURES
TOOL_NAMES = BUILTIN_AND_RETIRED_TOOLS | {
    "connector", "mcp", "plugin", "tool_call", "tool_describe", "tool_search", "unknown",
}
ADAPTER_PLATFORMS = GATEWAY_PLATFORMS | {"api_server", "local", "msgraph_webhook"}


# Desktop deltas: shared_metrics_contract.py:708-710, shared_metrics_desktop_contract.py:54,69-79.
# Original: the two later targets share the same tables.
def _contracts(later: bool) -> dict[str, dict[str, frozenset[str] | int | None]]:
    plugins = LATER_PLUGINS if later else PLUGIN_NAMES
    providers = plugins | {"builtin", "plugin"}
    areas = DESKTOP_FEATURE_AREAS
    actions = DESKTOP_ACTION_IDS
    if later:
        areas |= {"sidebar_messaging_eligible", "sidebar_messaging_hidden", "sidebar_messaging_tooltip_shown"}
        actions |= {
            "ia.messaging_filter.hidden", "ia.messaging_filter.shown", "ia.messaging_filter.tooltip_shown",
        }
    return {
        "hermes.client.active": {},
        "hermes.task_run.started": {
            "entrypoint": TASK_ENTRYPOINTS,
            "execution_surface": EXECUTION_SURFACES,
            "platform": GATEWAY_PLATFORMS,
        },
        "hermes.task_run.finished": {
            "duration_bucket": DURATION_BUCKETS,
            "end_reason": TASK_END_REASONS,
            "entrypoint": TASK_ENTRYPOINTS,
            "execution_surface": EXECUTION_SURFACES,
            "failure_class": TASK_FAILURE_CLASSES,
            "model_call_count_bucket": COUNT_BUCKETS,
            "outcome": TASK_OUTCOMES,
            "platform": GATEWAY_PLATFORMS,
            "retry_count_bucket": COUNT_BUCKETS,
            "termination": TASK_TERMINATIONS,
            "tool_call_count_bucket": COUNT_BUCKETS,
        },
        "hermes.model_route.count": {
            "call_role": MODEL_CALL_ROLES,
            "error_class": MODEL_ERROR_CLASSES,
            "model": 256,
            "outcome": MODEL_OUTCOMES,
            "provider": 64,
            "ttft_bucket": TTFT_BUCKETS,
        },
        "hermes.tool_call.count": {
            "approval_outcome": TOOL_APPROVAL_OUTCOMES,
            "latency_bucket": TOOL_LATENCY_BUCKETS,
            "outcome": TOOL_OUTCOMES,
            "retry_count_bucket": TOOL_RETRY_BUCKETS,
            "tool_category": TOOL_CATEGORIES,
        },
        "hermes.tool_call.latency": {
            "latency_bucket": TOOL_LATENCY_BUCKETS,
            "retry_count_bucket": TOOL_RETRY_BUCKETS,
            "tool_category": TOOL_CATEGORIES,
        },
        "hermes.task_run.duration": {
            "duration_bucket": DURATION_BUCKETS,
            "execution_surface": EXECUTION_SURFACES,
            "outcome": TASK_OUTCOMES,
            "retry_count_bucket": COUNT_BUCKETS,
        },
        "hermes.tool.usage.count": {
            "error_class": TOOL_ERROR_CLASSES,
            "outcome": TOOL_OUTCOMES,
            "tool_name": TOOL_NAMES,
        },
        "hermes.tool_approval.count": {
            "attribution": TOOL_APPROVAL_ATTRIBUTIONS,
            "outcome": _values("approved cancelled denied timed_out unknown"),
        },
        "hermes.skill.lifecycle.count": {
            "action": SKILL_LIFECYCLE_ACTIONS,
            "provenance": SKILL_PROVENANCES,
        },
        "hermes.skill.load.count": {
            "post_patch_state": SKILL_POST_PATCH_STATES,
            "provenance": SKILL_PROVENANCES,
            "reuse_state": SKILL_REUSE_STATES,
            "skill_name": SKILL_NAMES,
            "use_count_bucket": COUNT_BUCKETS,
        },
        "hermes.install.snapshot": {
            "behind_bucket": BEHIND_BUCKETS,
            "compression_prepare_ahead": _values("off on"),
            "cron_job_count_bucket": SIZE_BUCKETS,
            "display_language": DISPLAY_LANGUAGES,
            "gpu_class": GPU_CLASSES,
            "group_chat_active_7d_count_bucket": SIZE_BUCKETS,
            "group_chat_count_bucket": SIZE_BUCKETS,
            "group_chat_created_7d_count_bucket": SIZE_BUCKETS,
            "group_chat_peer_count_bucket": SIZE_BUCKETS,
            "hosting": HOSTINGS,
            "install_age_bucket": INSTALL_AGE_BUCKETS,
            "local_model_provider_used": YES_NO,
            "main_provider": 64,
            "mcp_server_count_bucket": SIZE_BUCKETS,
            "memory_provider": providers,
            "messaging_platform_count_bucket": SIZE_BUCKETS,
            "plugin_count_bucket": SIZE_BUCKETS,
            "profile_count_bucket": SIZE_BUCKETS,
            "ram_bucket": RAM_BUCKETS,
            "release_channel": RELEASE_CHANNELS,
            "skill_count_bucket": SIZE_BUCKETS,
            "terminal_backend": TERMINAL_BACKENDS,
            "version_age_bucket": VERSION_AGE_BUCKETS,
        },
        "hermes.session.count": {
            "active_duration_bucket": SESSION_DURATION_BUCKETS,
            "entrypoint": TASK_ENTRYPOINTS,
            "execution_surface": EXECUTION_SURFACES,
            "failed_turn_count_bucket": COUNT_BUCKETS,
            "last_outcome": TASK_OUTCOMES,
            "message_count_bucket": LONG_SIZE_BUCKETS,
            "model_call_count_bucket": LONG_SIZE_BUCKETS,
            "platform": GATEWAY_PLATFORMS,
            "tool_call_count_bucket": LONG_SIZE_BUCKETS,
            "turn_count_bucket": SIZE_BUCKETS,
        },
        "hermes.install.milestone": {"install_age_bucket": INSTALL_AGE_BUCKETS, "milestone": MILESTONES},
        "hermes.setup.completed": {"provider": 64, "surface": SETUP_SURFACES},
        "hermes.model_tokens.sum": {
            "aux_task": AUX_TASKS,
            "call_role": MODEL_CALL_ROLES,
            "model": 256,
            "provider": 64,
            "token_type": TOKEN_TYPES,
        },
        "hermes.compression.count": {
            "context_fill_bucket": CONTEXT_FILL_BUCKETS,
            "failure_class": COMPRESSION_FAILURE_CLASSES,
            "outcome": COMPRESSION_OUTCOMES,
            "trigger": COMPRESSION_TRIGGERS,
        },
        "hermes.model_switch.count": {
            "execution_surface": EXECUTION_SURFACES,
            "from_provider": 64,
            "to_provider": 64,
        },
        "hermes.fallback.count": {
            "error_class": MODEL_ERROR_CLASSES,
            "from_provider": 64,
            "to_provider": 64,
        },
        "hermes.slash_command.count": {"command": SLASH_COMMANDS, "execution_surface": EXECUTION_SURFACES},
        "hermes.extension.install.count": {
            "failure_class": EXTENSION_FAILURE_CLASSES,
            "kind": EXTENSION_KINDS,
            "name": SKILL_NAMES | plugins,
            "outcome": EXTENSION_OUTCOMES,
            "registry": EXTENSION_REGISTRIES,
            "source": EXTENSION_SOURCES,
        },
        "hermes.memory.op.count": {
            "failure_class": MEMORY_OP_FAILURE_CLASSES,
            "op": MEMORY_OPS,
            "origin": MEMORY_OP_ORIGINS,
            "outcome": MEMORY_OP_OUTCOMES,
            "provider": providers,
        },
        "hermes.curator.run.count": {
            "archived_bucket": COUNT_BUCKETS,
            "created_bucket": COUNT_BUCKETS,
            "merged_bucket": COUNT_BUCKETS,
            "outcome": CURATOR_OUTCOMES,
            "patched_bucket": COUNT_BUCKETS,
            "trigger": CURATOR_TRIGGERS,
        },
        "hermes.delegation.run.count": {
            "depth": DELEGATION_DEPTHS,
            "mode": DELEGATION_MODES,
            "outcome": DELEGATION_OUTCOMES,
            "subagent_count_bucket": COUNT_BUCKETS,
        },
        "hermes.execution_backend.count": {
            "backend": EXECUTION_BACKENDS,
            "error_class": TOOL_ERROR_CLASSES,
            "kind": EXECUTION_KINDS,
            "outcome": EXECUTION_OUTCOMES,
        },
        "hermes.platform.health": {
            "error_class": PLATFORM_ERROR_CLASSES,
            "event": PLATFORM_HEALTH_EVENTS,
            "platform": ADAPTER_PLATFORMS,
        },
        "hermes.platform.delivery": {
            "failure_class": DELIVERY_FAILURE_CLASSES,
            "outcome": DELIVERY_OUTCOMES,
            "platform": ADAPTER_PLATFORMS,
        },
        "hermes.gateway.reply_latency": {
            "first_response_bucket": REPLY_LATENCY_BUCKETS,
            "platform": ADAPTER_PLATFORMS,
        },
        "hermes.cron.run": {
            "delivery_kind": CRON_DELIVERY_KINDS,
            "duration_bucket": DURATION_BUCKETS,
            "outcome": CRON_RUN_OUTCOMES,
        },
        "hermes.model_tool_quality.count": {
            "call_role": MODEL_CALL_ROLES,
            "issue": TOOL_CALL_ISSUES,
            "model": 256,
            "provider": 64,
        },
        "hermes.model_friction.count": {"model": 256, "provider": 64, "signal": FRICTION_SIGNALS},
        "hermes.context_peak.count": {
            "limit_hit": LIMIT_HIT_VALUES,
            "model": 256,
            "peak_fill_bucket": CONTEXT_FILL_BUCKETS,
            "provider": 64,
            "window_bucket": CONTEXT_WINDOW_BUCKETS,
        },
        "hermes.startup.latency": {"latency_bucket": STARTUP_LATENCY_BUCKETS, "surface": STARTUP_SURFACES},
        "hermes.update.run": {
            "apply_mode": UPDATE_APPLY_MODES,
            "duration_bucket": UPDATE_DURATION_BUCKETS,
            "failed_stage": UPDATE_FAILED_STAGES,
            "failure_class": UPDATE_FAILURE_CLASSES,
            "from_version_age_bucket": VERSION_AGE_BUCKETS,
            "kind": UPDATE_KINDS,
            "outcome": UPDATE_RUN_OUTCOMES,
        },
        "hermes.update.stage": {
            "duration_bucket": UPDATE_DURATION_BUCKETS,
            "outcome": UPDATE_STAGE_OUTCOMES,
            "stage": UPDATE_STAGES,
        },
        "hermes.process.exit": {
            "crash_class": CRASH_CLASSES,
            "exit_kind": PROCESS_EXIT_KINDS,
            "process_kind": PROCESS_KINDS,
        },
        "hermes.file_edit.count": {
            "match_strategy": FILE_EDIT_STRATEGIES,
            "mode": FILE_EDIT_MODES,
            "outcome": FILE_EDIT_OUTCOMES,
            "tool": FILE_EDIT_TOOLS,
        },
        "hermes.loop_guard.count": {
            "detector": LOOP_GUARD_DETECTORS,
            "model": 256,
            "provider": 64,
            "signal": LOOP_GUARD_SIGNALS,
        },
        "hermes.tool_recovery.count": {
            "model": 256,
            "next_outcome": TOOL_RECOVERY_OUTCOMES,
            "next_tool": TOOL_RECOVERY_NEXT_TOOLS,
            "provider": 64,
            "tool": TOOL_NAMES,
        },
        "hermes.terminal.outcome.count": {
            "backend": TERMINAL_BACKENDS,
            "command_kind": TERMINAL_COMMAND_KINDS,
            "outcome": TERMINAL_OUTCOMES,
        },
        "hermes.model_reply_issue.count": {"issue": MODEL_REPLY_ISSUES, "model": 256, "provider": 64},
        "hermes.task_cost.count": {
            "api_calls_bucket": TURN_ACTIVITY_BUCKETS,
            "model": 256,
            "outcome": TASK_COST_OUTCOMES,
            "provider": 64,
            "tokens_bucket": TURN_TOKEN_BUCKETS,
            "tool_calls_bucket": TURN_ACTIVITY_BUCKETS,
        },
        "hermes.wasted_tokens.count": {
            "model": 256,
            "provider": 64,
            "reason": WASTE_REASONS,
            "tokens_bucket": TURN_TOKEN_BUCKETS,
        },
        "hermes.tool_output_truncation.count": {
            "original_size_bucket": TOOL_OUTPUT_SIZE_BUCKETS,
            "tool": TOOL_NAMES,
            "truncated": YES_NO,
        },
        "hermes.tool_overhead.count": {
            "enabled_tool_count_bucket": SIZE_BUCKETS,
            "execution_surface": EXECUTION_SURFACES,
            "tool_schema_tokens_bucket": TOOL_SCHEMA_TOKEN_BUCKETS,
        },
        "hermes.tool_enabled_unused.count": {"toolset": TOOLSET_NAMES, "used": YES_NO},
        "hermes.cache_break.count": {
            "cause": CACHE_BREAK_CAUSES,
            "model": 256,
            "prefix_diverged_at": PREFIX_DIVERGENCE_POINTS,
            "provider": 64,
        },
        "hermes.engagement.day.count": {
            "active_minutes_bucket": ACTIVE_MINUTES_BUCKETS,
            "active_profile_count_bucket": SIZE_BUCKETS,
            "gateway_peak_busy_chats_bucket": COUNT_BUCKETS,
            "primary_model": 256,
            "primary_provider": 64,
            "surfaces_used_count": SURFACES_USED_BUCKETS,
        },
        "hermes.engagement.surface_day.count": {
            "active_minutes_bucket": ACTIVE_MINUTES_BUCKETS,
            "surface": ENGAGEMENT_SURFACES,
        },
        "hermes.model_switch_after.count": {
            "model": 256,
            "provider": 64,
            "turns_before_switch_bucket": TURNS_BEFORE_SWITCH_BUCKETS,
        },
        "hermes.desktop.feature_use": {"area": areas},
        "hermes.desktop.friction": {
            "detail": DESKTOP_FRICTION_DETAIL_VALUES,
            "kind": DESKTOP_FRICTION_KINDS,
        },
        "hermes.desktop.onboarding": {"event": DESKTOP_ONBOARDING_EVENTS, "step": DESKTOP_ONBOARDING_STEPS},
        "hermes.desktop.mode_use": {
            "active_minutes_bucket": DESKTOP_ACTIVE_MINUTES_BUCKETS,
            "bot_count_bucket": SIZE_BUCKETS,
            "messages_sent_bucket": SIZE_BUCKETS,
            "mode": DESKTOP_MODES,
        },
        "hermes.desktop.long_frames.sum": {
            "frame_bucket": DESKTOP_LONG_FRAME_ROW_BUCKETS,
            "visible_minutes_bucket": DESKTOP_ACTIVE_MINUTES_BUCKETS,
        },
        "hermes.desktop.action_use": {
            "action": actions,
            "count_bucket": SIZE_BUCKETS,
            "via": DESKTOP_ACTION_VIAS,
        },
        "hermes.desktop.dislike": {
            "direction": DESKTOP_DISLIKE_DIRECTIONS,
            "setting": 96,
            "signal": DESKTOP_DISLIKE_SIGNALS,
            "target": areas | actions | OTHER_DISLIKE_TARGETS,
        },
        "hermes.desktop.connections": {
            "access_headers": YES_NO,
            "cloud_source": DESKTOP_CLOUD_SOURCES,
            "distinct_backends_bucket": SIZE_BUCKETS,
            "launch_mode": DESKTOP_LAUNCH_MODES,
            "primary_kind": _values("cloud local remote ssh unknown"),
            "remote_auth": DESKTOP_CONNECTION_AUTH,
            "saved_cloud_bucket": SIZE_BUCKETS,
            "saved_remote_bucket": SIZE_BUCKETS,
            "saved_ssh_bucket": SIZE_BUCKETS,
            "saved_total_bucket": SIZE_BUCKETS,
            "used_cloud": YES_NO,
            "used_count_bucket": SIZE_BUCKETS,
            "used_local": YES_NO,
            "used_remote": YES_NO,
            "used_ssh": YES_NO,
        },
        "hermes.desktop.connection_switch": {
            "count_bucket": SIZE_BUCKETS,
            "kind": DESKTOP_CONNECTION_KINDS,
            "outcome": DESKTOP_CONNECTION_OUTCOMES,
            "trigger": DESKTOP_CONNECTION_TRIGGERS,
        },
        "hermes.tool_unavailable.count": {
            "model": 256,
            "provider": 64,
            "tool_name": BUILTIN_AND_RETIRED_TOOLS,
        },
        "hermes.provider_setup.count": {
            "event": PROVIDER_SETUP_EVENTS,
            "failure_class": PROVIDER_SETUP_FAILURE_CLASSES,
            "provider": 64,
            "surface": PROVIDER_SETUP_SURFACES,
        },
        "hermes.feature_adoption.count": {
            "days_since_install_bucket": DAYS_SINCE_INSTALL_BUCKETS,
            "feature": FEATURES,
        },
        "hermes.feature_disabled.count": {
            "event": FEATURE_DISABLED_EVENTS,
            "kind": FEATURE_DISABLED_KINDS,
            "name": 64,
            "surface": FEATURE_DISABLED_SURFACES,
        },
        "hermes.config.off_default": {
            "origin": _values("custom former_default"),
            "setting": None,
        },
        "hermes.install.run": {
            "duration_bucket": UPDATE_DURATION_BUCKETS,
            "failed_stage": INSTALL_RUN_FAILED_STAGES,
            "failure_class": INSTALL_RUN_FAILURE_CLASSES,
            "installer": INSTALL_RUN_INSTALLERS,
            "outcome": INSTALL_RUN_OUTCOMES,
        },
        "hermes.tool_search.count": {
            "hits_bucket": COUNT_BUCKETS,
            "outcome": TOOL_SEARCH_OUTCOMES,
            "scope": TOOL_SEARCH_SCOPES,
        },
        "hermes.tool_batch.count": {
            "connector_share": CONNECTOR_SHARES,
            "model": 256,
            "provider": 64,
            "size_bucket": COUNT_BUCKETS,
        },
        "hermes.connector_chain.count": {
            "described_first": YES_NO,
            "outcome": TOOL_OUTCOMES,
            "searches_before_bucket": COUNT_BUCKETS,
        },
        "hermes.prepared_compaction.count": {
            "event": PREPARED_COMPACTION_EVENTS,
            "failure_class": COMPRESSION_FAILURE_CLASSES,
            "origin": PREPARED_COMPACTION_ORIGINS,
            "reason": PREPARED_COMPACTION_REASONS,
            "wait_bucket": PREPARED_COMPACTION_WAIT_BUCKETS,
        },
        "hermes.gateway.busy_arrival.count": {
            "disposition": BUSY_ARRIVAL_DISPOSITIONS,
            "platform": ADAPTER_PLATFORMS,
            "wait_bucket": BUSY_WAIT_BUCKETS,
        },
    }


_EARLY = _contracts(False)
_LATER = _contracts(True)
COUNTERS = {"1.0.0": _EARLY, "1.0.1": _LATER, "1.0.2": _LATER}

# Copied from hermes-agent v1.0.0..v1.0.2 shared_metrics_contract.py:1137-1190; changes:
# express each exact shape as fields omitted from the *union* above, current first. Only the
# old tool-call shape uses the entire union; task-finished never does. Surface is handled separately.
_GROUPS = {
    "group_chat_count_bucket", "group_chat_active_7d_count_bucket", "group_chat_created_7d_count_bucket",
    "group_chat_peer_count_bucket",
}
_PRE_HOSTING = _GROUPS | {"hosting"}
_PRE_COMPACTION = _PRE_HOSTING | {"compression_prepare_ahead"}
_PRE_V4 = _PRE_COMPACTION | {
    "behind_bucket", "gpu_class", "local_model_provider_used", "ram_bucket", "release_channel",
    "version_age_bucket",
}
OMISSIONS = {
    "hermes.model_route.count": (
        set(), {"call_role", "error_class", "outcome", "ttft_bucket"}, {"ttft_bucket"},
    ),
    "hermes.task_run.started": (set(), {"platform"}),
    "hermes.task_run.finished": (
        {"duration_bucket", "model_call_count_bucket", "retry_count_bucket", "tool_call_count_bucket"},
        {"failure_class", "platform"},
    ),
    "hermes.tool_call.count": ({"latency_bucket", "retry_count_bucket"}, set()),
    "hermes.compression.count": (set(), {"failure_class"}),
    "hermes.memory.op.count": (set(), {"failure_class"}),
    "hermes.skill.load.count": (set(), {"skill_name"}),
    "hermes.install.snapshot": (
        set(), _GROUPS, _PRE_HOSTING, _PRE_COMPACTION, _PRE_V4,
        _PRE_V4 | {
            "display_language", "install_age_bucket", "main_provider", "messaging_platform_count_bucket",
            "terminal_backend",
        },
    ),
    "hermes.session.count": (
        set(), {"message_count_bucket", "model_call_count_bucket", "tool_call_count_bucket"},
    ),
    "hermes.extension.install.count": (set(), {"failure_class", "registry"}),
    "hermes.update.run": (set(), {"failure_class"}),
    "hermes.engagement.day.count": (set(), {"gateway_peak_busy_chats_bucket"}),
    "hermes.cache_break.count": (set(), {"prefix_diverged_at"}),
}
