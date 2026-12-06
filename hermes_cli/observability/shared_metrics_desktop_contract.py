"""Closed desktop action ids shared by collection and export validation."""

# Button presses per day. Action ids are the Desktop keybinding registry (KEYBIND_ACTIONS in
# apps/desktop/src/lib/keybinds/actions.ts) plus the typed button table DESKTOP_BUTTON_ACTIONS in
# apps/desktop/src/store/desktop-metrics.ts; contributed/plugin actions collapse to `other`.
DESKTOP_ACTION_USE_MARK = DESKTOP_ACTION_USE_METRIC = "hermes.desktop.action_use"
DESKTOP_KEYBIND_ACTION_IDS = frozenset({
    "appearance.toggleMode", "composer.cancel", "composer.dictate", "composer.focus", "composer.help",
    "composer.history", "composer.mention", "composer.modelPicker", "composer.newline", "composer.queue",
    "composer.reasoningDown", "composer.reasoningUp", "composer.send", "composer.sendQueued", "composer.slash",
    "composer.steer", "composer.voice", "conversation.scrollPageDown", "conversation.scrollPageUp",
    "hud.snapToPointer", "keybinds.openPanel", "nav.agents", "nav.artifacts", "nav.capabilities",
    "nav.commandCenter", "nav.commandPalette", "nav.cron", "nav.messaging", "nav.profiles", "nav.settings",
    "profile.create", "profile.default", "profile.next", "profile.prev", "profile.toggleAll",
    "session.archive", "session.focusSearch", "session.new", "session.newTab", "session.newWindow",
    "session.next", "session.prev", "session.togglePin", "view.closeTab", "view.closeTerminal",
    "view.cycleSidebarGrouping", "view.findInPage", "view.findNext", "view.findPrevious", "view.flipPanes",
    "view.newTerminal", "view.nextTerminal", "view.prevTerminal", "view.reopenTab", "view.selectionToComposer",
    "view.showBrowser", "view.showFiles", "view.showTerminal", "view.terminalCopy", "view.terminalPaste",
    "view.toggleHud", "view.toggleProfileRail", "view.toggleReview", "view.toggleRightSidebar",
    "view.toggleSidebar", "view.toggleSimpleMode", "view.toggleStatusbar", "view.toggleTabStrip",
    "workspace.newWorktree", "workspace.openFolder",
})
DESKTOP_BUTTON_ACTION_IDS = frozenset({
    "composer.attach", "composer.voice_options", "message.copy", "message.retry",
    "sidebar.simplified.enable_settings", "sidebar.simplified.disable", "view_plans",
    "voice.read_aloud.off", "voice.read_aloud.on", "voice.wake_word.off", "voice.wake_word.on",
})
# Content-free IA counters; mirrored by store/ia-metrics-contract.ts in Desktop.
DESKTOP_IA_ACTIONS = {
    "rail": ('chat', 'profiles', 'capabilities', 'artifacts', 'cron', 'plugin'),
    "drawer": ('settings',),
    "session": ('opened_pinned', 'opened_agent', 'opened_search'),
    "section": ('pinned_expanded', 'pinned_collapsed', 'agent_expanded', 'agent_collapsed'),
    "search": ('opened', 'used', 'results', 'empty', 'partial_failure', 'selected', 'cleared', 'early'),
    "pin_count": ("zero", "one", "two", "three", "overflow"),
    "profile_pin_count": ("zero", "one", "two", "three", "overflow"),
    "pin": ('pinned_request', 'agent_request', 'search_request', 'pinned', 'unpinned', 'failed'),
    "new_session": ('sidebar', 'command', 'agent_row', 'picker_opened', 'picker_on_new', 'specific', 'default', 'dismissed'),
    "gateway": ('popover_open', 'popover_connecting', 'popover_offline', 'system', 'logs', 'reconnect', 'offline_agent'),
    "splash": ('rename_shown', 'rename_reopened', 'rename_dismissed_nav', 'rename_dismissed_button',
               'rename_dismissed_escape', 'first_time_shown', 'first_time_reopened', 'first_time_closed_nav',
               'first_time_closed_close', 'first_time_closed_escape', 'first_time_closed_signup'),
    "splash_row": ('rename_chats', 'rename_agents', 'rename_library', 'rename_routines', 'rename_machines',
                   'rename_notifications', 'first_time_chats', 'first_time_routines', 'first_time_agents',
                   'first_time_connections', 'first_time_library', 'first_time_theme'),
    "starter_chip": ('morning_briefing', 'research_options', 'summarize_document', 'clean_inbox'),
    "starter_chips": ('hidden_auto', 'hidden_user', 'shown_again'),
    "sign_up": ('splash', 'tray', 'chat', 'sidebar', 'recovery'),
    "theme_pick": ('mode_light', 'mode_dark', 'color_blue', 'color_violet', 'color_green', 'color_orange',
                   'color_pink', 'color_red', 'color_yellow', 'color_cyan'),
    "check_in": ('going_well', 'could_be_better', 'dismissed', 'reopened', 'try_video', 'try_weekly',
                 'open_tour'),
    "developer_view": ('offered', 'previewed', 'accepted', 'declined'),
    "alias_search": ('sessions', 'profiles', 'artifacts', 'cron', 'gateways'),
    "sign_in": ('shown', 'from_offer', 'from_button', 'completed', 'failed_busy', 'failed_error',
                'failed_timed_out', 'failed_unavailable', 'failed_unreachable'),
    "first_result": ('instance_ready', 'message', 'task_finished', 'proactive'),
    "sticking": ('first_routine', 'first_skill'),
    "update": ('offered', 'opened', 'started', 'finished', 'manual', 'failed', 'web_offered',
               'web_refresh', 'web_later'),
}
DESKTOP_IA_AREAS = (
    "chat", "profiles", "capabilities", "artifacts", "cron", "settings", "command-center", "plugin", "other",
)
DESKTOP_IA_ACTION_IDS = frozenset(
    f"ia.{group}.{event}" for group, events in DESKTOP_IA_ACTIONS.items() for event in events
) | frozenset(
    f"ia.{group}.{area}" for group in ("view", "backtrack") for area in DESKTOP_IA_AREAS
) | frozenset(
    f"ia.transition.{area}_to_{other}" for area in DESKTOP_IA_AREAS for other in DESKTOP_IA_AREAS if area != other
) | frozenset(
    f"ia.dwell.{area}_{bucket}" for area in DESKTOP_IA_AREAS
    for bucket in ("lt5s", "5s_to30s", "30s_to5m", "gte5m")
)
DESKTOP_ACTION_IDS = DESKTOP_KEYBIND_ACTION_IDS | DESKTOP_BUTTON_ACTION_IDS | DESKTOP_IA_ACTION_IDS | {"other"}
DESKTOP_ACTION_VIAS = frozenset({"click", "menu", "palette", "shortcut", "state"})
