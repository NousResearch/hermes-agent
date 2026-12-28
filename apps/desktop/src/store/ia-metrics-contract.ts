/** Closed, content-free IA counters. Mirrored by shared_metrics_desktop_contract.py. */
export const IA_ACTIONS = {
  rail: ['chat', 'profiles', 'capabilities', 'artifacts', 'cron', 'plugin'],
  drawer: ['settings'],
  session: ['opened_pinned', 'opened_agent', 'opened_search'],
  section: ['pinned_expanded', 'pinned_collapsed', 'agent_expanded', 'agent_collapsed'],
  search: ['opened', 'used', 'results', 'empty', 'partial_failure', 'selected', 'cleared', 'early'],
  pin_count: ['zero', 'one', 'two', 'three', 'overflow'],
  profile_pin_count: ['zero', 'one', 'two', 'three', 'overflow'],
  pin: ['pinned_request', 'agent_request', 'search_request', 'pinned', 'unpinned', 'failed'],
  new_session: [
    'sidebar',
    'command',
    'agent_row',
    'picker_opened',
    'picker_on_new',
    'specific',
    'default',
    'dismissed'
  ],
  gateway: ['popover_open', 'popover_connecting', 'popover_offline', 'system', 'logs', 'reconnect', 'offline_agent'],
  // A splash's events are prefixed by the splash (`rename_` for the rename splash, `first_time_` for
  // the first-time splash).
  splash: [
    'rename_shown',
    'rename_reopened',
    'rename_dismissed_nav',
    'rename_dismissed_button',
    'rename_dismissed_escape',
    'first_time_shown',
    'first_time_reopened',
    'first_time_closed_nav',
    'first_time_closed_close',
    'first_time_closed_escape',
    'first_time_closed_signup'
  ],
  // The first hover or focus of each row in one showing.
  splash_row: [
    'rename_chats',
    'rename_agents',
    'rename_library',
    'rename_routines',
    'rename_machines',
    'rename_notifications',
    'first_time_chats',
    'first_time_routines',
    'first_time_agents',
    'first_time_connections',
    'first_time_library',
    'first_time_theme'
  ],
  // A first-timer's starter ideas under the composer: which one was sent, by its code.
  starter_chip: ['morning_briefing', 'research_options', 'summarize_document', 'clean_inbox'],
  // The ideas leaving (on their own after two finished chats, or by Hide) and coming back (Show ideas).
  starter_chips: ['hidden_auto', 'hidden_user', 'shown_again'],
  // Sign up started, by where: the first-time splash, the notifications tray, a held chat (or the
  // composer's link beside it), the chat sidebar's Create an Account card, or the screen a failed sign
  // in comes back to.
  sign_up: ['splash', 'tray', 'chat', 'sidebar', 'recovery'],
  // "Make it yours" and Settings › Appearance: an automatic / light / dark pick, a background
  // choice (the built-in default rotation, a picked artwork, or none), or one of the nine colours
  // (the eight built-ins, the theme's salmon — the colour "atom" shipped as —
  // and the retired atom id, kept for the historical events).
  theme_pick: [
    'mode_auto',
    'mode_light',
    'mode_dark',
    'art_default',
    'art_custom',
    'art_none',
    'color_blue',
    'color_violet',
    'color_green',
    'color_orange',
    'color_pink',
    'color_red',
    'color_yellow',
    'color_cyan',
    'color_atom',
    'color_salmon'
  ],
  // An explicit Simple / Advanced switch in the redesigned shell (Settings, the layout picker, the
  // ⌘K toggle or its keybinding).
  interface_mode: ['simple', 'advanced'],
  // Chats sidebar messaging-source filter and platform-icon tooltip (HADESK-611).
  messaging_filter: ['hidden', 'shown', 'tooltip_shown'],
  // The check-in on a newcomer's landing ("How's Hermes going so far?"): the answer, Dismiss, its
  // return from the tray, and which suggestion was taken.
  check_in: ['going_well', 'could_be_better', 'dismissed', 'reopened', 'try_video', 'try_weekly', 'open_tour'],
  // The developer-view offer in a chat about code: offered, previewed (hover or focus), turned on, or
  // put away.
  developer_view: ['offered', 'previewed', 'accepted', 'declined'],
  // The host's in-chat catalog card for plugins: a card for a plugin shown in a session, Install
  // pressed (row, Advanced or Try again), or Not now / Skip remaining. Once per session per counter;
  // skill-only cards do not count. Never the plugin's name or the session id.
  chat_plugin_card: ['offered', 'install_clicked', 'declined'],
  // A ⌘K query that is one of the classic words, by word (never the query itself).
  alias_search: ['sessions', 'profiles', 'artifacts', 'cron', 'gateways'],
  // The free tier's sign-in dialog: shown, how it was started (the backend's timed offer, or a Sign in
  // button), signed in, or the closed reason it failed.
  sign_in: [
    'shown',
    'from_offer',
    'from_button',
    'completed',
    'failed_busy',
    'failed_error',
    'failed_timed_out',
    'failed_unavailable',
    'failed_unreachable'
  ],
  // A newcomer's first result: this window could first run a message, their first message, the first
  // chat a task of theirs finished in, and the first routine result to reach an empty Inbox.
  first_result: ['instance_ready', 'message', 'task_finished', 'proactive'],
  // The first routine saved where there were none, and the first skill Hermes saved for them.
  sticking: ['first_routine', 'first_skill'],
  // The desktop update: its toast offered or opened (its ✕ is already `notice_dismissed` friction),
  // then each machine's apply started, finished, left to a manual step, or failed; and a Webapp tab's
  // newer build offered, refreshed or put away.
  update: ['offered', 'opened', 'started', 'finished', 'manual', 'failed', 'web_offered', 'web_refresh', 'web_later']
} as const

export const IA_AREAS = [
  'chat',
  'profiles',
  'capabilities',
  'artifacts',
  'cron',
  'settings',
  'command-center',
  'plugin',
  'other'
] as const
export type IaArea = (typeof IA_AREAS)[number]
export const IA_DWELL_BUCKETS = ['lt5s', '5s_to30s', '30s_to5m', 'gte5m'] as const

export type IaAction =
  | {
      [K in keyof typeof IA_ACTIONS]: `ia.${K}.${(typeof IA_ACTIONS)[K][number]}`
    }[keyof typeof IA_ACTIONS]
  | `ia.view.${IaArea}`
  | `ia.backtrack.${IaArea}`
  | `ia.transition.${IaArea}_to_${IaArea}`
  | `ia.dwell.${IaArea}_${(typeof IA_DWELL_BUCKETS)[number]}`

export const IA_ACTION_IDS = [
  ...Object.entries(IA_ACTIONS).flatMap(([group, events]) => events.map(event => `ia.${group}.${event}`)),
  ...IA_AREAS.flatMap(area => [
    `ia.view.${area}`,
    `ia.backtrack.${area}`,
    ...IA_AREAS.filter(next => next !== area).map(next => `ia.transition.${area}_to_${next}`),
    ...IA_DWELL_BUCKETS.map(bucket => `ia.dwell.${area}_${bucket}`)
  ])
]

/** A color-mode pick (`ThemeMode`) → its `ia.theme_pick` counter. Re-picking the mode already on
 *  screen is a no-op (`current`), and an unknown mode has none. */
export function themeModePick(mode: string, current?: string): IaAction | null {
  if (mode === current) {
    return null
  }

  return mode === 'system'
    ? 'ia.theme_pick.mode_auto'
    : mode === 'dark'
      ? 'ia.theme_pick.mode_dark'
      : mode === 'light'
        ? 'ia.theme_pick.mode_light'
        : null
}
