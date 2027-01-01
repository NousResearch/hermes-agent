import { atom } from 'nanostores'

import { normalize } from '@/lib/text'

const SOURCE_LABELS: Record<string, string> = {
  acp: 'ACP',
  api_server: 'API',
  bluebubbles: 'iMessage',
  buzz: 'Buzz',
  cli: 'CLI',
  codex: 'Codex',
  desktop: 'Desktop',
  dingtalk: 'DingTalk',
  discord: 'Discord',
  email: 'Email',
  feishu: 'Feishu',
  gateway: 'Gateway',
  google_chat: 'Google Chat',
  googlechat: 'Google Chat',
  homeassistant: 'Home Assistant',
  irc: 'IRC',
  kanban: 'Kanban',
  line: 'LINE',
  local: 'Local',
  matrix: 'Matrix',
  mattermost: 'Mattermost',
  ntfy: 'ntfy',
  oneshot: 'One-shot',
  photon: 'Photon',
  qqbot: 'QQ',
  raft: 'Raft',
  signal: 'Signal',
  simplex: 'SimpleX Chat',
  slack: 'Slack',
  sms: 'SMS',
  teams: 'Microsoft Teams',
  telegram: 'Telegram',
  tui: 'TUI',
  webhook: 'Webhook',
  wecom: 'WeCom',
  weixin: 'WeChat',
  whatsapp: 'WhatsApp',
  whatsapp_cloud: 'WhatsApp',
  yuanbao: 'Yuanbao'
}

const SOURCE_ALIASES: Record<string, string[]> = {
  bluebubbles: ['apple messages', 'imessage'],
  photon: ['imessage', 'messages'],
  cli: ['terminal'],
  desktop: ['app', 'gui'],
  local: ['machine'],
  qqbot: ['qq'],
  telegram: ['tg'],
  tui: ['terminal'],
  weixin: ['wechat'],
  whatsapp: ['wa']
}

// Sources that run on the local machine rather than an external messaging
// platform. A handoff *from* one of these isn't a platform origin worth a badge.
// Exported so the recents fetch can keep these in the main list while the
// messaging fetch excludes them. `acp` runs as a local stdio process spawned
// by an editor, and its rows must never land in the messaging slice either.
export const LOCAL_SESSION_SOURCE_IDS = [
  'acp',
  'cli',
  'codex',
  'desktop',
  'gateway',
  'kanban',
  'local',
  'oneshot',
  'tui'
]
const LOCAL_SOURCE_IDS = new Set(LOCAL_SESSION_SOURCE_IDS)

// External messaging platforms that each get their own self-managed sidebar
// section (fetched separately from local recents). Mirrors the gateway platform
// adapters; keep in sync with PLATFORM_ICONS in app/messaging/platform-icon.tsx.
export const MESSAGING_SESSION_SOURCE_IDS = [
  'telegram',
  'discord',
  'slack',
  'teams',
  'mattermost',
  'matrix',
  'signal',
  'whatsapp',
  'whatsapp_cloud',
  'bluebubbles',
  'photon',
  'homeassistant',
  'email',
  'sms',
  'irc',
  'line',
  'simplex',
  'buzz',
  'ntfy',
  'raft',
  'webhook',
  'api_server',
  'googlechat',
  'google_chat',
  'weixin',
  'wecom',
  'qqbot',
  'yuanbao',
  'dingtalk',
  'feishu'
]
const MESSAGING_SOURCE_IDS = new Set(MESSAGING_SESSION_SOURCE_IDS)

// Sources that must never be registered dynamically as messaging platforms
// (local runtimes, internal channels, push notification transports, and protocols).
const NON_MESSAGING_SOURCE_IDS = new Set([
  ...LOCAL_SESSION_SOURCE_IDS,
  'a2a',
  'api',
  'cron',
  'push',
  'subagent',
  'tool',
  'web',
  'webapp'
])

const discoveredMessagingSources = new Set<string>()

/** Bumped whenever a runtime/plugin messaging platform source is newly discovered so reactive
 *  sidebar selectors re-evaluate cleanly. */
export const $discoveredMessagingSourcesVersion = atom(0)

/** True when a normalized platform id is local/internal/non-messaging and must never be treated
 *  as an external messaging platform. */
export function isNonMessagingSourceId(source: null | string | undefined): boolean {
  const id = normalizeSessionSource(source)

  return !id || NON_MESSAGING_SOURCE_IDS.has(id) || id.startsWith('plugin:')
}

/** Register dynamically discovered messaging platform adapters (e.g., third-party platform plugins
 *  reported by gateway status or `/api/messaging/platforms`) so they inherit the generic icon
 *  fallback, tooltip label, eligibility, and hide-messaging filtering. */
export function registerMessagingPlatformSources(sources: Iterable<null | string | undefined>): boolean {
  let added = false

  for (const raw of sources) {
    const id = normalizeSessionSource(raw)

    if (!id || id.includes(':') || isNonMessagingSourceId(id) || MESSAGING_SOURCE_IDS.has(id)) {
      continue
    }

    if (!discoveredMessagingSources.has(id)) {
      discoveredMessagingSources.add(id)
      added = true
    }
  }

  if (added) {
    $discoveredMessagingSourcesVersion.set($discoveredMessagingSourcesVersion.get() + 1)
  }

  return added
}

export function resetDiscoveredMessagingSourcesForTests(): void {
  if (discoveredMessagingSources.size > 0) {
    discoveredMessagingSources.clear()
    $discoveredMessagingSourcesVersion.set($discoveredMessagingSourcesVersion.get() + 1)
  }
}

/** Static messaging sources plus any dynamically discovered plugin platform adapters. */
export function allMessagingSessionSourceIds(): string[] {
  return discoveredMessagingSources.size > 0
    ? [...MESSAGING_SESSION_SOURCE_IDS, ...discoveredMessagingSources]
    : [...MESSAGING_SESSION_SOURCE_IDS]
}

/** The rows that are nobody's chat, on any platform. */
export const AUTOMATION_SESSION_SOURCE_IDS = ['acp', 'cron', 'kanban', 'oneshot', 'subagent', 'tool']

/** Sources a chat listing leaves out — pass as `excludeSources` to a session
 *  page: cron runs, kanban dispatcher workers, finite one-shot runs
 *  (`hermes -z`, `chat -q`), subagent/tool rows, editor-driven ACP sessions
 *  (every editor wake mints an auto-titled row), and each messaging platform,
 *  which is fetched into its own sidebar section. They are always the newest
 *  rows, so an unfiltered page lets them starve real conversations out of the
 *  window. */
export function chatExcludedSessionSourceIds(): string[] {
  return [...AUTOMATION_SESSION_SOURCE_IDS, ...allMessagingSessionSourceIds()]
}

/** Sources Library and classic Artifacts leave out of their 30-session window:
 *  automation runs that otherwise starve real chats out. Intentionally keeps
 *  messaging platforms (neither page fetches messaging chats separately),
 *  `oneshot` / `acp` (resuming one in Desktop retains its original source),
 *  and omits `subagent` (`subagent_listing_scope` treats naming `subagent` as
 *  the sidebar recents request and re-admits delegate runs when
 *  `sessions.show_subagents` is on; omitting it keeps them hidden). */
export function libraryExcludedSessionSourceIds(): string[] {
  return ['cron', 'kanban', 'tool']
}

// Surfaces a person starts a chat on at their own machine (`HOME_SURFACES` in session_rules/surfaces.py).
const HOME_SOURCE_IDS = new Set(['cli', 'desktop', 'tui'])

/** The source a chat is filed and badged under. `/handoff` or `/resume` moves a chat started here to a
 *  messaging app: `source` then names that app, and replies, permissions and unread follow it, but the
 *  chat keeps its place in the sidebar (#173114). A row that does not say where it was started is filed
 *  by `source`. */
export function filedSource(row: {
  created_source?: null | string
  source?: null | string
}): null | string {
  const created = normalizeSessionSource(row.created_source)

  return created && HOME_SOURCE_IDS.has(created) && isMessagingSource(row.source)
    ? created
    : normalizeSessionSource(row.source)
}

/** True when a source id is an external messaging platform (gets its own
 *  sidebar section) rather than a local/CLI/desktop session. */
export function isMessagingSource(source: null | string | undefined): boolean {
  const id = normalizeSessionSource(source)

  return id != null && (MESSAGING_SOURCE_IDS.has(id) || discoveredMessagingSources.has(id))
}

/** Normalized messaging platform source id, or null for local/non-messaging chats. */
export function messagingSessionSource(source: null | string | undefined): string | null {
  const id = normalizeSessionSource(source)

  return id != null && (MESSAGING_SOURCE_IDS.has(id) || discoveredMessagingSources.has(id)) ? id : null
}

export function normalizeSessionSource(source: null | string | undefined): string | null {
  return normalize(source) || null
}

/**
 * Resolve the origin messaging platform for a handed-off session. Returns the
 * normalized platform id (e.g. 'telegram') when the session completed a handoff
 * from a real messaging platform, otherwise null. After a handoff the live
 * source is local, so this is what drives the row's origin-platform badge.
 * A chat started here and sent TO that platform did not originate there.
 */
export function handoffOriginSource(
  handoffState: null | string | undefined,
  handoffPlatform: null | string | undefined,
  createdSource?: null | string
): string | null {
  if (handoffState !== 'completed' || HOME_SOURCE_IDS.has(normalize(createdSource))) {
    return null
  }

  const id = normalizeSessionSource(handoffPlatform)

  if (!id || LOCAL_SOURCE_IDS.has(id)) {
    return null
  }

  return id
}

export function sessionSourceLabel(source: null | string | undefined): string | null {
  const id = normalizeSessionSource(source)

  if (!id) {
    return null
  }

  return SOURCE_LABELS[id] || id.replace(/[_-]+/g, ' ').replace(/\b\w/g, char => char.toUpperCase())
}

export function sessionSourceSearchTerms(source: null | string | undefined): string[] {
  const id = normalizeSessionSource(source)
  const label = sessionSourceLabel(id)

  if (!id) {
    return []
  }

  return [id, label ?? '', ...(SOURCE_ALIASES[id] ?? [])].filter(Boolean)
}
