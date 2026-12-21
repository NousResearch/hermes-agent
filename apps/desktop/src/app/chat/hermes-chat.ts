/**
 * Main Hermes's one ongoing chat: the canonical Bot Chat registry row of a
 * profile, (profile, session titled exactly "Bot Chat"), resolved by NAME every
 * time (`session.list {title, include_hidden}`; compression resolves to the
 * live tip). Never a stored session id, never recency.
 *
 * An Inbox message row opens it through Bot Mode's own door when the plugin is
 * loaded (`openBotCanonicalChat`: the agent row's path, tab rules and intro), so
 * the row and the sidebar's agent row reach the very same history. Before the
 * plugin has loaded it opens the same registry row as an ordinary chat. A
 * missing row is minted adopt-before-mint: looked up again, created hidden,
 * titled, and on a title conflict the row that holds the title is opened.
 */
import { $pluginRecords } from '@/contrib/plugins-store'
import { CANONICAL_CHAT_TITLE, openBotCanonicalChat } from '@/plugins/hermes-bots/canonical-chat'
import { ID as BOT_MODE_ID } from '@/plugins/hermes-bots/shared'
import { $activeConnectionId } from '@/store/connections'
import { requestGatewayForAgent } from '@/store/gateway'
import { resolveActiveSourceOwnerRoute } from '@/store/profile'

import { openSession, type OpenSessionNavigate } from '../open-session'

/** The profile whose chat is main Hermes's. */
export const MAIN_HERMES_PROFILE = 'default'

export interface RegistryRow {
  id?: null | string
  live_message_count?: null | number
  message_count?: null | number
  resolved_id?: null | string
  title?: null | string
}

function botModeLoaded(): boolean {
  return $pluginRecords.get()[BOT_MODE_ID]?.status === 'loaded'
}

function request<T>(profile: string, method: string, params: Record<string, unknown>): Promise<T> {
  return requestGatewayForAgent<T>($activeConnectionId.get() ?? null, profile, method, params)
}

/** The profile's Bot Chat registry row (one exact-title lookup), or null when it has none. */
export async function findHermesChatRow(profile: string): Promise<null | RegistryRow> {
  const res = await request<{ sessions?: RegistryRow[] }>(profile, 'session.list', {
    include_hidden: true,
    limit: 20,
    title: CANONICAL_CHAT_TITLE
  })

  const row = (res?.sessions ?? []).find(candidate => (candidate.title ?? '').trim() === CANONICAL_CHAT_TITLE)

  return row?.id ? row : null
}

/** The registry row's live tip, or null when the profile has no Bot Chat. */
export async function findHermesChat(profile: string): Promise<null | string> {
  const row = await findHermesChatRow(profile)

  return row?.id ? String(row.resolved_id || row.id) : null
}

async function mintHermesChat(profile: string): Promise<null | string> {
  const existing = await findHermesChat(profile)

  if (existing) {
    return existing
  }

  const created = await request<{ session_id?: string; stored_session_id?: string }>(profile, 'session.create', {
    follow_profile_config: true,
    hidden: true,
    title: CANONICAL_CHAT_TITLE
  })

  if (created?.session_id) {
    try {
      await request(profile, 'session.title', { session_id: created.session_id, title: CANONICAL_CHAT_TITLE })
    } catch (error) {
      if (!/already in use/i.test(String((error as { message?: unknown })?.message ?? ''))) {
        throw error
      }
    }
  }

  return (await findHermesChat(profile)) ?? created?.stored_session_id ?? null
}

/** Open `profile`'s ongoing chat; the opened session id (its live tip), or null. */
export async function openHermesChat(profile: string, navigate: OpenSessionNavigate): Promise<null | string> {
  if (botModeLoaded()) {
    return (await openBotCanonicalChat(profile))?.openedId ?? null
  }

  const id = await mintHermesChat(profile)

  if (id) {
    const ownerRoute = resolveActiveSourceOwnerRoute(profile) ?? undefined
    openSession(id, navigate, 'in-place', { ownerRoute, workspaceMode: 'sessions' })
  }

  return id
}
