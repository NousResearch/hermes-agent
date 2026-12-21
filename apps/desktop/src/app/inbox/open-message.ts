import { $pluginRecords } from '@/contrib/plugins-store'
import { openBotChatSession } from '@/plugins/hermes-bots/canonical-chat'
import { ID as BOT_MODE_ID } from '@/plugins/hermes-bots/shared'
import { $activeConnectionId } from '@/store/connections'
import { requestGatewayForAgent } from '@/store/gateway'
import type { InboxItem } from '@/store/inbox'
import { requestMessageReveal } from '@/store/message-reveal'
import { $activeGatewayProfile, resolveActiveSourceOwnerRoute } from '@/store/profile'
import { isSessionNotFoundError } from '@/store/session-gone-latch'

import { findHermesChatRow, openHermesChat } from '../chat/hermes-chat'
import { openSession, type OpenSessionNavigate } from '../open-session'

/** The chat an Inbox message was saved in no longer exists (deleted): nothing was opened. */
export class InboxChatGoneError extends Error {
  constructor(sessionId: string) {
    super(`Inbox chat ${sessionId} no longer exists`)
    this.name = 'InboxChatGoneError'
  }
}

/** The Inbox's own window (`store/inbox`'s list limit). */
const RELIST_LIMIT = 200

function request<T>(profile: string, method: string, params: Record<string, unknown>): Promise<T> {
  return requestGatewayForAgent<T>($activeConnectionId.get() ?? null, profile, method, params)
}

/** Where the record is NOW. The list the row came from can predate a compression that moved its
 *  chat onto a continuation, so the backend's own lookup (`inbox.list`, which follows the saved
 *  session's lineage to its live tip and finds the row there) is asked again. A record no longer
 *  listed keeps what the row had. */
async function currentTarget(profile: string, item: InboxItem): Promise<Pick<InboxItem, 'message_id' | 'session_id'>> {
  if (!item.record_id) {
    return item
  }

  const listed = await request<{ items?: InboxItem[] }>(profile, 'inbox.list', {
    kinds: ['message'],
    limit: RELIST_LIMIT
  })

  return (listed?.items ?? []).find(row => row.kind === 'message' && row.record_id === item.record_id) ?? item
}

async function savedChatExists(profile: string, sessionId: string): Promise<boolean> {
  try {
    await request(profile, 'session.info', { session_id: sessionId })

    return true
  } catch (error) {
    if (isSessionNotFoundError(error)) {
      return false
    }

    throw error
  }
}

function botModeLoaded(): boolean {
  return $pluginRecords.get()[BOT_MODE_ID]?.status === 'loaded'
}

/** Open exactly the saved chat `sessionId` (its live tip) in `profile`, never another one. */
async function openSavedChat(profile: string, sessionId: string, navigate: OpenSessionNavigate): Promise<string> {
  if (!(await savedChatExists(profile, sessionId))) {
    throw new InboxChatGoneError(sessionId)
  }

  // Still the profile's ongoing Bot Chat: Bot Mode's own open (its workspace and tab rules) at this
  // exact session. It never re-resolves the registry, so a chat that took the title since this
  // lookup is never opened instead, and nothing is minted; a failed open rejects.
  if (botModeLoaded()) {
    const row = await findHermesChatRow(profile)

    if (row?.id && String(row.resolved_id || row.id) === sessionId) {
      return openBotChatSession(profile, sessionId, row)
    }
  }

  // A renamed chat is an ordinary chat of its profile now.
  const ownerRoute = resolveActiveSourceOwnerRoute(profile) ?? undefined
  openSession(sessionId, navigate, 'in-place', { ownerRoute, workspaceMode: 'sessions' })

  return sessionId
}

/**
 * An Inbox message row's door: open the chat the message was saved in (the
 * record's session at its live tip, in the row's profile), then ask that
 * chat's thread to reveal the message (scroll, brief highlight, composer focus;
 * "gone" when the backend found no row for it). Only a row saved without a
 * session falls back to the profile's ongoing chat by its name. Resolves to the
 * opened chat id, or null when nothing opened. Rejects with
 * {@link InboxChatGoneError} when the saved chat was deleted (no replacement is
 * ever opened or created), or with the failure when the open failed.
 */
export async function openInboxMessage(item: InboxItem, navigate: OpenSessionNavigate): Promise<null | string> {
  const profile = item.profile || $activeGatewayProfile.get()

  if (!(item.session_id ?? '').trim()) {
    const opened = await openHermesChat(profile, navigate)

    if (opened) {
      requestMessageReveal(opened, item.message_id ?? null)
    }

    return opened
  }

  const target = await currentTarget(profile, item)
  const saved = (target.session_id ?? '').trim() || item.session_id.trim()
  const opened = await openSavedChat(profile, saved, navigate)
  requestMessageReveal(opened, target.message_id ?? null)

  return opened
}
