import { $pluginRecords } from '@/contrib/plugins-store'
import { openBotCanonicalChat } from '@/plugins/hermes-bots/canonical-chat'
import { ID as BOT_MODE_ID } from '@/plugins/hermes-bots/shared'
import { $activeConnectionId } from '@/store/connections'
import { requestGatewayForAgent } from '@/store/gateway'
import type { InboxItem } from '@/store/inbox'
import { requestMessageReveal } from '@/store/message-reveal'
import { $activeGatewayProfile, resolveActiveSourceOwnerRoute } from '@/store/profile'

import { findHermesChat, openHermesChat } from '../chat/hermes-chat'
import { openSession, type OpenSessionNavigate } from '../open-session'

/** The chat an Inbox message was saved in no longer exists (deleted): nothing was opened. */
export class InboxChatGoneError extends Error {
  constructor(sessionId: string) {
    super(`Inbox chat ${sessionId} no longer exists`)
    this.name = 'InboxChatGoneError'
  }
}

/** A definitive "no such session" refusal; any other failure (a transport blip) stays an open failure. */
function isMissingSession(error: unknown): boolean {
  const obj = error && typeof error === 'object' ? (error as { data?: unknown; message?: unknown }) : null
  const data = obj?.data

  if (data && typeof data === 'object' && (data as { reason?: unknown }).reason === 'not_found') {
    return true
  }

  const message = (typeof obj?.message === 'string' ? obj.message : String(error ?? '')).trim()

  return /^(?:4001\s*[:,-]?\s*)?(?:not_found|session not found)[.!]?$/i.test(message)
}

async function savedChatExists(profile: string, sessionId: string): Promise<boolean> {
  try {
    await requestGatewayForAgent($activeConnectionId.get() ?? null, profile, 'session.info', { session_id: sessionId })

    return true
  } catch (error) {
    if (isMissingSession(error)) {
      return false
    }

    throw error
  }
}

function botModeLoaded(): boolean {
  return $pluginRecords.get()[BOT_MODE_ID]?.status === 'loaded'
}

/** Open the saved chat `sessionId` (the backend resolved it to its live tip) in `profile`. */
async function openSavedChat(
  profile: string,
  sessionId: string,
  navigate: OpenSessionNavigate
): Promise<null | string> {
  // Still the profile's ongoing Bot Chat: Bot Mode's own door (its tab rules and workspace). That door
  // re-resolves the registry by name, so the caller reveals only if it opened this very chat.
  if (botModeLoaded() && (await findHermesChat(profile)) === sessionId) {
    return (await openBotCanonicalChat(profile))?.openedId ?? null
  }

  // A renamed chat is an ordinary chat of its profile now. A deleted one is never replaced.
  if (!(await savedChatExists(profile, sessionId))) {
    throw new InboxChatGoneError(sessionId)
  }

  const ownerRoute = resolveActiveSourceOwnerRoute(profile) ?? undefined
  openSession(sessionId, navigate, 'in-place', { ownerRoute, workspaceMode: 'sessions' })

  return sessionId
}

/**
 * An Inbox message row's door: open the chat the message was saved in (the
 * row's session, already at its live tip, in the row's profile), then ask that
 * chat's thread to reveal the message (scroll, brief highlight, composer focus;
 * "gone" when the backend found no row for it). Only a row saved without a
 * session falls back to the profile's ongoing chat by its name. Resolves to the
 * opened chat id, or null when nothing opened; rejects with
 * {@link InboxChatGoneError} when the saved chat was deleted (no replacement is
 * ever opened or created for it).
 */
export async function openInboxMessage(item: InboxItem, navigate: OpenSessionNavigate): Promise<null | string> {
  const profile = item.profile || $activeGatewayProfile.get()
  const saved = (item.session_id ?? '').trim()

  if (!saved) {
    const opened = await openHermesChat(profile, navigate)

    if (opened) {
      requestMessageReveal(opened, item.message_id ?? null)
    }

    return opened
  }

  const opened = await openSavedChat(profile, saved, navigate)

  if (opened === saved) {
    requestMessageReveal(opened, item.message_id ?? null)
  }

  return opened
}
