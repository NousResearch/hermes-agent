import { activeConnectionScopeSuffix } from '@/lib/connection-scoped'
import { readJson, storedString, writeJson } from '@/lib/storage'
import type { SessionInfo } from '@/types/hermes'

import { type AgentRename, renameOwnerRoute } from './profile-owner-rename'
import {
  $connection,
  migrateRememberedNavigationForProfile,
  sessionMatchesStoredId,
  sessionOwnerRouteFromRow
} from './session'
import type { SessionOwnerRoute } from './session-request-router'

// The one chat on screen at the last remembered navigation, whichever agent owns
// it, with the owner route it was opened through. The per-profile keys in
// session.ts cannot carry it: a window boots on its startup agent, so a chat
// another agent owns was never restored (#167578).
//
// The owner travels with the id, and a restore needs a listed row that still
// names that exact owner, so the chat resumes through its own backend and never
// under whichever profile is active (the #67709 hazard 530d8148aa guarded with
// an active-profile-only rule). Untagged rows have no owner route to resume
// through, so they are never written here; their profile's own key covers them.
// Scoped by the window's connection like the per-profile keys (#77318).
const LAST_FOCUSED_CHAT_KEY = 'hermes.desktop.lastFocusedChat'

export interface FocusedChat {
  id: string
  owner: SessionOwnerRoute
}

type OwnedRow = Pick<SessionInfo, '_lineage_root_id' | 'connection_id' | 'id' | 'profile'>

const storageKey = () => `${LAST_FOCUSED_CHAT_KEY}${activeConnectionScopeSuffix()}`

function parseFocusedChat(value: unknown): FocusedChat | null {
  if (!value || typeof value !== 'object') {
    return null
  }

  const { id, owner } = value as { id?: unknown; owner?: { connectionId?: unknown; profile?: unknown } }

  if (typeof id !== 'string' || !id || typeof owner?.connectionId !== 'string' || typeof owner.profile !== 'string') {
    return null
  }

  return { id, owner: { connectionId: owner.connectionId, profile: owner.profile } }
}

/** The remembered chat; a value this build cannot read names no provable owner, so it is dropped. */
export function getLastFocusedChat(): FocusedChat | null {
  const chat = parseFocusedChat(readJson<unknown>(storageKey()))

  if (!chat && storedString(storageKey()) !== null) {
    writeJson(storageKey(), null)
  }

  return chat
}

/** Remember `row` as the chat on screen, or forget the last one when there is none to resume. */
export function setLastFocusedChat(id: null | string, row: OwnedRow | undefined): void {
  const owner = sessionOwnerRouteFromRow(row)

  writeJson(
    storageKey(),
    id && owner ? { id, owner: { connectionId: owner.connectionId, profile: owner.profile } } : null
  )
}

/** The remembered chat of an agent renamed on its machine resumes under the new name. While the window is on
 *  another machine's agent, what it remembers is saved under that agent's name, so it moves along. */
export function renameLastFocusedChat(rename: AgentRename): void {
  const chat = getLastFocusedChat()
  const owner = chat && renameOwnerRoute(chat.owner, rename)
  const scope = activeConnectionScopeSuffix()
  const tail = `.${encodeURIComponent(rename.from)}`
  const onIt = rename.connectionId && $connection.get()?.connectionId === rename.connectionId && scope.endsWith(tail)
  const newScope = onIt ? `${scope.slice(0, -tail.length)}.${encodeURIComponent(rename.to)}` : scope

  if (chat && (onIt || owner !== chat.owner)) {
    writeJson(storageKey(), null)
    writeJson(`${LAST_FOCUSED_CHAT_KEY}${newScope}`, { id: chat.id, owner })
  }

  if (onIt) {
    migrateRememberedNavigationForProfile(rename.from, rename.to, scope, newScope)
  }
}

/** The listed row a remembered chat may resume through: same stored id, same owner. */
export function focusedChatRow<T extends OwnedRow>(sessions: readonly T[], chat: FocusedChat): T | undefined {
  return sessions.find(row => {
    const owner = sessionOwnerRouteFromRow(row)

    return (
      owner?.connectionId === chat.owner.connectionId &&
      owner.profile === chat.owner.profile &&
      sessionMatchesStoredId(row, chat.id)
    )
  })
}

/** Whether the remembered chat's owner has listed any chat yet, i.e. its session list has answered. */
export function ownerHasListed(sessions: readonly OwnedRow[], chat: FocusedChat): boolean {
  return sessions.some(row => {
    const owner = sessionOwnerRouteFromRow(row)

    return owner?.connectionId === chat.owner.connectionId && owner.profile === chat.owner.profile
  })
}
