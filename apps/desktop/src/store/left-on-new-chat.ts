import { readJson, writeJson } from '@/lib/storage'

import { takeSessionDraft } from './composer'
import { $connectionsRegistry } from './connection-registry-state'
import { $newChatProfile, ambientNewChatProfile, normalizeProfileKey, resolveNewChatOwnerRoute } from './profile'
import { $connection } from './session'
import { isMainWindow } from './windows'

// Written while the gateway is away too, so it cannot live under the per-connection navigation keys:
// their scope is only known once a connection answers.
const LEFT_ON_NEW_CHAT_KEY = 'hermes.desktop.leftOnNewChat'

export interface NewChatOwner {
  /** Null: the profile's own door, no saved connection. Nobody named yet is a null owner. */
  connectionId: null | string
  profile: string
  targetProfile?: string
}

interface LeftOnNewChat {
  owner?: Partial<NewChatOwner> | null
  shown?: boolean
}

/** The agent the new chat on screen is for. */
function shownNewChatOwner(): NewChatOwner | null {
  const route = resolveNewChatOwnerRoute()

  if (route) {
    return { connectionId: route.connectionId, profile: route.profile, targetProfile: route.targetProfile }
  }

  const profile = $newChatProfile.get() ?? ($connection.get() ? ambientNewChatProfile() : null)

  return profile ? { connectionId: null, profile: normalizeProfileKey(profile) } : null
}

/** Remember whether the main window shows its new chat, for the next launch. Its agent stays known behind another chat. */
export const rememberNewChatShown = (shown: boolean): void =>
  writeJson(LEFT_ON_NEW_CHAT_KEY, { owner: shown ? shownNewChatOwner() : keptNewChatOwner(), shown })

/** The main window was left on its new chat, or the user is working in it now. */
export const newChatWasShown = (): boolean =>
  isMainWindow() && readJson<LeftOnNewChat>(LEFT_ON_NEW_CHAT_KEY)?.shown === true

/** That new chat holds an unsent message: it is where the window opens again. */
export const launchKeepsNewChat = (): boolean => newChatWasShown() && Boolean(takeSessionDraft(null).text.trim())

/** The agent that new chat was for; null when no gateway had named one yet, or its connection was removed since. */
export function keptNewChatOwner(): NewChatOwner | null {
  const owner = readJson<LeftOnNewChat>(LEFT_ON_NEW_CHAT_KEY)?.owner

  if (!owner?.profile) {
    return null
  }

  const { connectionId = null, profile, targetProfile } = owner
  const saved = $connectionsRegistry.get()?.connections

  if (connectionId && saved && !saved.some(connection => connection.id === connectionId)) {
    return null
  }

  return { connectionId, profile, ...(targetProfile ? { targetProfile } : {}) }
}
