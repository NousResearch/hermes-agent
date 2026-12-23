import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useMemo } from 'react'

import { activeGatewayScopeSuffix } from '@/lib/connection-scoped'
import { readJson, storedString, writeJson } from '@/lib/storage'

import type { FocusedChat } from './last-focused-chat'

// The chat the window opens on cold start, when the user pinned one from a
// session's context menu. It outranks the remembered last chat (#167578) and
// the per-profile remembered route — and it belongs to the gateway, not to the
// profile the window happens to boot on: the stored owner travels with the id
// so a chat owned by another agent resumes through that agent's backend, the
// same contract as the last-focused chat.
//
// Scoped by gateway (no profile), so a window that boots on another agent
// still finds the default chat stored while a different agent was on screen.
const DEFAULT_CHAT_KEY = 'hermes.desktop.defaultChat'

/** Bumped on every write so menus showing "Set as default chat" re-read the value. */
export const $defaultChatVersion = atom(0)

export type DefaultChat = FocusedChat

const storageKey = () => `${DEFAULT_CHAT_KEY}${activeGatewayScopeSuffix()}`

function parseDefaultChat(value: unknown): DefaultChat | null {
  if (!value || typeof value !== 'object') {
    return null
  }

  const { id, owner } = value as { id?: unknown; owner?: { connectionId?: unknown; profile?: unknown } }

  if (typeof id !== 'string' || !id || typeof owner?.connectionId !== 'string' || typeof owner.profile !== 'string') {
    return null
  }

  return { id, owner: { connectionId: owner.connectionId, profile: owner.profile } }
}

/** The stored default chat; a value this build cannot read names no provable owner, so it is dropped. */
export function getDefaultChat(): DefaultChat | null {
  const chat = parseDefaultChat(readJson<unknown>(storageKey()))

  if (!chat && storedString(storageKey()) !== null) {
    writeJson(storageKey(), null)
  }

  return chat
}

/** Pin a chat as the one to open on launch, or clear the choice with `null`. */
export function setDefaultChat(chat: null | DefaultChat): void {
  writeJson(
    storageKey(),
    chat ? { id: chat.id, owner: { connectionId: chat.owner.connectionId, profile: chat.owner.profile } } : null
  )
  $defaultChatVersion.set($defaultChatVersion.get() + 1)
}

/** Reactive read for menus: re-renders when this window sets or clears the default. */
export function useDefaultChat(): DefaultChat | null {
  const version = useStore($defaultChatVersion)

  // `version` is the dependency: the storage read itself has no reactive input,
  // so React Compiler would otherwise keep serving the first render's value.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  return useMemo(() => getDefaultChat(), [version])
}

/** Whether `chat` (from {@link getDefaultChat}) names the same chat + owner as `id` / `owner`. */
export function isSameDefaultChat(
  chat: DefaultChat | null,
  id: string,
  owner: { connectionId: string; profile: string }
): boolean {
  return Boolean(
    chat && chat.id === id && chat.owner.connectionId === owner.connectionId && chat.owner.profile === owner.profile
  )
}
