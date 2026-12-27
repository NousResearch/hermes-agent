import { atom } from 'nanostores'

import type { ChatMessage } from '@/lib/chat-messages'

import { $sessionTiles } from './session-states'

/**
 * What a tab shows before its chat has a live runtime: the cached tail of its last visit, then the newest page the
 * moment it is read. `session.resume` answers later (it can take seconds on a busy or remote gateway), and the slice
 * it publishes replaces this. Display only: never a runtime's messages, never a merge baseline.
 */
export const $provisionalTileMessages = atom<Record<string, ChatMessage[]>>({})

export function showProvisionalTileMessages(storedSessionId: string, messages: ChatMessage[] | null): void {
  const tile = $sessionTiles.get().find(candidate => candidate.storedSessionId === storedSessionId)

  if (messages?.length && tile && !tile.runtimeId) {
    $provisionalTileMessages.set({ ...$provisionalTileMessages.get(), [storedSessionId]: messages })
  }
}

export function clearProvisionalTileMessages(storedSessionId: string): void {
  const { [storedSessionId]: shown, ...rest } = $provisionalTileMessages.get()

  if (shown) {
    $provisionalTileMessages.set(rest)
  }
}
