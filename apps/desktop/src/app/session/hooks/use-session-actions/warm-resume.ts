import type { ChatMessage } from '@/lib/chat-messages'

import type { ClientSessionState } from '../../../types'

import {
  createPersistedDisplayTranscriptProvenance,
  hasPersistedDisplayTranscriptProvenance
} from './transcript-provenance'

/** Return an unbound warm target's cached transcript when it already carries
 *  persisted-display authority for the listed row, or null otherwise. */
export function resolveWarmPaintMessages(
  warmAtEntry: { state: ClientSessionState } | null,
  foregroundIsTarget: boolean,
  listedStored: { _lineage_root_id?: null | string } | undefined,
  entryRestScope: Parameters<typeof createPersistedDisplayTranscriptProvenance>[0]['scope'],
  storedSessionId: string
): ChatMessage[] | null {
  if (!warmAtEntry || foregroundIsTarget || !listedStored) {
    return null
  }

  const provenance = createPersistedDisplayTranscriptProvenance({
    lineageRootId: listedStored._lineage_root_id ?? null,
    scope: entryRestScope,
    storedSessionId
  })

  return hasPersistedDisplayTranscriptProvenance(warmAtEntry.state, provenance) ? warmAtEntry.state.messages : null
}

/** Populate the draft fallback before clearing `$activeSessionId` so subscribers
 *  transition directly to a proven warm transcript without an intermediate `[]`. */
export function applyWarmEntryMessages(
  warmPaintMessages: ChatMessage[] | null,
  keepsPaintedTranscript: boolean,
  setMessages: (messages: ChatMessage[]) => void
): void {
  if (warmPaintMessages !== null) {
    setMessages(warmPaintMessages)
  } else if (!keepsPaintedTranscript) {
    setMessages([])
  }
}

export interface WarmTailPersistFlags {
  activatedMessages: ChatMessage[]
  clearedClarifyProjection: { messages: ChatMessage[] } | null
  hasValidProvenance: boolean
  pendingClarifyProjection: unknown
  pendingConnectionProjection: unknown
  transcriptChanged: boolean
}

/** Skip synchronous `localStorage` serialization when a proven warm transcript
 *  did not change on activation and no live clarify/connection projection ran. */
export function shouldPersistWarmTranscriptTail(flags: WarmTailPersistFlags): boolean {
  const clearedClarifyChanged = Boolean(
    flags.clearedClarifyProjection && flags.clearedClarifyProjection.messages !== flags.activatedMessages
  )

  return Boolean(
    flags.transcriptChanged ||
    !flags.hasValidProvenance ||
    flags.pendingClarifyProjection ||
    clearedClarifyChanged ||
    flags.pendingConnectionProjection
  )
}
