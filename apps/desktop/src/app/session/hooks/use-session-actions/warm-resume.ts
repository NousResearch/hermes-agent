import type { ChatMessage } from '@/lib/chat-messages'
import { gatewayAgentReady } from '@/store/profile'
import type { SessionProfileRoute } from '@/store/session-request-router'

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

/** Whether a click can bind the warm target straight away: its transcript is proven (`warmPaintMessages`) and the
 *  gateway of the agent that owns it is already the one in front. */
export function bindsAtEntry<Warm extends { state: ClientSessionState }>(
  warmAtEntry: null | Warm,
  warmPaintMessages: ChatMessage[] | null,
  ownerRoute: SessionProfileRoute | undefined,
  listedStored: { connection_id?: null | string; profile?: null | string } | undefined,
  ambientConnectionId: string
): warmAtEntry is Warm {
  return (
    warmAtEntry !== null &&
    warmPaintMessages !== null &&
    gatewayAgentReady(
      ownerRoute?.connectionId || listedStored?.connection_id || ambientConnectionId,
      ownerRoute?.profile || listedStored?.profile || 'default'
    )
  )
}
