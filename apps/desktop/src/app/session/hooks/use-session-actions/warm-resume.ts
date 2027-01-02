import type { ChatMessage } from '@/lib/chat-messages'
import { gatewayAgentReady } from '@/store/profile'
import { setActiveSessionId, setBusy } from '@/store/session'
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

interface WarmTarget {
  runtimeId: string
  state: ClientSessionState
}

/** The warm target a click can bind straight away, else null: its transcript is proven (`warmPaintMessages`) and the
 *  gateway of the agent that owns it is already the one in front. */
export function bindableAtEntry(
  warmAtEntry: null | WarmTarget,
  warmPaintMessages: ChatMessage[] | null,
  ownerRoute: SessionProfileRoute | undefined,
  listedStored: { connection_id?: null | string; profile?: null | string } | undefined,
  ambientConnectionId: string
): null | WarmTarget {
  const ready =
    warmPaintMessages !== null &&
    gatewayAgentReady(
      ownerRoute?.connectionId || listedStored?.connection_id || ambientConnectionId,
      ownerRoute?.profile || listedStored?.profile || 'default'
    )

  return ready ? warmAtEntry : null
}

/** Leave the chat in front for the one the user opened. A bindable target has nothing to wait for: showing "no active
 *  chat" until the gateway answers redrew the whole window twice on every switch (HADESK-866).
 *
 *  Its messages and busy state go out before its id does. `syncSessionStateToView` leaves a running chat to the next
 *  frame, and until then the window-close save, a second resume or the sidebar would read the old chat's messages as
 *  the new chat's. Without a target the busy state clears: loading history is not a running turn. */
export function showTargetAtEntry(
  target: null | WarmTarget,
  paintEntryMessages: () => void,
  {
    activeSessionIdRef,
    busyRef,
    syncSessionStateToView
  }: {
    activeSessionIdRef: { current: null | string }
    busyRef: { current: boolean }
    syncSessionStateToView: (runtimeId: string, state: ClientSessionState) => void
  }
): void {
  paintEntryMessages()
  busyRef.current = target?.state.busy ?? false
  setBusy(busyRef.current)
  setActiveSessionId(target?.runtimeId ?? null)
  activeSessionIdRef.current = target?.runtimeId ?? null

  if (target) {
    syncSessionStateToView(target.runtimeId, target.state)
  }
}
