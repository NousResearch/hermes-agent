import { $freshSessionServed } from '@/store/draft-url-sync'
import {
  $activeGatewayProfile,
  $freshSessionRequest,
  $newChatProfile,
  normalizeProfileKey,
  resolveNewChatOwnerRoute
} from '@/store/profile'

// A profile switch re-pins the new-chat owner and bumps $freshSessionRequest
// synchronously, but the chat controller serves that fresh draft one React
// effect later (useFreshSessionRequest). A send in that gap still carries the
// OLD draft's words while every owner read already names the NEW profile, so
// the first message would mint a chat on an agent the user never wrote to.
// The same holds when the owner pins move during a new-chat send's awaits.

/** The latest fresh-draft request has not been served by the chat controller yet. */
export function freshDraftRequestUnserved(): boolean {
  return $freshSessionRequest.get() > $freshSessionServed.get()
}

function freshDraftOwnerKey(): string {
  const route = resolveNewChatOwnerRoute()
  const profile = $newChatProfile.get() || normalizeProfileKey($activeGatewayProfile.get())

  return JSON.stringify([route?.connectionId ?? null, route?.profile ?? null, route?.targetProfile ?? null, profile])
}

export interface FreshDraftSendOwner {
  readonly owner: string
  readonly request: number
  readonly unserved: boolean
}

/** Snapshot the draft a new-chat send starts on. */
export function captureFreshDraftSendOwner(): FreshDraftSendOwner {
  return {
    owner: freshDraftOwnerKey(),
    request: $freshSessionRequest.get(),
    unserved: freshDraftRequestUnserved()
  }
}

/** The send's draft is no longer the one the owner pins describe: stop before any backend call. */
export function freshDraftSendOwnerMoved(start: FreshDraftSendOwner): boolean {
  return (
    start.unserved ||
    freshDraftRequestUnserved() ||
    $freshSessionRequest.get() !== start.request ||
    freshDraftOwnerKey() !== start.owner
  )
}
