import { freshDraftScope } from '@/store/composer'
import { $freshSessionServed } from '@/store/draft-url-sync'
import { freshDraftEndpointGeneration } from '@/store/fresh-draft-owners'
import {
  $activeGatewayProfile,
  $freshSessionRequest,
  $newChatProfile,
  newChatOwnerKey,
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
  /** The concrete draft key the words were typed under. */
  readonly draftKey: string
  /** The draft owner (`<connection>::<profile>`) and how often a dial has moved its endpoint. */
  readonly draftOwner: null | string
  readonly endpointGeneration: number
  readonly owner: string
  readonly request: number
  readonly unserved: boolean
}

/** Snapshot the draft a new-chat send starts on. */
export function captureFreshDraftSendOwner(): FreshDraftSendOwner {
  const draftOwner = newChatOwnerKey()

  return {
    draftKey: freshDraftScope(),
    draftOwner,
    endpointGeneration: freshDraftEndpointGeneration(draftOwner),
    owner: freshDraftOwnerKey(),
    request: $freshSessionRequest.get(),
    unserved: freshDraftRequestUnserved()
  }
}

/** A dial moved the send's owner to another endpoint since Enter: the words were typed for the
 *  old one. Holds through dispatch, after the create's own key handoff. */
export function freshDraftSendEndpointMoved(start: FreshDraftSendOwner): boolean {
  return freshDraftEndpointGeneration(start.draftOwner) !== start.endpointGeneration
}

// Sends a dial's endpoint move stopped. The composer gives their words back with the same identity,
// so Enter on them again would otherwise pass a guard captured after the move and carry the old
// endpoint's words to the new one.
const endpointMovedSubmissions = new Set<string>()

/** Stop `start`'s send for good when a dial moved its owner's endpoint; true when it did. */
export function refuseSendAfterEndpointMove(start: FreshDraftSendOwner, submissionId?: string): boolean {
  if (submissionId && endpointMovedSubmissions.has(submissionId)) {
    return true
  }

  if (!freshDraftSendEndpointMoved(start)) {
    return false
  }

  if (submissionId) {
    endpointMovedSubmissions.add(submissionId)
  }

  return true
}

/** The send's draft is no longer the one the owner pins describe: stop before any backend call. */
export function freshDraftSendOwnerMoved(start: FreshDraftSendOwner): boolean {
  return (
    start.unserved ||
    freshDraftRequestUnserved() ||
    $freshSessionRequest.get() !== start.request ||
    freshDraftOwnerKey() !== start.owner ||
    freshDraftScope() !== start.draftKey ||
    freshDraftSendEndpointMoved(start)
  )
}

/** Stop a new-chat send before (or right after) its create: a dial moved the owner's endpoint
 *  (final for this submission), or the owner pins moved off the draft it was typed on. */
export function freshDraftSendRefused(start: FreshDraftSendOwner, submissionId?: string): boolean {
  return refuseSendAfterEndpointMove(start, submissionId) || freshDraftSendOwnerMoved(start)
}

/** Why a new-chat send whose create returned nothing stopped quietly, or null for a real failure. */
export function freshDraftRefusal(start: FreshDraftSendOwner, submissionId?: string): 'fresh-draft-owner' | null {
  return freshDraftSendRefused(start, submissionId) ? 'fresh-draft-owner' : null
}

/** A send that created its new chat stops at dispatch when a dial moved the owner's endpoint since
 *  Enter: its words stay off the new one. A send into an existing chat is never refused here. */
export function refuseCreatedDraftDispatch(
  start: FreshDraftSendOwner,
  createdForDraft: boolean,
  submissionId?: string
): boolean {
  return createdForDraft && refuseSendAfterEndpointMove(start, submissionId)
}
