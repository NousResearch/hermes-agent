import { atom } from 'nanostores'

import type { ClientSessionState } from '@/app/types'

// Sessions with a folder or site approval card parked, by runtime id. The prompt store keeps the
// set current. Such a card outlives its turn, and the turn's `needsInput` flag ends with the turn.
export const $sessionsWaitingOnCard = atom<ReadonlySet<string>>(new Set())

export function setSessionsWaitingOnCard(runtimeIds: readonly string[]): void {
  const current = $sessionsWaitingOnCard.get()

  if (runtimeIds.length !== current.size || runtimeIds.some(id => !current.has(id))) {
    $sessionsWaitingOnCard.set(new Set(runtimeIds))
  }
}

/** Attention can come from the turn, a listed child approval, or a card parked on this client. */
export const sessionNeedsInput = (state: ClientSessionState | undefined, runtimeId: string): boolean =>
  Boolean(state?.needsInput || state?.pendingDispatchApproval) || $sessionsWaitingOnCard.get().has(runtimeId)

/** Something new asks the user, named by the session's runtime id or by the pane that shows its card.
 *  `sessionNeedsInput` cannot tell a second request from the first one still open. */
export type UserRequest = { paneId: string } | { sessionId: string }

export const $userRequest = atom<null | UserRequest>(null)
