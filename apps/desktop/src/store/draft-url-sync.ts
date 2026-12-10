import { atom } from 'nanostores'

import type { SessionOwnerRoute } from './session-request-router'

export interface CommittedDraftOwner {
  intent: number
  request: number
  route: SessionOwnerRoute
  sequence: number
}

let committedDraftSequence = 0

export const $committedDraftOwner = atom<CommittedDraftOwner | null>(null)
// Last fresh-session request served by the chat controller; shared by
// freshSessionServed() and useBrowserDraftUrlSync so both observe one counter.
export const $freshSessionServed = atom(0)

export function noteCommittedDraftOwner(route: SessionOwnerRoute, intent: number, request = 0): void {
  committedDraftSequence += 1
  $committedDraftOwner.set({
    intent,
    request,
    route: {
      connectionId: route.connectionId.trim(),
      profile: route.profile.trim() || 'default',
      ...(route.targetProfile ? { targetProfile: route.targetProfile.trim() || 'default' } : {})
    },
    sequence: committedDraftSequence
  })
}

export function _resetDraftUrlSyncForTests(): void {
  committedDraftSequence = 0
  $committedDraftOwner.set(null)
  $freshSessionServed.set(0)
}
