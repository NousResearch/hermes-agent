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
export const $freshSessionServedCount = atom(0)

export function noteFreshSessionServed(request: number): void {
  $freshSessionServedCount.set(Math.max($freshSessionServedCount.get(), request))
}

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
  $freshSessionServedCount.set(0)
}
