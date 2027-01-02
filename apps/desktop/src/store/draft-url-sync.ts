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
// Intent of an in-flight or unflushed user draft pick that preserved the prior
// remote draft hash for failure recovery. Route resume must not re-adopt that
// preserved hash on gateway reconnect while this intent is still current.
export const $pendingDraftPickIntent = atom<number | null>(null)
// Last fresh-session request served by the chat controller; shared by
// freshSessionServed() and useBrowserDraftUrlSync so both observe one counter.
export const $freshSessionServed = atom(0)
// Bumped when a pending draft pick fails and restores a preserved remote draft
// owner so useRouteResume reconciles foreground if the gateway already reopened
// onto another owner while the failed pick was in flight.
export const $preservedDraftReconcile = atom(0)

export function requestPreservedDraftReconcile(): void {
  $preservedDraftReconcile.set($preservedDraftReconcile.get() + 1)
}

export function beginPendingDraftPick(intent: number): void {
  $pendingDraftPickIntent.set(intent)
}

export function clearPendingDraftPick(intent?: number): void {
  if (intent === undefined || $pendingDraftPickIntent.get() === intent) {
    $pendingDraftPickIntent.set(null)
  }
}

export function hasPendingDraftPick(currentIntent: number): boolean {
  const pending = $pendingDraftPickIntent.get()

  return pending !== null && pending === currentIntent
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
  $pendingDraftPickIntent.set(null)
  $freshSessionServed.set(0)
  $preservedDraftReconcile.set(0)
}
