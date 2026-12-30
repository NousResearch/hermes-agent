import { type GatewayEvent, registryBackendScopeKey } from '@hermes/shared'
import { atom } from 'nanostores'

import type { ClientSessionState } from '@/app/types'

import { normalizeProfileKey } from './profile'
import { secondaryProfileOwnerForEvent } from './session-event-provenance'
import type { SessionOwnerScope } from './session-request-router'

const sessionScopeByRuntimeId = new Map<string, string>()
const sessionOwnerByRuntimeId = new Map<string, SessionOwnerScope>()

// A poll can precede the first event. Keep its provenance on that exact
// projection, not on the reusable runtime id or in the RPC owner ledger.
const snapshotScopes = new WeakMap<ClientSessionState, string>()

export function noteLiveSnapshot(state: ClientSessionState, scope: string): void {
  snapshotScopes.set(state, scope)
}

/** The backend whose live-status list reported exactly this state, if one did. */
export function liveSnapshotScope(state: ClientSessionState | undefined): string | undefined {
  return state && snapshotScopes.get(state)
}

/** Monotonic revision bumped whenever runtime-event owner bindings change. */
export const $runtimeSessionOwnersVersion = atom(0)

function bumpVersion(): void {
  $runtimeSessionOwnersVersion.set($runtimeSessionOwnersVersion.get() + 1)
}

export function recordRuntimeSessionEventScope(event: {
  connectionId?: string
  profile?: string
  session_id?: string
}): boolean {
  if (!event.session_id) {
    return false
  }

  if (event.connectionId) {
    const nextScope = registryBackendScopeKey(event.connectionId, event.profile)
    const nextProfile = String(event.profile ?? '').trim() || 'default'
    const prevScope = sessionScopeByRuntimeId.get(event.session_id)
    const prevOwner = sessionOwnerByRuntimeId.get(event.session_id)

    if (
      prevScope === nextScope &&
      typeof prevOwner === 'object' &&
      prevOwner !== null &&
      prevOwner.connectionId === event.connectionId &&
      prevOwner.profile === nextProfile &&
      prevOwner.targetProfile === undefined
    ) {
      return false
    }

    sessionScopeByRuntimeId.set(event.session_id, nextScope)
    sessionOwnerByRuntimeId.set(event.session_id, {
      connectionId: event.connectionId,
      profile: nextProfile
    })
    bumpVersion()

    return true
  }

  // Only gateway.ts's secondary closure can add this non-serializable marker.
  // A profile field from a primary or arbitrary inbound event is descriptive,
  // not an owner route, and must keep failing closed in multi-profile installs.
  const profile = secondaryProfileOwnerForEvent(event as GatewayEvent)

  if (profile) {
    const profileKey = normalizeProfileKey(profile)

    if (
      sessionScopeByRuntimeId.get(event.session_id) === profileKey &&
      sessionOwnerByRuntimeId.get(event.session_id) === profileKey
    ) {
      return false
    }

    sessionOwnerByRuntimeId.set(event.session_id, profileKey)
    sessionScopeByRuntimeId.set(event.session_id, profileKey)
    bumpVersion()

    return true
  }

  return false
}

export function getRuntimeSessionOwner(runtimeId: string): SessionOwnerScope {
  return sessionOwnerByRuntimeId.get(runtimeId)
}

/** The owner an inbound runtime EVENT proved for `sessionId` (#97511): the
 *  exact (connectionId, profile) of the socket that delivered its events, or
 *  the bare profile of a legacy profile-only pool. */
export function runtimeSessionOwner(sessionId: null | string | undefined): SessionOwnerScope {
  const id = String(sessionId ?? '').trim()

  return id ? sessionOwnerByRuntimeId.get(id) : undefined
}

/** The composite source scope (connection + profile) a runtime's own events
 *  proved — `registryBackendScopeKey` of the socket that delivered them. */
export function sessionEventScopeFor(runtimeId: null | string | undefined): string | undefined {
  const id = String(runtimeId ?? '').trim()

  return id ? sessionScopeByRuntimeId.get(id) : undefined
}

export function deleteRuntimeSessionOwner(runtimeId: string): void {
  sessionScopeByRuntimeId.delete(runtimeId)

  if (sessionOwnerByRuntimeId.delete(runtimeId)) {
    bumpVersion()
  }
}

export function clearRuntimeSessionOwners(): void {
  sessionScopeByRuntimeId.clear()

  if (sessionOwnerByRuntimeId.size > 0) {
    sessionOwnerByRuntimeId.clear()
    bumpVersion()
  }
}

/** Forget only profile-pool runtime owners during permanent LOCAL profile
 *  teardown. Exact connection descriptors survive a same-named remote profile's
 *  local delete/rename. */
export function forgetProfileOnlyRuntimeOwners(profile: string): void {
  const retired = normalizeProfileKey(profile)
  let changed = false

  for (const [runtimeId, owner] of sessionOwnerByRuntimeId) {
    if (typeof owner === 'string' && normalizeProfileKey(owner) === retired) {
      sessionOwnerByRuntimeId.delete(runtimeId)
      sessionScopeByRuntimeId.delete(runtimeId)
      changed = true
    }
  }

  if (changed) {
    bumpVersion()
  }
}
