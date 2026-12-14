import { type GatewayEvent, registryBackendScopeKey } from '@hermes/shared'
import { atom } from 'nanostores'

import { normalizeProfileKey } from './profile'
import { secondaryProfileOwnerForEvent } from './session-event-provenance'
import type { SessionOwnerScope } from './session-request-router'

const sessionScopeByRuntimeId = new Map<string, string>()
const sessionOwnerByRuntimeId = new Map<string, SessionOwnerScope>()

/** Monotonic revision bumped whenever runtime-event owner bindings change. */
export const $runtimeSessionOwnersVersion = atom(0)

function bumpVersion(): void {
  $runtimeSessionOwnersVersion.set($runtimeSessionOwnersVersion.get() + 1)
}

export function recordRuntimeSessionEventScope(event: {
  connectionId?: string
  profile?: string
  session_id?: string
}): void {
  if (!event.session_id) {
    return
  }

  if (event.connectionId) {
    sessionScopeByRuntimeId.set(event.session_id, registryBackendScopeKey(event.connectionId, event.profile))
    sessionOwnerByRuntimeId.set(event.session_id, {
      connectionId: event.connectionId,
      profile: String(event.profile ?? '').trim() || 'default'
    })
    bumpVersion()

    return
  }

  // Only gateway.ts's secondary closure can add this non-serializable marker.
  // A profile field from a primary or arbitrary inbound event is descriptive,
  // not an owner route, and must keep failing closed in multi-profile installs.
  const profile = secondaryProfileOwnerForEvent(event as GatewayEvent)

  if (profile) {
    const profileKey = normalizeProfileKey(profile)
    sessionOwnerByRuntimeId.set(event.session_id, profileKey)
    sessionScopeByRuntimeId.set(event.session_id, profileKey)
    bumpVersion()
  }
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
