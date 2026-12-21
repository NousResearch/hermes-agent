import { backendScopeKey } from '@hermes/shared'
import { atom } from 'nanostores'

import type { OwnerScope } from '@/api/client'
import type { VoiceLiveStatus } from '@/lib/voice-live'
import { activeGatewayConnectionId, activeGatewayProfileKey } from '@/store/gateway'

/**
 * Voice-live status per chat owner that names a profile (a Bot chat opened in
 * place keeps the launch profile active, #137801), keyed by
 * `voiceLiveOwnerKey`. An owner without a profile reads the ambient
 * `$voiceLiveStatus` instead. Split composers on different agents each read
 * their own entry, so no composer can see, start or write another's engines.
 */
export const $voiceLiveOwnerStatuses = atom<Readonly<Record<string, null | VoiceLiveStatus>>>({})

/** The owner's entry key, or null for the ambient (active route) status. */
export function voiceLiveOwnerKey(owner?: null | OwnerScope): null | string {
  const profile = owner?.profile?.trim()

  return profile ? backendScopeKey(owner?.connectionId?.trim() || activeGatewayConnectionId(), profile) : null
}

/** Whether two owners are the same agent. A deferred voice action (a pending start, a retained
 *  notice) acts only while its composer's CURRENT owner is still the one it was made for. */
export function sameVoiceLiveOwner(a?: null | OwnerScope, b?: null | OwnerScope): boolean {
  return voiceLiveOwnerKey(a) === voiceLiveOwnerKey(b)
}

/** The Keys page edits the active route's profile, so a shortcut there only fits that agent
 *  (the guard Settings' live-voice access uses). */
export function voiceLiveOwnerKeysEditable(owner?: null | OwnerScope): boolean {
  const key = voiceLiveOwnerKey(owner)

  return key === null || key === backendScopeKey(activeGatewayConnectionId(), activeGatewayProfileKey())
}

// Mounted composers per owner entry: only those entries are kept and re-read.
const retained = new Map<string, { count: number; owner: OwnerScope }>()

/** A composer showing `owner`'s voice controls mounted. The returned release drops the entry once
 *  no mounted composer shows that agent. */
export function retainVoiceLiveOwner(owner: OwnerScope): () => void {
  const key = voiceLiveOwnerKey(owner)

  if (!key) {
    return () => undefined
  }

  const held = retained.get(key)
  retained.set(key, { count: (held?.count ?? 0) + 1, owner: held?.owner ?? owner })
  let released = false

  return () => {
    const current = retained.get(key)

    if (released || !current) {
      return
    }

    released = true

    if (current.count > 1) {
      retained.set(key, { ...current, count: current.count - 1 })

      return
    }

    retained.delete(key)
    const rest = { ...$voiceLiveOwnerStatuses.get() }
    delete rest[key]
    $voiceLiveOwnerStatuses.set(rest)
  }
}

/** The owners a mounted composer shows. */
export function retainedVoiceLiveOwners(): OwnerScope[] {
  return [...retained.values()].map(entry => entry.owner)
}
