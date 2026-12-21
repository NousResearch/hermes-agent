import { backendScopeKey } from '@hermes/shared'
import { atom } from 'nanostores'

import type { OwnerScope } from '@/api/client'
import type { VoiceLiveStatus } from '@/lib/voice-live'
import { activeGatewayConnectionId } from '@/store/gateway'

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
