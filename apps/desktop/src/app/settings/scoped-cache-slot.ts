import { type ProfileScope, profileScopeKey } from '@/api/client'

/** Canonical cache slot combining the active connection and profile scope. */
export const scopedProfileSlot = (
  connectionId: null | string | undefined,
  scopeProfile: ProfileScope | undefined
): string => `${(connectionId ?? '').trim()}::${profileScopeKey(scopeProfile)}`
