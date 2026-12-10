import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'

import type { OwnerScope } from '@/api/client'
import type { ProfileScope } from '@/hermes'
import { fetchVoiceLiveStatus, type VoiceLiveStatus } from '@/lib/voice-live'
import { $activeConnectionId } from '@/store/connections'
import { $voiceLiveCredentialEpoch } from '@/store/voice-live'

/** Prefix of every scoped status query; invalidating it re-reads all owners after a voice config write. */
export const VOICE_LIVE_STATUS_QUERY_KEY = ['voice-live-status'] as const

export interface ScopedVoiceLiveStatus {
  /** The (connection, profile) the status was read for. */
  owner: OwnerScope
  /** The first read has not settled (or the hook is disabled). */
  pending: boolean
  /** `null` until the editor's backend answers, and when it predates the status endpoint. */
  status: null | VoiceLiveStatus
}

/** The editor's scope as one explicit (connection, profile) owner. The connection is resolved here, at
 *  render time, so the answer can only land in the cache slot named by the key it was fetched for. */
function ownerForScope(scope: ProfileScope | undefined, activeConnectionId: null | string): OwnerScope {
  if (typeof scope === 'object' && scope !== null) {
    return { connectionId: scope.connectionId?.trim() || activeConnectionId, profile: scope.profile }
  }

  return { connectionId: activeConnectionId, profile: scope }
}

/**
 * Voice-live status for the agent a settings editor edits, not the chat the window has open: the
 * global `$voiceLiveStatus` follows the active route, so reading it here would offer or hide an engine
 * by the wrong profile's keys. A key saved or cleared elsewhere bumps the credential epoch, which
 * moves the cache slot and re-reads.
 */
export function useScopedVoiceLiveStatus(scope: ProfileScope | undefined, enabled = true): ScopedVoiceLiveStatus {
  const activeConnectionId = useStore($activeConnectionId)
  const epoch = useStore($voiceLiveCredentialEpoch)
  const owner = ownerForScope(scope, activeConnectionId)

  const { data, isPending } = useQuery({
    enabled,
    queryFn: () => fetchVoiceLiveStatus(owner),
    queryKey: [...VOICE_LIVE_STATUS_QUERY_KEY, owner.connectionId ?? '', owner.profile ?? '', epoch],
    staleTime: 30_000
  })

  return { owner, pending: isPending, status: data ?? null }
}
