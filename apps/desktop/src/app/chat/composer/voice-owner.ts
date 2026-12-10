import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { $apiRequestScope, type OwnerScope } from '@/api/client'
import { useScopedVoiceLiveStatus } from '@/app/settings/use-scoped-voice-live-status'
import type { VoiceLiveStatus } from '@/lib/voice-live'
import { $activeConnectionId } from '@/store/connections'
import { $activeGatewayProfile } from '@/store/profile'

import { useComposerScope } from './scope'

/**
 * The one (connection, profile) every voice decision of a composer is made for: the radio, tooltip,
 * mode write, Start readiness and the `Add Gemini key` link. A Bot tile pins its own; the main
 * composer names the profile the window DISPLAYS, which on a shared-primary route is not the launch
 * profile of the socket it rides (`$activeGatewayRoute`), so reads, writes and links all land on the
 * agent the user is looking at.
 */
export function useComposerVoiceOwner(): OwnerScope {
  const { connectionId, profile } = useComposerScope()
  const ambient = useStore($apiRequestScope)
  const activeConnectionId = useStore($activeConnectionId)
  const activeProfile = useStore($activeGatewayProfile)
  // Same precedence as `resolveVoiceLiveOwner`: pinned scope, then the ambient REST request scope.
  const ownerConnectionId = connectionId || ambient.connectionId || activeConnectionId
  const ownerProfile = profile || ambient.profile || activeProfile

  return useMemo(() => ({ connectionId: ownerConnectionId, profile: ownerProfile }), [ownerConnectionId, ownerProfile])
}

/**
 * Readiness of `useComposerVoiceOwner()`'s backend, keyed by that owner: switching agents never
 * shows (or starts from) the previous owner's snapshot, and a credential save re-reads it.
 */
export function useOwnerVoiceStatus(): { owner: OwnerScope; status: null | VoiceLiveStatus } {
  const owner = useComposerVoiceOwner()

  return { owner, status: useScopedVoiceLiveStatus(owner).status }
}
