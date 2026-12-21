import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import type { OwnerScope } from '@/api/client'
import type { VoiceLiveStatus } from '@/lib/voice-live'
import { $voiceLiveStatus } from '@/store/voice-live'
import { $voiceLiveOwnerStatuses, voiceLiveOwnerKey } from '@/store/voice-live-owners'

import { useComposerScope } from '../scope'

/** This composer's chat owner, as the voice-live store addresses it. */
export function useVoiceLiveOwner(): OwnerScope {
  const { connectionId, profile } = useComposerScope()

  return useMemo(() => ({ connectionId: connectionId ?? null, profile: profile ?? null }), [connectionId, profile])
}

/** `owner`'s voice-live status now (callbacks): its own entry, or the ambient one without a profile. */
export function voiceLiveStatusOf(owner: null | OwnerScope): null | VoiceLiveStatus {
  const key = voiceLiveOwnerKey(owner)

  return key ? ($voiceLiveOwnerStatuses.get()[key] ?? null) : $voiceLiveStatus.get()
}

/** The voice-live status of this composer's chat owner (a split's Bot chat reads the Bot's). */
export function useVoiceLiveStatus(): null | VoiceLiveStatus {
  const owner = useVoiceLiveOwner()
  const ambient = useStore($voiceLiveStatus)
  const entries = useStore($voiceLiveOwnerStatuses)
  const key = voiceLiveOwnerKey(owner)

  return key ? (entries[key] ?? null) : ambient
}
