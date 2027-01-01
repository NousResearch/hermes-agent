import { useStore } from '@nanostores/react'
import { useEffect, useLayoutEffect, useMemo, useRef } from 'react'

import type { OwnerScope } from '@/api/client'
import type { VoiceLiveStatus } from '@/lib/voice-live'
import { $voiceLiveStatus } from '@/store/voice-live'
import {
  $voiceLiveOwnerStatuses,
  retainVoiceLiveOwner,
  type VoiceActionHost,
  voiceLiveOwnerKey
} from '@/store/voice-live-owners'

import { useComposerScope } from '../scope'

/** This composer's chat owner, as the voice-live store addresses it. */
export function useVoiceLiveOwner(): OwnerScope {
  const { connectionId, profile } = useComposerScope()

  return useMemo(() => ({ connectionId: connectionId ?? null, profile: profile ?? null }), [connectionId, profile])
}

/** The voice-live status of this composer's chat owner (a split's Bot chat reads the Bot's). */
export function useVoiceLiveStatus(): null | VoiceLiveStatus {
  const owner = useVoiceLiveOwner()
  const ambient = useStore($voiceLiveStatus)
  const entries = useStore($voiceLiveOwnerStatuses)
  const key = voiceLiveOwnerKey(owner)

  return key ? (entries[key] ?? null) : ambient
}

/** This composer's owner, retained while it is mounted, and the host its deferred voice actions
 *  check (`retainVoiceAction`, `voiceOwnerPinHeld`): still mounted, and its owner now. */
export function useVoiceActionHost(): { host: VoiceActionHost; owner: OwnerScope } {
  const owner = useVoiceLiveOwner()
  const ownerRef = useRef(owner)
  ownerRef.current = owner
  const mountedRef = useRef(false)

  useLayoutEffect(() => {
    mountedRef.current = true

    return () => {
      mountedRef.current = false
    }
  }, [])
  useEffect(() => retainVoiceLiveOwner(owner), [owner])

  const host = useMemo(() => ({ mounted: () => mountedRef.current, owner: () => ownerRef.current }), [])

  return { host, owner }
}
