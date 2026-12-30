import { useEffect } from 'react'

import { registerPreloadHost } from '@/app/session/session-preload'

import { hydrateStoredSessionTranscript } from './use-background-sync'
import { useSessionTileDelegate } from './use-session-tile-delegate'

/** Hand this window's session cache to what works on it from outside the wiring: chat tiles, and the
 *  sidebar's hover preload. */
export function useSessionCacheDelegates(params: Parameters<typeof useSessionTileDelegate>[0]): void {
  const { runtimeIdByStoredSessionIdRef, updateSessionState } = params

  useSessionTileDelegate(params)

  useEffect(
    () =>
      registerPreloadHost({
        bindings: runtimeIdByStoredSessionIdRef,
        refresh: (storedSessionId, runtimeSessionId, storedProfile) =>
          void hydrateStoredSessionTranscript({
            attempts: 1,
            runtimeSessionId,
            storedProfile,
            storedSessionId,
            updateSessionState
          })
      }),
    [runtimeIdByStoredSessionIdRef, updateSessionState]
  )
}
