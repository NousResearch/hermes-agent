import { useEffect, useState } from 'react'

import type { DesktopBackendLiveness } from '@/global'

// Poll interval while the renderer socket is down and the window is viewed.
// Kept light (10s) and completely idle while the WebSocket is open.
const LIVENESS_POLL_MS = 10_000

/**
 * Out-of-band liveness probe for the local backend process when the renderer
 * WebSocket is not open (`idle`, `closed`, `error`, `connecting`).
 *
 * Returns `null` while connected or on remote/browser hosts without the IPC.
 */
export function useBackendLiveness(
  gatewayState: string,
  profile: string,
  remote: boolean
): DesktopBackendLiveness | null {
  const [liveness, setLiveness] = useState<DesktopBackendLiveness | null>(null)
  const shouldProbe = gatewayState !== 'open' && !remote

  useEffect(() => {
    if (!shouldProbe) {
      setLiveness(null)

      return
    }

    const probe = window.hermesDesktop?.getBackendLiveness

    if (!probe) {
      setLiveness(null)

      return
    }

    let cancelled = false
    let timer: number | undefined

    const isViewed = () => document.visibilityState === 'visible' && document.hasFocus()

    const schedule = () => {
      if (!cancelled) {
        timer = window.setTimeout(() => void refresh(false), LIVENESS_POLL_MS)
      }
    }

    const refresh = async (force: boolean) => {
      if (!force && !isViewed()) {
        schedule()

        return
      }

      try {
        const next = await probe(profile)

        if (!cancelled && next && typeof next.state === 'string') {
          setLiveness(previous =>
            previous &&
            previous.state === next.state &&
            previous.pid === next.pid &&
            previous.gatewayState === next.gatewayState
              ? previous
              : next
          )
        }
      } catch {
        // Bridge unavailable or probe failed — keep the last reading.
      } finally {
        schedule()
      }
    }

    const onReturn = () => {
      if (!cancelled && isViewed()) {
        if (timer !== undefined) {
          window.clearTimeout(timer)
        }

        void refresh(true)
      }
    }

    document.addEventListener('visibilitychange', onReturn)
    window.addEventListener('focus', onReturn)
    void refresh(true)

    return () => {
      cancelled = true
      document.removeEventListener('visibilitychange', onReturn)
      window.removeEventListener('focus', onReturn)

      if (timer !== undefined) {
        window.clearTimeout(timer)
      }
    }
  }, [profile, shouldProbe])

  return liveness
}
