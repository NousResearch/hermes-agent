import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { useGatewayRequest } from '@/app/gateway/hooks/use-gateway-request'
import { $diskPluginsScanPending } from '@/contrib/runtime-loader'
import { $activeConnectionId } from '@/store/connections'
import { checkDesktopHalves } from '@/store/follow-desktop-halves'
import { $activeGatewayProfile } from '@/store/profile'
import { $gatewayState } from '@/store/session'

const HOUR_MS = 60 * 60 * 1000

/** Plugins on another machine also change without this app: from its terminal, or by the daily auto-update.
 *  Ask on connect and hourly which commits it has, so this app's copies of their pages keep up. */
export function useFollowDesktopHalves(): void {
  const { requestGateway } = useGatewayRequest()
  const open = useStore($gatewayState) === 'open'
  const connectionId = useStore($activeConnectionId)
  const profile = useStore($activeGatewayProfile)
  // The app's own pages are known only after the first look at its plugin folder.
  const scanning = useStore($diskPluginsScanPending)

  useEffect(() => {
    if (!open || scanning) {
      return
    }

    // A failed look is retried at the next one; the Plugins page shows its own errors.
    const run = () => void checkDesktopHalves(requestGateway).catch(() => undefined)
    const timer = window.setInterval(run, HOUR_MS)

    run()

    return () => window.clearInterval(timer)
  }, [connectionId, open, profile, requestGateway, scanning])
}
