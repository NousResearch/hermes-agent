import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { useGatewayRequest } from '@/app/gateway/hooks/use-gateway-request'
import { $diskPluginsScanPending } from '@/contrib/plugins-store'
import { refreshPluginPages } from '@/contrib/refresh-plugin-pages'
import { $activeConnectionId } from '@/store/connections'
import { checkDesktopHalves } from '@/store/follow-desktop-halves'
import { $pluginsChangeTick } from '@/store/live-sync'
import { $activeGatewayProfile } from '@/store/profile'
import { $gatewayState } from '@/store/session'

const HOUR_MS = 60 * 60 * 1000

/** Plugins also change without this app: from a terminal, or by the daily auto-update. The gateway says so
 *  (`plugins.changed`); on connect, because an update often restarts it, and hourly, because an older one never
 *  does, look anyway. Pages from this computer are copied anew; for another machine's, ask which commits it has. */
export function useFollowDesktopHalves(): void {
  const { requestGateway } = useGatewayRequest()
  const open = useStore($gatewayState) === 'open'
  const connectionId = useStore($activeConnectionId)
  const profile = useStore($activeGatewayProfile)
  // The app's own pages are known only after the first look at its plugin folder.
  const scanning = useStore($diskPluginsScanPending)
  const changes = useStore($pluginsChangeTick)

  useEffect(() => {
    if (!open || scanning) {
      return
    }

    // A failed look is retried at the next one; the Plugins page shows its own errors.
    const run = () =>
      void refreshPluginPages()
        .then(() => checkDesktopHalves(requestGateway))
        .catch(() => undefined)

    const timer = window.setInterval(run, HOUR_MS)

    run()

    return () => window.clearInterval(timer)
  }, [changes, connectionId, open, profile, requestGateway, scanning])
}
