import { useEffect } from 'react'

import { refreshFleetRoster } from '@/store/fleet-roster'
import { onKeptRouteOpened } from '@/store/gateway-kept-routes'
import { $gatewayState } from '@/store/session'

/**
 * Keep the fleet roster fresh for the profile rail while more than one
 * gateway is registered: pull on mount, when the window regains focus or
 * visibility, immediately when the connection registry changes, and when the
 * gateway (re)opens. No timer — the multi-connection contract rules out
 * periodic fleet polling from the sidebar, and a 60s stale window in the store
 * absorbs focus churn.
 *
 * The open edge matters on a cold start: the first pull races `gateway
 * ensure`, whose boot outlives the roster's per-source deadline, so This
 * device enumerates as unreachable (one square instead of its profiles) and
 * nothing else would ask again until a window focus. Kept gateways get the
 * same edge: under a remote primary, This device is pooled only once the
 * gateway keeper's dial lands (after its install probe), seconds after the
 * primary's open edge, so that pull still lists it as connect-on-demand.
 */
export function useFleetRoster(enabled: boolean): void {
  useEffect(() => {
    if (!enabled) {
      return
    }

    void refreshFleetRoster()

    const onFocus = () => void refreshFleetRoster()

    const onVisibility = () => {
      if (document.visibilityState === 'visible') {
        void refreshFleetRoster()
      }
    }

    window.addEventListener('focus', onFocus)
    document.addEventListener('visibilitychange', onVisibility)
    const offRegistry = window.hermesDesktop?.connections?.onChanged?.(() => void refreshFleetRoster({ force: true }))
    // A source the last pull had to defer became enumerable (a cold-start Hermes Cloud listing
    // confirmed its machine awake after the per-source wait). Force past the stale window: the
    // answer this event invalidates is the incomplete roster the store would otherwise keep.
    const offRosterChanged = window.hermesDesktop?.onAgentRosterChanged?.(
      () => void refreshFleetRoster({ force: true })
    )
    let wasOpen = $gatewayState.get() === 'open'

    const offGateway = $gatewayState.listen(state => {
      const open = state === 'open'

      if (open && !wasOpen) {
        void refreshFleetRoster({ force: true })
      }

      wasOpen = open
    })

    const offKept = onKeptRouteOpened(() => void refreshFleetRoster({ force: true }))

    return () => {
      window.removeEventListener('focus', onFocus)
      document.removeEventListener('visibilitychange', onVisibility)
      offRegistry?.()
      offRosterChanged?.()
      offGateway()
      offKept()
    }
  }, [enabled])
}
