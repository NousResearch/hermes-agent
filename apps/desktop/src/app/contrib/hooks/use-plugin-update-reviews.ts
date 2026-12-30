import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { useEffect } from 'react'

import { agentMachine } from '@/app/agent-settings/landing'
import { $agentPlugins, type AgentPluginRow, isDesktopRelevantPlugin } from '@/store/agent-plugins'
import { $gateway, activeGatewayConnectionId, requestGatewayForAgent } from '@/store/gateway'
import { followPluginReviewToast, syncPluginReviewToast } from '@/store/plugin-update-review-toast'
import {
  $pluginReviewOwner,
  $pluginReviewsStale,
  reviewsFromRows,
  setPluginReviews
} from '@/store/plugin-update-reviews'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'

import { useFollowDesktopHalves } from './use-follow-desktop-halves'

const HOUR_MS = 60 * 60 * 1000
const FOCUS_MIN_GAP_MS = 60 * 1000
const SETTLE_MS = 500

/** The agent the window shows, as one value. Its profile is not always the socket's: agents that share the primary
 *  gateway switch without the socket (or `$activeGatewayRoute`) moving. */
const $shownAgent = computed([$gateway, $activeGatewayProfile, $connection], (_gateway, profile) =>
  JSON.stringify([activeGatewayConnectionId(), profile])
)

/** Read the active agent's list for updates waiting on a person: on connect, hourly (the gateway checks daily),
 *  on return to the window, and after the plugin list or a plugin notice says something changed. */
export function usePluginUpdateReviews(): void {
  const open = useStore($gatewayState) === 'open'
  const shownAgent = useStore($shownAgent)

  useEffect(followPluginReviewToast, [])

  useEffect(() => {
    if (!open) {
      return
    }

    const [connectionId, profile] = JSON.parse(shownAgent) as [null | string, string]
    const owner = { connectionId: agentMachine(connectionId), profile }
    let live = true
    let reading = false
    let readAgain = false
    let readAt = 0
    let settle: number | undefined

    // One read at a time, and at most one more after it for whatever changed meanwhile: a later read that fails
    // can then never discard an earlier answer.
    const read = () => {
      if (reading) {
        readAgain = true

        return
      }

      reading = true
      readAgain = false
      readAt = Date.now()
      // Named to its own agent, never the ambient socket. A failed read keeps what was known until the next one.
      requestGatewayForAgent<{ plugins?: AgentPluginRow[] }>(connectionId, profile, 'plugins.manage', {
        action: 'list',
        profile
      })
        .then(
          result => {
            if (live) {
              setPluginReviews(owner, reviewsFromRows((result?.plugins ?? []).filter(isDesktopRelevantPlugin)))
            }
          },
          () => undefined
        )
        .finally(() => {
          reading = false

          if (live && readAgain) {
            read()
          }
        })
    }

    const readSoon = () => {
      window.clearTimeout(settle)
      settle = window.setTimeout(read, SETTLE_MS)
    }

    const onFocus = () => {
      // A snooze that ran out while the computer slept has no timer to thank.
      syncPluginReviewToast()

      if (Date.now() - readAt >= FOCUS_MIN_GAP_MS) {
        read()
      }
    }

    $pluginReviewOwner.set(owner)
    read()
    const timer = window.setInterval(read, HOUR_MS)
    const stopPlugins = $agentPlugins.listen(readSoon)
    const stopStale = $pluginReviewsStale.listen(readSoon)
    window.addEventListener('focus', onFocus)

    return () => {
      live = false
      window.clearTimeout(settle)
      window.clearInterval(timer)
      stopPlugins()
      stopStale()
      window.removeEventListener('focus', onFocus)
      $pluginReviewOwner.set(null)
    }
  }, [open, shownAgent])
}

/** What the window keeps up with on the active agent's plugins while no plugin page is open. */
export function useAgentPluginWatch(): void {
  useFollowDesktopHalves()
  usePluginUpdateReviews()
}
