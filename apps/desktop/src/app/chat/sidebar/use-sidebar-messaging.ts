import { useStore } from '@nanostores/react'
import { useEffect, useMemo } from 'react'

import type { SessionInfo } from '@/hermes'
import { $desktopMetricsGate } from '@/store/desktop-metrics'
import { $sidebarOpen } from '@/store/layout'
import {
  $sidebarEffectiveHideMessaging,
  $sidebarMessagingEligible,
  recordSidebarMessagingView
} from '@/store/sidebar-messaging'

import { filterSessionsByProfileScope } from './profile-scope'

/** Consent-gated adoption view hook (HADESK-611): records daily-unique eligible & hidden state
 *  while the sidebar is visible, across both Portal and Classic shells. */
export function useSidebarMessagingViewMetric(): void {
  const hideMessaging = useStore($sidebarEffectiveHideMessaging)
  const messagingEligible = useStore($sidebarMessagingEligible)
  const desktopMetricsGate = useStore($desktopMetricsGate)
  const sidebarOpen = useStore($sidebarOpen)

  useEffect(() => {
    if (desktopMetricsGate === 'on' && sidebarOpen && messagingEligible) {
      recordSidebarMessagingView(true, hideMessaging)
    }
  }, [desktopMetricsGate, hideMessaging, messagingEligible, sidebarOpen])
}

/** Classic sidebar messaging slice: filters by profile scope, omits rows while Hide messaging
 *  chats is active, and records the consent-gated eligible view signal. */
export function useVisibleMessagingSessions(messagingSessions: SessionInfo[], displayScope: string): SessionInfo[] {
  const hideMessaging = useStore($sidebarEffectiveHideMessaging)

  useSidebarMessagingViewMetric()

  return useMemo(
    () => (hideMessaging ? [] : filterSessionsByProfileScope(messagingSessions, displayScope)),
    [messagingSessions, displayScope, hideMessaging]
  )
}
