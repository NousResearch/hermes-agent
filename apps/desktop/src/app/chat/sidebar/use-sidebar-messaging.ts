import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo } from 'react'

import type { SessionInfo } from '@/hermes'
import { isMessagingSource } from '@/lib/session-source'
import { $desktopMetricsGate } from '@/store/desktop-metrics'
import { $sidebarOpen } from '@/store/layout'
import {
  $sidebarEffectiveHideMessaging,
  $sidebarMessagingEligible,
  recordSidebarMessagingView
} from '@/store/sidebar-messaging'

import { filterSessionsByProfileScope } from './profile-scope'
import type { SidebarProjectTree } from './projects'

/** Shared source predicate for Hide messaging chats across all Classic and Portal row pools. */
export function isHiddenMessagingSession(row: Pick<SessionInfo, 'source'>, hideMessaging: boolean): boolean {
  return hideMessaging && isMessagingSource(row.source)
}

export function filterHiddenMessagingRows<T extends Pick<SessionInfo, 'source'>>(
  rows: readonly T[],
  hideMessaging: boolean
): T[] {
  return hideMessaging ? rows.filter(row => !isMessagingSource(row.source)) : [...rows]
}

export function mergeWithProjectShelf(
  sessions: SessionInfo[],
  projectTree: readonly SidebarProjectTree[],
  hideMessaging = false
): SessionInfo[] {
  const shelf = projectTree.flatMap(node => node.shelfSessions ?? [])
  const merged = shelf.length ? [...sessions, ...shelf] : sessions

  return filterHiddenMessagingRows(merged, hideMessaging)
}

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

/** Classic sidebar messaging slice: filters by profile scope, exposes the shared hide-messaging
 *  predicate for pinned/search/archived/project filtering, and records the eligible view signal. */
export function useClassicMessagingFilter(
  messagingSessions: SessionInfo[],
  displayScope: string
): {
  filterRows: <T extends Pick<SessionInfo, 'source'>>(rows: readonly T[]) => T[]
  hideMessaging: boolean
  isHiddenRow: (row: Pick<SessionInfo, 'source'>) => boolean
  visibleMessagingSessions: SessionInfo[]
} {
  const hideMessaging = useStore($sidebarEffectiveHideMessaging)

  useSidebarMessagingViewMetric()

  const visibleMessagingSessions = useMemo(
    () => (hideMessaging ? [] : filterSessionsByProfileScope(messagingSessions, displayScope)),
    [messagingSessions, displayScope, hideMessaging]
  )
  const filterRows = useCallback(
    <T extends Pick<SessionInfo, 'source'>>(rows: readonly T[]) => filterHiddenMessagingRows(rows, hideMessaging),
    [hideMessaging]
  )
  const isHiddenRow = useCallback(
    (row: Pick<SessionInfo, 'source'>) => isHiddenMessagingSession(row, hideMessaging),
    [hideMessaging]
  )

  return { filterRows, hideMessaging, isHiddenRow, visibleMessagingSessions }
}
