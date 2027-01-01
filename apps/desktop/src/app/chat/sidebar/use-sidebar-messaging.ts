import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo } from 'react'

import type { SessionInfo } from '@/hermes'
import { filedSource, isMessagingSource } from '@/lib/session-source'
import { $desktopMetricsGate } from '@/store/desktop-metrics'
import { $sidebarOpen } from '@/store/layout'
import {
  $sidebarEffectiveHideMessaging,
  $sidebarMessagingEligible,
  recordSidebarMessagingView
} from '@/store/sidebar-messaging'

import { filterSessionsByProfileScope } from './profile-scope'
import type { SidebarProjectTree } from './projects'

type FiledRow = Pick<SessionInfo, 'created_source' | 'source'>

/** Shared source predicate for Hide messaging chats across all Classic and Portal row pools. */
export function isHiddenMessagingSession(row: FiledRow, hideMessaging: boolean): boolean {
  return hideMessaging && isMessagingSource(filedSource(row))
}

export function filterHiddenMessagingRows<T extends FiledRow>(
  rows: readonly T[],
  hideMessaging: boolean
): T[] {
  return hideMessaging ? rows.filter(row => !isMessagingSource(filedSource(row))) : [...rows]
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
  sessions: SessionInfo[],
  messagingSessions: SessionInfo[],
  displayScope: string
): {
  filterRows: <T extends FiledRow>(rows: readonly T[]) => T[]
  hideMessaging: boolean
  isHiddenRow: (row: FiledRow) => boolean
  /** The local chats, with those started here that a messaging app continues. */
  listedSessions: SessionInfo[]
  visibleMessagingSessions: SessionInfo[]
} {
  const hideMessaging = useStore($sidebarEffectiveHideMessaging)

  useSidebarMessagingViewMetric()

  const visibleMessagingSessions = useMemo(
    () =>
      hideMessaging
        ? []
        : filterSessionsByProfileScope(messagingSessions, displayScope).filter(row => isMessagingSource(filedSource(row))),
    [messagingSessions, displayScope, hideMessaging]
  )
  const listedSessions = useMemo(() => {
    const listed = new Set(sessions.map(row => row.id))
    const handedOff = messagingSessions.filter(row => !listed.has(row.id) && !isMessagingSource(filedSource(row)))

    return handedOff.length ? [...sessions, ...handedOff] : sessions
  }, [messagingSessions, sessions])
  const filterRows = useCallback(
    <T extends FiledRow>(rows: readonly T[]) => filterHiddenMessagingRows(rows, hideMessaging),
    [hideMessaging]
  )
  const isHiddenRow = useCallback(
    (row: FiledRow) => isHiddenMessagingSession(row, hideMessaging),
    [hideMessaging]
  )

  return { filterRows, hideMessaging, isHiddenRow, listedSessions, visibleMessagingSessions }
}
