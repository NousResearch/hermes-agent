import { useStore } from '@nanostores/react'
import { type KeyboardEvent, useRef } from 'react'

import type { SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { $sidebarStatusFilter } from '@/store/layout'
import { type SessionDotState, sessionStatusBucket, type SessionStatusBucket } from '@/store/session-dot-state'

import { densityFilterStripCopy } from './portal-density-filter-copy'

export type AttentionQuickFilterId = 'all' | 'needs-input' | 'working' | 'unread'

export interface AttentionFilterCounts {
  all: number
  needsInput: number
  working: number
  unread: number
}

/** Count sessions per quick-filter bucket (`stalled`, `background`, and `delegating` fold into `working`). */
export function computeAttentionFilterCounts(
  sessions: readonly SessionInfo[],
  dotStates: Readonly<Record<string, SessionDotState>>
): AttentionFilterCounts {
  let needsInput = 0
  let working = 0
  let unread = 0

  for (const row of sessions) {
    const bucket = sessionStatusBucket(dotStates[row.id])

    if (bucket === 'needs-input') {
      needsInput += 1
    } else if (bucket === 'working') {
      working += 1
    } else if (bucket === 'unread') {
      unread += 1
    }
  }

  return { all: sessions.length, needsInput, working, unread }
}

/** Resolve which quick-filter pill is active from the shared `$sidebarStatusFilter` state. */
export function activeQuickFilterId(statusFilter: readonly SessionStatusBucket[]): AttentionQuickFilterId | null {
  if (statusFilter.length === 0) {
    return 'all'
  }

  if (statusFilter.length === 1) {
    const only = statusFilter[0]

    if (only === 'needs-input' || only === 'working' || only === 'unread') {
      return only
    }
  }

  return null
}

/** Toggle a quick filter pill into `$sidebarStatusFilter` (re-clicking an active bucket returns to All). */
export function applyAttentionQuickFilter(id: AttentionQuickFilterId): void {
  if (id === 'all') {
    $sidebarStatusFilter.set([])

    return
  }

  const current = $sidebarStatusFilter.get()

  if (current.length === 1 && current[0] === id) {
    $sidebarStatusFilter.set([])
  } else {
    $sidebarStatusFilter.set([id])
  }
}

interface PortalDensityFilterStripProps {
  dotStates: Readonly<Record<string, SessionDotState>>
  sessions: readonly SessionInfo[]
}

/**
 * Compact / Pro-density quick filter strip ("Needs attention", "Active", "Unread", "All") with
 * live tabular counts. Reuses `$sidebarStatusFilter` so it stays 100% synchronized with
 * `PortalFilterMenu` and `PortalActiveFilterBar`.
 */
export function PortalDensityFilterStrip({ dotStates, sessions }: PortalDensityFilterStripProps) {
  const { locale } = useI18n()
  const copy = densityFilterStripCopy(locale)
  const statusFilter = useStore($sidebarStatusFilter)
  const counts = computeAttentionFilterCounts(sessions, dotStates)
  const active = activeQuickFilterId(statusFilter)
  const groupRef = useRef<HTMLDivElement>(null)

  const pills: readonly { count: number; id: AttentionQuickFilterId; label: string; tone?: 'attention' | 'active' }[] = [
    { id: 'all', label: copy.all, count: counts.all },
    { id: 'needs-input', label: copy.needsAttention, count: counts.needsInput, tone: 'attention' },
    { id: 'working', label: copy.active, count: counts.working, tone: 'active' },
    { id: 'unread', label: copy.unread, count: counts.unread }
  ]

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const buttons = [...(groupRef.current?.querySelectorAll<HTMLButtonElement>('button') ?? [])]
    const index = buttons.indexOf(event.target as HTMLButtonElement)

    if (index === -1 || buttons.length === 0) {
      return
    }

    const nextIndex =
      event.key === 'ArrowRight'
        ? (index + 1) % buttons.length
        : event.key === 'ArrowLeft'
          ? (index - 1 + buttons.length) % buttons.length
          : event.key === 'Home'
            ? 0
            : event.key === 'End'
              ? buttons.length - 1
              : -1

    if (nextIndex !== -1) {
      event.preventDefault()
      buttons[nextIndex]?.focus()
    }
  }

  return (
    <div
      aria-label={copy.groupLabel}
      className="portal-density-filter-strip"
      data-slot="portal-density-filter-strip"
      onKeyDown={onKeyDown}
      ref={groupRef}
      role="group"
    >
      {pills.map(pill => {
        const pressed = active === pill.id

        return (
          <button
            aria-pressed={pressed}
            className="portal-density-filter-pill"
            data-filter={pill.id}
            data-has-items={pill.count > 0 ? 'true' : undefined}
            data-tone={pill.tone}
            key={pill.id}
            onClick={() => applyAttentionQuickFilter(pill.id)}
            type="button"
          >
            {pill.tone && pill.count > 0 && <span aria-hidden className="portal-density-filter-dot" />}
            <span className="portal-density-filter-label">{pill.label}</span>
            <span className="portal-density-filter-count">{pill.count}</span>
          </button>
        )
      })}
    </div>
  )
}
