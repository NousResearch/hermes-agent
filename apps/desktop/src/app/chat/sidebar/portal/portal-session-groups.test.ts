import { afterEach, describe, expect, it } from 'vitest'

import { en } from '@/i18n/en'
import { DAY, HOUR, SECOND } from '@/lib/time'
import {
  $portalSidebarGrouping,
  cyclePortalSidebarGrouping,
  DEFAULT_PORTAL_SIDEBAR_GROUPING,
  PORTAL_SIDEBAR_GROUPINGS,
  setPortalSidebarGrouping
} from '@/store/portal-sidebar-grouping'
import type { SessionDotState, SessionStatusBucket } from '@/store/session-dot-state'
import { makeSessionInfo } from '@/test/session-info'

import { groupPortalSessionsByDate, groupPortalSessionsByStatus } from './portal-session-groups'

const STATUS_LABELS: Record<SessionStatusBucket, string> = {
  draft: en.sidebar.filter.draft,
  idle: en.sidebar.filter.idle,
  'needs-input': en.sidebar.filter.needsInput,
  unread: en.sidebar.filter.unread,
  working: en.sidebar.filter.working
}

afterEach(() => {
  setPortalSidebarGrouping(DEFAULT_PORTAL_SIDEBAR_GROUPING)
})

describe('portal-sidebar-grouping store', () => {
  it('defaults to project and cycles through all grouping modes', () => {
    expect($portalSidebarGrouping.get()).toBe('project')
    const visited: string[] = []

    for (let i = 0; i < PORTAL_SIDEBAR_GROUPINGS.length; i += 1) {
      cyclePortalSidebarGrouping()
      visited.push($portalSidebarGrouping.get())
    }

    expect(new Set(visited)).toEqual(new Set(PORTAL_SIDEBAR_GROUPINGS))
    expect($portalSidebarGrouping.get()).toBe('project')
  })
})

describe('groupPortalSessionsByDate', () => {
  // Wednesday, 2026-10-14 15:00 local time.
  const nowMs = new Date(2026, 9, 14, 15, 0, 0).getTime()

  it('buckets sessions newest-first even when input is sorted non-chronologically', () => {
    const today = makeSessionInfo({ id: 'today', last_active: (nowMs - HOUR) / SECOND })
    const yesterday = makeSessionInfo({ id: 'yesterday', last_active: (nowMs - DAY) / SECOND })
    const lastWeek = makeSessionInfo({ id: 'last-week', last_active: (nowMs - 8 * DAY) / SECOND })

    // Pass oldest-first (e.g. token/cost ordering) and verify buckets still sort newest-first.
    const groups = groupPortalSessionsByDate([lastWeek, yesterday, today], en.sidebar.dateDivider, nowMs, 1)

    expect(groups.map(group => group.key)).toEqual(['date:today', 'date:yesterday', 'date:last-week'])
    expect(groups.map(group => group.sessions.map(row => row.id))).toEqual([['today'], ['yesterday'], ['last-week']])
    expect(groups.map(group => group.count)).toEqual([1, 1, 1])
  })

  it('keeps user branches in their parent cluster date bucket', () => {
    const parent = makeSessionInfo({ id: 'parent', last_active: (nowMs - DAY) / SECOND })
    const branch = makeSessionInfo({
      id: 'branch',
      last_active: (nowMs - HOUR) / SECOND,
      parent_session_id: 'parent'
    })

    const groups = groupPortalSessionsByDate([parent, branch], en.sidebar.dateDivider, nowMs, 1)

    expect(groups).toHaveLength(1)
    expect(groups[0].key).toBe('date:yesterday')
    expect(groups[0].count).toBe(1)
    expect(groups[0].sessions.map(row => row.id)).toEqual(['parent', 'branch'])
  })
})

describe('groupPortalSessionsByStatus', () => {
  it('groups by priority order, omits empty buckets, and maps provisional drafts to draft', () => {
    const idle = makeSessionInfo({ id: 's-idle' })
    const working = makeSessionInfo({ id: 's-working', is_active: true })
    const needsInput = makeSessionInfo({ id: 's-input' })
    const unread = makeSessionInfo({ id: 's-unread' })
    const provisional = makeSessionInfo({ id: 's-provisional', provisional: true })

    const dotStates: Record<string, SessionDotState> = {
      's-idle': 'idle',
      's-input': 'needs-input',
      's-unread': 'unread'
    }

    const groups = groupPortalSessionsByStatus(
      [idle, working, needsInput, unread, provisional],
      dotStates,
      STATUS_LABELS
    )

    expect(groups.map(group => group.status)).toEqual(['needs-input', 'working', 'unread', 'draft', 'idle'])
    expect(groups.map(group => group.sessions.map(row => row.id))).toEqual([
      ['s-input'],
      ['s-working'],
      ['s-unread'],
      ['s-provisional'],
      ['s-idle']
    ])

    const onlyIdle = groupPortalSessionsByStatus([idle], dotStates, STATUS_LABELS)
    expect(onlyIdle.map(group => group.status)).toEqual(['idle'])
  })
})
