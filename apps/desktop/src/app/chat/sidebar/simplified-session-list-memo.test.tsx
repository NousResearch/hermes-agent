// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'

import { sessionRowPropsEqual, SimplifiedSessionList } from './simplified-session-list'

const noop = () => undefined
const makeSessionInfo = (overrides: Partial<SessionInfo> & { id: string }): SessionInfo =>
  ({
    archived: false,
    ended_at: null,
    input_tokens: 0,
    is_active: true,
    last_active: 1_700_000_000,
    message_count: 2,
    model: 'claude',
    output_tokens: 0,
    pinned: false,
    preview: null,
    profile: 'default',
    source: 'desktop',
    started_at: 1_700_000_000,
    title: overrides.id,
    tool_call_count: 0,
    ...overrides
  }) as SessionInfo

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
})

describe('sessionRowPropsEqual', () => {
  const now = 1_700_000_000_000
  const oldRow = makeSessionInfo({ id: 'chat-a', last_active: now / 1000 - 3 * 86_400, profile: 'default' })
  const baseProps = () => ({
    ambiguousIds: new Set<string>(),
    now,
    onArchiveSession: noop,
    onBranchSession: noop,
    onDeleteSession: noop,
    onResumeSession: noop,
    onUpdate: noop,
    pinnedIds: new Set<string>(),
    row: oldRow,
    selected: false,
    surface: 'agent' as const
  })

  it('ignores unrelated pinnedIds/ambiguousIds/branchTags churn and same-bucket minute ticks', () => {
    const prev = baseProps()
    const next = {
      ...prev,
      ambiguousIds: new Set(['other-chat']),
      branchTags: new Map([['other-chat', { label: 'feat', tooltip: 'feat' }]]),
      now: now + 60_000,
      pinnedIds: new Set(['["","default","other-chat"]']),
      pinPending: () => false
    }

    expect(sessionRowPropsEqual(prev, next as typeof prev)).toBe(true)
  })

  it('returns false when this row flips pin, ambiguity, pending, selection, ref, or age bucket', () => {
    const prev = baseProps()
    expect(sessionRowPropsEqual(prev, { ...prev, pinnedIds: new Set(['["","default","chat-a"]']) })).toBe(false)
    expect(sessionRowPropsEqual(prev, { ...prev, ambiguousIds: new Set(['chat-a']) })).toBe(false)
    expect(sessionRowPropsEqual(prev, { ...prev, pinPending: () => true })).toBe(false)
    expect(sessionRowPropsEqual(prev, { ...prev, selected: true })).toBe(false)
    expect(sessionRowPropsEqual(prev, { ...prev, row: { ...oldRow, title: 'Renamed' } })).toBe(false)

    // 3d -> 4d crosses the coarse elapsed bucket.
    expect(sessionRowPropsEqual(prev, { ...prev, now: now + 86_400_000 })).toBe(false)

    // 2m -> 3m crosses the minute bucket.
    const recentRow = makeSessionInfo({ id: 'chat-r', last_active: now / 1000 - 120, profile: 'default' })
    const recentPrev = { ...prev, row: recentRow }
    expect(sessionRowPropsEqual(recentPrev, { ...recentPrev, now: now + 60_000 })).toBe(false)
  })
})

describe('SimplifiedSessionList shared minute clock', () => {
  it('registers one 60 s interval across multiple mounted lists and clears it on unmount', () => {
    vi.useFakeTimers()
    const setIntervalSpy = vi.spyOn(window, 'setInterval')
    const clearIntervalSpy = vi.spyOn(window, 'clearInterval')
    const rows = [makeSessionInfo({ id: 'a', title: 'A' }), makeSessionInfo({ id: 'b', title: 'B' })]

    const list = (key: string) => (
      <SimplifiedSessionList
        activeSessionId={null}
        ambiguousIds={new Set()}
        key={key}
        onArchiveSession={noop}
        onBranchSession={noop}
        onDeleteSession={noop}
        onResumeSession={noop}
        onUpdate={noop}
        pinnedIds={new Set()}
        sessions={rows}
      />
    )

    const { unmount } = render(
      <MemoryRouter>
        <StableNavigateProvider>
          <RootTooltipProvider>
            {list('1')}
            {list('2')}
            {list('3')}
          </RootTooltipProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    )

    const minuteIntervals = setIntervalSpy.mock.calls.filter(([, delay]) => delay === 60_000)
    expect(minuteIntervals).toHaveLength(1)

    unmount()
    expect(clearIntervalSpy).toHaveBeenCalledTimes(1)
  })
})
