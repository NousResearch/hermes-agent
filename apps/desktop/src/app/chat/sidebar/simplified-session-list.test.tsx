import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { PROFILE_SWATCHES } from '@/lib/profile-color'
import { $activeGatewayProfile } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId, $sessions, sessionPinId } from '@/store/session'
import { $sessionColorOverrides, setSessionColorOverride } from '@/store/session-color'
import { $sessionTiles, clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { $subagentsBySession } from '@/store/subagents'
import { makeCwdSession } from '@/test/session-info'

import { SimplifiedSessionList } from './simplified-session-list'

const noop = () => {}

// A real picker value (the row menu's Appearance submenu writes PROFILE_SWATCHES).
const SWATCH = PROFILE_SWATCHES[0]

function mount(sessions: SessionInfo[]) {
  return render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedSessionList
            activeSessionId={null}
            ambiguousIds={new Set()}
            onArchiveSession={noop}
            onBranchSession={noop}
            onDeleteSession={noop}
            onResumeSession={noop}
            onUpdate={noop}
            pinnedIds={new Set()}
            sessions={sessions}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

/** The innermost span of the settled mark — the element the stylesheet paints. */
const idleInk = (container: HTMLElement) =>
  container.querySelector<HTMLElement>('.portal-row-mark[data-state="idle"] > span > span')!

/** jsdom normalizes whatever color it is handed, so compare against that same form. */
function painted(color: string) {
  const probe = document.createElement('span')

  probe.style.backgroundColor = color

  return probe.style.backgroundColor
}

beforeEach(() => {
  clearAllSessionStates()
  $subagentsBySession.set({})
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $activeGatewayProfile.set('default')
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
  $sessions.set([])
  $sessionTiles.set([])
  $sessionColorOverrides.set({})
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  $subagentsBySession.set({})
  $sessions.set([])
  $sessionTiles.set([])
  $sessionColorOverrides.set({})
  $apiRequestScope.set({ connectionId: null, profile: null })
})

describe('the settled row mark', () => {
  it('paints the session color where the user picked it, and restores the default ink when cleared', () => {
    const session = makeCwdSession('/www/app', {
      connection_id: 'local',
      id: 'chosen',
      profile: 'default',
      title: 'Colored row'
    })

    $sessions.set([session])
    const { container } = mount([session])

    // No color chosen: the row keeps the stylesheet's neutral ink, no inline paint.
    expect(idleInk(container).style.backgroundColor).toBe('')

    // Picking a color repaints the mark in place (no remount, no stale subscription).
    // The non-empty guard keeps the comparison honest if jsdom ever drops the value.
    const expected = painted(SWATCH)

    expect(expected).not.toBe('')

    act(() => setSessionColorOverride(sessionPinId(session), SWATCH))
    expect(idleInk(container).style.backgroundColor).toBe(expected)

    // Clearing falls back to that same neutral ink.
    act(() => setSessionColorOverride(sessionPinId(session), null))
    expect(idleInk(container).style.backgroundColor).toBe('')
  })

  it('colors a row whose color was picked under its durable lineage id', () => {
    // The row menu writes `sessionPinId(row)`, which is the lineage ROOT once
    // auto-compression has rotated the live id. The paint must resolve through
    // that key, not the row's current id.
    const session = makeCwdSession('/www/app', {
      _lineage_root_id: 'root',
      connection_id: 'local',
      id: 'compressed',
      profile: 'default',
      title: 'Colored row'
    })

    $sessions.set([session])
    setSessionColorOverride(sessionPinId(session), SWATCH)
    const { container } = mount([session])

    expect(idleInk(container).style.backgroundColor).toBe(painted(SWATCH))
  })

  it('yields to a live semantic mark: an unread row keeps its own dot, not the session color', () => {
    const session: SessionInfo = {
      ...makeCwdSession('/www/app', {
        connection_id: 'local',
        id: 'chosen',
        profile: 'default',
        title: 'Colored row'
      }),
      unread: true
    }

    $sessions.set([session])
    setSessionColorOverride(sessionPinId(session), SWATCH)
    const { container } = mount([session])

    const mark = container.querySelector('.portal-row-mark')!

    expect(mark.getAttribute('data-state')).toBe('unread')
    // SessionStatusDot owns this dot; the session color never overpaints it.
    expect(mark.querySelector<HTMLElement>('[style*="background"]')).toBeNull()
  })

  it('HADESK-249: renders a distinct pulsing violet delegating mark when waiting on subagents', async () => {
    const { $subagentsBySession } = await import('@/store/subagents')
    const { clearAllSessionStates, publishSessionState } = await import('@/store/session-states')
    const { createClientSessionState } = await import('@/lib/chat-runtime')

    const session = makeCwdSession('/www/app', {
      connection_id: 'local',
      id: 'sub-parent',
      profile: 'default',
      title: 'Waiting on subagents'
    })

    try {
      $sessions.set([session])
      publishSessionState('rt-sub', { ...createClientSessionState('sub-parent'), busy: false })
      $subagentsBySession.set({
        'rt-sub': [
          {
            filesRead: [],
            filesWritten: [],
            goal: 'research',
            id: 'child-1',
            parentId: null,
            startedAt: 0,
            status: 'running',
            stream: [],
            taskCount: 1,
            taskIndex: 0,
            updatedAt: 0
          }
        ]
      })
      const { container } = mount([session])
      const mark = container.querySelector('.portal-row-mark')!

      expect(mark.getAttribute('data-state')).toBe('delegating')
      expect(mark.querySelector('.bg-violet-500.animate-pulse')).not.toBeNull()
    } finally {
      $subagentsBySession.set({})
      clearAllSessionStates()
    }
  })
})

describe('active running indicators', () => {
  it('renders a spinner, running arc, and data-working for a running chat, distinct from unread', () => {
    const running = makeCwdSession('/www/app', {
      connection_id: 'local',
      id: 'running-1',
      profile: 'default',
      title: 'Running chat'
    })

    const unread: SessionInfo = {
      ...makeCwdSession('/www/app', {
        connection_id: 'local',
        id: 'unread-1',
        profile: 'default',
        title: 'Unread chat'
      }),
      unread: true
    }

    $sessions.set([running, unread])
    publishSessionState('rt-running-1', { ...createClientSessionState('running-1'), busy: true })

    const { container } = mount([running, unread])
    const rows = Array.from(container.querySelectorAll<HTMLElement>('.portal-session-row'))
    const runningRow = rows.find(row => row.textContent?.includes('Running chat'))!
    const unreadRow = rows.find(row => row.textContent?.includes('Unread chat'))!

    expect(runningRow.dataset.working).toBe('true')
    expect(runningRow.querySelector('.arc-border.arc-row')).not.toBeNull()
    const spinner = runningRow.querySelector<HTMLElement>('.portal-row-mark[data-state="working"] .portal-row-spinner')
    expect(spinner).not.toBeNull()
    expect(spinner?.getAttribute('role')).toBe('status')
    expect(spinner?.getAttribute('aria-label')).toBe('Session running')

    expect(unreadRow.dataset.working).toBeUndefined()
    expect(unreadRow.querySelector('.arc-border.arc-row')).toBeNull()
    expect(unreadRow.querySelector('.portal-row-spinner')).toBeNull()
    expect(unreadRow.querySelector('.portal-row-mark')?.getAttribute('data-state')).toBe('unread')

    // Finishing the turn immediately clears the running arc and spinner.
    act(() => publishSessionState('rt-running-1', { ...createClientSessionState('running-1'), busy: false }))
    expect(runningRow.dataset.working).toBeUndefined()
    expect(runningRow.querySelector('.arc-border.arc-row')).toBeNull()
    expect(runningRow.querySelector('.portal-row-spinner')).toBeNull()
  })

  it('keeps the running arc for background subagent work and omits it for needs-input', () => {
    const background = makeCwdSession('/www/app', {
      connection_id: 'local',
      id: 'bg-1',
      profile: 'default',
      title: 'Background chat'
    })

    const waiting = makeCwdSession('/www/app', {
      connection_id: 'local',
      id: 'wait-1',
      profile: 'default',
      title: 'Waiting chat'
    })

    $sessions.set([background, waiting])
    publishSessionState('rt-bg-1', { ...createClientSessionState('bg-1'), busy: false })
    $subagentsBySession.set({
      'rt-bg-1': [
        {
          filesRead: [],
          filesWritten: [],
          goal: 'test',
          id: 'sub-1',
          parentId: null,
          startedAt: 0,
          status: 'running',
          stream: [],
          taskCount: 1,
          taskIndex: 0,
          updatedAt: 0
        }
      ]
    })
    publishSessionState('rt-wait-1', {
      ...createClientSessionState('wait-1'),
      busy: true,
      needsInput: true
    })

    const { container } = mount([background, waiting])
    const rows = Array.from(container.querySelectorAll<HTMLElement>('.portal-session-row'))
    const bgRow = rows.find(row => row.textContent?.includes('Background chat'))!
    const waitRow = rows.find(row => row.textContent?.includes('Waiting chat'))!

    expect(bgRow.dataset.working).toBe('true')
    expect(bgRow.querySelector('.arc-border.arc-row')).not.toBeNull()
    expect(bgRow.querySelector('.portal-row-mark')?.getAttribute('data-state')).toBe('delegating')

    expect(waitRow.dataset.working).toBe('true')
    expect(waitRow.querySelector('.arc-border.arc-row')).toBeNull()
    expect(waitRow.querySelector('.portal-row-mark')?.getAttribute('data-state')).toBe('needs-input')
  })
})
