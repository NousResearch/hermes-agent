import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { PROFILE_SWATCHES } from '@/lib/profile-color'
import { $activeGatewayProfile } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId, $sessions, sessionPinId } from '@/store/session'
import { $sessionColorOverrides, setSessionColorOverride } from '@/store/session-color'
import { $sessionTiles } from '@/store/session-states'
import { makeCwdSession } from '@/test/session-info'

import { type SessionListCap, SimplifiedSessionList } from './simplified-session-list'

const noop = () => {}

// A real picker value (the row menu's Appearance submenu writes PROFILE_SWATCHES).
const SWATCH = PROFILE_SWATCHES[0]

function mount(sessions: SessionInfo[], cap?: SessionListCap) {
  return render(
    <MemoryRouter><StableNavigateProvider><RootTooltipProvider>
      <SimplifiedSessionList
        activeSessionId={null}
        ambiguousIds={new Set()}
        cap={cap}
        onArchiveSession={noop}
        onBranchSession={noop}
        onDeleteSession={noop}
        onResumeSession={noop}
        onUpdate={noop}
        pinnedIds={new Set()}
        sessions={sessions}
      />
    </RootTooltipProvider></StableNavigateProvider></MemoryRouter>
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
})

describe('nested rows', () => {
  const row = (id: string, overrides: Partial<SessionInfo> = {}) =>
    makeCwdSession('/www/app', { connection_id: 'local', id, profile: 'default', title: id, ...overrides })

  /** Each rendered row's title, with its tree stem when it has one. */
  const rendered = (container: HTMLElement) =>
    [...container.querySelectorAll('.portal-session-row')].map(el => {
      const stem = el.querySelector('[data-slot="session-branch-stem"]')?.textContent ?? ''

      return `${stem}${el.querySelector('[data-slot="session-title"]')?.textContent}`
    })

  it('draws a delegate run and a /branch fork under their parent, indented with the tree stem', () => {
    const parent = row('parent', { last_active: 3_000 })
    const other = row('other', { last_active: 2_000 })
    const sub = row('sub', { last_active: 1_000, parent_session_id: 'parent', source: 'subagent' })
    const fork = row('fork', { _branched_from: 'parent', last_active: 900, parent_session_id: 'parent' })

    $sessions.set([parent, other, sub, fork])
    const { container } = mount([parent, other, sub, fork])

    expect(rendered(container)).toEqual(['parent', '├─ sub', '└─ fork', 'other'])
    expect(container.querySelectorAll('.portal-session-row[data-branch]')).toHaveLength(2)
  })

  it('keeps a /new continuation and an orphaned child as top-level rows', () => {
    const parent = row('parent', { last_active: 3_000 })
    const reset = row('reset', { _reset_from: 'parent', last_active: 2_000, parent_session_id: 'parent' })
    const orphan = row('orphan', { last_active: 1_000, parent_session_id: 'not-listed', source: 'subagent' })

    $sessions.set([parent, reset, orphan])
    const { container } = mount([parent, reset, orphan])

    expect(rendered(container)).toEqual(['parent', 'reset', 'orphan'])
  })

  it('nests only under a parent of the same owner, and under a parent whose live id compression rotated', () => {
    const parent = row('tip', { _lineage_root_id: 'root', last_active: 3_000 })
    const sub = row('sub', { last_active: 2_000, parent_session_id: 'root', source: 'subagent' })
    const twin = row('elsewhere', { last_active: 1_000, parent_session_id: 'root', profile: 'research', source: 'subagent' })

    $sessions.set([parent, sub, twin])
    const { container } = mount([parent, sub, twin])

    expect(rendered(container)).toEqual(['tip', '└─ sub', 'elsewhere'])
  })

  it('folds a parent and its nested rows together: they do not spend the cap', () => {
    const parent = row('parent', { last_active: 3_000 })
    const sub = row('sub', { last_active: 2_500, parent_session_id: 'parent', source: 'subagent' })
    const other = row('other', { last_active: 2_000 })
    const cap: SessionListCap = { limit: 1, onToggle: noop, showAll: false }

    $sessions.set([parent, sub, other])
    const { container } = mount([parent, sub, other], cap)

    expect(rendered(container)).toEqual(['parent', '└─ sub'])
  })
})
