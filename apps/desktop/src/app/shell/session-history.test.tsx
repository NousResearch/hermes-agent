import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $cronSessions, $selectedStoredSessionId, $sessions } from '@/store/session'
import type * as SessionStates from '@/store/session-states'
import { $sessionTiles } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import { ARTIFACTS_ROUTE } from '../routes'

import {
  currentSessionVisit,
  noteSessionVisit,
  replaySessionVisit,
  SESSION_VISIT_STATE_KEY,
  sessionVisitFromState
} from './session-history'

const focusOpenSession = vi.hoisted(() => vi.fn())
const frontWorkspacePane = vi.hoisted(() => vi.fn())
const markSelectionRestore = vi.hoisted(() => vi.fn((_forSessionId?: string) => undefined))
const sessionOwnerOpenable = vi.hoisted(() => vi.fn((_id: string, _owner?: unknown) => true))

vi.mock('@/store/session-states', async importOriginal => ({
  ...(await importOriginal<typeof SessionStates>()),
  focusOpenSession: (id: string, scope?: unknown) => focusOpenSession(id, scope),
  frontWorkspacePane,
  markSelectionRestore,
  sessionOwnerOpenable: (id: string, owner?: unknown) => sessionOwnerOpenable(id, owner)
}))

beforeEach(() => {
  focusOpenSession.mockReset()
  frontWorkspacePane.mockReset()
  markSelectionRestore.mockReset()
  sessionOwnerOpenable.mockReset()
  sessionOwnerOpenable.mockReturnValue(true)
  $selectedStoredSessionId.set(null)
  $sessions.set([])
  $cronSessions.set([])
  $sessionTiles.set([])
  window.history.replaceState(null, '', '/#/A')
})

describe('noteSessionVisit', () => {
  it('records a tab visit as a state-only entry on the live route', () => {
    const navigate = vi.fn()
    window.history.replaceState({ usr: { kept: 'yes' } }, '', '/#/B?profile=work')

    expect(
      noteSessionVisit(
        navigate,
        's1',
        { workspaceMode: 'sessions', ownerRoute: { connectionId: 'local', profile: 'work' } },
        { before: null, focused: 'tile' }
      )
    ).toBe(true)

    expect(navigate).toHaveBeenCalledWith('/B?profile=work', {
      state: {
        kept: 'yes',
        [SESSION_VISIT_STATE_KEY]: {
          sessionId: 's1',
          scope: { ownerRoute: { connectionId: 'local', profile: 'work' }, workspaceMode: 'sessions' }
        }
      }
    })
  })

  it('records a main focus as a plain entry so Back can return to the tab it left', () => {
    const navigate = vi.fn()
    window.history.replaceState(
      {
        usr: {
          [SESSION_VISIT_STATE_KEY]: { sessionId: 'tab-b', scope: { workspaceMode: 'sessions' } },
          kept: 'yes'
        }
      },
      '',
      '/#/A'
    )

    expect(
      noteSessionVisit(navigate, 'A', { workspaceMode: 'sessions' }, { before: 'tab-b', focused: 'main' })
    ).toBe(true)
    expect(navigate).toHaveBeenCalledWith('/A', { state: { kept: 'yes' } })
  })

  it('ignores a main focus on a page (the page entry is what Back returns to)', () => {
    const navigate = vi.fn()
    window.history.replaceState(null, '', `/#${ARTIFACTS_ROUTE}`)

    expect(
      noteSessionVisit(navigate, 'A', { workspaceMode: 'sessions' }, { before: 'tab-b', focused: 'main' })
    ).toBe(false)
    expect(navigate).not.toHaveBeenCalled()
  })

  it('ignores a focus that is not a session tab or main session', () => {
    const navigate = vi.fn()

    expect(noteSessionVisit(navigate, 's1', { workspaceMode: 'sessions' }, { before: null, focused: null })).toBe(
      false
    )
    expect(navigate).not.toHaveBeenCalled()
  })

  it('ignores a re-select of the chat that already has focus', () => {
    const navigate = vi.fn()

    expect(noteSessionVisit(navigate, 's1', { workspaceMode: 'sessions' }, { before: 's1', focused: 'tile' })).toBe(
      false
    )
    expect(noteSessionVisit(navigate, 's1', { workspaceMode: 'sessions' }, { before: 's1', focused: 'main' })).toBe(
      false
    )
    expect(navigate).not.toHaveBeenCalled()
  })

  it('ignores a chat the current entry already names', () => {
    const navigate = vi.fn()
    window.history.replaceState(
      { usr: { [SESSION_VISIT_STATE_KEY]: { sessionId: 's1', scope: { workspaceMode: 'sessions' } } } },
      '',
      '/#/A'
    )

    expect(currentSessionVisit()?.sessionId).toBe('s1')
    expect(noteSessionVisit(navigate, 's1', { workspaceMode: 'sessions' }, { before: 's0', focused: 'tile' })).toBe(
      false
    )
    expect(navigate).not.toHaveBeenCalled()
  })
})

describe('sessionVisitFromState', () => {
  it('rejects anything that is not a visit', () => {
    expect(sessionVisitFromState(null)).toBeNull()
    expect(sessionVisitFromState({})).toBeNull()
    expect(sessionVisitFromState({ [SESSION_VISIT_STATE_KEY]: { sessionId: '' } })).toBeNull()
    expect(sessionVisitFromState({ [SESSION_VISIT_STATE_KEY]: { sessionId: 's', scope: {} } })).toBeNull()
  })
})

describe('replaySessionVisit', () => {
  const visit = { sessionId: 's1', scope: { workspaceMode: 'sessions' as const } }

  it('fronts the tab the visit recorded and scopes selection restore to a changing main route', () => {
    const navigate = vi.fn()
    $selectedStoredSessionId.set('C')
    focusOpenSession.mockReturnValue('tile')

    expect(replaySessionVisit(navigate, visit, '/A')).toBe(true)
    expect(focusOpenSession).toHaveBeenCalledWith('s1', { workspaceMode: 'sessions' })
    expect(markSelectionRestore).toHaveBeenCalledWith('A')
    expect(navigate).not.toHaveBeenCalled()
  })

  it('leaves selection restore unarmed when the underlying main route is already selected', () => {
    const navigate = vi.fn()
    $selectedStoredSessionId.set('A')
    focusOpenSession.mockReturnValue('tile')

    expect(replaySessionVisit(navigate, visit, '/A')).toBe(true)
    expect(focusOpenSession).toHaveBeenCalledWith('s1', { workspaceMode: 'sessions' })
    expect(markSelectionRestore).not.toHaveBeenCalled()
    expect(navigate).not.toHaveBeenCalled()
  })

  it('reopens a closed tab in main when the chat still exists', () => {
    const navigate = vi.fn()
    focusOpenSession.mockReturnValue(null)
    $sessions.set([makeSessionInfo({ id: 's1' })])

    expect(replaySessionVisit(navigate, visit)).toBe(true)
    expect(navigate).toHaveBeenCalledWith('/s1', { replace: true })
    expect(markSelectionRestore).not.toHaveBeenCalled()
  })

  it('finds a closed cron session that is not in the recent slice', () => {
    const navigate = vi.fn()
    focusOpenSession.mockReturnValue(null)
    $cronSessions.set([makeSessionInfo({ id: 's1' })])

    expect(replaySessionVisit(navigate, visit)).toBe(true)
    expect(navigate).toHaveBeenCalledWith('/s1', { replace: true })
  })

  it('carries the replayed owner route into the URL', () => {
    const navigate = vi.fn()
    focusOpenSession.mockReturnValue(null)
    $sessions.set([makeSessionInfo({ id: 's1' })])

    replaySessionVisit(navigate, {
      sessionId: 's1',
      scope: { ownerRoute: { connectionId: 'cloud', profile: 'work' }, workspaceMode: 'sessions' }
    })

    expect(navigate).toHaveBeenCalledWith('/s1?connection=cloud&profile=work', { replace: true })
  })

  it('refuses a chat the current profile cannot open', () => {
    const navigate = vi.fn()
    focusOpenSession.mockReturnValue(null)
    $sessions.set([makeSessionInfo({ id: 's1' })])
    sessionOwnerOpenable.mockReturnValue(false)

    expect(replaySessionVisit(navigate, visit)).toBe(false)
    expect(navigate).not.toHaveBeenCalled()
  })

  it('leaves the view alone when the chat is gone', () => {
    const navigate = vi.fn()
    focusOpenSession.mockReturnValue(null)

    expect(replaySessionVisit(navigate, visit)).toBe(false)
    expect(navigate).not.toHaveBeenCalled()
  })

  it('leaves the view alone while a workspace page covers the chat', () => {
    const navigate = vi.fn()

    expect(replaySessionVisit(navigate, visit, ARTIFACTS_ROUTE)).toBe(false)
    expect(focusOpenSession).not.toHaveBeenCalled()
    expect(navigate).not.toHaveBeenCalled()
  })
})
