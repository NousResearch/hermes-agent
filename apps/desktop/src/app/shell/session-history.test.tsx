import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $sessions } from '@/store/session'
import type * as SessionStates from '@/store/session-states'
import { $sessionTiles } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import { $workspaceIsPage } from '../routes'

import {
  currentSessionVisit,
  noteSessionVisit,
  replaySessionVisit,
  SESSION_VISIT_STATE_KEY,
  sessionVisitFromState
} from './session-history'

const focusOpenSession = vi.hoisted(() => vi.fn())

vi.mock('@/store/session-states', async importOriginal => ({
  ...(await importOriginal<typeof SessionStates>()),
  focusOpenSession: (...args: unknown[]) => focusOpenSession(...args)
}))

beforeEach(() => {
  focusOpenSession.mockReset()
  $sessions.set([])
  $sessionTiles.set([])
  $workspaceIsPage.set(false)
  window.history.replaceState(null, '', '/#/A')
})

describe('noteSessionVisit', () => {
  it('records the chat in a state-only entry on the live route', () => {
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

  it('ignores a focus that is not a session tab', () => {
    const navigate = vi.fn()

    expect(noteSessionVisit(navigate, 's1', { workspaceMode: 'sessions' }, { before: null, focused: null })).toBe(
      false
    )
    expect(noteSessionVisit(navigate, 's1', { workspaceMode: 'sessions' }, { before: null, focused: 'main' })).toBe(
      false
    )
    expect(navigate).not.toHaveBeenCalled()
  })

  it('ignores a re-select of the chat that already has focus', () => {
    const navigate = vi.fn()

    expect(noteSessionVisit(navigate, 's1', { workspaceMode: 'sessions' }, { before: 's1', focused: 'tile' })).toBe(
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

  it('fronts the tab the visit recorded', () => {
    const navigate = vi.fn()
    focusOpenSession.mockReturnValue('tile')

    expect(replaySessionVisit(navigate, visit)).toBe(true)
    expect(focusOpenSession).toHaveBeenCalledWith('s1', { workspaceMode: 'sessions' })
    expect(navigate).not.toHaveBeenCalled()
  })

  it('reopens a closed tab in main when the chat still exists', () => {
    const navigate = vi.fn()
    focusOpenSession.mockReturnValue(null)
    $sessions.set([makeSessionInfo({ id: 's1' })])

    expect(replaySessionVisit(navigate, visit)).toBe(true)
    expect(navigate).toHaveBeenCalledWith('/s1', { replace: true })
  })

  it('leaves the view alone when the chat is gone', () => {
    const navigate = vi.fn()
    focusOpenSession.mockReturnValue(null)

    expect(replaySessionVisit(navigate, visit)).toBe(false)
    expect(navigate).not.toHaveBeenCalled()
  })

  it('leaves the view alone while a workspace page covers the chat', () => {
    const navigate = vi.fn()
    $workspaceIsPage.set(true)

    expect(replaySessionVisit(navigate, visit)).toBe(false)
    expect(focusOpenSession).not.toHaveBeenCalled()
    expect(navigate).not.toHaveBeenCalled()
  })
})
