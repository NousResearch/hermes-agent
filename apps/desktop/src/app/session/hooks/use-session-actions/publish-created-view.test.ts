import { afterEach, expect, it, vi } from 'vitest'

import {
  adoptNewSessionDraft,
  clearSessionDraft,
  newSessionDraftAnnouncedFor,
  pendingNewSessionDraftKey,
  rotateFreshDraftKey,
  stashSessionDraft,
  takeSessionDraft
} from '@/store/composer'
import { setActiveSessionId, setSelectedStoredSessionId } from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'
import type { SessionCreateResponse } from '@/types/hermes'

import { sessionRoute } from '../../../routes'

import { type CreatedSessionView, holdCreatedSessionView, publishCreatedSessionView } from './publish-created-view'

vi.mock('@/store/session-sync', () => ({ broadcastSessionsChanged: vi.fn() }))

const keysToClear: string[] = []

afterEach(() => {
  adoptNewSessionDraft(null)
  clearSessionDraft(null)
  clearSessionDraft('stored-new')

  while (keysToClear.length > 0) {
    clearSessionDraft(keysToClear.pop())
  }

  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  clearAllSessionStates()
  rotateFreshDraftKey()
  vi.restoreAllMocks()
})

function held(routeToken = { current: 'new-route' }, startingFreshDraftKey?: string) {
  const navigate = vi.fn()
  const onComposerScopeAssigned = vi.fn()
  const releaseCreatingSessionGuard = vi.fn()
  const selectedStoredSessionIdRef = { current: 'stored-new' as null | string }
  const pendingCreatedStoredSessionIdRef = { current: 'stored-new' as null | string }
  let settle: { abandon: () => void; publish: () => boolean } | undefined

  const view: CreatedSessionView = {
    created: { session_id: 'rt-new', stored_session_id: 'stored-new' } as SessionCreateResponse,
    stored: 'stored-new',
    capturedRoute: null,
    capturedProfile: undefined,
    createOverrides: { onComposerScopeAssigned },
    originFreshDraftKey: startingFreshDraftKey,
    runtimeStartedAt: 1,
    navigate,
    releaseCreatingSessionGuard,
    updateSessionState: vi.fn()
  }

  holdCreatedSessionView(
    view,
    (publish, abandon) => {
      settle = { abandon, publish }
    },
    {
      getRouteToken: () => routeToken.current,
      pendingCreatedStoredSessionIdRef,
      selectedStoredSessionIdRef,
      startingFreshDraftKey
    }
  )

  return { navigate, onComposerScopeAssigned, releaseCreatingSessionGuard, routeToken, selectedStoredSessionIdRef, settle: settle! }
}

it('publishes the held view when route and selection still name the created chat', () => {
  const { navigate, releaseCreatingSessionGuard, settle } = held()

  expect(settle.publish()).toBe(true)
  expect(navigate).toHaveBeenCalledTimes(1)
  expect(releaseCreatingSessionGuard).not.toHaveBeenCalled()
})

// The user picked another chat while the view was held: publishing would navigate back onto the
// chat they just left and re-select it. That choice wins; only the create guard is dropped.
it('abandons instead of publishing once the user has switched chats', () => {
  const routeMoved = held()
  routeMoved.routeToken.current = `${sessionRoute('stored-other')}::`

  expect(routeMoved.settle.publish()).toBe(false)
  expect(routeMoved.navigate).not.toHaveBeenCalled()
  expect(routeMoved.releaseCreatingSessionGuard).toHaveBeenCalledTimes(1)

  const selectionMoved = held()
  selectionMoved.selectedStoredSessionIdRef.current = 'stored-other'

  expect(selectionMoved.settle.publish()).toBe(false)
  expect(selectionMoved.navigate).not.toHaveBeenCalled()

  const aborted = held()
  aborted.settle.abandon()

  expect(aborted.navigate).not.toHaveBeenCalled()
  expect(aborted.releaseCreatingSessionGuard).toHaveBeenCalledTimes(1)
})

// A named chat (`/new <name>`) holds its view across the session.title RPC. When that RPC takes
// longer than the create guard's release timer (3 s), the guard itself navigates to the created
// chat. That is the route arriving where the publication was going anyway, not a user switch: the
// view must still publish so the send's draft scope and recovery copy move onto the new chat.
it('publishes when the create guard itself has already navigated onto the created chat', () => {
  const slowTitle = held({ current: '/:' })
  slowTitle.routeToken.current = `${sessionRoute('stored-new')}::`

  expect(slowTitle.settle.publish()).toBe(true)
  expect(slowTitle.onComposerScopeAssigned).toHaveBeenCalledWith('stored-new')
  expect(slowTitle.releaseCreatingSessionGuard).not.toHaveBeenCalled()
})

it('abandons a held view when the fresh draft key rotated before publication', () => {
  const freshA = rotateFreshDraftKey()
  keysToClear.push(freshA)
  const rotated = held({ current: '/::' }, freshA)

  const freshB = rotateFreshDraftKey()
  keysToClear.push(freshB)

  expect(rotated.settle.publish()).toBe(false)
  expect(rotated.navigate).not.toHaveBeenCalled()
  expect(rotated.releaseCreatingSessionGuard).toHaveBeenCalledTimes(1)
  expect(newSessionDraftAnnouncedFor('stored-new')).toBe(false)
})

it('binds a published announcement to originFreshDraftKey so a newer fresh chat cannot adopt it', () => {
  const freshA = rotateFreshDraftKey()
  keysToClear.push(freshA)
  const freshB = rotateFreshDraftKey()
  keysToClear.push(freshB)
  stashSessionDraft(freshB, 'private in B', [])

  publishCreatedSessionView({
    created: { session_id: 'rt-new', stored_session_id: 'stored-new' } as SessionCreateResponse,
    stored: 'stored-new',
    capturedRoute: null,
    capturedProfile: undefined,
    originFreshDraftKey: freshA,
    runtimeStartedAt: 1,
    navigate: vi.fn(),
    releaseCreatingSessionGuard: vi.fn(),
    updateSessionState: vi.fn()
  })

  expect(newSessionDraftAnnouncedFor('stored-new')).toBe(false)
  expect(pendingNewSessionDraftKey()).toBeNull()
  expect(adoptNewSessionDraft('stored-new', freshB)).toBe(false)
  expect(takeSessionDraft('stored-new').text).toBe('')
  expect(takeSessionDraft(freshB).text).toBe('private in B')
})
