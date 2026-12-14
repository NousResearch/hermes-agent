import { afterEach, expect, it, vi } from 'vitest'

import type { SessionCreateResponse } from '@/types/hermes'

import { type CreatedSessionView, holdCreatedSessionView } from './publish-created-view'

vi.mock('@/store/session-sync', () => ({ broadcastSessionsChanged: vi.fn() }))

afterEach(() => {
  vi.restoreAllMocks()
})

function held(routeToken = { current: 'new-route' }) {
  const navigate = vi.fn()
  const releaseCreatingSessionGuard = vi.fn()
  const selectedStoredSessionIdRef = { current: 'stored-new' as null | string }
  const pendingCreatedStoredSessionIdRef = { current: 'stored-new' as null | string }
  let settle: { abandon: () => void; publish: () => boolean } | undefined

  const view: CreatedSessionView = {
    created: { session_id: 'rt-new', stored_session_id: 'stored-new' } as SessionCreateResponse,
    stored: 'stored-new',
    capturedRoute: null,
    capturedProfile: undefined,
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
    { getRouteToken: () => routeToken.current, selectedStoredSessionIdRef, pendingCreatedStoredSessionIdRef }
  )

  return { navigate, releaseCreatingSessionGuard, routeToken, selectedStoredSessionIdRef, settle: settle! }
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
  routeMoved.routeToken.current = 'other-route'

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
