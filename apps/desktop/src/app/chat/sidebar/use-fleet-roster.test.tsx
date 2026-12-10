import { cleanup, renderHook } from '@testing-library/react'
import { act } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import type { DesktopAgentRoster } from '@/global'
import { $fleetRoster, _resetFleetRosterForTests } from '@/store/fleet-roster'
import { keepRoute, keptRouteOpened } from '@/store/gateway-kept-routes'
import { $gatewayState } from '@/store/session'

import { useFleetRoster } from './use-fleet-roster'

afterEach(() => {
  cleanup()
  _resetFleetRosterForTests()
  $gatewayState.set('idle')
  vi.unstubAllGlobals()
})

it('re-enumerates a roster that timed out while the local gateway was still booting', async () => {
  // A cold `gateway ensure` outlives the roster's per-source deadline, so the
  // first enumeration reports This device unreachable. Nothing else refetches
  // it until a window focus, and the rail counted This device as one square.
  const booting: DesktopAgentRoster = {
    agents: [],
    sources: [{ connectionId: 'local', label: 'This device', kind: 'local', reachable: false, error: 'timed out' }]
  }

  const getAgentRoster = vi.fn().mockResolvedValue(booting)
  window.hermesDesktop = { getAgentRoster } as never

  $gatewayState.set('connecting')
  renderHook(() => useFleetRoster(true))
  await act(async () => undefined)
  expect(getAgentRoster).toHaveBeenCalledTimes(1)

  await act(async () => {
    $gatewayState.set('open')
  })

  expect(getAgentRoster).toHaveBeenCalledTimes(2)
})

it('re-enumerates a deferred cloud source the main process reports as ready, past the stale window', async () => {
  // Cold start (#173562): the first pull deferred a Hermes Cloud row because its machine listing
  // had not settled, so only the default agent showed. Once that listing confirms the machine
  // awake, main pushes the invalidation; the pull must bypass the store's stale window or the
  // named bots stay missing until a window focus.
  const deferred: DesktopAgentRoster = {
    agents: [],
    sources: [
      {
        connectionId: 'hermes-cloud',
        label: 'Hermes Cloud',
        kind: 'cloud',
        reachable: false,
        error: 'connect-on-demand'
      }
    ]
  }
  const complete: DesktopAgentRoster = {
    agents: [
      {
        connectionId: 'hermes-cloud',
        connectionKind: 'cloud',
        connectionLabel: 'Hermes Cloud',
        handle: 'default',
        profile: 'default'
      },
      {
        connectionId: 'hermes-cloud',
        connectionKind: 'cloud',
        connectionLabel: 'Hermes Cloud',
        handle: 'night-owl',
        profile: 'night-owl'
      }
    ],
    sources: [{ connectionId: 'hermes-cloud', label: 'Hermes Cloud', kind: 'cloud', reachable: true }]
  }

  let rosterChanged: () => void = () => undefined
  const getAgentRoster = vi.fn().mockResolvedValueOnce(deferred).mockResolvedValue(complete)
  window.hermesDesktop = {
    getAgentRoster,
    onAgentRosterChanged: (callback: () => void) => {
      rosterChanged = callback

      return () => undefined
    }
  } as never

  renderHook(() => useFleetRoster(true))
  await act(async () => undefined)
  expect(getAgentRoster).toHaveBeenCalledTimes(1)
  expect($fleetRoster.get()?.agents).toEqual([])

  await act(async () => {
    rosterChanged()
  })

  expect(getAgentRoster).toHaveBeenCalledTimes(2)
  expect($fleetRoster.get()?.agents.map(agent => agent.profile)).toEqual(['default', 'night-owl'])
})

it('queues one re-enumeration when the roster-ready push lands during the first pull', async () => {
  // The push usually lands while the first `getAgentRoster` is still in flight: the store must
  // queue one more pull after it rather than returning the in-flight (deferred) answer.
  const deferred: DesktopAgentRoster = {
    agents: [],
    sources: [
      {
        connectionId: 'hermes-cloud',
        label: 'Hermes Cloud',
        kind: 'cloud',
        reachable: false,
        error: 'connect-on-demand'
      }
    ]
  }
  const complete: DesktopAgentRoster = {
    agents: [
      {
        connectionId: 'hermes-cloud',
        connectionKind: 'cloud',
        connectionLabel: 'Hermes Cloud',
        handle: 'night-owl',
        profile: 'night-owl'
      }
    ],
    sources: [{ connectionId: 'hermes-cloud', label: 'Hermes Cloud', kind: 'cloud', reachable: true }]
  }

  const first = Promise.withResolvers<DesktopAgentRoster>()
  let rosterChanged: () => void = () => undefined
  const getAgentRoster = vi.fn().mockReturnValueOnce(first.promise).mockResolvedValue(complete)
  window.hermesDesktop = {
    getAgentRoster,
    onAgentRosterChanged: (callback: () => void) => {
      rosterChanged = callback

      return () => undefined
    }
  } as never

  renderHook(() => useFleetRoster(true))
  await act(async () => undefined)
  expect(getAgentRoster).toHaveBeenCalledTimes(1)

  await act(async () => {
    rosterChanged()
  })

  // Still the first pull: nothing new can be asked until it settles.
  expect(getAgentRoster).toHaveBeenCalledTimes(1)

  await act(async () => {
    first.resolve(deferred)
  })
  await act(async () => undefined)

  expect(getAgentRoster).toHaveBeenCalledTimes(2)
  expect($fleetRoster.get()?.agents.map(agent => agent.profile)).toEqual(['night-owl'])
})

it('re-enumerates when a kept gateway opens after the first pull', async () => {
  // With a remote primary, This device is connect-on-demand until the gateway
  // keeper pools it, seconds after the primary's open edge. That roster
  // counts as complete, so only a forced pull gets past the 60s stale window.
  const deferred: DesktopAgentRoster = {
    agents: [],
    sources: [
      { connectionId: 'local', label: 'This device', kind: 'local', reachable: false, error: 'connect-on-demand' }
    ]
  }

  const getAgentRoster = vi.fn().mockResolvedValue(deferred)
  window.hermesDesktop = { getAgentRoster } as never
  const release = keepRoute('local', 'default')

  const { unmount } = renderHook(() => useFleetRoster(true))
  await act(async () => undefined)
  expect(getAgentRoster).toHaveBeenCalledTimes(1)

  await act(async () => keptRouteOpened('local', 'default'))
  expect(getAgentRoster).toHaveBeenCalledTimes(2)

  unmount()
  await act(async () => keptRouteOpened('local', 'default'))
  expect(getAgentRoster).toHaveBeenCalledTimes(2)
  release()
})
