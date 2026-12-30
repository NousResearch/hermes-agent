import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter, useLocation, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { ROUTES_AREA } from '@/app/routes'
import { registry } from '@/contrib/registry'
import { $activeGatewayProfile } from '@/store/profile'
import { setConnection } from '@/store/session'

import { useOverlayRouting } from './use-overlay-routing'

let routing: ReturnType<typeof useOverlayRouting>
let navigateTo: (to: string) => void
let path = ''

function Driver() {
  const navigate = useNavigate()
  const location = useLocation()
  routing = useOverlayRouting()
  navigateTo = to => void navigate(to)
  path = `${location.pathname}${location.search}${location.hash}`

  return null
}

function mount(initial: string) {
  render(
    <MemoryRouter initialEntries={[initial]}>
      <Driver />
    </MemoryRouter>
  )
}

const go = (to: string) => act(() => navigateTo(to))
const close = () => act(() => void routing.closeOverlayToPreviousRoute())
const closeBoard = () => act(() => void routing.closeContributedRoute())

afterEach(cleanup)

// HADESK-717: Settings' Back returns to the page it was opened from, an overlay page included.
it('closing Settings opened from the Agents page returns to Agents, and Agents keeps its own way back', () => {
  mount('/session-a')
  go('/profiles')
  go('/settings?tab=about')
  close()
  expect(path).toBe('/profiles')

  close()
  expect(path).toBe('/session-a')
})

it('revisiting Settings over Agents never loops: Back runs out to the chat', () => {
  mount('/session-a')
  go('/settings')
  go('/profiles')
  go('/settings?tab=about')
  close()
  expect(path).toBe('/session-a')
})

it('a Settings deep link with nothing before it falls back to a new chat', () => {
  mount('/settings')
  close()
  expect(path).toBe('/')
})

describe('closing contributed routes', () => {
  let unregisterBoard: () => void

  beforeEach(() => {
    setConnection(null)
    $activeGatewayProfile.set('default')
    unregisterBoard = registry.register({
      area: ROUTES_AREA,
      id: 'kanban-close-test',
      data: { path: '/kanban' },
      render: () => null
    })
  })

  afterEach(() => {
    unregisterBoard()
    setConnection(null)
    $activeGatewayProfile.set('default')
  })

  it('returns to the full original route after a settings round trip, without a return loop', () => {
    mount('/conversation?panel=tools#item')
    go('/kanban')
    go('/settings')
    close()
    expect(path).toBe('/kanban')
    closeBoard()
    expect(path).toBe('/conversation?panel=tools#item')
    go('/kanban')
    closeBoard()
    expect(path).toBe('/conversation?panel=tools#item')
  })

  it('skips a previous contributed page if its plugin has unloaded', () => {
    const unregisterPrevious = registry.register({
      area: ROUTES_AREA,
      id: 'previous-page',
      data: { path: '/previous-plugin' },
      render: () => null
    })

    mount('/conversation')
    go('/previous-plugin')
    go('/kanban')
    unregisterPrevious()
    closeBoard()
    expect(path).toBe('/conversation')
  })

  it('returns home when launched directly', () => {
    mount('/kanban')
    closeBoard()
    expect(path).toBe('/')
  })

  it.each(['profile', 'connection'] as const)('discards the return route after a %s switch', scope => {
    mount('/conversation')
    go('/kanban')
    act(() => {
      if (scope === 'profile') {
        $activeGatewayProfile.set('other')
      } else {
        setConnection({
          connectionId: 'other',
          baseUrl: 'https://other.example',
          wsUrl: 'wss://other.example/ws',
          token: '',
          logs: [],
          isFullscreen: false,
          nativeOverlayWidth: 0,
          windowButtonPosition: null
        })
      }
    })
    closeBoard()
    expect(path).toBe('/')
  })
})
