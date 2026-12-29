import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter, useLocation, useNavigate } from 'react-router'
import { afterEach, expect, it } from 'vitest'

import { useOverlayRouting } from './use-overlay-routing'

let routing: ReturnType<typeof useOverlayRouting>
let navigateTo: (to: string) => void
let path = ''

function Driver() {
  const navigate = useNavigate()
  const location = useLocation()
  routing = useOverlayRouting()
  navigateTo = to => void navigate(to)
  path = `${location.pathname}${location.search}`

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
