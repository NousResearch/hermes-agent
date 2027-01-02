import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { NotificationsSettings } from './notifications-settings'

vi.mock('@/store/notifications', () => ({ notify: vi.fn() }))

const { dataset } = window.document.documentElement
const host = dataset.hermesDesktopHost
const bridge = window.hermesDesktop

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  localStorage.removeItem('hermes.desktop.dockBounce')
  window.hermesDesktop = bridge

  if (host === undefined) {
    delete dataset.hermesDesktopHost
  } else {
    dataset.hermesDesktopHost = host
  }
})

it('on macOS the Dock bounces until opened by default, and each choice travels with the next notification', async () => {
  const send = vi.fn(async () => true)
  window.hermesDesktop = { ...bridge, notify: send } as typeof window.hermesDesktop
  vi.spyOn(window.navigator, 'platform', 'get').mockReturnValue('MacIntel')
  dataset.hermesDesktopHost = 'electron'
  render(
    <MemoryRouter>
      <NotificationsSettings subpage="alerts" />
    </MemoryRouter>
  )
  const dock = within(screen.getByRole('group', { name: 'Bounce Dock icon' }))
  const test = screen.getByRole('button', { name: 'Send test notification' })

  expect(dock.getByRole('button', { pressed: true }).textContent).toBe('Until opened')

  for (const [name, dockBounce] of [
    [null, 'persistent'],
    ['Off', 'off'],
    ['Once', 'once'],
    ['Until opened', 'persistent']
  ] as const) {
    if (name) {
      fireEvent.click(dock.getByRole('button', { name }))
    }

    send.mockClear()
    fireEvent.click(test)
    await waitFor(() => expect(send).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ dockBounce })))
  }
})
