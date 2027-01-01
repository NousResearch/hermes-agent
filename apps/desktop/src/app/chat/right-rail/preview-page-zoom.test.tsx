import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { openGuestContextMenu } from '@/app/context-menu/store'

import { pageRectInPane } from './preview-page-zoom'
import { PreviewPane } from './preview-pane'

vi.mock('./real-profile-consent-dialog', () => ({ RealProfileConsentDialog: () => null }))
vi.mock('@/app/context-menu/store', async original => ({
  ...(await original<object>()),
  openGuestContextMenu: vi.fn()
}))

const originalDesktop = window.hermesDesktop

beforeEach(() => {
  window.hermesDesktop = { ...originalDesktop, zoom: { factor: () => 1.25 } } as never
})

afterEach(() => {
  cleanup()
  window.hermesDesktop = originalDesktop
})

it('opens the menu at the click and inspects that point, in window pixels', () => {
  const url = 'https://example.com'
  const view = render(<PreviewPane target={{ kind: 'url', label: 'Page', source: url, url }} />)
  const inspectElement = vi.fn()
  const webview = Object.assign(view.container.querySelector('webview')!, { inspectElement })

  // Measured live at a 125% UI scale: window CSS (840, 260) arrives as params (1050, 325).
  act(() => void fireEvent(webview, Object.assign(new Event('context-menu'), { params: { x: 1050, y: 325 } })))

  const [x, y, , guest] = vi.mocked(openGuestContextMenu).mock.calls[0]!
  guest.inspectElement()

  expect([x, y]).toEqual([840, 260])
  // Electron subtracts the guest's offset itself; page coordinates picked <html> every time.
  expect(inspectElement).toHaveBeenCalledWith(1050, 325)
})

it('places what the pane draws over a page by page zoom against the app scale', () => {
  const rect = { height: 40, width: 80, x: 100, y: 200 }

  expect(pageRectInPane(rect, { change: vi.fn(), percent: 100 })).toEqual({ height: 32, width: 64, x: 80, y: 160 })
  expect(pageRectInPane(rect, undefined)).toEqual(rect)
})
