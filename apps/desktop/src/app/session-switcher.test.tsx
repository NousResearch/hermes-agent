import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

const setPlatform = (value: string) => Object.defineProperty(navigator, 'platform', { configurable: true, value })

let originalScrollIntoView: typeof Element.prototype.scrollIntoView | undefined

beforeEach(() => {
  vi.resetModules()
  localStorage.clear()
  originalScrollIntoView = Element.prototype.scrollIntoView
  Element.prototype.scrollIntoView = vi.fn()
})

afterEach(() => {
  cleanup()
  delete window.document.documentElement.dataset.hermesDesktopHost
  setPlatform('')
  localStorage.clear()

  if (originalScrollIntoView) {
    Element.prototype.scrollIntoView = originalScrollIntoView
  } else {
    Reflect.deleteProperty(Element.prototype, 'scrollIntoView')
  }
})

it('hides slot badges when session.slot bindings are unbound in a non-macOS browser tab and renders live combos when bound', async () => {
  setPlatform('Linux x86_64')
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'

  const { $switcherIndex, $switcherOpen, $switcherSessions } = await import('@/store/session-switcher')
  const { setBinding } = await import('@/store/keybinds')
  const { SessionSwitcher } = await import('./session-switcher')

  $switcherSessions.set([{ id: 's1', title: 'Alpha chat' } as never, { id: 's2', title: 'Beta chat' } as never])
  $switcherIndex.set(0)
  $switcherOpen.set(true)

  render(
    <MemoryRouter>
      <SessionSwitcher />
    </MemoryRouter>
  )

  expect(window.document.body.textContent).toContain('Alpha chat')
  expect(window.document.body.textContent).not.toContain('⌃1')
  expect(window.document.body.textContent).not.toContain('Ctrl+1')

  act(() => setBinding('session.slot.1', ['alt+shift+1']))
  expect(window.document.body.textContent).toContain('Alt+Shift+1')
})

it('keeps macOS Control slot badges in a browser tab', async () => {
  setPlatform('MacIntel')
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'

  const { $switcherIndex, $switcherOpen, $switcherSessions } = await import('@/store/session-switcher')
  const { SessionSwitcher } = await import('./session-switcher')

  $switcherSessions.set([{ id: 's1', title: 'Alpha chat' } as never])
  $switcherIndex.set(0)
  $switcherOpen.set(true)

  render(
    <MemoryRouter>
      <SessionSwitcher />
    </MemoryRouter>
  )

  expect(window.document.body.textContent).toContain('⌃1')
})
