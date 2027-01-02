import { act, cleanup, render, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { makeSessionInfo } from '@/test/session-info'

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
  vi.restoreAllMocks()
  delete window.document.documentElement.dataset.hermesDesktopHost
  setPlatform('')
  localStorage.clear()

  if (originalScrollIntoView) {
    Element.prototype.scrollIntoView = originalScrollIntoView
  } else {
    Reflect.deleteProperty(Element.prototype, 'scrollIntoView')
  }
})

it('keeps a long snapshot windowed and reveals the highlighted chat when cycling across either end', async () => {
  const { $sessions } = await import('@/store/session')
  const { $switcherIndex, $switcherOpen, $switcherSessions, openOrAdvanceSwitcher } =
    await import('@/store/session-switcher')
  const { SessionSwitcher } = await import('./session-switcher')
  const sessions = Array.from({ length: 1000 }, (_, i) => makeSessionInfo({ id: `s${i}`, title: `Chat ${i}` }))
  $sessions.set(sessions)
  $switcherSessions.set(sessions)
  $switcherIndex.set(0)
  $switcherOpen.set(true)

  // jsdom has no layout. Give the switcher ten visible rows and real scroll events.
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockImplementation(function (this: HTMLElement) {
    return this.classList.contains('overflow-y-auto') ? 400 : 40
  })
  vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockReturnValue(300)
  const view = render(
    <MemoryRouter>
      <style>{'.overflow-y-auto { overflow-y: auto }'}</style>
      <SessionSwitcher />
    </MemoryRouter>
  )
  const first = view.getByText('Chat 0')
  const scroller = first.closest<HTMLElement>('.overflow-y-auto')!

  Object.defineProperty(scroller, 'clientHeight', { value: 400 })
  Object.defineProperty(scroller, 'scrollHeight', { value: sessions.length * 40 })
  const rect = new DOMRect(0, 0, 300, 400)
  scroller.getClientRects = () => Object.assign([rect], { item: () => rect })
  scroller.scrollTo = ((options: ScrollToOptions) => {
    scroller.scrollTop = options.top ?? 0
    queueMicrotask(() => scroller.dispatchEvent(new Event('scroll')))
  }) as typeof scroller.scrollTo

  expect(view.getAllByText(/^Chat \d+$/).length).toBeLessThan(100)
  act(() => void openOrAdvanceSwitcher(-1))
  await waitFor(() => expect(view.getByText('Chat 999')).toBeTruthy())
  expect(view.queryByText('Chat 0')).toBeNull()
  act(() => void openOrAdvanceSwitcher(1))
  await waitFor(() => expect(view.getByText('Chat 0')).toBeTruthy())
  expect(view.queryByText('Chat 999')).toBeNull()
  $sessions.set([])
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
