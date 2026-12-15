import { act, cleanup, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() })
}))

beforeEach(() => {
  vi.resetModules()
  localStorage.clear()
  vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Linux x86_64')
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

async function mountKeybinds(archiveSelectedSession = vi.fn()) {
  const { useKeybinds } = await import('./use-keybinds')

  renderHook(
    () =>
      useKeybinds({
        archiveSelectedSession,
        openNewSessionTab: vi.fn(),
        requestGateway: vi.fn(),
        startFreshSession: vi.fn(),
        toggleCommandCenter: vi.fn(),
        toggleSelectedPin: vi.fn()
      }),
    { wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter> }
  )

  // ⌘⇧S / Ctrl+Shift+S: the statusbar toggle's default chord.
  return (key = 'S', repeat = false) => {
    const event = new KeyboardEvent('keydown', {
      bubbles: true,
      cancelable: true,
      code: `Key${key}`,
      ctrlKey: true,
      key,
      repeat,
      shiftKey: true
    })

    act(() => {
      window.document.body.dispatchEvent(event)
    })

    return event
  }
}

it('dispatches the statusbar chord to the active shell without mutating the other shell', async () => {
  const pressToggle = await mountKeybinds()
  const { $portalStatusBarOpen, setPortalStatusBarOpen } = await import('@/store/portal-status-bar')
  const { $statusbarVisible } = await import('@/store/statusbar-prefs')
  const { $shellChoice } = await import('@/store/shell-variant')

  setPortalStatusBarOpen(true)

  // In the redesign, ⌘⇧S toggles the redesign status bar while leaving classic's strip intact.
  expect(pressToggle().defaultPrevented).toBe(true)
  expect($portalStatusBarOpen.get()).toBe(false)
  expect($statusbarVisible.get()).toBe(true)

  act(() => $shellChoice.set(false))

  expect(pressToggle().defaultPrevented).toBe(true)
  expect($statusbarVisible.get()).toBe(false)
})

it('uses a connected hovered row only on opt-in and ignores a held archive chord', async ({ onTestFinished }) => {
  const selected = vi.fn()
  const hovered = vi.fn()
  const press = await mountKeybinds(selected)
  const { setBinding } = await import('@/store/keybinds')
  const { registry } = await import('@/contrib/registry')
  const { setHover, clearHover } = await import('@/app/chat/sidebar/sidebar-actions')
  const el = window.document.body.appendChild(window.document.createElement('div'))
  setBinding('session.archive', ['mod+shift+e'])
  setHover(el, hovered)
  press('E')
  expect(selected).toHaveBeenCalledTimes(1)

  onTestFinished(registry.register({ area: 'sidebar.archive', id: 'row', data: { hover: true } }))
  setHover(el, hovered)
  clearHover(window.document.body)
  expect(press('E').defaultPrevented).toBe(true)
  clearHover(el)
  expect(press('E', true).defaultPrevented).toBe(true)
  expect(hovered).toHaveBeenCalledTimes(1)
  expect(selected).toHaveBeenCalledTimes(1)
  setHover(el, hovered)
  el.remove()
  press('E')
  expect(selected).toHaveBeenCalledTimes(2)
  clearHover(el)
})

it('uses a contributed archive chord only while unclaimed and respects explicit clearing', async () => {
  const selected = vi.fn()
  const press = await mountKeybinds(selected)
  const { bindingsFor, clearBinding, setBinding } = await import('@/store/keybinds')
  const { registry } = await import('@/contrib/registry')
  const offer = () => registry.register({ area: 'sidebar.archive', id: 'offer', data: { shortcut: 'mod+shift+e' } })
  const dispose = offer()
  try {
    expect(bindingsFor('session.archive')).toEqual(['mod+shift+e'])
    press('E')
    expect(selected).toHaveBeenCalledTimes(1)
    setBinding('session.togglePin', ['mod+shift+e'])
    expect(bindingsFor('session.archive')).toEqual([])
    clearBinding('session.togglePin')
  } finally {
    dispose()
  }
  expect(bindingsFor('session.archive')).toEqual([])
  const remove = offer()
  try {
    clearBinding('session.archive')
    expect(bindingsFor('session.archive')).toEqual([])
  } finally {
    remove()
  }
})
