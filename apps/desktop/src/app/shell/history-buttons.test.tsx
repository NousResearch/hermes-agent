import { cleanup, fireEvent, render, renderHook, waitFor } from '@testing-library/react'
import { HashRouter, useLocation, useNavigate } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { keybindAction } from '@/lib/keybinds/actions'
import type * as PlatformModule from '@/lib/platform'
import { $shellChoice } from '@/store/shell-variant'

import { $workspaceIsPage, NEW_CHAT_ROUTE } from '../routes'

import { $historyPosition, useMouseHistoryButtons, useTrackHistoryPosition } from './history-position'

const platform = vi.hoisted(() => ({ linux: false }))

vi.mock('@/lib/host-capabilities', () => ({ hostHas: () => true }))
vi.mock('@/lib/platform', async importOriginal => ({
  ...(await importOriginal<typeof PlatformModule>()),
  isLinuxPlatform: () => platform.linux
}))

afterEach(() => {
  cleanup()
  platform.linux = false
  $shellChoice.set(null)
  $workspaceIsPage.set(false)
  $historyPosition.set({ index: 0, last: 0 })
  vi.restoreAllMocks()
})

describe('mouse back/forward buttons', () => {
  it('walk exactly one entry per press in the native window', () => {
    const back = vi.spyOn(window.history, 'back').mockImplementation(() => undefined)
    const forward = vi.spyOn(window.history, 'forward').mockImplementation(() => undefined)
    renderHook(() => useMouseHistoryButtons(true, vi.fn()))

    fireEvent.mouseDown(window.document.body, { button: 3 })
    fireEvent.mouseDown(window.document.body, { button: 4 })
    fireEvent.mouseDown(window.document.body, { button: 0 })

    expect(back).toHaveBeenCalledOnce()
    expect(forward).toHaveBeenCalledOnce()
  })

  it('cancel the release of its own press, so Chromium does not walk the history a second time', () => {
    vi.spyOn(window.history, 'back').mockImplementation(() => undefined)
    renderHook(() => useMouseHistoryButtons(true, vi.fn()))

    fireEvent.mouseDown(window.document.body, { button: 3 })

    expect(fireEvent.mouseUp(window.document.body, { button: 3 })).toBe(false)
    expect(fireEvent.mouseUp(window.document.body, { button: 0 })).toBe(true)
  })

  it('leave the step to Chromium on Linux, which already walks the host history', () => {
    platform.linux = true
    const back = vi.spyOn(window.history, 'back').mockImplementation(() => undefined)
    const forward = vi.spyOn(window.history, 'forward').mockImplementation(() => undefined)
    renderHook(() => useMouseHistoryButtons(true, vi.fn()))

    fireEvent.mouseDown(window.document.body, { button: 3 })
    fireEvent.mouseDown(window.document.body, { button: 4 })

    expect(back).not.toHaveBeenCalled()
    expect(forward).not.toHaveBeenCalled()
    // Chromium's own traversal happens on the release; it must not be cancelled.
    expect(fireEvent.mouseUp(window.document.body, { button: 3 })).toBe(true)
  })

  it.each([true, false])('claims Settings Back on press and release (Linux: %s)', linux => {
    platform.linux = linux
    $shellChoice.set(true)
    const navigate = vi.fn()
    const back = vi.spyOn(window.history, 'back').mockImplementation(() => undefined)
    const { href } = window.location

    try {
      renderHook(() => useMouseHistoryButtons(true, navigate))
      for (const route of ['/settings?tab=billing', '/settings?tab=home']) {
        window.history.replaceState(null, '', `/#${route}`)
        expect(fireEvent.mouseDown(window.document.body, { button: 3 })).toBe(false)
        expect(fireEvent.mouseUp(window.document.body, { button: 3 })).toBe(false)
      }

      expect(navigate).toHaveBeenCalledExactlyOnceWith('/settings', { replace: true })
      expect(back).not.toHaveBeenCalled()
    } finally {
      window.history.replaceState(null, '', href)
    }
  })

  it('leave a press the preview pane already claimed for its own page', () => {
    const back = vi.spyOn(window.history, 'back').mockImplementation(() => undefined)
    renderHook(() => useMouseHistoryButtons(true, vi.fn()))
    const { getByTestId } = render(<aside data-testid="preview" onMouseDown={event => event.preventDefault()} />)

    fireEvent.mouseDown(getByTestId('preview'), { button: 3 })

    expect(back).not.toHaveBeenCalled()
    // The pane took the press, so its release must not also walk the host.
    expect(fireEvent.mouseUp(getByTestId('preview'), { button: 3 })).toBe(false)
  })

  it('take the band Back’s way out of a workspace page with nothing behind it', () => {
    const back = vi.spyOn(window.history, 'back').mockImplementation(() => undefined)
    const navigate = vi.fn()
    $historyPosition.set({ index: 0, last: 0 })
    $workspaceIsPage.set(true)
    renderHook(() => useMouseHistoryButtons(true, navigate))

    fireEvent.mouseDown(window.document.body, { button: 3 })

    expect(navigate).toHaveBeenCalledWith(NEW_CHAT_ROUTE)
    expect(back).not.toHaveBeenCalled()
  })

  it('keeps that fallback on Linux too, where Chromium has nothing to walk', () => {
    platform.linux = true
    const navigate = vi.fn()
    $historyPosition.set({ index: 0, last: 0 })
    $workspaceIsPage.set(true)
    renderHook(() => useMouseHistoryButtons(true, navigate))

    fireEvent.mouseDown(window.document.body, { button: 3 })

    expect(navigate).toHaveBeenCalledWith(NEW_CHAT_ROUTE)
  })

  it('still cancels release after the Linux fallback changes the route', async () => {
    platform.linux = true
    window.history.pushState(null, '', '/#/skills')
    $workspaceIsPage.set(true)

    function Buttons() {
      useMouseHistoryButtons(true, useNavigate())

      return <span>{useLocation().pathname}</span>
    }

    const view = render(
      <HashRouter useTransitions={false}>
        <Buttons />
      </HashRouter>
    )

    fireEvent.mouseDown(window.document.body, { button: 3 })
    await view.findByText(NEW_CHAT_ROUTE)
    expect(fireEvent.mouseUp(window.document.body, { button: 3 })).toBe(false)
  })

  it('do nothing in the classic shell', () => {
    const back = vi.spyOn(window.history, 'back').mockImplementation(() => undefined)
    renderHook(() => useMouseHistoryButtons(false, vi.fn()))

    fireEvent.mouseDown(window.document.body, { button: 3 })

    expect(back).not.toHaveBeenCalled()
  })
})

it('keeps native Back inside Settings without showing the previous page or losing Forward', async () => {
  $shellChoice.set(true)
  const { href } = window.location
  const routes: string[] = []

  function History() {
    useTrackHistoryPosition()
    const { pathname, search } = useLocation()
    routes.push(pathname + search)

    return null
  }

  window.history.replaceState({ idx: 0 }, '', '/#/profiles')
  window.history.pushState({ idx: 1 }, '', '/#/settings?tab=billing')
  window.history.pushState({ idx: 2 }, '', '/#/artifacts')
  const view = render(
    <HashRouter useTransitions={false}>
      <History />
    </HashRouter>
  )

  try {
    window.history.back()
    await waitFor(() => expect(routes.at(-1)).toBe('/settings?tab=billing'))
    window.history.back()
    await waitFor(() => expect(routes.at(-1)).toBe('/settings'))

    const go = vi.spyOn(window.history, 'go')
    window.history.back()
    await waitFor(() => {
      expect(go).toHaveBeenCalledWith(1)
      expect(window.location.hash).toBe('#/settings')
    })
    expect(routes).not.toContain('/profiles')

    window.history.forward()
    await waitFor(() => expect(routes.at(-1)).toBe('/artifacts'))
  } finally {
    view.unmount()
    window.history.replaceState(null, '', href)
  }
})

it('keeps native Back inside Settings from hash-assigned entries when window.navigation is unavailable', async () => {
  $shellChoice.set(true)
  const { href } = window.location
  const routes: string[] = []
  const prevNavigation = (window as Window & { navigation?: unknown }).navigation
  Object.defineProperty(window, 'navigation', { configurable: true, value: undefined, writable: true })

  function History() {
    useTrackHistoryPosition()
    const { pathname, search } = useLocation()
    routes.push(pathname + search)

    return null
  }

  window.history.replaceState({ idx: 0 }, '', '/#/chat')
  window.history.pushState({ idx: 1 }, '', '/#/artifacts')
  const view = render(
    <HashRouter useTransitions={false}>
      <History />
    </HashRouter>
  )

  try {
    await waitFor(() => expect(routes.at(-1)).toBe('/artifacts'))
    window.history.back()
    await waitFor(() => expect(routes.at(-1)).toBe('/chat'))
    // Simulate `openMachinesSettings()` assigning location.hash directly (history.state === null).
    window.history.pushState(null, '', '/#/settings?tab=gateway')
    window.dispatchEvent(new PopStateEvent('popstate'))
    await waitFor(() => expect(routes.at(-1)).toBe('/settings?tab=gateway'))

    window.history.back()
    await waitFor(() => expect(routes.at(-1)).toBe('/settings'))
    expect(window.location.hash).toBe('#/settings')
  } finally {
    view.unmount()
    Object.defineProperty(window, 'navigation', { configurable: true, value: prevNavigation, writable: true })
    window.history.replaceState(null, '', href)
  }
})

describe('Back/Forward shortcuts', () => {
  it('are rows of the shortcut map, in Navigation', () => {
    expect(keybindAction('nav.back')?.category).toBe('navigation')
    expect(keybindAction('nav.forward')?.category).toBe('navigation')
  })
})
