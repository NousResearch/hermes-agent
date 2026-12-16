import { cleanup, fireEvent, render, renderHook } from '@testing-library/react'
import { HashRouter, useLocation, useNavigate } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { keybindAction } from '@/lib/keybinds/actions'
import type * as PlatformModule from '@/lib/platform'

import { $workspaceIsPage, NEW_CHAT_ROUTE } from '../routes'

import { $historyPosition, useMouseHistoryButtons } from './history-position'

const platform = vi.hoisted(() => ({ linux: false }))

vi.mock('@/lib/host-capabilities', () => ({ hostHas: () => true }))
vi.mock('@/lib/platform', async importOriginal => ({
  ...(await importOriginal<typeof PlatformModule>()),
  isLinuxPlatform: () => platform.linux
}))

afterEach(() => {
  cleanup()
  platform.linux = false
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

describe('Back/Forward shortcuts', () => {
  it('are rows of the shortcut map, in Navigation', () => {
    expect(keybindAction('nav.back')?.category).toBe('navigation')
    expect(keybindAction('nav.forward')?.category).toBe('navigation')
  })
})
