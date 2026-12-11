import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { installTitlebarBandProperty } from '@/app/shell/use-touch-titlebar'
import type { HermesConnection } from '@/global'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from './dropdown-menu'

// The window geometry a macOS redesign window reports: traffic lights at {x: 11, y: 23} in the 60px
// band, so main publishes 45px of top clearance (23 + 14px cluster + 8px gap).
const MAC_CHROME = { nativeChrome: { end: 0, start: 77, top: 45 }, windowButtonPosition: { x: 11, y: 23 } }

const VIEWPORT = { height: 600, width: 900 }
const TRIGGER = { height: 20, left: 300, top: 480, width: 20 }
const MENU = { height: 540, width: 288 }

beforeAll(() => {
  Element.prototype.hasPointerCapture ??= () => false
  Element.prototype.releasePointerCapture ??= () => undefined
  Element.prototype.scrollIntoView ??= () => undefined
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  $connection.set(null)
  $shellChoice.set(null)
})

/** jsdom has no layout: give the viewport, the kebab trigger and the tall agent menu real boxes so
 *  Floating UI flips the menu above a trigger near the bottom, as it does on a short window. */
const isMenuBox = (el: HTMLElement) =>
  el.getAttribute('role') === 'menu' || el.hasAttribute('data-radix-popper-content-wrapper')

function stageGeometry() {
  const root = window.document.documentElement
  vi.spyOn(root, 'clientWidth', 'get').mockReturnValue(VIEWPORT.width)
  vi.spyOn(root, 'clientHeight', 'get').mockReturnValue(VIEWPORT.height)
  vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockImplementation(function (this: HTMLElement) {
    return isMenuBox(this) ? MENU.width : 0
  })
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockImplementation(function (this: HTMLElement) {
    return isMenuBox(this) ? MENU.height : 0
  })
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
    if (this.dataset.testid === 'kebab') {
      return DOMRect.fromRect({ height: TRIGGER.height, width: TRIGGER.width, x: TRIGGER.left, y: TRIGGER.top })
    }

    if (isMenuBox(this)) {
      return DOMRect.fromRect({ height: MENU.height, width: MENU.width })
    }

    return DOMRect.fromRect()
  })
}

function renderOpenMenu() {
  render(
    <DropdownMenu open>
      <DropdownMenuTrigger data-testid="kebab">Agent actions</DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <DropdownMenuItem>View and manage agent</DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )

  const wrapper = screen.getByRole('menu').parentElement as HTMLElement

  return {
    availableHeight: () => parseFloat(wrapper.style.getPropertyValue('--radix-popper-available-height')),
    side: () => screen.getByRole('menu').getAttribute('data-side')
  }
}

describe('menus keep clear of the window controls (HADESK-636)', () => {
  it('stops a menu flipped above a low sidebar card at the macOS traffic-light band, not the 8px edge', async () => {
    stageGeometry()
    $connection.set({ ...MAC_CHROME, nativeOverlayWidth: 0 } as unknown as HermesConnection)
    const uninstall = installTitlebarBandProperty()

    const menu = renderOpenMenu()

    await waitFor(() => expect(menu.side()).toBe('top'))
    // Room above the trigger once the menu stops 45px from the window top (4px side offset).
    await waitFor(() => expect(menu.availableHeight()).toBe(TRIGGER.top - 4 - MAC_CHROME.nativeChrome.top))
    uninstall()
  })

  it("stops below the redesign's self-drawn Windows/Linux buttons, which span the 48px chat bar", async () => {
    stageGeometry()
    $connection.set({
      customWindowControls: true,
      nativeChrome: { end: 144, start: 0, top: 34 },
      nativeOverlayWidth: 0,
      windowButtonPosition: null
    } as unknown as HermesConnection)
    const uninstall = installTitlebarBandProperty()

    const menu = renderOpenMenu()

    await waitFor(() => expect(menu.side()).toBe('top'))
    // The cluster sits on the workspace card's 6px inset + 1px stroke and is 48px tall: 55px.
    await waitFor(() => expect(menu.availableHeight()).toBe(TRIGGER.top - 4 - 55))
    uninstall()
  })

  it('leaves the classic shell on the plain 8px edge, as on main', async () => {
    stageGeometry()
    $shellChoice.set(false)
    $connection.set({ ...MAC_CHROME, nativeOverlayWidth: 0 } as unknown as HermesConnection)
    const uninstall = installTitlebarBandProperty()

    const menu = renderOpenMenu()

    await waitFor(() => expect(menu.side()).toBe('top'))
    await waitFor(() => expect(menu.availableHeight()).toBe(TRIGGER.top - 4 - 8))
    uninstall()
  })

  it('keeps the plain 8px edge in fullscreen and on the browser host, where no window controls sit', async () => {
    stageGeometry()
    $connection.set({
      nativeChrome: { end: 0, start: 0, top: 0 },
      nativeOverlayWidth: 0
    } as unknown as HermesConnection)
    const uninstall = installTitlebarBandProperty()

    const menu = renderOpenMenu()

    await waitFor(() => expect(menu.side()).toBe('top'))
    await waitFor(() => expect(menu.availableHeight()).toBe(TRIGGER.top - 4 - 8))
    uninstall()
  })
})
