import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { installTitlebarBandProperty } from '@/app/shell/use-touch-titlebar'
import type { HermesConnection } from '@/global'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from './dropdown-menu'

// The window geometry a macOS redesign window reports: traffic lights at {x: 11, y: 23} in the 60px
// band, so main publishes 45px of top clearance (23 + 14px cluster + 8px gap) over the leading 77px.
const MAC_CHROME = { nativeChrome: { end: 0, start: 77, top: 45 }, windowButtonPosition: { x: 11, y: 23 } }

// The redesign's self-drawn Windows/Linux cluster: the trailing 144px of the window.
const LINUX_CHROME = {
  customWindowControls: true,
  nativeChrome: { end: 144, start: 0, top: 34 },
  windowButtonPosition: null
}

const VIEWPORT = { height: 600, width: 900 }
const MENU = { height: 540, width: 288 }
// A sidebar card's kebab low in the window; the end-aligned menu spans x 32-320, over the lights.
const SIDEBAR_KEBAB = { height: 20, left: 300, top: 480, width: 20 }
// The same kebab near the trailing corner: the menu spans x 592-880, under the Windows/Linux buttons.
const CORNER_KEBAB = { ...SIDEBAR_KEBAB, left: 860 }
// A composer pill mid-window: the menu spans x 332-620, away from either corner.
const MIDDLE_KEBAB = { ...SIDEBAR_KEBAB, left: 600 }

type Box = typeof SIDEBAR_KEBAB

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
 *  Floating UI flips the menu above a trigger near the bottom, as it does on a short window. The
 *  popper wrapper's box follows the translate Floating UI writes on it. */
const isWrapper = (el: HTMLElement) => el.hasAttribute('data-radix-popper-content-wrapper')
const isMenuBox = (el: HTMLElement) => el.getAttribute('role') === 'menu' || isWrapper(el)

/** The wrapper's offset from its translate: px once placed, `translate(0, -200%)` (a box above
 *  the window) while Radix measures. */
function placedAt(el: HTMLElement): { x: number; y: number } {
  const match = /translate\((-?[\d.]+)(?:px)?,\s*(-?[\d.]+)(px|%)\)/.exec(el.style.transform)

  if (!match) {
    return { x: 0, y: 0 }
  }

  const y = Number(match[2])

  return { x: Number(match[1]), y: match[3] === '%' ? (y / 100) * MENU.height : y }
}

function stageGeometry(trigger: Box) {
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
      return DOMRect.fromRect({ height: trigger.height, width: trigger.width, x: trigger.left, y: trigger.top })
    }

    if (isWrapper(this)) {
      return DOMRect.fromRect({ height: MENU.height, width: MENU.width, ...placedAt(this) })
    }

    if (isMenuBox(this)) {
      return DOMRect.fromRect({ height: MENU.height, width: MENU.width })
    }

    return DOMRect.fromRect()
  })
}

async function openMenu(trigger: Box, connection: object) {
  stageGeometry(trigger)
  $connection.set({ nativeOverlayWidth: 0, ...connection } as unknown as HermesConnection)
  const uninstall = installTitlebarBandProperty()

  render(
    <DropdownMenu open>
      <DropdownMenuTrigger data-testid="kebab">Agent actions</DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <DropdownMenuItem>View and manage agent</DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )

  const wrapper = screen.getByRole('menu').parentElement as HTMLElement
  await waitFor(() => expect(screen.getByRole('menu').getAttribute('data-side')).toBe('top'))
  // Let any re-placement land, so an 8px reading is the settled box, not the first frame.
  await new Promise(resolve => setTimeout(resolve, 50))

  return {
    availableHeight: () => parseFloat(wrapper.style.getPropertyValue('--radix-popper-available-height')),
    uninstall
  }
}

/** Room above the trigger when the flipped menu stops `edge` px from the window top (4px offset). */
const roomBelow = (trigger: Box, edge: number) => trigger.top - 4 - edge

describe('menus keep clear of the window controls (HADESK-636)', () => {
  it('stops a menu flipped above a low sidebar card at the macOS traffic-light band, not the 8px edge', async () => {
    const menu = await openMenu(SIDEBAR_KEBAB, MAC_CHROME)

    await waitFor(() => expect(menu.availableHeight()).toBe(roomBelow(SIDEBAR_KEBAB, MAC_CHROME.nativeChrome.top)))
    menu.uninstall()
  })

  it("stops a menu that reaches the trailing corner below the redesign's self-drawn Windows/Linux buttons", async () => {
    const menu = await openMenu(CORNER_KEBAB, LINUX_CHROME)

    // The cluster sits on the workspace card's 6px inset + 1px stroke and is 48px tall: 55px.
    await waitFor(() => expect(menu.availableHeight()).toBe(roomBelow(CORNER_KEBAB, 55)))
    menu.uninstall()
  })

  it('keeps the 8px edge for menus outside the window controls column, so short windows lose no room', async () => {
    const linux = await openMenu(SIDEBAR_KEBAB, LINUX_CHROME)

    await waitFor(() => expect(linux.availableHeight()).toBe(roomBelow(SIDEBAR_KEBAB, 8)))
    linux.uninstall()
    cleanup()
    vi.restoreAllMocks()

    const mac = await openMenu(MIDDLE_KEBAB, MAC_CHROME)

    await waitFor(() => expect(mac.availableHeight()).toBe(roomBelow(MIDDLE_KEBAB, 8)))
    mac.uninstall()
  })

  it('leaves the classic shell on the plain 8px edge, as on main', async () => {
    $shellChoice.set(false)
    const menu = await openMenu(SIDEBAR_KEBAB, MAC_CHROME)

    await waitFor(() => expect(menu.availableHeight()).toBe(roomBelow(SIDEBAR_KEBAB, 8)))
    menu.uninstall()
  })

  it('keeps the plain 8px edge in fullscreen and on the browser host, where no window controls sit', async () => {
    const menu = await openMenu(SIDEBAR_KEBAB, { nativeChrome: { end: 0, start: 0, top: 0 } })

    await waitFor(() => expect(menu.availableHeight()).toBe(roomBelow(SIDEBAR_KEBAB, 8)))
    menu.uninstall()
  })
})
