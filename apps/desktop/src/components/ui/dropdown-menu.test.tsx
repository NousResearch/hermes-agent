import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { $touchPointer } from '@/lib/touch-interaction'

import { Dialog, DialogContent } from './dialog'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSearch,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger
} from './dropdown-menu'

// Radix menus use pointer capture and scrollIntoView; jsdom has neither.
beforeAll(() => {
  Element.prototype.hasPointerCapture ??= () => false
  Element.prototype.releasePointerCapture ??= () => undefined
  Element.prototype.scrollIntoView ??= () => undefined
})

afterEach(() => {
  cleanup()
  $touchPointer.set(false)
  vi.useRealTimers()
})

const hover = (element: Element) => fireEvent.pointerMove(element, { pointerType: 'mouse' })
const unhover = (element: Element) => fireEvent.pointerLeave(element, { pointerType: 'mouse' })

function SearchableMenu({ withSearch = true }: { withSearch?: boolean }) {
  return (
    <DropdownMenu open>
      <DropdownMenuContent>
        {withSearch && <DropdownMenuSearch aria-label="Search" />}
        <DropdownMenuItem>Plain row</DropdownMenuItem>
        <DropdownMenuRadioGroup value="a">
          <DropdownMenuRadioItem value="a">Radio row</DropdownMenuRadioItem>
        </DropdownMenuRadioGroup>
        <DropdownMenuSub>
          <DropdownMenuSubTrigger>Sub row</DropdownMenuSubTrigger>
          <DropdownMenuSubContent>
            <DropdownMenuItem>Sub option</DropdownMenuItem>
          </DropdownMenuSubContent>
        </DropdownMenuSub>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

describe('DropdownMenuSearch autofocus', () => {
  it('autofocuses the search input on a fine pointer', () => {
    render(<SearchableMenu />)

    const search = screen.getByRole('textbox', { name: 'Search' })
    expect(search.ownerDocument.activeElement).toBe(search)
  })

  it('skips search autofocus on touch pointers', () => {
    $touchPointer.set(true)
    render(<SearchableMenu />)

    const search = screen.getByRole('textbox', { name: 'Search' })
    expect(search.ownerDocument.activeElement).not.toBe(search)
  })
})

describe('DropdownMenuSearch hover focus', () => {
  it('keeps focus in the search field while the mouse moves over rows (#53980)', () => {
    render(<SearchableMenu />)

    const search = screen.getByRole('textbox', { name: 'Search' })
    search.focus()
    expect(search.ownerDocument.activeElement).toBe(search)

    for (const name of ['Plain row', 'Radio row', 'Sub row']) {
      const row = screen.getByText(name).closest('[role^="menuitem"]')!
      hover(row)
      expect(search.ownerDocument.activeElement).toBe(search)
      unhover(row)
      expect(search.ownerDocument.activeElement).toBe(search)
    }
  })

  it('still highlights the hovered row without taking focus', () => {
    render(<SearchableMenu />)

    screen.getByRole('textbox', { name: 'Search' }).focus()
    const row = screen.getByRole('menuitem', { name: 'Plain row' })

    hover(row)
    expect(row.hasAttribute('data-highlighted')).toBe(true)

    unhover(row)
    expect(row.hasAttribute('data-highlighted')).toBe(false)
  })

  it('opens a hovered submenu and closes it when another row is hovered, without taking focus', () => {
    vi.useFakeTimers()
    render(<SearchableMenu />)

    const search = screen.getByRole('textbox', { name: 'Search' })
    search.focus()

    hover(screen.getByRole('menuitem', { name: 'Sub row' }))
    act(() => vi.advanceTimersByTime(200))

    expect(screen.queryByRole('menuitem', { name: 'Sub option' })).not.toBeNull()
    expect(search.ownerDocument.activeElement).toBe(search)

    hover(screen.getByRole('menuitem', { name: 'Plain row' }))
    act(() => vi.advanceTimersByTime(500))

    expect(screen.queryByRole('menuitem', { name: 'Sub option' })).toBeNull()
    expect(search.ownerDocument.activeElement).toBe(search)
  })

  it('drops a pending submenu hover-open once the user types, so the submenu cannot take the caret', () => {
    vi.useFakeTimers()
    render(<SearchableMenu />)

    const search = screen.getByRole('textbox', { name: 'Search' })
    search.focus()

    hover(screen.getByRole('menuitem', { name: 'Sub row' }))
    fireEvent.keyDown(search, { key: 'g' })
    act(() => vi.advanceTimersByTime(200))

    expect(screen.queryByRole('menuitem', { name: 'Sub option' })).toBeNull()
    expect(search.ownerDocument.activeElement).toBe(search)
  })

  it('keeps Radix hover-to-focus once focus has left the search field', () => {
    render(<SearchableMenu />)

    const row = screen.getByRole('menuitem', { name: 'Plain row' })
    screen.getByRole('menuitemradio', { name: 'Radio row' }).focus()

    hover(row)
    expect(row.ownerDocument.activeElement).toBe(row)
  })

  it('leaves menus without a search field on Radix hover-to-focus', () => {
    render(<SearchableMenu withSearch={false} />)

    const row = screen.getByRole('menuitem', { name: 'Plain row' })

    hover(row)
    expect(row.ownerDocument.activeElement).toBe(row)
  })
})

describe('DropdownMenuSub list scroll', () => {
  it('closes an open submenu when the list holding its row scrolls, not when the submenu scrolls (#158986)', () => {
    vi.useFakeTimers()
    render(
      <DropdownMenu open>
        <DropdownMenuContent>
          <DropdownMenuSearch aria-label="Search" />
          <div data-testid="model-list" style={{ maxHeight: 40, overflowY: 'auto' }}>
            <DropdownMenuSub>
              <DropdownMenuSubTrigger>Model row</DropdownMenuSubTrigger>
              <DropdownMenuSubContent>
                <DropdownMenuItem>Effort</DropdownMenuItem>
              </DropdownMenuSubContent>
            </DropdownMenuSub>
            <DropdownMenuItem>Other model</DropdownMenuItem>
          </div>
        </DropdownMenuContent>
      </DropdownMenu>
    )

    screen.getByRole('textbox', { name: 'Search' }).focus()
    hover(screen.getByRole('menuitem', { name: 'Model row' }))
    act(() => vi.advanceTimersByTime(200))

    const effort = screen.getByRole('menuitem', { name: 'Effort' })
    fireEvent.scroll(effort.closest('[data-slot="dropdown-menu-sub-content"]')!)
    expect(screen.queryByRole('menuitem', { name: 'Effort' })).not.toBeNull()

    fireEvent.scroll(screen.getByTestId('model-list'))
    act(() => vi.advanceTimersByTime(500))
    expect(screen.queryByRole('menuitem', { name: 'Effort' })).toBeNull()
  })

  it('drops a pending hover-open when the list holding its row scrolls before the delay (#158986)', () => {
    vi.useFakeTimers()
    render(
      <DropdownMenu open>
        <DropdownMenuContent>
          <DropdownMenuSearch aria-label="Search" />
          <div data-testid="model-list" style={{ maxHeight: 40, overflowY: 'auto' }}>
            <DropdownMenuSub>
              <DropdownMenuSubTrigger>Model row</DropdownMenuSubTrigger>
              <DropdownMenuSubContent>
                <DropdownMenuItem>Effort</DropdownMenuItem>
              </DropdownMenuSubContent>
            </DropdownMenuSub>
            <DropdownMenuItem>Other model</DropdownMenuItem>
          </div>
        </DropdownMenuContent>
      </DropdownMenu>
    )

    screen.getByRole('textbox', { name: 'Search' }).focus()
    hover(screen.getByRole('menuitem', { name: 'Model row' }))
    act(() => vi.advanceTimersByTime(50))
    fireEvent.scroll(screen.getByTestId('model-list'))
    act(() => vi.advanceTimersByTime(500))

    expect(screen.queryByRole('menuitem', { name: 'Effort' })).toBeNull()
  })
})

describe('DropdownMenuSubContent portal', () => {
  function OpenSubmenu({ portalContainer }: { portalContainer?: HTMLElement | null }) {
    return (
      <DropdownMenu open>
        <DropdownMenuContent portalContainer={portalContainer}>
          <DropdownMenuSub open>
            <DropdownMenuSubTrigger>Model</DropdownMenuSubTrigger>
            <DropdownMenuSubContent>
              <DropdownMenuItem>High</DropdownMenuItem>
            </DropdownMenuSubContent>
          </DropdownMenuSub>
        </DropdownMenuContent>
      </DropdownMenu>
    )
  }

  it('keeps a submenu on the body portal, at z-50, outside a dialog', () => {
    render(<OpenSubmenu />)

    const sub = screen.getByText('High').closest('[data-slot="dropdown-menu-sub-content"]')

    expect(sub).not.toBeNull()
    expect(sub?.closest('[data-slot="dialog-content"]')).toBeNull()
    expect(sub?.ownerDocument.body.contains(sub)).toBe(true)
    expect(sub?.className).toContain('z-50')
    expect(sub?.className).not.toContain('z-(--z-modal-popover)')
  })

  it('portals a submenu into the dialog content and raises it above the parent menu', () => {
    render(
      <Dialog open>
        <DialogContent>
          <OpenSubmenu />
        </DialogContent>
      </Dialog>
    )

    const sub = screen.getByText('High').closest('[data-slot="dropdown-menu-sub-content"]')
    const dialog = screen.getByRole('dialog')
    const menu = screen.getByRole('menuitem', { name: 'Model' }).closest('[data-slot="dropdown-menu-content"]')

    expect(dialog.contains(sub)).toBe(true)
    expect(dialog.contains(menu)).toBe(true)
    expect(sub?.className).toContain('z-(--z-modal-popover)')
    expect((sub as HTMLElement).style.pointerEvents).toBe('auto')
  })

  it('uses the same explicit portal container as the parent menu', () => {
    function Hosted() {
      const [host, setHost] = useState<HTMLDivElement | null>(null)

      return (
        <>
          <div ref={setHost} />
          {host ? <OpenSubmenu portalContainer={host} /> : null}
        </>
      )
    }

    const { container } = render(<Hosted />)

    const sub = screen.getByText('High').closest('[data-slot="dropdown-menu-sub-content"]')
    const menu = screen.getByRole('menuitem', { name: 'Model' }).closest('[data-slot="dropdown-menu-content"]')
    const host = container.firstElementChild

    expect(host?.contains(sub)).toBe(true)
    expect(host?.contains(menu)).toBe(true)
    expect(sub?.className).toContain('z-(--z-modal-popover)')
  })

  it('selects a submenu row inside a dialog without dismissing the parent menu', async () => {
    const onMenuOpenChange = vi.fn()
    const onSelect = vi.fn((event: Event) => event.preventDefault())

    function EffortMenu({ subOpen }: { subOpen: boolean }) {
      return (
        <Dialog open>
          <DialogContent>
            <DropdownMenu onOpenChange={onMenuOpenChange} open>
              <DropdownMenuContent>
                <DropdownMenuSub open={subOpen}>
                  <DropdownMenuSubTrigger>Model</DropdownMenuSubTrigger>
                  <DropdownMenuSubContent>
                    <DropdownMenuItem onSelect={onSelect}>High</DropdownMenuItem>
                  </DropdownMenuSubContent>
                </DropdownMenuSub>
              </DropdownMenuContent>
            </DropdownMenu>
          </DialogContent>
        </Dialog>
      )
    }

    // Open the submenu after the parent menu, as a hover would.
    const { rerender } = render(<EffortMenu subOpen={false} />)
    rerender(<EffortMenu subOpen />)

    // DismissableLayer registers its document pointerdown listener in a
    // setTimeout(0); flush it so an outside press would actually dismiss.
    await act(() => new Promise(resolve => setTimeout(resolve, 10)))

    const row = screen.getByRole('menuitem', { name: 'High' })
    fireEvent.pointerDown(row, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(row, { button: 0, pointerType: 'mouse' })
    fireEvent.click(row)

    expect(onSelect).toHaveBeenCalledTimes(1)
    expect(onMenuOpenChange).not.toHaveBeenCalledWith(false)
  })
})

describe('narrow-viewport horizontal clamping (#166427)', () => {
  const originalInnerWidth = window.innerWidth

  afterEach(() => {
    Object.defineProperty(window, 'innerWidth', { configurable: true, value: originalInnerWidth })
    window.document.documentElement.style.removeProperty('--browser-ui-scale')
  })

  function stubWrapperRect(element: Element, rect: { left: number; width: number }) {
    const wrapper = element.parentElement!
    wrapper.style.transform = `translate(${rect.left}px, 200px)`
    vi.spyOn(wrapper, 'getBoundingClientRect').mockReturnValue({
      bottom: 360,
      height: 160,
      left: rect.left,
      right: rect.left + rect.width,
      toJSON: () => ({}),
      top: 200,
      width: rect.width,
      x: rect.left,
      y: 200
    })

    return wrapper
  }

  it('shifts an off-screen submenu back into a 410px viewport and leaves wide desktop untouched', () => {
    Object.defineProperty(window, 'innerWidth', { configurable: true, value: 410 })

    render(
      <DropdownMenu open>
        <DropdownMenuContent>
          <DropdownMenuSub open>
            <DropdownMenuSubTrigger>Effort</DropdownMenuSubTrigger>
            <DropdownMenuSubContent className="w-52 p-0">
              <DropdownMenuItem>High</DropdownMenuItem>
            </DropdownMenuSubContent>
          </DropdownMenuSub>
        </DropdownMenuContent>
      </DropdownMenu>
    )

    const sub = screen.getByRole('menuitem', { name: 'High' }).closest('[data-slot="dropdown-menu-sub-content"]') as HTMLElement

    // Right overflow (e.g. model-options submenu next to a full-width model menu): [398, 606] -> shift -204px -> [194, 402].
    stubWrapperRect(sub, { left: 398, width: 208 })
    act(() => {
      window.dispatchEvent(new Event('resize'))
    })
    expect(sub.style.left).toBe('-204px')

    // Left overflow (e.g. Effort submenu flipped left of right-aligned `…` menu): [-72, 152] -> shift +80px -> [8, 232].
    stubWrapperRect(sub, { left: -72, width: 224 })
    act(() => {
      window.dispatchEvent(new Event('resize'))
    })
    expect(sub.style.left).toBe('80px')

    // Wide desktop: already inside [8, 1272] -> clears any shift.
    Object.defineProperty(window, 'innerWidth', { configurable: true, value: 1280 })
    stubWrapperRect(sub, { left: 400, width: 208 })
    act(() => {
      window.dispatchEvent(new Event('resize'))
    })
    expect(sub.style.left).toBe('')
  })

  it('clamps submenus under Webapp CSS zoom and caps top-level composer menus to the scaled viewport', () => {
    Object.defineProperty(window, 'innerWidth', { configurable: true, value: 410 })
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.25')

    render(
      <DropdownMenu open>
        <DropdownMenuContent align="end" className="w-52 p-0" side="top">
          <DropdownMenuItem>Medium</DropdownMenuItem>
          <DropdownMenuSub open>
            <DropdownMenuSubTrigger>Effort</DropdownMenuSubTrigger>
            <DropdownMenuSubContent className="w-52 p-0">
              <DropdownMenuItem>Max</DropdownMenuItem>
            </DropdownMenuSubContent>
          </DropdownMenuSub>
        </DropdownMenuContent>
      </DropdownMenu>
    )

    const content = screen.getByRole('menuitem', { name: 'Medium' }).closest('[data-slot="dropdown-menu-content"]') as HTMLElement
    const sub = screen.getByRole('menuitem', { name: 'Max' }).closest('[data-slot="dropdown-menu-sub-content"]') as HTMLElement

    // 410px / 1.25 = 328px layout width -> maxRight = 320px.
    // Screen rect [375, 635] => layout [300, 508] => shift 320 - 508 = -188px.
    stubWrapperRect(sub, { left: 375, width: 260 })
    stubWrapperRect(content, { left: -40, width: 260 })
    act(() => {
      window.dispatchEvent(new Event('resize'))
    })

    expect(sub.style.left).toBe('-188px')
    // Screen rect [-40, 220] => layout [-32, 176] => shift 8 - (-32) = 40px.
    expect(content.style.left).toBe('40px')
    expect(content.className).toContain('max-w-[calc(100vw/var(--browser-ui-scale,1)-1rem)]')
  })

  it('restores caller-owned style.left on unclamp and forwards React 19 callback ref cleanup', () => {
    Object.defineProperty(window, 'innerWidth', { configurable: true, value: 410 })
    const refCleanup = vi.fn()
    const contentRef = { current: null as HTMLDivElement | null }

    const { unmount } = render(
      <DropdownMenu open>
        <DropdownMenuContent ref={contentRef}>
          <DropdownMenuSub open>
            <DropdownMenuSubTrigger>Effort</DropdownMenuSubTrigger>
            <DropdownMenuSubContent
              ref={node => {
                if (node) {
                  return refCleanup
                }
              }}
              style={{ left: 5 }}
            >
              <DropdownMenuItem>High</DropdownMenuItem>
            </DropdownMenuSubContent>
          </DropdownMenuSub>
        </DropdownMenuContent>
      </DropdownMenu>
    )

    const sub = screen.getByRole('menuitem', { name: 'High' }).closest('[data-slot="dropdown-menu-sub-content"]') as HTMLElement
    expect(contentRef.current).toBeInstanceOf(HTMLDivElement)

    stubWrapperRect(sub, { left: 398, width: 208 })
    act(() => {
      window.dispatchEvent(new Event('resize'))
    })
    expect(sub.style.left).toBe('-204px')

    Object.defineProperty(window, 'innerWidth', { configurable: true, value: 1280 })
    stubWrapperRect(sub, { left: 400, width: 208 })
    act(() => {
      window.dispatchEvent(new Event('resize'))
    })
    expect(sub.style.left).toBe('5px')

    unmount()
    expect(refCleanup).toHaveBeenCalledTimes(1)
    expect(contentRef.current).toBeNull()
  })

  it.each([
    // Settled box [1068, 1358] sits inside [8, 1358]: no stale +8px shift from the x=0 start box.
    { expectedLeft: '', settle: 'transitionend', settledLeft: 1068 },
    // Settled box [1100, 1390] overflows maxRight 1366 - 8 = 1358: the shift resumes -> -32px.
    { expectedLeft: '-32px', settle: 'transitionend', settledLeft: 1100 },
    { expectedLeft: '-32px', settle: 'transitioncancel', settledLeft: 1100 },
    // No transition event: the follow-up frame queued by the wrapper's style change re-clamps.
    { expectedLeft: '-32px', settle: 'frame', settledLeft: 1100 }
  ])(
    'waits for a running wrapper transform transition, then clamps on $settle (settled left $settledLeft)',
    async ({ expectedLeft, settle, settledLeft }) => {
      Object.defineProperty(window, 'innerWidth', { configurable: true, value: 1366 })

      render(
        <DropdownMenu open>
          <DropdownMenuContent align="end" side="top">
            <DropdownMenuItem>Compact conversation</DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      )

      const content = screen
        .getByRole('menuitem', { name: 'Compact conversation' })
        .closest('[data-slot="dropdown-menu-content"]') as HTMLElement
      const wrapper = content.parentElement!

      // Simulate Radix flipping `transform` from parked `translate(0px, -200%)` to the real right-edge
      // coordinates while a `transition-duration: 0.01ms` transition keeps getBoundingClientRect() at x=0.
      let transitioning = true
      const rectSpy = vi.spyOn(wrapper, 'getBoundingClientRect').mockReturnValue({
        bottom: -369,
        height: 369,
        left: 0,
        right: 290,
        toJSON: () => ({}),
        top: -738,
        width: 290,
        x: 0,
        y: -738
      })
      Object.defineProperty(wrapper, 'getAnimations', {
        configurable: true,
        value: () =>
          transitioning ? [{ playState: 'running', transitionProperty: 'transform' } as unknown as CSSTransition] : []
      })
      vi.useFakeTimers({ toFake: ['requestAnimationFrame', 'cancelAnimationFrame'] })

      act(() => {
        wrapper.style.transform = `translate(${settledLeft}px, 371px)`
      })
      await act(async () => {
        await Promise.resolve()
      })

      // Must not latch a stale +8px shift from the parked x=0 transition-start box.
      expect(content.style.left).toBe('')

      transitioning = false
      rectSpy.mockReturnValue({
        bottom: 740,
        height: 369,
        left: settledLeft,
        right: settledLeft + 290,
        toJSON: () => ({}),
        top: 371,
        width: 290,
        x: settledLeft,
        y: 371
      })

      act(() => {
        if (settle === 'frame') {
          vi.advanceTimersToNextFrame()
        } else {
          wrapper.dispatchEvent(new Event(settle))
        }
      })

      expect(content.style.left).toBe(expectedLeft)
    }
  )

  it('re-clamps an open menu when Webapp zoom changes and stops listening on unmount', () => {
    Object.defineProperty(window, 'innerWidth', { configurable: true, value: 1366 })
    const bridge = window.hermesDesktop
    let zoomChanged: (() => void) | undefined
    const unsubscribe = vi.fn()
    Object.assign(window, {
      hermesDesktop: {
        zoom: {
          onChanged: (callback: () => void) => {
            zoomChanged = callback

            return unsubscribe
          }
        }
      }
    })

    try {
      const { unmount } = render(
        <DropdownMenu open>
          <DropdownMenuContent align="end" side="top">
            <DropdownMenuItem>Compact conversation</DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      )

      const content = screen
        .getByRole('menuitem', { name: 'Compact conversation' })
        .closest('[data-slot="dropdown-menu-content"]') as HTMLElement

      // 100%: box [1000, 1300] sits inside [8, 1358].
      const wrapper = stubWrapperRect(content, { left: 1000, width: 300 })
      act(() => {
        window.dispatchEvent(new Event('resize'))
      })
      expect(content.style.left).toBe('')

      // 200% with no resize event: 1366 / 2 = 683px layout width -> maxRight 675px. The unmoved
      // 1000px layout offset measures [2000, 2600] on screen => layout [1000, 1300] => shift -625px.
      window.document.documentElement.style.setProperty('--browser-ui-scale', '2')
      vi.spyOn(wrapper, 'getBoundingClientRect').mockReturnValue({
        bottom: 720,
        height: 320,
        left: 2000,
        right: 2600,
        toJSON: () => ({}),
        top: 400,
        width: 600,
        x: 2000,
        y: 400
      })
      act(() => {
        zoomChanged?.()
      })
      expect(content.style.left).toBe('-625px')

      unmount()
      expect(unsubscribe).toHaveBeenCalledTimes(1)
    } finally {
      Object.assign(window, { hermesDesktop: bridge })
    }
  })
})
