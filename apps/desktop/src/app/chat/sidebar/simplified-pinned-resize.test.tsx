// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ComponentProps, ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ESCAPE_PRIORITY, isTopEscapeLayer } from '@/lib/escape-layers'
import { $portalPinnedSectionHeight, $portalPinnedSectionOpen } from '@/store/agent-sidebar-preferences'

import { SimplifiedPinnedSessions } from './simplified-pinned-sessions'

vi.mock('@/components/ui/tooltip', () => ({
  Tip: ({ children, disabled }: { children: ReactNode; disabled?: boolean }) => (
    <div data-disabled={disabled ? 'true' : 'false'}>{children}</div>
  )
}))

vi.mock('./simplified-session-list', () => ({
  FOCUSED_ELSEWHERE: '\u0000focused-elsewhere',
  SimplifiedSessionList: () => (
    <ul data-testid="pinned-rows">
      <li className="portal-session-row">Chat</li>
    </ul>
  )
}))

type Props = ComponentProps<typeof SimplifiedPinnedSessions>

const saved = () => $portalPinnedSectionHeight.get()

// The Webapp at 125%: a box measures 1.25× its CSS height and the pointer moves in screen pixels.
const SCALE = 1.25
const PINNED_PX = 200
const CAPTION_PX = 32
const ROW_PX = 36
const AGENTS_PX = 300
const AGENTS_FLOOR_PX = 48
const STOP_PX = PINNED_PX + AGENTS_PX - AGENTS_FLOOR_PX

const box = (element: Element | null, props: Record<string, number>) => {
  for (const [key, value] of Object.entries(props)) {
    Object.defineProperty(element, key, { configurable: true, value })
  }
}

const section = () => screen.getByRole('region', { name: 'Pinned' })
const handle = () => screen.getByTestId('portal-pinned-resize')

// Agents' floor as the sidebar's stylesheet sets it: stock until Pinned is sized by hand.
const FLOOR_CSS = `
  [data-slot='agent-section'] { min-height: ${2 * AGENTS_FLOOR_PX}px; }
  [data-slot='pinned-section']:is([data-resized], [data-resizing]) ~ [data-slot='agent-section'] {
    min-height: ${AGENTS_FLOOR_PX}px;
  }
`

/** Pinned beside Agents in the sections column. jsdom has no layout, so each box the strip reads is
 *  declared: Pinned's height, its caption and first row, and Agents with its CSS floor. */
function renderColumn() {
  const view = render(
    <div className="portal-sidebar-sections">
      <style>{FLOOR_CSS}</style>
      <SimplifiedPinnedSessions {...({ sessions: [] } as unknown as Props)} />
      <section data-slot="agent-section" />
    </div>
  )

  const pinned = section()
  const agents = view.container.querySelector<HTMLElement>("[data-slot='agent-section']")!
  const pinnedHeight = () => {
    const explicit = Number.parseFloat(pinned.style.maxHeight)

    return Number.isFinite(explicit) ? explicit : PINNED_PX
  }

  Object.defineProperty(pinned, 'offsetHeight', { configurable: true, get: pinnedHeight })
  Object.defineProperty(pinned, 'offsetWidth', { configurable: true, get: () => 0 })
  pinned.getBoundingClientRect = () => ({ height: pinnedHeight() * SCALE }) as DOMRect
  box(pinned.querySelector('.portal-section-header'), { offsetHeight: CAPTION_PX })
  box(pinned.querySelector('.portal-session-row'), { offsetHeight: ROW_PX })
  Object.defineProperty(agents, 'offsetHeight', {
    configurable: true,
    get: () => Math.max(AGENTS_FLOOR_PX, PINNED_PX + AGENTS_PX - pinnedHeight())
  })

  return view
}

// Frames run when the test says so, the way a browser paints between pointer events.
const frames: FrameRequestCallback[] = []
const paintFrames = () => frames.splice(0).forEach(paint => paint(0))

const press = (clientY: number) => fireEvent.pointerDown(handle(), { button: 0, clientY, pointerId: 1 })

const moveTo = (clientY: number) => {
  fireEvent.pointerMove(window, { clientY, pointerId: 1 })
  paintFrames()
}
const release = () => fireEvent.pointerUp(window, { pointerId: 1 })

describe('Pinned ↔ Agents divider', () => {
  beforeEach(() => {
    $portalPinnedSectionOpen.set(true)
    $portalPinnedSectionHeight.set(null)
    window.document.documentElement.style.setProperty('--browser-ui-scale', String(SCALE))
    frames.length = 0
    vi.stubGlobal('requestAnimationFrame', (paint: FrameRequestCallback) => frames.push(paint))
    vi.stubGlobal('cancelAnimationFrame', vi.fn())
  })

  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
    window.document.documentElement.style.removeProperty('--browser-ui-scale')
    localStorage.clear()
  })

  it('previews the drag in CSS pixels under the UI scale and saves it only on release', () => {
    renderColumn()
    press(100)
    // 50 screen pixels down at 125% are 40 CSS pixels.
    moveTo(150)

    expect(section().style.maxHeight).toBe(`${PINNED_PX + 40}px`)
    expect(saved()).toBeNull()

    release()
    expect(saved()).toBe(PINNED_PX + 40)
  })

  it('holds the edge where it is at the press, while the rules for a hand-sized Pinned take over', () => {
    renderColumn()
    press(100)

    // The stock split may hold Pinned under its cap; without its height held, the edge jumps down.
    expect(section().hasAttribute('data-resizing')).toBe(true)
    expect(section().style.maxHeight).toBe(`${PINNED_PX}px`)

    // Pressed and let go without moving: nothing is sized by hand.
    release()
    expect(section().style.maxHeight).toBe('')
    expect(saved()).toBeNull()
  })

  it('stops where Agents reaches its CSS floor, and the edge turns back at once', () => {
    renderColumn()
    press(100)
    moveTo(2000)
    expect(section().style.maxHeight).toBe(`${STOP_PX}px`)

    moveTo(100 - 10 * SCALE)
    expect(section().style.maxHeight).toBe(`${PINNED_PX - 10}px`)

    moveTo(2000)
    release()
    expect(saved()).toBe(STOP_PX)
  })

  it('never goes above the caption and the first row', () => {
    renderColumn()
    press(500)
    moveTo(0)
    release()

    expect(saved()).toBe(CAPTION_PX + ROW_PX)
  })

  it('owns Escape for the gesture: the edge goes back, a sheet under it stays open, nothing saved', () => {
    renderColumn()

    press(100)
    moveTo(160)
    expect(isTopEscapeLayer(ESCAPE_PRIORITY.sheet)).toBe(false)
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(section().style.maxHeight).toBe('')
    expect(isTopEscapeLayer(ESCAPE_PRIORITY.sheet)).toBe(true)

    press(100)
    moveTo(160)
    fireEvent.pointerCancel(window, { pointerId: 1 })
    expect(section().style.maxHeight).toBe('')

    expect(saved()).toBeNull()
  })

  it('moves 16 CSS pixels per arrow at any scale; Home, End, Delete and double-click', () => {
    renderColumn()
    // jsdom boxes are declared after mount; focus measures them again, as a window resize would.
    fireEvent.focus(handle())
    // From the stock split, End and the separator's maximum already count Agents' resized floor.
    expect(handle().getAttribute('aria-valuenow')).toBe(String(PINNED_PX))
    expect(handle().getAttribute('aria-valuemax')).toBe(String(STOP_PX))
    expect(handle().getAttribute('aria-controls')).toBe(section().id)

    fireEvent.keyDown(handle(), { key: 'End' })
    expect(saved()).toBe(STOP_PX)

    fireEvent.keyDown(handle(), { key: 'ArrowUp' })
    expect(saved()).toBe(STOP_PX - 16)

    fireEvent.keyDown(handle(), { key: 'ArrowUp' })
    expect(saved()).toBe(STOP_PX - 32)

    fireEvent.keyDown(handle(), { key: 'ArrowDown' })
    expect(saved()).toBe(STOP_PX - 16)

    fireEvent.keyDown(handle(), { key: 'End' })
    expect(saved()).toBe(STOP_PX)

    fireEvent.keyDown(handle(), { key: 'Home' })
    expect(saved()).toBe(CAPTION_PX + ROW_PX)

    fireEvent.keyDown(handle(), { key: 'Delete' })
    expect(saved()).toBeNull()

    fireEvent.keyDown(handle(), { key: 'End' })
    fireEvent.doubleClick(handle())
    expect(saved()).toBeNull()
    expect(section().style.maxHeight).toBe('')
  })

  it('stops at Pinned’s own content when the rows run out before Agents does', () => {
    renderColumn()
    box(section().querySelector('.portal-section-scroll'), { scrollHeight: 150 })

    press(100)
    moveTo(2000)

    // Caption plus the rows' scroll height, not the taller Agents floor.
    expect(section().style.maxHeight).toBe(`${CAPTION_PX + 150}px`)
    release()
    expect(saved()).toBe(CAPTION_PX + 150)
  })

  it('Backspace returns to the stock cap the same way Delete does', () => {
    renderColumn()
    fireEvent.focus(handle())
    fireEvent.keyDown(handle(), { key: 'End' })
    expect(saved()).toBe(STOP_PX)

    fireEvent.keyDown(handle(), { key: 'Backspace' })

    expect(saved()).toBeNull()
    expect(section().style.maxHeight).toBe('')
  })

  it('commits the preview when focus leaves the window or the pointer capture is lost', () => {
    renderColumn()

    press(100)
    moveTo(140)
    fireEvent(handle(), new Event('lostpointercapture'))

    const afterCapture = PINNED_PX + (140 - 100) / SCALE
    expect(saved()).toBe(afterCapture)

    press(100)
    moveTo(120)
    fireEvent.blur(window)

    expect(saved()).toBe(afterCapture + (120 - 100) / SCALE)
  })

  it('keeps the sash tooltip shut for the whole drag, including Escape and cancel', () => {
    renderColumn()
    const tip = () => handle().parentElement as HTMLElement
    expect(tip().getAttribute('data-disabled')).toBe('false')

    press(100)
    expect(tip().getAttribute('data-disabled')).toBe('true')

    fireEvent.keyDown(window, { key: 'Escape' })
    expect(tip().getAttribute('data-disabled')).toBe('false')

    press(100)
    expect(tip().getAttribute('data-disabled')).toBe('true')

    fireEvent.pointerCancel(window, { pointerId: 1 })
    expect(tip().getAttribute('data-disabled')).toBe('false')
  })

  it('stands down while Pinned is collapsed, even with a height dragged earlier', () => {
    $portalPinnedSectionHeight.set(320)
    $portalPinnedSectionOpen.set(false)
    render(<SimplifiedPinnedSessions {...({ sessions: [] } as unknown as Props)} />)

    expect(screen.queryByTestId('portal-pinned-resize')).toBeNull()
    expect(section().style.maxHeight).toBe('')
  })
})
