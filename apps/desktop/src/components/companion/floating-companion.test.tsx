import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setCompanionInfo } from '@/store/companion'
import { $companionOverlayActive } from '@/store/companion-overlay'
import { $shellChoice } from '@/store/shell-variant'

import { FloatingCompanion } from './floating-companion'
import { COMPANION_POSITION_KEY } from './companion-bounds'

// The companion's gateway/theme plumbing is unrelated to bounds; the sprite is a canvas
// jsdom can't paint, so stand it in with a stable test node.
vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({
  useGatewayRequest: () => ({ requestGateway: vi.fn(async () => null) })
}))
vi.mock('@/themes/context', () => ({ useTheme: () => ({ resolvedMode: 'dark' }) }))
vi.mock('@/components/companion/companion-sprite', () => ({
  CompanionSprite: () => <canvas aria-label="Boba companion" />,
  roamWalkRow: () => ({ mirror: false, row: undefined })
}))

const COMPANION = {
  displayName: 'Boba',
  enabled: true,
  frameH: 208,
  frameW: 192,
  scale: 0.33,
  spritesheetBase64: 'stub'
}

function mount() {
  render(
    <MemoryRouter>
      <FloatingCompanion />
    </MemoryRouter>
  )

  return document.querySelector<HTMLElement>('[data-slot="floating-companion"]')!
}

const storedPosition = () => JSON.parse(localStorage.getItem(COMPANION_POSITION_KEY) ?? 'null') as { x: number; y: number }

describe('FloatingCompanion titlebar rescue', () => {
  beforeEach(() => {
    localStorage.clear()
    $companionOverlayActive.set(false)
    setCompanionInfo(COMPANION)
  })

  afterEach(() => {
    cleanup()
    setCompanionInfo({ enabled: false })
    $shellChoice.set(null)
    localStorage.clear()
    vi.restoreAllMocks()
  })

  it('opts out of native window dragging and rescues a classic titlebar-strand on load', () => {
    $shellChoice.set(false)
    localStorage.setItem(COMPANION_POSITION_KEY, JSON.stringify({ x: 120, y: 0 }))

    const companion = mount()

    // The interactive surface opts out of app-region drag (Electron can still
    // prefer an overlapping native region, so the clamp below is the real fix).
    expect(companion.className).toContain('[-webkit-app-region:no-drag]')
    // 34px classic band + the 3px overlay-header overhang.
    expect(companion.style.top).toBe('37px')
    expect(storedPosition()).toEqual({ x: 120, y: 37 })
  })

  it('rescues a stranded companion below the redesign rail-top drag strip', () => {
    $shellChoice.set(true)
    localStorage.setItem(COMPANION_POSITION_KEY, JSON.stringify({ x: 120, y: 0 }))

    expect(mount().style.top).toBe('79px')
  })

  it('clamps a drag back out of the titlebar instead of starting a window move', () => {
    $shellChoice.set(false)
    localStorage.setItem(COMPANION_POSITION_KEY, JSON.stringify({ x: 100, y: 300 }))

    const companion = mount()
    companion.setPointerCapture = vi.fn()
    companion.releasePointerCapture = vi.fn()
    vi.spyOn(companion, 'getBoundingClientRect').mockReturnValue({
      bottom: 364,
      height: 64,
      left: 100,
      right: 164,
      top: 300,
      width: 64,
      x: 100,
      y: 300,
      toJSON: () => ({})
    } as DOMRect)

    act(() => {
      fireEvent.pointerDown(companion, { clientX: 110, clientY: 310, pointerId: 1 })
      fireEvent.pointerMove(companion, { clientX: 110, clientY: -50, pointerId: 1 })
    })
    expect(companion.style.top).toBe('37px')

    act(() => fireEvent.pointerUp(companion, { clientX: 110, clientY: -50, pointerId: 1 }))
    expect(storedPosition()).toEqual({ x: 100, y: 37 })
  })
})
