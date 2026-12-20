import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setPetInfo, setPetRoamMode } from '@/store/pet'
import { $petChatOpen, $petOverlayActive, popInPet, setPetChatOpen } from '@/store/pet-overlay'
import { resetPetPluginMessages } from '@/store/pet-plugin-messages'
import { $shellChoice } from '@/store/shell-variant'

import { FloatingPet } from './floating-pet'
import { PET_FEET_DROP_PX, PET_POSITION_KEY } from './pet-bounds'
import { DOUBLE_CLICK_WINDOW_MS } from './use-pet-companion'

// The pet's gateway/theme plumbing is unrelated to bounds; the sprite is a canvas
// jsdom can't paint, so stand it in with a stable test node.
vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({
  useGatewayRequest: () => ({ requestGateway: vi.fn(async () => null) })
}))
vi.mock('@/themes/context', () => ({ useTheme: () => ({ resolvedMode: 'dark' }) }))
vi.mock('@/components/pet/pet-sprite', () => ({
  PetSprite: () => <canvas aria-label="Boba pet" />,
  roamWalkRow: () => ({ mirror: false, row: undefined })
}))

const PET = {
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
      <FloatingPet />
    </MemoryRouter>
  )

  // eslint-disable-next-line no-restricted-globals -- mount helper: query the render root for the pet element
  return document.querySelector<HTMLElement>('[data-slot="floating-pet"]')!
}

const storedPosition = () => JSON.parse(localStorage.getItem(PET_POSITION_KEY) ?? 'null') as { x: number; y: number }

// `window.innerWidth/innerHeight` in CSS px — exactly what webFrame zoom changes.
function setViewport(width: number, height: number): void {
  Object.defineProperty(window, 'innerWidth', { configurable: true, value: width })
  Object.defineProperty(window, 'innerHeight', { configurable: true, value: height })
}

const PET_W = 192 * 0.33
const PET_H = 208 * 0.33
const inside = (pet: HTMLElement, width: number, height: number): boolean => {
  const x = Number.parseFloat(pet.style.left)
  const y = Number.parseFloat(pet.style.top)

  // The sprite's transparent foot padding may hang just past the bottom edge so
  // a resting pet's visible feet meet the floor (see `clampPetPoint`).
  return x >= 0 && y >= 0 && x <= width - PET_W + 0.01 && y <= height - PET_H + PET_FEET_DROP_PX + 0.01
}

describe('FloatingPet titlebar rescue', () => {
  beforeEach(() => {
    localStorage.clear()
    $petOverlayActive.set(false)
    setPetInfo(PET)
  })

  afterEach(() => {
    cleanup()
    setPetInfo({ enabled: false })
    $shellChoice.set(null)
    localStorage.clear()
    vi.restoreAllMocks()
  })

  it('opts out of native window dragging and rescues a classic titlebar-strand on load', () => {
    $shellChoice.set(false)
    localStorage.setItem(PET_POSITION_KEY, JSON.stringify({ x: 120, y: 0 }))

    const pet = mount()

    // The interactive surface opts out of app-region drag (Electron can still
    // prefer an overlapping native region, so the clamp below is the real fix).
    expect(pet.className).toContain('[-webkit-app-region:no-drag]')
    // 34px classic band + the 3px overlay-header overhang.
    expect(pet.style.top).toBe('37px')
    expect(storedPosition()).toEqual({ x: 120, y: 37 })
  })

  it('rescues a stranded pet below the redesign rail-top drag strip', () => {
    $shellChoice.set(true)
    localStorage.setItem(PET_POSITION_KEY, JSON.stringify({ x: 120, y: 0 }))

    expect(mount().style.top).toBe('79px')
  })

  it('keeps the pet inside the visible viewport across an Electron zoom-in and restore', () => {
    setViewport(1280, 800)
    localStorage.setItem(PET_POSITION_KEY, JSON.stringify({ x: 1200, y: 700 }))

    const pet = mount()
    expect(inside(pet, 1280, 800)).toBe(true)

    // Ctrl/Cmd +/- (webFrame zoom) shrinks the CSS viewport in place and fires resize.
    setViewport(800, 500)
    act(() => {
      window.dispatchEvent(new Event('resize'))
    })
    expect(inside(pet, 800, 500)).toBe(true)

    // Zooming back out must not strand it past the restored right/bottom edge either.
    setViewport(1600, 1000)
    act(() => {
      window.dispatchEvent(new Event('resize'))
    })
    expect(inside(pet, 1600, 1000)).toBe(true)
  })

  it('clamps in layout pixels, not screen pixels, under Webapp CSS zoom', () => {
    setViewport(1280, 800)
    localStorage.setItem(PET_POSITION_KEY, JSON.stringify({ x: 1200, y: 700 }))
    // Webapp UI scale lives as CSS zoom: `innerWidth` stays 1280 screen px while
    // the fixed-position layout viewport is 1280 / 1.5 CSS px wide.
    globalThis.document.documentElement.style.setProperty('--browser-ui-scale', '1.5')

    try {
      const pet = mount()
      expect(inside(pet, 1280 / 1.5, 800 / 1.5)).toBe(true)

      globalThis.document.documentElement.style.setProperty('--browser-ui-scale', '1')
      act(() => {
        window.dispatchEvent(new Event('resize'))
      })
      expect(inside(pet, 1280, 800)).toBe(true)
    } finally {
      globalThis.document.documentElement.style.removeProperty('--browser-ui-scale')
    }
  })

  it('clamps a drag back out of the titlebar instead of starting a window move', () => {
    $shellChoice.set(false)
    localStorage.setItem(PET_POSITION_KEY, JSON.stringify({ x: 100, y: 300 }))

    const pet = mount()
    pet.setPointerCapture = vi.fn()
    pet.releasePointerCapture = vi.fn()
    vi.spyOn(pet, 'getBoundingClientRect').mockReturnValue({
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
      fireEvent.pointerDown(pet, { clientX: 110, clientY: 310, pointerId: 1 })
      fireEvent.pointerMove(pet, { clientX: 110, clientY: -50, pointerId: 1 })
    })
    expect(pet.style.top).toBe('37px')

    act(() => {
      fireEvent.pointerUp(pet, { clientX: 110, clientY: -50, pointerId: 1 })
    })
    expect(storedPosition()).toEqual({ x: 100, y: 37 })
  })
})

describe('FloatingPet in-window companion & strict Hermes lock', () => {
  beforeEach(() => {
    localStorage.clear()
    $petOverlayActive.set(false)
    setPetRoamMode('window')
    setPetChatOpen(false)
    resetPetPluginMessages()
    setPetInfo(PET)
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
      petOverlay: {
        close: vi.fn(),
        control: vi.fn(),
        onControl: () => () => {},
        open: vi.fn(async () => ({ bounds: null })),
        pushState: vi.fn()
      }
    }
  })

  afterEach(() => {
    cleanup()
    popInPet()
    setPetRoamMode('off')
    setPetChatOpen(false)
    resetPetPluginMessages()
    setPetInfo({ enabled: false })
    $shellChoice.set(null)
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    localStorage.clear()
    vi.restoreAllMocks()
  })

  const clickPet = (pet: HTMLElement, x: number, y: number, extra: Record<string, unknown> = {}) => {
    act(() => {
      fireEvent.pointerDown(pet, { button: 0, clientX: x, clientY: y, pointerId: 1, ...extra })
      fireEvent.pointerUp(pet, { button: 0, clientX: x, clientY: y, pointerId: 1, ...extra })
    })
  }

  it('single, double, rapid, and Shift clicks never pop the pet out of Hermes and never auto-open chat', () => {
    vi.useFakeTimers()

    try {
      const pet = mount()
      pet.setPointerCapture = vi.fn()
      pet.releasePointerCapture = vi.fn()

      // Shift-click must NOT pop the pet out into the desktop overlay.
      clickPet(pet, 110, 310, { shiftKey: true })
      expect($petOverlayActive.get()).toBe(false)

      // Single click → surprise (! + Message Icon + ?), stays inside Hermes, chat stays closed.
      act(() => {
        vi.advanceTimersByTime(DOUBLE_CLICK_WINDOW_MS + 20)
      })
      expect(screen.getByLabelText('Pet surprised expression')).toBeTruthy()
      expect(screen.getByLabelText('Open pet chat')).toBeTruthy()
      expect(screen.getByLabelText('Question mark')).toBeTruthy()
      expect($petChatOpen.get()).toBe(false)
      expect($petOverlayActive.get()).toBe(false)

      // Advance past rapid-click window then double-click → Message Icon only (no ?), no pop-out, no auto-open.
      act(() => {
        vi.advanceTimersByTime(700)
      })
      clickPet(pet, 110, 310)
      clickPet(pet, 110, 310)
      expect(screen.getByLabelText('Open pet chat')).toBeTruthy()
      expect(screen.queryByLabelText('Question mark')).toBeNull()
      expect($petChatOpen.get()).toBe(false)
      expect($petOverlayActive.get()).toBe(false)

      // 3rd rapid click → dizzy expression + Message Icon + Dizzy, still inside Hermes.
      clickPet(pet, 110, 310)
      expect(screen.getByLabelText('Pet dizzy expression')).toBeTruthy()
      expect(screen.getByLabelText('Dizzy symbol')).toBeTruthy()
      expect($petChatOpen.get()).toBe(false)
      expect($petOverlayActive.get()).toBe(false)
    } finally {
      vi.useRealTimers()
    }
  })

  it('opens the adaptive chatbox directly inside Hermes when the Message Icon is clicked', () => {
    const pet = mount()
    pet.setPointerCapture = vi.fn()
    pet.releasePointerCapture = vi.fn()

    // Double-click reveals the Message Icon immediately without popping out.
    clickPet(pet, 110, 310)
    clickPet(pet, 110, 310)
    expect($petOverlayActive.get()).toBe(false)

    act(() => {
      fireEvent.click(screen.getByLabelText('Open pet chat'))
    })

    expect($petChatOpen.get()).toBe(true)
    expect($petOverlayActive.get()).toBe(false)
    expect(screen.getByLabelText('Pet companion chat')).toBeTruthy()

    // Closing settles into a resting cue inside Hermes without popping out.
    act(() => {
      fireEvent.click(screen.getByLabelText('Close pet chat (the pet rests)'))
    })
    expect($petChatOpen.get()).toBe(false)
    expect($petOverlayActive.get()).toBe(false)
    expect(screen.getByText(/resting/i)).toBeTruthy()
  })

  it('moves the pet out ONLY when Settings switches roaming to Desktop, and locks it back in for Hermes window / Off', () => {
    const pet = mount()
    vi.spyOn(pet, 'getBoundingClientRect').mockReturnValue({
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

    expect($petOverlayActive.get()).toBe(false)

    act(() => {
      setPetRoamMode('desktop')
    })
    expect($petOverlayActive.get()).toBe(true)

    act(() => {
      setPetRoamMode('window')
    })
    expect($petOverlayActive.get()).toBe(false)
  })

  it('cancels click expressions after a drag and clamps dragging strictly inside Hermes', () => {
    setViewport(1000, 700)
    localStorage.setItem(PET_POSITION_KEY, JSON.stringify({ x: 100, y: 300 }))

    const pet = mount()
    pet.setPointerCapture = vi.fn()
    pet.releasePointerCapture = vi.fn()
    vi.spyOn(pet, 'getBoundingClientRect').mockReturnValue({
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
      fireEvent.pointerDown(pet, { button: 0, clientX: 110, clientY: 310, pointerId: 1 })
      fireEvent.pointerMove(pet, { button: 0, clientX: 2500, clientY: 310, pointerId: 1 })
      fireEvent.pointerUp(pet, { button: 0, clientX: 2500, clientY: 310, pointerId: 1 })
    })

    expect(inside(pet, 1000, 700)).toBe(true)
    expect($petChatOpen.get()).toBe(false)
    expect($petOverlayActive.get()).toBe(false)
    expect(screen.queryByLabelText('Open pet chat')).toBeNull()
  })
})
