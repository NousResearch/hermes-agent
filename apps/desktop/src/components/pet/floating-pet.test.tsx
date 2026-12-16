import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setPetInfo } from '@/store/pet'
import { $petOverlayActive } from '@/store/pet-overlay'
import { $shellChoice } from '@/store/shell-variant'

import { FloatingPet } from './floating-pet'
import { PET_POSITION_KEY } from './pet-bounds'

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
vi.mock('@/components/pet/pet-vrm', () => ({
  PetVrm: () => <canvas aria-label="VRM pet" />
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

  return document.querySelector<HTMLElement>('[data-slot="floating-pet"]')!
}

const storedPosition = () => JSON.parse(localStorage.getItem(PET_POSITION_KEY) ?? 'null') as { x: number; y: number }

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

    act(() => fireEvent.pointerUp(pet, { clientX: 110, clientY: -50, pointerId: 1 }))
    expect(storedPosition()).toEqual({ x: 100, y: 37 })
  })

  it('keeps a VRM facing forward while dragging and saves its position on lost capture', () => {
    setPetInfo({ enabled: true, renderer: 'vrm', modelRevision: 'test', frameW: 192, frameH: 208, scale: 0.33 })
    const pet = mount()
    pet.setPointerCapture = vi.fn()
    vi.spyOn(pet, 'getBoundingClientRect').mockReturnValue({
      bottom: 364, height: 64, left: 100, right: 164, top: 300, width: 64, x: 100, y: 300, toJSON: () => ({})
    } as DOMRect)

    act(() => {
      fireEvent.pointerDown(pet, { clientX: 110, clientY: 310, pointerId: 1 })
      fireEvent.pointerMove(pet, { clientX: 210, clientY: 350, pointerId: 1 })
      fireEvent.lostPointerCapture(pet, { pointerId: 1 })
    })

    expect(pet.querySelector('canvas')?.parentElement?.style.transform).toBe('none')
    expect(storedPosition()).toEqual({ x: 200, y: 340 })
    expect(pet.style.cursor).toBe('grab')
  })
})
