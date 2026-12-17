// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import { clampPetPoint, loadPetPosition, PET_FEET_DROP_PX, PET_POSITION_KEY } from './pet-bounds'
import { groundTop } from './roam-geometry'

const VIEWPORT = { height: 768, width: 1024 }

describe('clampPetPoint', () => {
  it('keeps the whole visible sprite inside the viewport', () => {
    expect(clampPetPoint(-40, -40, 96, 96, 0, VIEWPORT)).toEqual({ x: 0, y: 0 })
    expect(clampPetPoint(5000, 5000, 96, 96, 0, VIEWPORT)).toEqual({
      x: VIEWPORT.width - 96,
      // Only the transparent foot padding hangs past the bottom edge.
      y: VIEWPORT.height - 96 + PET_FEET_DROP_PX
    })
  })

  it('lets the pet rest on the window floor, where its feet hang past the edge', () => {
    const petH = 96
    const rest = groundTop({ left: 0, right: VIEWPORT.width, y: VIEWPORT.height }, petH)

    // The floor rest line is the clamp's lower bound: a pet already resting
    // there is not pulled up into a fall loop (#167865 review).
    expect(clampPetPoint(120, rest, 96, petH, 0, VIEWPORT).y).toBe(rest)
  })

  it('floors a dropped pet below the window-top drag chrome', () => {
    expect(clampPetPoint(120, -80, 96, 96, 37, VIEWPORT).y).toBe(37)
    expect(clampPetPoint(120, 0, 96, 96, 79, VIEWPORT).y).toBe(79)
    // Already clear of the chrome: untouched apart from the viewport edges.
    expect(clampPetPoint(120, 300, 96, 96, 37, VIEWPORT).y).toBe(300)
  })

  it('prefers the chrome floor in a window too short to hold both bounds', () => {
    expect(clampPetPoint(10, 500, 96, 200, 79, { height: 150, width: 300 }).y).toBe(79)
  })
})

describe('loadPetPosition', () => {
  beforeEach(() => {
    localStorage.clear()
  })

  it('rescues a stored pet parked on the titlebar', () => {
    localStorage.setItem(PET_POSITION_KEY, JSON.stringify({ x: 120, y: 0 }))

    expect(loadPetPosition(37)).toEqual({ x: 120, y: 37 })
  })

  it('ignores malformed or out-of-shape storage', () => {
    localStorage.setItem(PET_POSITION_KEY, '{"x":"nope"}')

    const point = loadPetPosition(37)
    expect(point.y).toBe((window.innerHeight || 600) - 220)
  })
})
