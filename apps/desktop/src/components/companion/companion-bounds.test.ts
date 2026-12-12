// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import { clampCompanionPoint, loadCompanionPosition, COMPANION_POSITION_KEY } from './companion-bounds'

const VIEWPORT = { height: 768, width: 1024 }

describe('clampCompanionPoint', () => {
  it('keeps the whole sprite inside the viewport', () => {
    expect(clampCompanionPoint(-40, -40, 96, 96, 0, VIEWPORT)).toEqual({ x: 0, y: 0 })
    expect(clampCompanionPoint(5000, 5000, 96, 96, 0, VIEWPORT)).toEqual({
      x: VIEWPORT.width - 96,
      y: VIEWPORT.height - 96
    })
  })

  it('floors a dropped companion below the window-top drag chrome', () => {
    expect(clampCompanionPoint(120, -80, 96, 96, 37, VIEWPORT).y).toBe(37)
    expect(clampCompanionPoint(120, 0, 96, 96, 79, VIEWPORT).y).toBe(79)
    // Already clear of the chrome: untouched apart from the viewport edges.
    expect(clampCompanionPoint(120, 300, 96, 96, 37, VIEWPORT).y).toBe(300)
  })

  it('prefers the chrome floor in a window too short to hold both bounds', () => {
    expect(clampCompanionPoint(10, 500, 96, 200, 79, { height: 150, width: 300 }).y).toBe(79)
  })
})

describe('loadCompanionPosition', () => {
  beforeEach(() => {
    localStorage.clear()
  })

  it('rescues a stored companion parked on the titlebar', () => {
    localStorage.setItem(COMPANION_POSITION_KEY, JSON.stringify({ x: 120, y: 0 }))

    expect(loadCompanionPosition(37)).toEqual({ x: 120, y: 37 })
  })

  it('ignores malformed or out-of-shape storage', () => {
    localStorage.setItem(COMPANION_POSITION_KEY, '{"x":"nope"}')

    const point = loadCompanionPosition(37)
    expect(point.y).toBe((window.innerHeight || 600) - 220)
  })
})
