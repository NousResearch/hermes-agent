import { describe, expect, it } from 'vitest'

import {
  areaIndexFor,
  CROSS_CHANCE,
  isWithin,
  neighboursOf,
  petBoundsIn,
  planHop,
  planStroll,
  type Rect,
  ROAM_EDGE_MARGIN,
  roamAreasFor
} from './roam-desktop'

const PET_W = 64
const PET_H = 68

// Two side-by-side 1920x1040 work areas (taskbar excluded), the left one on
// negative x like a secondary monitor placed left of the primary.
const LEFT: Rect = { x: -1920, y: 0, width: 1920, height: 1040 }
const RIGHT: Rect = { x: 0, y: 0, width: 1920, height: 1040 }
// Stacked monitor above, offset vertically (different resolution).
const ABOVE: Rect = { x: 200, y: -900, width: 1280, height: 900 }

const seq = (...values: number[]) => {
  let i = 0

  return () => values[Math.min(i++, values.length - 1)]
}

describe('petBoundsIn / desktop boundaries', () => {
  it('lets the pet reach every corner and edge of a work area (only the tiny roam margin remains)', () => {
    const b = petBoundsIn(RIGHT, PET_W, PET_H)

    expect(b.minX).toBe(ROAM_EDGE_MARGIN)
    expect(b.minY).toBe(ROAM_EDGE_MARGIN)
    expect(b.maxX + PET_W).toBe(1920 - ROAM_EDGE_MARGIN)
    expect(b.maxY + PET_H).toBe(1040 - ROAM_EDGE_MARGIN)
  })

  it('works in negative multi-monitor coordinates', () => {
    const b = petBoundsIn(LEFT, PET_W, PET_H)

    expect(b.minX).toBe(-1920 + ROAM_EDGE_MARGIN)
    expect(b.maxX).toBe(-ROAM_EDGE_MARGIN - PET_W)
  })

  it('never produces an inverted range for an area smaller than the pet', () => {
    const b = petBoundsIn({ x: 0, y: 0, width: 10, height: 10 }, PET_W, PET_H)

    expect(b.maxX).toBeGreaterThanOrEqual(b.minX)
    expect(b.maxY).toBeGreaterThanOrEqual(b.minY)
  })
})

describe('areaIndexFor', () => {
  it('picks the monitor containing the pet centre', () => {
    expect(areaIndexFor([LEFT, RIGHT], { x: -500, y: 100 }, PET_W, PET_H)).toBe(0)
    expect(areaIndexFor([LEFT, RIGHT], { x: 500, y: 100 }, PET_W, PET_H)).toBe(1)
  })

  it('snaps a stale position (unplugged monitor) to the nearest remaining one', () => {
    expect(areaIndexFor([RIGHT], { x: -5000, y: 100 }, PET_W, PET_H)).toBe(0)
    expect(areaIndexFor([], { x: 0, y: 0 }, PET_W, PET_H)).toBe(-1)
  })
})

describe('roamAreasFor — scope selects the wanderable rectangles', () => {
  const host = { bounds: { x: 100, y: 80, width: 1000, height: 700 }, minimized: false, visible: true }
  const info = { displays: [{ workArea: LEFT }, { workArea: RIGHT }], host }

  it('desktop scope = every monitor work area', () => {
    expect(roamAreasFor('desktop', info, null)).toEqual([LEFT, RIGHT])
  })

  it('window scope = only the Hermes window rect, never the screen', () => {
    expect(roamAreasFor('window', info, RIGHT)).toEqual([host.bounds])
  })

  it('window scope pauses (no areas) while Hermes is minimized, hidden or gone — and never falls back to the screen', () => {
    expect(roamAreasFor('window', { ...info, host: { ...host, minimized: true } }, RIGHT)).toEqual([])
    expect(roamAreasFor('window', { ...info, host: { ...host, visible: false } }, RIGHT)).toEqual([])
    expect(roamAreasFor('window', { displays: info.displays, host: null }, RIGHT)).toEqual([])
    expect(roamAreasFor('window', null, RIGHT)).toEqual([])
  })

  it('window scope tracks a moved/resized window on the next read', () => {
    const moved = { ...info, host: { ...host, bounds: { x: 400, y: 300, width: 600, height: 400 } } }

    expect(roamAreasFor('window', moved, null)).toEqual([{ x: 400, y: 300, width: 600, height: 400 }])
  })

  it('desktop scope degrades to the overlay monitor when main reports no displays', () => {
    expect(roamAreasFor('desktop', null, RIGHT)).toEqual([RIGHT])
    expect(roamAreasFor('desktop', null, null)).toEqual([])
  })
})

describe('planStroll', () => {
  it('strolls horizontally along the current area, staying inside it', () => {
    const b = petBoundsIn(RIGHT, PET_W, PET_H)

    for (let i = 0; i < 50; i++) {
      const legs = planStroll([RIGHT], { x: 900, y: 500 }, PET_W, PET_H, { allowCross: true })

      for (const leg of legs) {
        expect(leg.kind).toBe('walk') // a single monitor never leaps
        expect(isWithin(leg, b, 0)).toBe(true)
        expect(leg.y).toBe(500)
      }
    }
  })

  it('can walk right up to an edge and a corner', () => {
    const b = petBoundsIn(RIGHT, PET_W, PET_H)
    // rng: 0.1 (< STROLL_TOWARD_ROOM 0.85 -> head to the roomier right side),
    // then 0.999 -> travel the maximum distance to the edge.
    const toEdge = planStroll([RIGHT], { x: b.minX + 100, y: b.maxY }, PET_W, PET_H, {
      allowCross: false,
      rng: seq(0.1, 0.999)
    })

    expect(toEdge).toHaveLength(1)
    expect(toEdge[0].x).toBeGreaterThan(b.maxX - 5)
    expect(toEdge[0].y).toBe(b.maxY) // bottom edge/corner row
  })

  it('returns a pet that was dragged outside every area straight back inside (window-only never escapes)', () => {
    const win: Rect = { x: 300, y: 200, width: 800, height: 600 }
    const b = petBoundsIn(win, PET_W, PET_H)
    const legs = planStroll([win], { x: 2500, y: -400 }, PET_W, PET_H, { allowCross: false })

    expect(legs).toHaveLength(1)
    expect(legs[0].kind).toBe('walk')
    expect(legs[0]).toMatchObject({ x: b.maxX, y: b.minY })
  })

  it('does not plan a stroll shorter than a step', () => {
    const tiny: Rect = { x: 0, y: 0, width: PET_W + 2 * ROAM_EDGE_MARGIN + 4, height: 200 }

    expect(planStroll([tiny], { x: ROAM_EDGE_MARGIN, y: 50 }, PET_W, PET_H, { allowCross: false })).toEqual([])
  })

  it('returns nothing without areas', () => {
    expect(planStroll([], { x: 0, y: 0 }, PET_W, PET_H, { allowCross: true })).toEqual([])
  })

  describe('multi-monitor crossing', () => {
    it('walks to the shared edge then leaps onto the neighbouring monitor (left -> right)', () => {
      const bl = petBoundsIn(LEFT, PET_W, PET_H)
      const br = petBoundsIn(RIGHT, PET_W, PET_H)
      // rng calls: cross-chance (0 < CROSS_CHANCE), neighbour pick, y pick.
      const legs = planStroll([LEFT, RIGHT], { x: -600, y: 400 }, PET_W, PET_H, {
        allowCross: true,
        rng: seq(0, 0, 0.5)
      })

      expect(legs).toHaveLength(2)
      expect(legs[0]).toMatchObject({ kind: 'walk', x: bl.maxX })
      expect(legs[1]).toMatchObject({ kind: 'leap', x: br.minX })
      // Same y on both sides of the seam, inside both monitors' wanderable range.
      expect(legs[0].y).toBe(legs[1].y)
      expect(legs[1].y).toBeGreaterThanOrEqual(br.minY)
      expect(legs[1].y).toBeLessThanOrEqual(br.maxY)
    })

    it('crosses right -> left too', () => {
      const bl = petBoundsIn(LEFT, PET_W, PET_H)
      const br = petBoundsIn(RIGHT, PET_W, PET_H)
      const legs = planStroll([LEFT, RIGHT], { x: 600, y: 400 }, PET_W, PET_H, { allowCross: true, rng: seq(0, 0, 0.5) })

      expect(legs[0]).toMatchObject({ kind: 'walk', x: br.minX })
      expect(legs[1]).toMatchObject({ kind: 'leap', x: bl.maxX })
    })

    it('crosses between vertically stacked monitors', () => {
      const legs = planStroll([RIGHT, ABOVE], { x: 600, y: 500 }, PET_W, PET_H, { allowCross: true, rng: seq(0, 0, 0.5) })

      expect(legs).toHaveLength(2)
      expect(legs[1].kind).toBe('leap')
      expect(legs[1].y).toBeLessThan(0) // landed on the monitor above (negative y)
    })

    it('never crosses when crossing is disallowed (window scope) or the chance roll fails', () => {
      const none = planStroll([LEFT, RIGHT], { x: -600, y: 400 }, PET_W, PET_H, { allowCross: false, rng: seq(0, 0, 0.5) })
      const unlucky = planStroll([LEFT, RIGHT], { x: -600, y: 400 }, PET_W, PET_H, {
        allowCross: true,
        rng: seq(CROSS_CHANCE + 0.01, 0.5)
      })

      expect(none.every(l => l.kind === 'walk')).toBe(true)
      expect(unlucky.every(l => l.kind === 'walk')).toBe(true)
    })

    it('finds no neighbour for monitors that do not touch', () => {
      const far: Rect = { x: 5000, y: 0, width: 1000, height: 800 }

      expect(neighboursOf([RIGHT, far], 0, PET_W, PET_H, () => 0.5)).toEqual([])
    })
  })
})

describe('planHop', () => {
  it('hops within the area, in bounds, and never leaves the Hermes window rect', () => {
    const win: Rect = { x: 300, y: 200, width: 800, height: 600 }
    const b = petBoundsIn(win, PET_W, PET_H)

    for (let i = 0; i < 60; i++) {
      const t = planHop([win], { x: 500, y: 300 }, PET_W, PET_H)

      expect(t).not.toBeNull()
      expect(isWithin(t!, b, 0)).toBe(true)
    }
  })

  it('returns an escaped pet to the area instead of hopping further out', () => {
    const win: Rect = { x: 300, y: 200, width: 800, height: 600 }
    const t = planHop([win], { x: -900, y: 5000 }, PET_W, PET_H)

    expect(isWithin(t!, petBoundsIn(win, PET_W, PET_H), 0)).toBe(true)
  })

  it('is null with no areas', () => {
    expect(planHop([], { x: 0, y: 0 }, PET_W, PET_H)).toBeNull()
  })
})

describe('avatar independence', () => {
  // Frame sizes differ between sheets/scales; planning only needs the pixel size.
  it.each([
    ['small avatar', 40, 44],
    ['default crab-size avatar', 63, 69],
    ['large scaled avatar', 192, 208]
  ])('%s: stays in bounds', (_name, w, h) => {
    const b = petBoundsIn(RIGHT, w, h)

    for (let i = 0; i < 25; i++) {
      for (const leg of planStroll([LEFT, RIGHT], { x: 400, y: 300 }, w, h, { allowCross: true })) {
        const target = areaIndexFor([LEFT, RIGHT], leg, w, h) === 0 ? petBoundsIn(LEFT, w, h) : b

        expect(isWithin(leg, target, 0)).toBe(true)
      }
    }
  })
})
