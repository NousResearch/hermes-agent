import { describe, expect, it } from 'vitest'

import { ANNOTATE_CARD_WIDTH } from '@/lib/preview-annotate'

import { placeAnnotateCard } from './preview-annotate-card'

describe('placeAnnotateCard', () => {
  it('sits to the right of the pin instead of past a full-width selection', () => {
    const placed = placeAnnotateCard({
      paneHeight: 640,
      paneWidth: 420,
      rect: { height: 220, width: 400, x: 8, y: 48 }
    })

    expect(placed.left).toBeLessThan(80)
    expect(placed.left).toBeGreaterThan(12)
    expect(placed.top).toBeGreaterThanOrEqual(12)
  })

  it('stays inside the pane when the pin is on the right edge', () => {
    const placed = placeAnnotateCard({
      paneHeight: 400,
      paneWidth: 360,
      rect: { height: 40, width: 80, x: 300, y: 20 }
    })

    expect(placed.left + ANNOTATE_CARD_WIDTH).toBeLessThanOrEqual(360)
    expect(placed.left).toBeGreaterThanOrEqual(12)
    expect(placed.top).toBeGreaterThanOrEqual(12)
  })

  it('keeps a tall Adjust card off the element being adjusted, below it or above it', () => {
    const height = 300
    const covers = (rect: { height: number; y: number }, top: number) =>
      top < rect.y + rect.height && top + height > rect.y

    const high = { height: 110, width: 230, x: 20, y: 150 }
    const low = { height: 40, width: 120, x: 20, y: 560 }

    for (const rect of [high, low]) {
      const placed = placeAnnotateCard({ clearTarget: true, height, paneHeight: 820, paneWidth: 300, rect })

      expect(covers(rect, placed.top)).toBe(false)
      expect(placed.top).toBeGreaterThanOrEqual(12)
      expect(placed.top + height).toBeLessThanOrEqual(820)
    }
  })

  it('bounds the Adjust panel to the room a short pane leaves under the pill', () => {
    const paneHeight = 300
    const placed = placeAnnotateCard({
      clearTarget: true,
      height: 392,
      paneHeight,
      paneWidth: 360,
      rect: { height: 30, width: 80, x: 20, y: 120 }
    })

    expect(placed.top).toBeGreaterThanOrEqual(12)
    expect(placed.top + 44 + 8 + (placed.panelMaxHeight ?? Infinity)).toBeLessThanOrEqual(paneHeight - 12)
  })
})
