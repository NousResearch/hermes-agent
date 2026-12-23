import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

import {
  collapseDelay,
  expansionDelay,
  outlineDrawPlan,
  PORTAL_DISCLOSURE_MOTION
} from './portal-sidebar-motion'

describe('HADESK-436 disclosure timing', () => {
  it('handles empty and single-row disclosures without dividing by zero', () => {
    expect(expansionDelay(0, 0)).toBe(0)
    expect(expansionDelay(0, 1)).toBe(0)
    expect(collapseDelay(0, 0)).toBe(0)
    expect(collapseDelay(0, 1)).toBe(0)
  })

  it('starts the top row at once and the bottom at the 150ms stagger cap', () => {
    expect(expansionDelay(0, 10)).toBe(0)
    expect(expansionDelay(9, 10)).toBe(150)
    expect(expansionDelay(4, 10)).toBeGreaterThan(0)
    expect(expansionDelay(4, 10)).toBeLessThan(150)
  })

  it('never staggers an expansion beyond 150ms and stays monotonic top to bottom', () => {
    const delays = Array.from({ length: 10 }, (_, index) => expansionDelay(index, 10))

    expect(Math.max(...delays)).toBeLessThanOrEqual(PORTAL_DISCLOSURE_MOTION.expandStaggerMs)

    for (let index = 1; index < delays.length; index++) {
      expect(delays[index]!).toBeGreaterThanOrEqual(delays[index - 1]!)
    }
  })

  it('collapses the bottom row first and the top row last', () => {
    expect(collapseDelay(9, 10)).toBe(0)
    expect(collapseDelay(0, 10)).toBe(90)
    expect(collapseDelay(4, 10)).toBeGreaterThan(0)
    expect(collapseDelay(4, 10)).toBeLessThan(90)
  })

  it('finishes every collapse row by the 190ms container deadline', () => {
    for (let count = 0; count <= 40; count++) {
      for (let index = 0; index < count; index++) {
        expect(collapseDelay(index, count) + PORTAL_DISCLOSURE_MOTION.collapseRowMs).toBeLessThanOrEqual(190)
      }
    }
  })

  it('fades a visible outline for 90ms, resets the offset only at zero opacity, then draws 360ms', () => {
    const { duration, keyframes } = outlineDrawPlan(0.6, '0.4', true)

    expect(duration).toBe(450)
    expect(keyframes[0]).toMatchObject({ opacity: '0.6', strokeDashoffset: '0.4', offset: 0 })
    expect(keyframes[1]).toMatchObject({ opacity: '0', strokeDashoffset: '0.4', offset: 0.2 })
    expect(keyframes[2]).toMatchObject({ opacity: '0', strokeDashoffset: '1', offset: 0.2 })
    expect(keyframes[3]).toMatchObject({ opacity: '.60', strokeDashoffset: '0', offset: 1 })
  })

  it('omits permanent will-change on idle .portal-caret-flip rules', () => {
    const css = readFileSync(resolve(process.cwd(), 'src/app/chat/sidebar/portal/portal-sidebar.css'), 'utf8')
    const match = /(?:^|\n)\.portal-caret-flip\s*\{([^}]*)\}/.exec(css)

    expect(match).not.toBeNull()
    expect(match![1]).toMatch(/(?:^|\n)\s*display:\s*inline-flex;/)
    expect(match![1]).toMatch(/(?:^|\n)\s*transform-origin:\s*center;/)
    expect(match![1]).not.toMatch(/will-change\s*:/)
  })
})
