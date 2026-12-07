import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

/**
 * The single-row composer's one centreline (HADESK-592 class of bug): `+`, the editor, the model
 * and effort pills, the mic split button and the circular voice/send button must all sit on the
 * card's centre. The row is a bottom-aligned grid (`align-items: end`), so a lane only shares that
 * centre while it is the SAME height as the lane the row is sized from: the editor's one-line box.
 * The regression was the editor's scaled line-height (chat-text scale) outgrowing the 36px control
 * lane, which bottom-aligned the shorter model/effort/mic/send lane below the centre.
 *
 * The fix is the group composer's own padding pattern (37575cf), applied to the portal editor:
 * `calc((var(--composer-control-size) - 1lh) / 2)`, so one line plus its padding IS the lane.
 */

const here = dirname(fileURLToPath(import.meta.url))
const CSS = readFileSync(join(here, '../../../redesign/portal-composer.css'), 'utf8')
const TYPE = readFileSync(join(here, '../../../redesign/tokens/type.css'), 'utf8')

/** The declarations of one rule, found by its exact selector. */
function ruleBody(selector: string): string {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const start = CSS.search(new RegExp(`(^|\\n)${escaped} \\{`))

  expect(start, `${selector} exists`).toBeGreaterThan(-1)

  const open = CSS.indexOf('{', start)

  return CSS.slice(open + 1, CSS.indexOf('}', open))
}

const ROOT = ":root[data-shell='portal'] [data-portal-composer]"
const EDITOR = `${ROOT} [data-slot='composer-rich-input']`
const GROWN_EDITOR = `${ROOT} .portal-composer-body[data-expanded] [data-slot='composer-rich-input']`
const GROUP_EDITOR = ":root[data-shell='portal'] [data-room-composer-grid] textarea"

/** A `rem` token's value in CSS pixels (the redesign draws at the browser's 16px root). */
function rem(declaration: RegExp, source: string): number {
  const value = declaration.exec(source)

  expect(value, `token ${declaration} exists`).toBeTruthy()

  return Number.parseFloat(value![1]) * 16
}

const CONTROL_SIZE = rem(/--composer-control-size:\s*([\d.]+)rem;/, ruleBody(ROOT))
const LINE = rem(/--portal-type-composer-line:\s*([\d.]+)rem;/, TYPE)

describe("the single-row composer's one centreline", () => {
  it('sizes the resting editor to the control lane with the group composer’s own padding', () => {
    expect(ruleBody(EDITOR)).toMatch(/padding:\s*calc\(\(var\(--composer-control-size\) - 1lh\) \/ 2\)/)

    // Parity: the group composer reaches one line centred on its row the same way.
    expect(ruleBody(GROUP_EDITOR)).toMatch(/padding:\s*calc\(\(var\(--composer-control-size\) - 1lh\) \/ 2\)/)
    expect(ruleBody(GROUP_EDITOR)).toMatch(/min-height:\s*var\(--composer-control-size\)/)
  })

  // Replicates the geometry the browser resolves: padding = (lane − line) / 2, so
  // line + padding·2 = lane at every chat-text preset — the editor can never outgrow the lane.
  it('keeps one line plus its padding exactly the control lane at every chat-text scale', () => {
    expect(LINE).toBeGreaterThan(0)
    expect(CONTROL_SIZE).toBe(36)

    for (const preset of [90, 100, 110, 125, 150, 175]) {
      const line = LINE * (preset / 110)
      const padding = (CONTROL_SIZE - line) / 2

      expect(padding, `preset ${preset}% leaves a non-negative padding`).toBeGreaterThanOrEqual(0)
      expect(line + 2 * padding, `preset ${preset}%`).toBeCloseTo(CONTROL_SIZE, 5)
    }
  })

  it('drops the resting padding once the editor takes its own grown row', () => {
    expect(ruleBody(GROWN_EDITOR)).toMatch(/padding:\s*4px 2px/)
  })
})
