import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

import { GLYPH_SPINNER_FRAME_HEIGHT } from './glyph-spinner'

// The spinner clips its animation strip to a fixed-height window, one frame at
// a time. Braille (U+2800..U+28FF) is drawn by a system fallback face rather
// than the bundled mono, and that face's ink is ~1.33em tall (12px face: 12px
// ascent + 4px descent). The window used to be exactly 1em, so the bottom row
// of dots was cut off — visibly in the run-summary icon and worse in the tool
// row, whose 0.95rem glyph overflows a 0.875rem cell. These assertions pin the
// geometry that a jsdom test cannot lay out.
const CSS = readFileSync(resolve(process.cwd(), 'src/components/ui/glyph-spinner.css'), 'utf8')

function ruleBody(selector: string): string {
  const escaped = selector.replaceAll(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const body = new RegExp(`${escaped}\\s*\\{([^}]*)\\}`).exec(CSS)?.[1]

  if (!body) {
    throw new Error(`glyph-spinner.css has no rule for ${selector}`)
  }

  return body
}

describe('glyph spinner clip window', () => {
  it('clips a window taller than the fallback ink while keeping a 1em layout footprint', () => {
    const viewport = ruleBody('.glyph-spinner')

    expect(parseFloat(GLYPH_SPINNER_FRAME_HEIGHT)).toBeGreaterThan(1.25)
    expect(viewport).toMatch(
      new RegExp(`height:\\s*var\\(--glyph-spinner-frame-height, ${GLYPH_SPINNER_FRAME_HEIGHT}\\)`)
    )
    expect(viewport).toMatch(/margin-block:\s*-0\.25em/)
  })

  it('centres every frame in the same-height box so neither edge clips the dots', () => {
    const frame = ruleBody('.glyph-spinner__frame')

    expect(frame).toMatch(new RegExp(`height:\\s*var\\(--glyph-spinner-frame-height, ${GLYPH_SPINNER_FRAME_HEIGHT}\\)`))
    expect(frame).toMatch(/align-items:\s*center/)
    expect(frame).toMatch(/justify-content:\s*center/)
    expect(frame).toMatch(/overflow:\s*hidden/)
  })

  it('travels by whole frame heights so steps() parks on a centred glyph', () => {
    const keyframes = CSS.slice(CSS.indexOf('@keyframes glyph-spinner-advance'))

    expect(keyframes).toMatch(/var\(--glyph-spinner-frames[^)]*\)\s*\*\s*-1\s*\*\s*var\(--glyph-spinner-frame-height/)
    expect(keyframes).not.toMatch(/-100%/)
  })
})
