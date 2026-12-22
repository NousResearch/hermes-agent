// @vitest-environment node
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

/**
 * The Library's open photo has to show whole. jsdom lays nothing out, so the contract that makes it
 * whole is asserted on the shipped sheet: the photo is fitted by `max-height: 100%`, and a percentage
 * max-height only resolves against a definite containing block — which is exactly what a bounded
 * `minmax(0, 1fr)` track gives it. With an auto track the track first sizes to the photo's natural
 * pixels, the percentage falls back to `auto`, and the photo paints oversized inside its frame: the
 * in-page preview then has to be scrolled to see the rest of the shot, and the full-window overlay
 * clips it with nothing to scroll at all.
 */
// Comments carry prose, not declarations: drop them so a selector's rule is only its own body.
const CSS = readFileSync(join(dirname(fileURLToPath(import.meta.url)), 'library.css'), 'utf8').replace(
  /\/\*[\s\S]*?\*\//g,
  ''
)
const BOUNDED_TRACK = /^minmax\(0,\s*1fr\)$/

/** A track that is definite to the layout: the photo's percentage max-height needs one. */
function expectBoundedTrack(value: string | undefined, track: string) {
  expect(value, track).toBeDefined()
  expect(value, track).toMatch(BOUNDED_TRACK)
}

/** The declarations of the rule whose selector list is exactly `selector` (whitespace-insensitive). */
function declarations(selector: string): Map<string, string> {
  const want = selector.replace(/\s+/g, ' ').trim()

  for (const match of CSS.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    if (match[1].replace(/\s+/g, ' ').trim() === want) {
      const decls = new Map<string, string>()

      for (const decl of match[2].matchAll(/([\w-]+)\s*:\s*([^;]+);/g)) {
        decls.set(decl[1], decl[2].trim())
      }

      return decls
    }
  }

  throw new Error(`No rule for ${selector}`)
}

const stage = declarations('.library-preview-stage')
const imageButton = declarations('.library-preview-image')
const lightboxBody = declarations('.library-lightbox-body')

describe('Library open image fits its frame', () => {
  it('spends the page height the photo preview sits in instead of a fixed frame', () => {
    expect(stage.has('height')).toBe(false)
    expect(stage.get('flex')).toBe('1 1 auto')
    // The floor keeps the stage usable in a short window; the page scrolls below it, not the photo.
    expect(stage.get('min-height')).toBe('18rem')
  })

  it('grows the preview column with the image stage, leaving the markdown preview its own stage', () => {
    expect(declarations('.library-preview:has(> .library-preview-stage)').get('flex')).toBe('1 1 auto')
  })

  it('bounds the stage tracks so the photo max-height has a definite box', () => {
    expectBoundedTrack(stage.get('grid-template-rows'), 'stage rows')
    expectBoundedTrack(stage.get('grid-template-columns'), 'stage columns')
  })

  it('bounds the image button tracks, the photo being a grid item of its own button', () => {
    expectBoundedTrack(imageButton.get('grid-template-rows'), 'image button rows')
    expectBoundedTrack(imageButton.get('grid-template-columns'), 'image button columns')
  })

  it('bounds the full-window lightbox row so a tall photo is not clipped past the window', () => {
    expectBoundedTrack(lightboxBody.get('grid-template-rows'), 'lightbox row')
  })
})
