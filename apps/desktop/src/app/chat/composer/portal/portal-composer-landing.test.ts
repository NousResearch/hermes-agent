import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

/**
 * The centered landing (empty / new chat) is the older, taller composer: a full-width
 * multi-line editor over one action row. A docked conversation keeps the compact
 * single-row pill that grows only when the draft does. These are the CSS contracts
 * behind `data-landing`; the component test proves the marker reaches the DOM.
 */
const here = dirname(fileURLToPath(import.meta.url))
const CSS = readFileSync(join(here, '../../../redesign/portal-composer.css'), 'utf8')

/** Whitespace-normalised CSS: the landing selectors wrap across lines in the source. */
const FLAT = CSS.replace(/\s+/g, ' ')

/** The declarations of one rule, found by its (normalised) exact selector. */
function ruleBody(selector: string): string {
  const start = FLAT.indexOf(`${selector} {`)

  expect(start, `${selector} exists`).toBeGreaterThan(-1)

  const open = FLAT.indexOf('{', start)

  return FLAT.slice(open + 1, FLAT.indexOf('}', open))
}

/** The whole at-rule block whose prelude is `prelude`, brace-balanced. */
function atRule(prelude: string): string {
  const start = FLAT.indexOf(prelude)

  expect(start, `${prelude} exists`).toBeGreaterThan(-1)

  const open = FLAT.indexOf('{', start)
  let depth = 0

  for (let i = open; i < FLAT.length; i += 1) {
    if (FLAT[i] === '{') {
      depth += 1
    } else if (FLAT[i] === '}') {
      depth -= 1

      if (depth === 0) {
        return FLAT.slice(open + 1, i)
      }
    }
  }

  throw new Error(`unbalanced ${prelude}`)
}

const ROOT = ":root[data-shell='portal'] [data-portal-composer]"
const LANDING_MARK = '.portal-composer-body[data-landing]'
const LANDING_BODY = `${ROOT} ${LANDING_MARK}`
const LANDING = `${LANDING_BODY}:not([data-dictating], [data-voice-active])`
const LANDING_SURFACE = `${ROOT}:has(${LANDING_MARK}:not([data-dictating])) [data-slot='composer-surface']`
const LANDING_FIELD = `${LANDING_BODY}:not([data-dictating]) .portal-composer-field`
const LANDING_EDITOR = `${LANDING_BODY}:not([data-dictating]) [data-slot='composer-rich-input']`
const LANDING_PLACEHOLDER = `${LANDING_BODY} .portal-composer-placeholder`
const COMPACT_BODY = `${ROOT} .portal-composer-body`
const GROWN_BODY = `${COMPACT_BODY}[data-expanded]`

const LANDING_BLOCK = atRule('@container chat-stage (min-height: 34rem)')

describe('the centered landing composer', () => {
  it('turns the body into the tall two-row card: full-width editor, then the action row', () => {
    const body = ruleBody(LANDING)

    expect(body).toMatch(
      /grid-template-areas: 'q q q' 'chips chips chips' 'field field field' 'add \. tools'/
    )
    expect(body).toMatch(/grid-template-columns: auto minmax\(0, 1fr\) auto/)
    expect(body).toMatch(/align-items: center/)
    // Empty queued/attachment tracks must not open a gap above the writing area.
    expect(body).toMatch(/row-gap: 0/)
  })

  it('gives the writing area the older card’s breathing room and a transform-free grow', () => {
    const body = ruleBody(LANDING)
    const surface = ruleBody(LANDING_SURFACE)
    const field = ruleBody(LANDING_FIELD)
    const editor = ruleBody(LANDING_EDITOR)

    // 16px card padding, matched to the older taller composer.
    expect(surface).toMatch(/--composer-surface-pad-x: 1rem/)
    expect(surface).toMatch(/--composer-surface-pad-y: 1rem/)
    // The landing must not pin the editor cap: the desktop base sets 15rem/40dvh, and the
    // portrait-phone / virtual-keyboard rules keep their tight cap.
    expect(surface).not.toMatch(/--composer-input-max-height/)
    expect(surface).toMatch(/padding: 0/)

    // Three lines at every chat-text preset: `lh` follows the editor's scaled line-height.
    expect(body).toMatch(/--composer-input-min-height: calc\(3 \* 1lh \+ 1rem\)/)

    // The editor fills the writing row and scrolls internally past its cap.
    expect(editor).toMatch(/min-height: var\(--composer-input-min-height\)/)
    expect(editor).toMatch(/padding: 0\.5rem 0\.25rem/)
    expect(editor).toMatch(/overflow-y: auto/)

    // One crisp 8px rhythm between the writing area and the action row.
    expect(field).toMatch(/margin-block: 0 var\(--portal-space-tight\)/)
    expect(field).toMatch(/min-height: 0/)
    expect(field).toMatch(/padding: 0/)
  })

  it('leaves the editor cap to the base card, so phones and keyboards keep the tight cap', () => {
    const base = ruleBody(`${ROOT} [data-slot='composer-surface']`)

    expect(base).toMatch(/--composer-input-max-height: min\(15rem, 40dvh\)/)
    expect(FLAT).toContain('--composer-input-max-height: var(--composer-input-max-height-tight)')
  })

  it('hands dictation back to the compact strip, not the landing card', () => {
    // Starting dictation drops `data-landing` in the component; the CSS carries the same
    // `:not([data-dictating])` guard on the tall padding and field layout.
    expect(ruleBody(LANDING_SURFACE)).toBeTruthy()
    expect(ruleBody(LANDING_FIELD)).toBeTruthy()
    expect(LANDING_BLOCK).toContain(`${LANDING_MARK}:not([data-dictating])`)
  })

  it('keeps three lines at every chat-text scale because the height is in `lh`', () => {
    // `lh` is the editor's own scaled line-height, so the writing area grows with the
    // 90–175% presets instead of pinning a pixel height that a preset would outgrow.
    expect(ruleBody(LANDING)).toMatch(/--composer-input-min-height: calc\(3 \* 1lh \+ 1rem\)/)

    const compactEditor = ruleBody(`${ROOT} [data-slot='composer-rich-input']`)

    expect(compactEditor).toMatch(
      /font-size: calc\(var\(--portal-type-composer-size\) \* var\(--chat-text-scale-relative, 1\)\)/
    )
    expect(compactEditor).toMatch(
      /line-height: calc\(var\(--portal-type-composer-line\) \* var\(--chat-text-scale-relative, 1\)\)/
    )
  })

  it('keeps the resting prompt on the writing area’s first line', () => {
    const placeholder = ruleBody(LANDING_PLACEHOLDER)

    expect(placeholder).toMatch(/top: 0\.5rem/)
    expect(placeholder).toMatch(/margin-top: 0/)
  })

  it('is the rounded card radius the compact pill already uses', () => {
    const compactSurface = ruleBody(`${ROOT} [data-slot='composer-surface']`)

    expect(compactSurface).toMatch(/border-radius: var\(--portal-radius-composer\)/)
  })

  it('only applies while the landing is actually centered (the 34rem stage contract)', () => {
    // The tall rules live inside the same stage-height query stage.css uses to center the
    // card, so a short viewport that docks it early keeps the compact row.
    expect(LANDING_BLOCK).toContain(LANDING)
    expect(LANDING_BLOCK).toContain(LANDING_SURFACE)
    expect(LANDING_BLOCK).toContain(LANDING_EDITOR)
    // Nothing outside the query paints a landing layout.
    expect(FLAT.replace(LANDING_BLOCK, '')).not.toContain('data-landing')
  })

  it('leaves the docked single-row pill and its grown row byte-for-byte in charge', () => {
    const compact = ruleBody(COMPACT_BODY)
    const grown = ruleBody(GROWN_BODY)

    expect(compact).toMatch(/grid-template-areas: 'q q q' 'chips chips chips' 'add field tools'/)
    expect(compact).not.toContain('data-landing')
    expect(grown).toMatch(/grid-template-areas: 'q q q' 'chips chips chips' 'field field field' 'add \. tools'/)
    expect(grown).not.toContain('data-landing')
  })
})
