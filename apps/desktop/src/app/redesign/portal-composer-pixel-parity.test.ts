import { readFileSync } from 'node:fs'
import { join } from 'node:path'

import { describe, expect, it } from 'vitest'

/**
 * The composer's shapes are asserted at the source: jsdom never resolves the stylesheet, and these
 * are exactly the values the shared `portal-controls.css` rule
 * (`:is(button, a)[data-size][data-variant]` → 3px) used to win — squaring the circles, rounding
 * the End pill to a rectangle, and leaving every icon button at 3px. `--portal-radius-round`
 * resolves to 9999px.
 */
const CSS = readFileSync(join(__dirname, 'portal-composer.css'), 'utf8')

/** The declarations of the rule opening at the first `selector` occurrence. */
function rule(selector: string): string {
  const start = CSS.indexOf(selector)

  expect(start, `${selector} is missing from portal-composer.css`).toBeGreaterThan(-1)

  const open = CSS.indexOf('{', start)

  return CSS.slice(open + 1, CSS.indexOf('}', open))
}

describe('portal composer pixel shapes', () => {
  it('draws Send, Talk and Stop as true 36px circles', () => {
    for (const selector of ['.portal-composer-send {', ':is(.portal-composer-talk, .portal-composer-stop) {']) {
      const declarations = rule(selector)

      expect(declarations).toContain('width: var(--composer-control-size);')
      expect(declarations).toContain('height: var(--composer-control-size);')
      expect(declarations).toContain('border-radius: var(--portal-radius-round) !important;')
    }
  })

  it('draws the End pill as a full pill', () => {
    const declarations = rule('.portal-voice-end {')

    expect(declarations).toContain('height: 2.25rem;')
    expect(declarations).toContain('border-radius: var(--portal-radius-round) !important;')
  })

  it('keeps the icon buttons at 10px and the split ▾ at 8px', () => {
    expect(CSS).toContain('border-radius: var(--portal-radius-composer-control) !important;')
    expect(rule('.portal-composer-voice-toggle')).toContain('border-radius: var(--portal-radius-floating) !important;')
  })

  it('gives the cycling placeholder the field’s full width, so it never collapses to 0', () => {
    const declarations = rule('.portal-composer-placeholder {')

    expect(declarations).toContain('left: 4px;')
    expect(declarations).toContain('right: 4px;')
  })

  it('reserves only the surface overlap above the dock, never the whole dock twice', () => {
    // The scroller already ends `dock - surface` above the floor; adding the whole
    // dock here left the extra strip/status height as dead space above the card,
    // and +0.5rem clears the dock's built-in top fade band without excess padding.
    const declarations = rule('[data-chat-surface]:not([data-hud-shell] *) {')

    expect(declarations).toContain(
      '--thread-last-message-clearance: calc(var(--composer-surface-measured-height) + 0.5rem);'
    )
  })

  it('ends the scroller against this surface’s own dock, so status rows never cover the last turn', () => {
    // styles.css declares the viewport height on :root, where the vars resolve to the ROOT
    // fallbacks: the scroller ran to the floor and Subagents/Background rows sliced the last turn.
    const declarations = rule('[data-chat-surface]:not([data-hud-shell] *) {')

    expect(declarations).toMatch(
      /--thread-viewport-height:\s*max\(\s*0rem,\s*calc\(\s*100%\s*-\s*var\(--composer-measured-height\)\s*\+\s*var\(--composer-surface-measured-height\)\s*\)\s*\);/
    )
  })

  it('keeps one flexed middle lane while a transcript processes, so the actions never move', () => {
    const lane = rule('.portal-dictation-lane {')

    expect(lane).toContain('flex: 1;')
    expect(lane).toContain('min-width: 0;')
    expect(lane).toContain('height: 28px;')
    // The transcribing state replaces only the lane's content, never its box.
    expect(rule('.portal-dictation-processing {')).toContain('display: flex;')
  })

  it('renders nothing below the card: no sub-row or approvals-off chrome', () => {
    expect(CSS).not.toContain('.portal-composer-subrow')
    expect(CSS).not.toContain('.portal-composer-meta')
    expect(CSS).not.toContain('.portal-approvals-off')
  })

  it('makes the dictation strip the card’s one row, with the field only while there is a draft', () => {
    expect(rule('[data-dictating] {')).toContain('display: flex;')
    expect(rule('[data-dictating][data-empty]')).toContain('display: none;')
  })
})
