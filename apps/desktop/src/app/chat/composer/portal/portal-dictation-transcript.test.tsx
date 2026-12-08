// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { PortalDictationTranscript } from './portal-dictation-transcript'

/** The pane's own stylesheet: a jsdom render cannot compute these, so the rules ARE the contract. */
const CSS = readFileSync(join(dirname(fileURLToPath(import.meta.url)), '../../../redesign/portal-composer.css'), 'utf8')
const FLAT = CSS.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\s+/g, ' ')

const PANE = ":root[data-shell='portal'] [data-portal-composer] .portal-dictation-transcript"
const LIVE_PANE = `${PANE}[data-live] .portal-dictation-transcript-word`

/** One rule's declarations, found by its exact (whitespace-insensitive) selector. */
function ruleBody(selector: string): Map<string, string> {
  const want = selector.replace(/\s+/g, ' ').trim()
  const start = FLAT.indexOf(`${want} {`)

  expect(start).toBeGreaterThan(-1)

  const open = FLAT.indexOf('{', start)
  const body = new Map<string, string>()

  for (const declaration of FLAT.slice(open + 1, FLAT.indexOf('}', open)).split(';')) {
    const [property, value] = declaration.split(':')

    if (property && value) {
      body.set(property.trim(), value.trim())
    }
  }

  return body
}

afterEach(cleanup)

describe('PortalDictationTranscript', () => {
  it('draws nothing until the engine streams a word', () => {
    for (const partial of [undefined, '', '   ']) {
      const view = render(<PortalDictationTranscript live partial={partial} />)

      expect(view.container.querySelector("[data-slot='portal-dictation-transcript']")).toBeNull()
      view.unmount()
    }
  })

  it('draws the hypothesis one span per word, in the muted pane', () => {
    const view = render(<PortalDictationTranscript live partial="three four five" />)
    const pane = view.container.querySelector<HTMLElement>("[data-slot='portal-dictation-transcript']")

    expect(pane).toBeTruthy()
    expect(pane!.textContent).toBe('three four five')
    expect(pane!.getAttribute('aria-live')).toBe('polite')
    expect(pane!.hasAttribute('data-live')).toBe(true)
    expect([...pane!.querySelectorAll('.portal-dictation-transcript-word')].map(word => word.textContent)).toEqual([
      'three ',
      'four ',
      'five'
    ])
  })

  it('re-renders only the words that just arrived', () => {
    const view = render(<PortalDictationTranscript live partial="three" />)
    const settled = view.container.querySelector('.portal-dictation-transcript-word')

    view.rerender(<PortalDictationTranscript live partial="three four" />)

    const words = view.container.querySelectorAll('.portal-dictation-transcript-word')

    // The settled word keeps its node: a text node that only changes its contents never restarts
    // the reveal, so nothing already read fades or flashes again.
    expect(words).toHaveLength(2)
    expect(words[0]).toBe(settled)
    expect(view.container.querySelector("[data-slot='portal-dictation-transcript']")!.textContent).toBe('three four')
  })

  it('settles the reveal layer when the stream stops and leaves on an empty take', () => {
    const view = render(<PortalDictationTranscript live partial="three" />)

    view.rerender(<PortalDictationTranscript live={false} partial="three" />)
    expect(view.container.querySelector("[data-slot='portal-dictation-transcript']")!.hasAttribute('data-live')).toBe(
      false
    )

    // Stop / cancel clears `partial` with the take: the pane leaves with it, back to the plain strip.
    view.rerender(<PortalDictationTranscript live={false} partial="" />)
    expect(view.container.querySelector("[data-slot='portal-dictation-transcript']")).toBeNull()
  })
})

describe('the transcript pane stylesheet', () => {
  it('caps the pane where the editor caps, scrolls itself, and paints muted ink', () => {
    const pane = ruleBody(PANE)

    // 240px is the editor's own cap (`min(15rem, 40dvh)` on the card), so the transcript and the
    // draft it follows grow and stop together at every chat-text scale. The literal is only the
    // fallback for a card that has not set it.
    expect(pane.get('max-height')).toBe('var(--composer-input-max-height, min(15rem, 40dvh))')
    expect(pane.get('overflow-y')).toBe('auto')
    expect(pane.get('color')).toBe('var(--portal-text-secondary)')
    expect(pane.get('font-size')).toBe('calc(var(--portal-type-composer-size) * var(--chat-text-scale-relative, 1))')
  })

  it('reveals a live word on the shared curve and drops the layer once the stream stops', () => {
    // Only the live pane animates: without `data-live` no word carries an animation at all.
    expect(ruleBody(LIVE_PANE).get('animation')).toBe(
      'portal-dictation-word-in var(--portal-motion-base) var(--portal-ease-reveal) both'
    )

    const motionOff = /prefers-reduced-motion: reduce\) \{([^}]*)/.exec(FLAT)?.[1] ?? ''

    expect(motionOff).toContain('.portal-dictation-transcript[data-live] .portal-dictation-transcript-word')
    expect(motionOff).toContain('animation: none')
    expect(FLAT).toContain(
      'data-renderer-animations-paused] [data-portal-composer] .portal-dictation-transcript[data-live] .portal-dictation-transcript-word'
    )
  })
})
