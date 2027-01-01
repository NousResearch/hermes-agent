// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { afterEach, describe, expect, it } from 'vitest'

// The translucency peek (store/translucency.ts) ghosts the overlay a held
// appearance slider lives in, so the window behind it becomes the preview.
// That only makes sense for the classic floating card: the redesign mounts
// Settings as a full page ([data-page-surface]) over the whole workspace, so
// ghosting it fades the slider in hand, its % readout and every other row to
// near-invisible for as long as the drag lasts.

const STYLES = readFileSync(join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'styles.css'), 'utf8').replace(
  /\/\*[\s\S]*?\*\//g,
  ''
)

/** Selectors of every styles.css rule that sets opacity while a peek is held. */
function peekOpacitySelectors(): string[] {
  const selectors: string[] = []

  for (const match of STYLES.matchAll(/([^{};]*\[data-hermes-translucency-peek\][^{};]*)\{([^{}]*)\}/g)) {
    if (/(^|[\s;])opacity\s*:/.test(match[2])) {
      selectors.push(...match[1].split(',').map(selector => selector.trim()))
    }
  }

  return selectors
}

function mountSurface(page: boolean): HTMLElement {
  const surface = document.createElement('div')
  surface.setAttribute('data-overlay-surface', '')

  if (page) {
    surface.setAttribute('data-page-surface', 'true')
  }

  const row = document.createElement('div')
  row.setAttribute('data-translucency-peek-scope', '')
  surface.append(row)
  document.body.append(surface)

  return surface
}

const ghosted = (surface: HTMLElement): boolean => peekOpacitySelectors().some(selector => surface.matches(selector))

describe('translucency peek scope', () => {
  afterEach(() => {
    document.documentElement.removeAttribute('data-hermes-translucency-peek')
    document.body.replaceChildren()
  })

  it('has a peek rule to check', () => {
    expect(peekOpacitySelectors().length).toBeGreaterThan(0)
  })

  it('ghosts the classic floating settings overlay while a slider is held', () => {
    const surface = mountSurface(false)

    expect(ghosted(surface)).toBe(false)
    document.documentElement.setAttribute('data-hermes-translucency-peek', '')
    expect(ghosted(surface)).toBe(true)
  })

  it('never ghosts a full-page settings surface, so the slider in hand stays readable', () => {
    const surface = mountSurface(true)

    document.documentElement.setAttribute('data-hermes-translucency-peek', '')
    expect(ghosted(surface)).toBe(false)
  })
})
