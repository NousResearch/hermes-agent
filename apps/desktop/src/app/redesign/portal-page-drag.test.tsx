// @vitest-environment jsdom
import { readdirSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { OverlayView } from '@/app/overlays/overlay-view'
import { $shellChoice } from '@/store/shell-variant'

// Which `-webkit-app-region` the redesign's stylesheets give an element (or its ::before) on a
// desktop-width window. jsdom has no layout and no pseudo-element cascade, so this resolves it
// itself: every rule of every redesign stylesheet, `min-width` media blocks taken as matching, in
// document order, the last matching declaration winning, the way Chromium collects app regions.
const REDESIGN = resolve(process.cwd(), 'src/app/redesign')

interface Rule {
  region: string
  selectors: string[]
}

function splitSelectors(text: string): string[] {
  const out: string[] = []
  let depth = 0
  let current = ''

  for (const char of text) {
    depth += char === '(' ? 1 : char === ')' ? -1 : 0

    if (char === ',' && depth === 0) {
      out.push(current.trim())
      current = ''
    } else {
      current += char
    }
  }

  return [...out, current.trim()]
}

function regionRules(): Rule[] {
  const rules: Rule[] = []

  // jsdom's CSSOM drops `-webkit-app-region` (an unknown property), so walk the source blocks.
  const visit = (css: string) => {
    let start = 0
    let depth = 0
    let open = -1

    for (let index = 0; index < css.length; index += 1) {
      if (css[index] === '{') {
        if (depth === 0) {
          open = index
        }

        depth += 1
      } else if (css[index] === '}' && --depth === 0) {
        const prelude = css.slice(start, open).trim()
        const body = css.slice(open + 1, index)
        start = index + 1

        if (prelude.startsWith('@')) {
          if (!/^@(keyframes|font-face)|max-width/.test(prelude)) {
            visit(body)
          }
        } else {
          const region = body.match(/-webkit-app-region:\s*([\w-]+)/)?.[1]

          if (region) {
            rules.push({ region, selectors: splitSelectors(prelude.replace(/\s+/g, ' ')) })
          }
        }
      } else if (css[index] === ';' && depth === 0) {
        start = index + 1
      }
    }
  }

  for (const file of readdirSync(REDESIGN).filter(name => name.endsWith('.css')).sort()) {
    visit(readFileSync(resolve(REDESIGN, file), 'utf8').replace(/\/\*[\s\S]*?\*\//g, ''))
  }

  return rules
}

/** A selector jsdom cannot parse (a vendor pseudo-class) matches nothing here. */
function matches(element: Element, selector: string): boolean {
  try {
    return element.matches(selector)
  } catch {
    return false
  }
}

function regionOf(element: Element, pseudo?: '::before'): string {
  let region = 'none'

  for (const rule of regionRules()) {
    for (const selector of rule.selectors) {
      const base = pseudo ? (selector.endsWith(pseudo) ? selector.slice(0, -pseudo.length) : null) : selector

      if (base && !base.includes('::') && matches(element, base)) {
        region = rule.region
      }
    }
  }

  return region
}

beforeEach(() => {
  globalThis.document.documentElement.dataset.shell = 'portal'
  $shellChoice.set(true)
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  delete globalThis.document.documentElement.dataset.shell
  vi.restoreAllMocks()
})

describe('the top band of a redesign page moves the window', () => {
  it('drags across a full-page card and leaves the page controls clickable', () => {
    const { container, getByRole } = render(
      <OverlayView onClose={() => undefined}>
        <button type="button">Create agent</button>
      </OverlayView>
    )

    const card = container.querySelector('[data-overlay-surface][data-page-surface] [data-glass-raised]')!

    expect(regionOf(card, '::before')).toBe('drag')
    expect(regionOf(getByRole('button', { name: 'Create agent' }))).toBe('no-drag')
  })

  it('drags across a workspace page zone that has no tab strip, not one that has', () => {
    const zone = globalThis.document.createElement('div')
    zone.setAttribute('data-tree-group', 'g')
    zone.setAttribute('data-zone-page', 'true')
    zone.setAttribute('data-window-top', 'true')
    const link = globalThis.document.createElement('a')
    link.href = '#/connections'
    zone.append(link)
    globalThis.document.body.append(zone)

    expect(regionOf(zone, '::before')).toBe('drag')
    expect(regionOf(link)).toBe('no-drag')

    zone.setAttribute('data-zone-header', 'true')
    expect(regionOf(zone, '::before')).toBe('none')
    zone.remove()
  })
})
