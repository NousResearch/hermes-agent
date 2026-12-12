import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

const HERE = dirname(fileURLToPath(import.meta.url))

const INDICATORS = readFileSync(join(HERE, 'portal-sidebar-indicators.css'), 'utf8')
  .replace(/\/\*[\s\S]*?\*\//g, '')
  .replace(/\s+/g, ' ')

const SIDEBAR = readFileSync(join(HERE, 'portal-sidebar.css'), 'utf8')
  .replace(/\/\*[\s\S]*?\*\//g, '')
  .replace(/\s+/g, ' ')

const GLYPHS = readFileSync(join(HERE, '../../../../components/ui/portal-status-glyph.css'), 'utf8')
  .replace(/\/\*[\s\S]*?\*\//g, '')
  .replace(/\s+/g, ' ')

/** The first rule mentioning `selector`: its selector list and declarations. */
function ruleFor(selector: string): { body: string; selectors: string } {
  const at = INDICATORS.indexOf(selector)

  expect(at, `missing rule ${selector}`).toBeGreaterThanOrEqual(0)

  const open = INDICATORS.indexOf('{', at)
  const close = INDICATORS.indexOf('}', open)

  return {
    body: INDICATORS.slice(open + 1, close),
    selectors: INDICATORS.slice(INDICATORS.lastIndexOf('}', at) + 1, open)
  }
}

const RUNNING = ".portal-session-row[data-session-state='working']"

describe('a running chat row wears the live ring (HADESK-708)', () => {
  it('rings every authoritatively live state with an animated brand shadow, no extra layout', () => {
    const { body, selectors } = ruleFor(RUNNING)

    for (const state of ['background', 'delegating', 'stalled', 'working']) {
      expect(selectors).toContain(`[data-session-state='${state}']`)
    }

    // An inset shadow cannot shift the row or overflow the sidebar's clip, and the
    // brand token is the one accent both themes resolve to AA ink.
    expect(body).toContain('inset 0 0 0 1.5px')
    expect(body).toContain('var(--portal-text-brand)')
    expect(body).toContain('animation: portal-session-live-ring var(--portal-motion-orbit)')
    // It rides the fill layer, not the row box, so its inset matches the fill gap.
    expect(selectors).toContain('::after')
  })

  it('keeps the ring on the inset fill layer so adjacent running rows never double up', () => {
    // The fill layers are inset by half the chat fill gap; the ring inherits that
    // geometry, leaving 4px between two running rows instead of a 3px double rim.
    expect(SIDEBAR).toContain('inset: calc(var(--portal-sidebar-chat-fill-gap) / 2) 0;')

    // An unselected running row shows only the ring, never the selected fill.
    const unselected = ruleFor(
      ".portal-session-row[data-session-state='working']:not([aria-current='page'])::after"
    )

    expect(unselected.body).toContain('background: transparent')

    // No state paints a shadow on the row box itself.
    expect(INDICATORS).not.toMatch(/\.portal-session-row\[data-session-state='[a-z-]+'\]\s*\{[^}]*box-shadow/)
  })

  it('does not strip the rim when the row’s button takes keyboard focus', () => {
    const selector = '.portal-sidebar .portal-session-row:has(.portal-session-open:focus-visible)'
    const at = SIDEBAR.indexOf(selector)

    expect(at).toBeGreaterThanOrEqual(0)

    const body = SIDEBAR.slice(SIDEBAR.indexOf('{', at) + 1, SIDEBAR.indexOf('}', at))

    expect(body).toContain('outline:')
    expect(body).not.toContain('box-shadow')
  })

  it('gives a chat waiting on the user a static amber rim instead of motion', () => {
    const { body } = ruleFor(".portal-session-row[data-session-state='needs-input']::after")

    expect(body).toContain('var(--portal-status-attention)')
    expect(body).not.toContain('animation')
  })

  it('stands its breathing down under reduced motion and the renderer pause, keeping the ring', () => {
    const reduced = INDICATORS.slice(INDICATORS.indexOf('@media (prefers-reduced-motion: reduce)'))

    expect(reduced).toContain(RUNNING)
    expect(reduced).toContain('animation: none')

    const paused = INDICATORS.slice(INDICATORS.indexOf('[data-renderer-animations-paused]'))

    expect(paused).toContain("[data-session-state='working']")
    expect(paused).toContain('animation: none !important')
  })
})

describe('a finished chat stays flagged until it is opened (HADESK-708)', () => {
  it('paints the unread dot in the success ink with a halo', () => {
    const unread = GLYPHS.slice(GLYPHS.indexOf('.portal-indicator-dot--unread'))

    expect(unread).toContain('var(--portal-status-online)')
    expect(unread).toContain('box-shadow')
  })

  it('gives the unread row the open chat’s title weight', () => {
    const { body } = ruleFor(".portal-session-row[data-session-state='unread'] .portal-session-title")

    expect(body).toContain('var(--portal-weight-semibold)')
  })
})
