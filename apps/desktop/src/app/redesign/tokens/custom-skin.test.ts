import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

// The shipped token and artwork stylesheet text (vitest does not load CSS modules).
const here = dirname(fileURLToPath(import.meta.url))
const color = readFileSync(join(here, 'color.css'), 'utf8')
const raw = readFileSync(join(here, 'raw.css'), 'utf8')
const artwork = readFileSync(join(here, '../portal-artwork.css'), 'utf8')

const PORTAL = ":root[data-shell='portal'] {"
const CUSTOM = ":root[data-shell='portal'][data-custom-skin] {"

/** The declarations of the first root-level rule with this exact selector. */
function block(css: string, selector: string): string {
  const start = css.indexOf(selector)

  if (start < 0) {
    throw new Error(`no rule for ${selector}`)
  }

  const end = css.indexOf('\n}', start)

  return css.slice(start, end)
}

const value = (css: string, name: string) => {
  const match = css.match(new RegExp(`${name}:\\s*([^;]+);`))

  if (!match) {
    throw new Error(`${name} is not declared`)
  }

  return match[1]!.trim()
}

describe('the default Portal skin keeps Figma navy', () => {
  const portal = block(color, PORTAL)

  it('mixes every dark surface from the tint, which is still the Figma blue', () => {
    expect(value(portal, '--portal-surface-tint')).toBe('var(--portal-raw-blue)')
    expect(value(raw, '--portal-raw-blue')).toBe('#0000f2')

    for (const name of [
      '--portal-composer-fill',
      '--portal-surface-stage',
      '--portal-sidebar-background',
      '--portal-page-background',
      '--portal-surface-card',
      '--portal-settings-card',
      '--portal-surface-collection',
      '--portal-welcome-card',
      '--portal-surface-chrome',
      '--portal-sidebar-panel-background'
    ]) {
      expect(value(portal, name), name).toContain('var(--portal-surface-tint)')
      expect(value(portal, name), name).not.toContain('var(--portal-raw-blue)')
    }
  })

  it('keeps the stage and floating fills exactly as drawn', () => {
    expect(value(portal, '--portal-surface-stage')).toContain('var(--portal-raw-black) 85%')
    expect(value(portal, '--portal-surface-stage')).toContain('var(--portal-surface-tint) 60%')
    expect(value(portal, '--portal-surface-elevated')).toBe('var(--portal-raw-elevated-dark)')
    expect(value(raw, '--portal-raw-elevated-dark')).toBe('#0d0d1e')
  })

  it('leaves the brand card branded, not neutral', () => {
    expect(value(portal, '--portal-surface-brand-card')).toBe('var(--portal-raw-brand-10)')
  })
})

describe('a custom skin paints the redesign from its own seeds', () => {
  const custom = block(color, CUSTOM)

  it('clears the tint and takes the canvas from the theme', () => {
    expect(value(custom, '--portal-surface-tint')).toBe('transparent')
    expect(value(custom, '--portal-surface-canvas')).toBe('var(--portal-skin-window, var(--ui-bg-chrome))')
  })

  it('maps every surface role onto the theme seeds with neutral elevation steps', () => {
    expect(value(custom, '--portal-surface-stage')).toBe('var(--theme-background-seed)')
    expect(value(custom, '--portal-page-background')).toBe('var(--theme-background-seed)')
    expect(value(custom, '--portal-sidebar-background')).toBe('var(--ui-bg-sidebar)')
    expect(value(custom, '--portal-surface-elevated')).toBe('var(--ui-bg-elevated)')

    for (const name of [
      '--portal-surface-stage-veil',
      '--portal-surface-stage-veil-conversation',
      '--portal-surface-card',
      '--portal-settings-card',
      '--portal-surface-collection',
      '--portal-welcome-card'
    ]) {
      expect(value(custom, name), name).toMatch(/^color-mix\(in srgb, var\(--(ui-base|theme-background-seed)\)/)
    }
  })

  it('never restates the Portal navy or its accent tint', () => {
    expect(custom).not.toContain('var(--portal-raw-blue)')
    expect(custom).not.toContain('var(--portal-raw-brand-10)')
    expect(custom).not.toContain('var(--portal-raw-elevated-dark)')
    expect(custom).not.toMatch(/#[0-9a-f]{3,8}\b/i)
  })

  it('is one mode-agnostic block, so dark and light custom themes both read it', () => {
    // Ink steps over the theme's own background are a lift on dark and a shade on light: the rule
    // needs no `.dark` / `:not(.dark)` fork, unlike the Portal palette's navy and white veils.
    expect(custom).not.toContain('.dark')
    expect(color.match(new RegExp(CUSTOM.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'g'))).toHaveLength(1)
  })
})

describe('the artwork never overwrites a custom skin', () => {
  it('guards every dark ground and baked-navy image rule', () => {
    // 11 dark artwork rules (vanilla, none, wing, angel, ascend, karborn, cathedral, forest, sword,
    // throne, lattice) all sit behind :not([data-custom-skin]).
    expect(artwork.match(/:not\(\[data-custom-skin\]\)\[data-artwork-dark=/g)?.length).toBe(11)
    expect(artwork).not.toMatch(/^:root\.dark\[data-shell='portal'\]\[data-artwork-dark=/m)
  })

  it('guards every light artwork rule', () => {
    expect(artwork.match(/:not\(\[data-custom-skin\]\)\[data-artwork-light=/g)?.length).toBe(3)
    expect(artwork).not.toMatch(/^:root\[data-shell='portal'\]:not\(\.dark\)\[data-artwork-light=/m)
  })

  it('paints no image at all for a custom skin', () => {
    expect(artwork).toMatch(/:is\(\s*\[data-custom-skin\]/)
    expect(block(artwork, ":root[data-shell='portal']:is(\n  [data-custom-skin],")).toContain(
      '--artwork-image: linear-gradient(transparent);'
    )
  })
})
