// @vitest-environment node
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

// HADESK-1364: the open zone tab has to wear the surface of the pane it opens. Every value here is
// read from the shipped CSS, so the reported inversion cannot come back: an ink fill (10% of the
// foreground) is DARKER than both the band and the pane in light mode, which is what read as a
// recessed, inverted selection, and it is a grey block floating on a near-black pane in dark mode.
// The guard also keeps the one brand rule that names the open tab (>= 3:1 in both modes) and the
// single hover paint (no second box stacking on the idle wash).

const SRC = join(dirname(fileURLToPath(import.meta.url)), '..', '..')

/** Comments hold selectors and values in prose; only the declarations themselves are read. */
const stripComments = (css: string) => css.replace(/\/\*[\s\S]*?\*\//g, '')

const shell = stripComments(readFileSync(join(SRC, 'app/redesign/portal-shell.css'), 'utf8'))

/** The declarations of the rule whose selector list is exactly `selector` (whitespace-insensitive). */
function declarations(css: string, selector: string): Map<string, string> {
  const want = selector.replace(/\s+/g, ' ').trim()

  for (const match of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    if (match[1].replace(/\s+/g, ' ').trim() === want) {
      const out = new Map<string, string>()

      for (const decl of match[2].matchAll(/([\w-]+)\s*:\s*([^;]+);/g)) {
        out.set(decl[1], decl[2].trim())
      }

      return out
    }
  }

  throw new Error(`No rule for ${selector}`)
}

// ── Token resolution ───────────────────────────────────────────────────────────────────────────
// Only the shapes the token files actually use: a hex literal, `transparent`, `var()` with an
// optional fallback, and `color-mix(in srgb, A p%, B)`.

type RGBA = [number, number, number, number]

const CLEAR: RGBA = [0, 0, 0, 0]

const TOKEN_FILES = ['raw.css', 'color.css', 'bridge.css'].map((name) =>
  stripComments(readFileSync(join(SRC, 'app/redesign/tokens', name), 'utf8')),
)

/** The Portal skin's own seeds, which no token file defines: the theme writes `--ui-base` and
 *  `--portal-skin-window` from themes/portal.ts (foreground, and the window canvas of each mode). */
const SEEDS: Record<'dark' | 'light', Record<string, string>> = {
  dark: { '--portal-skin-window': '#0a0a1a', '--ui-base': '#f2f2f2' },
  light: { '--portal-skin-window': '#ededed', '--ui-base': '#171719' },
}

/** Root-level custom properties: the base blocks lead (first definition wins, so the per-accent,
 *  custom-skin, glass and artwork blocks, which paint another palette, are skipped), and light then
 *  layers color.css's `:not(.dark)` block on top of them. */
function tokenTable(mode: 'dark' | 'light'): Map<string, string> {
  const table = new Map<string, string>()

  for (const css of TOKEN_FILES) {
    for (const match of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
      const selector = match[1].replace(/\s+/g, ' ').trim()

      if (/custom-skin|hermes-glass|data-portal-accent|data-artwork/.test(selector)) {
        continue
      }

      const light = selector.includes(':not(.dark)')

      if (light && mode !== 'light') {
        continue
      }

      for (const decl of match[2].matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)) {
        // The base blocks are first-wins; the light block is the later layer and may override.
        if (!light && table.has(decl[1])) {
          continue
        }

        table.set(decl[1], decl[2].trim())
      }
    }
  }

  return table
}

function splitTopLevel(value: string): string[] {
  const parts: string[] = []
  let depth = 0
  let start = 0

  for (let i = 0; i < value.length; i++) {
    if (value[i] === '(') {
      depth++
    } else if (value[i] === ')') {
      depth--
    } else if (value[i] === ',' && depth === 0) {
      parts.push(value.slice(start, i))
      start = i + 1
    }
  }

  parts.push(value.slice(start))

  return parts.map((part) => part.trim())
}

/** `color-mix(in srgb, A p%, B)`: CSS weights each side by its own alpha (premultiplied). */
function mix(a: RGBA, percent: number, b: RGBA): RGBA {
  const alpha = (a[3] * percent + b[3] * (100 - percent)) / 100

  if (alpha === 0) {
    return CLEAR
  }

  const channel = (index: number) => (a[index] * a[3] * percent + b[index] * b[3] * (100 - percent)) / 100 / alpha

  return [channel(0), channel(1), channel(2), alpha]
}

function flatten(fg: RGBA, bg: RGBA): RGBA {
  const a = fg[3]
  const channel = (index: number) => fg[index] * a + bg[index] * (1 - a)

  return [channel(0), channel(1), channel(2), 1]
}

function resolve(value: string, tokens: Map<string, string>, depth = 0): RGBA {
  const trimmed = value.trim()

  if (depth > 12) {
    throw new Error(`Token chain too deep at ${trimmed}`)
  }

  if (trimmed === 'transparent') {
    return CLEAR
  }

  const hex = /^#([\da-f]{3}|[\da-f]{6})$/i.exec(trimmed)

  if (hex) {
    const digits = hex[1].length === 3 ? [...hex[1]].map((d) => d + d).join('') : hex[1]

    return [
      Number.parseInt(digits.slice(0, 2), 16),
      Number.parseInt(digits.slice(2, 4), 16),
      Number.parseInt(digits.slice(4, 6), 16),
      1,
    ]
  }

  const reference = /^var\(\s*(--[\w-]+)\s*(?:,\s*([\s\S]+?))?\s*\)$/.exec(trimmed)

  if (reference) {
    const named = tokens.get(reference[1])

    if (named !== undefined) {
      return resolve(named, tokens, depth + 1)
    }

    if (reference[2] !== undefined) {
      return resolve(reference[2], tokens, depth + 1)
    }

    throw new Error(`Undefined token ${reference[1]}`)
  }

  const colorMix = /^color-mix\(\s*in srgb\s*,\s*([\s\S]+)\)$/.exec(trimmed)

  if (colorMix) {
    const [a, b] = splitTopLevel(colorMix[1])
    const first = /^(.*?)\s+([\d.]+)%$/.exec(a)

    if (!first) {
      throw new Error(`Unsupported color-mix operand ${a}`)
    }

    return mix(resolve(first[1], tokens, depth + 1), Number(first[2]), resolve(b, tokens, depth + 1))
  }

  throw new Error(`Unsupported value ${trimmed}`)
}

/** WCAG 2.x relative luminance and the contrast ratio built on it. */
const luminance = (color: RGBA): number => {
  const channel = (value: number) => {
    const v = value / 255

    return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4
  }

  return 0.2126 * channel(color[0]) + 0.7152 * channel(color[1]) + 0.0722 * channel(color[2])
}

const contrast = (a: RGBA, b: RGBA): number => {
  const [light, dark] = [luminance(a), luminance(b)].sort((x, y) => y - x)

  return (light + 0.05) / (dark + 0.05)
}

const MODES = ['dark', 'light'] as const

const STRIP_RULE = ":root[data-shell='portal'] [data-tree-group] > [data-panel-header] [data-zone-tabstrip]"
const ACTIVE_RULE = ":root[data-shell='portal'] [data-zone-tabstrip] [role='tab'][data-active='true']"

const stripDeclaration = (property: string) => declarations(shell, STRIP_RULE).get(property) ?? ''
const activeDeclaration = (property: string) => declarations(shell, ACTIVE_RULE).get(property) ?? ''

/** The band and the pane a strip rides (the zone's veil over the canvas, and the stage the tab
 *  opens), the tab's fill as the shipped strip rule paints it, and each state's ink. Reading the
 *  fill from the CSS is what makes an ink or selection tint return here as the darker chip it is. */
function surfaces(mode: (typeof MODES)[number]) {
  const tokens = new Map([...tokenTable(mode), ...Object.entries(SEEDS[mode])])
  const canvas = resolve('var(--portal-surface-canvas)', tokens)
  const pane = flatten(resolve('var(--portal-surface-stage)', tokens), canvas)
  const tab = flatten(resolve(stripDeclaration('--pane-tab-active-bg'), tokens), pane)

  return {
    band: flatten(resolve('var(--portal-surface-stage-veil-conversation)', tokens), canvas),
    brand: resolve('var(--portal-text-brand)', tokens),
    tab,
    tabInk: flatten(resolve(activeDeclaration('color'), tokens), tab),
    idleInk: flatten(resolve('var(--ui-text-tertiary)', tokens), tab),
  }
}

describe('HADESK-1364 the open tab wears its pane', () => {
  it('fills the active tab with the pane surface role, not an ink or selection tint', () => {
    expect(stripDeclaration('--pane-tab-active-bg')).toBe('var(--ui-chat-surface-background)')
    expect(activeDeclaration('background-color')).toBe('var(--pane-tab-active-bg)')
  })

  it('gives a side tool pane its own panel fill, artwork and Glass included', () => {
    const side = declarations(
      shell,
      ":root[data-shell='portal'] [data-tree-group]:is( [data-zone-pane='files'], [data-zone-pane='review'], [data-zone-pane^='preview-tile'] ) > [data-panel-header] [data-zone-tabstrip]"
    )

    expect(side.get('--pane-tab-active-bg')).toBe('var(--portal-sidebar-panel-background)')
  })

  it('marks the open tab with one brand rule and one control rim, in one box shadow', () => {
    const shadow = activeDeclaration('box-shadow')

    expect(shadow).toContain('inset 0 -2px 0 var(--portal-text-brand)')
    expect(shadow).toContain('inset 0 0 0 1px var(--portal-stroke-control)')
    expect(shadow.split('inset').length - 1).toBe(2)
  })

  it('keeps the open tab on hover: no idle wash and no second box stacked on it', () => {
    const idle = declarations(shell, ":root[data-shell='portal'] [data-zone-tabstrip] [role='tab']:hover")
    const activeBackground = activeDeclaration('background-color')
    const activeShadow = activeDeclaration('box-shadow')
    const activeHover = declarations(
      shell,
      ":root[data-shell='portal'] [data-zone-tabstrip] [role='tab'][data-active='true']:hover"
    )

    // The idle tab's only hover paint is the strip's own single wash: the primitive's 100vmax
    // darkening box is zeroed here, so hover never stacks two tints.
    expect(idle.get('background-color')).toBe('var(--portal-nav-fill-hover)')
    expect(idle.get('box-shadow')).toBe('none')
    expect(activeHover.get('background-color')).toBe(activeBackground)
    expect(activeHover.get('box-shadow')).toBe(activeShadow)
  })

  it.each(MODES)('clears AA in %s mode: 4.5:1 tab text, 3:1 for the rule naming the open tab', mode => {
    const { tab, tabInk, idleInk, brand } = surfaces(mode)

    expect(contrast(tabInk, tab)).toBeGreaterThanOrEqual(4.5)
    expect(contrast(idleInk, tab)).toBeGreaterThanOrEqual(4.5)
    expect(contrast(brand, tab)).toBeGreaterThanOrEqual(3)
  })

  it.each(MODES)('never makes the open tab darker than the band around it in %s mode', mode => {
    const { band, tab } = surfaces(mode)

    // Equal is the point: the tab IS the pane. Darker than the band is the reported inversion.
    expect(luminance(tab)).toBeGreaterThanOrEqual(luminance(band) - 1e-6)
    expect(tab[3]).toBe(1)
  })
})
