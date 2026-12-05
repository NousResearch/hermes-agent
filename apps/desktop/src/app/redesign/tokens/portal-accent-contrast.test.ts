import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

import { parseTokenCss } from '@/lib/design-tokens'
import { PORTAL_ACCENTS, type PortalAccent } from '@/store/portal-accent'
import { portalTheme } from '@/themes/portal'

// The shipped stylesheet's text (vitest does not load CSS modules).
const tokenDir = dirname(fileURLToPath(import.meta.url))
const readTokenCss = (file: string) => readFileSync(join(tokenDir, file), 'utf8')
const raw = readTokenCss('raw.css')
const colorCss = readTokenCss('color.css')
const bridgeCss = readTokenCss('bridge.css')
const sidebarCss = readTokenCss('sidebar.css')

// "Make it yours" lets the redesign's brand gesture wear eight colours (store/portal-accent.ts). Each
// must keep every contrast duty the blue has, in light and in dark (WCAG AA, 4.5:1 for text): the
// on-brand ink on the fill, the brand ink on every panel and on a brand selection, and the text on a
// brand selection. A bright fill meets the first with a dark on-brand ink, not by being dimmed. Computed from the values the stylesheets ship: the primitives in raw.css (and the
// accent each `data-portal-accent` block selects) and the Hermes Portal skin's seeds.

const AA = 4.5

/** `--portal-raw-*` literals of raw.css, and the accent pair each accent block selects. */
function readPrimitives() {
  const literals = new Map<string, string>()

  for (const [, name, value] of raw.matchAll(/(--portal-raw-[\w-]+):\s*(#[0-9a-f]{3,6})\s*;/gi)) {
    literals.set(name!, value!.toLowerCase())
  }

  const resolve = (token: string) => {
    const value = literals.get(token)

    if (!value) {
      throw new Error(`raw.css has no literal for ${token}`)
    }

    return value
  }

  const named = (block: string, token: string) => {
    const name = new RegExp(`${token}:\\s*var\\((--portal-raw-[\\w-]+)\\)`).exec(block)?.[1]

    if (!name) {
      throw new Error(`an accent block names no ${token}`)
    }

    return resolve(name)
  }

  const set = (block: string) => ({
    fill: named(block, '--portal-raw-accent'),
    on: named(block, '--portal-raw-accent-on'),
    inkLight: named(block, '--portal-raw-accent-ink-light'),
    inkDark: named(block, '--portal-raw-accent-ink-dark')
  })

  const rootBlock = /:root\[data-shell='portal'\] \{([^}]*)\}/.exec(raw)?.[1] ?? ''
  const accents = {} as Record<PortalAccent, ReturnType<typeof set>>

  for (const accent of PORTAL_ACCENTS) {
    const block =
      accent === 'blue'
        ? rootBlock
        : (new RegExp(`\\[data-portal-accent='${accent}'\\] \\{([^}]*)\\}`).exec(raw)?.[1] ?? '')

    accents[accent] = set(block)
  }

  return { accents, resolve }
}

type Rgb = [number, number, number]

const rgb = (hex: string): Rgb => {
  const full = hex.length === 4 ? `#${[...hex.slice(1)].map(c => c + c).join('')}` : hex

  return [1, 3, 5].map(i => parseInt(full.slice(i, i + 2), 16)) as Rgb
}

/** `color-mix(in srgb, top p, bottom)`: an alpha-composited ink is the same mix. */
const mix = (top: Rgb, bottom: Rgb, p: number): Rgb => top.map((c, i) => c * p + bottom[i]! * (1 - p)) as Rgb

const luminance = (color: Rgb) => {
  const [r, g, b] = color.map(c => {
    const v = c / 255

    return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4
  })

  return 0.2126 * r! + 0.7152 * g! + 0.0722 * b!
}

const contrast = (a: Rgb, b: Rgb) => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x)

  return (hi! + 0.05) / (lo! + 0.05)
}

const { accents, resolve } = readPrimitives()
const pureWhite = rgb(resolve('--portal-raw-pure-white'))
const black = rgb(resolve('--portal-raw-black'))
const blue = rgb(resolve('--portal-raw-blue'))
const dark = portalTheme.darkColors!
const light = portalTheme.colors

// The panels a brand mark sits on. Dark: the skin's window, stage, card and floating seeds, and the
// conversation stage as color.css flattens it (white .05 / black .85 / blue .60 over the window).
const darkWindow = rgb('#0a0a1a')

const darkPanels: Rgb[] = [
  rgb(dark.background),
  rgb(dark.card),
  rgb(dark.popover),
  rgb(dark.sidebarBackground!),
  darkWindow,
  mix(pureWhite, mix(black, mix(blue, darkWindow, 0.6), 0.85), 0.05)
]

// Light: the canvas, its window, white veils and cards.
const lightPanels: Rgb[] = [rgb(light.background), rgb(light.card), rgb('#ededed'), pureWhite]

describe.each(PORTAL_ACCENTS)('the %s accent', accent => {
  const fill = rgb(accents[accent].fill)
  const on = rgb(accents[accent].on)
  const inkLight = rgb(accents[accent].inkLight)
  const inkDark = rgb(accents[accent].inkDark)

  it('keeps the on-brand ink readable on its fill', () => {
    expect(contrast(on, fill)).toBeGreaterThanOrEqual(AA)
  })

  it('in light: the brand ink, and the text on a brand selection, read on every panel', () => {
    const ink = rgb(light.foreground)
    const secondary = (panel: Rgb) => mix(ink, panel, 0.8)

    for (const panel of lightPanels) {
      const selected = mix(fill, panel, 0.12)

      expect(contrast(inkLight, panel)).toBeGreaterThanOrEqual(AA)
      expect(contrast(inkLight, selected)).toBeGreaterThanOrEqual(AA)
      expect(contrast(ink, selected)).toBeGreaterThanOrEqual(AA)
      expect(contrast(secondary(selected), selected)).toBeGreaterThanOrEqual(AA)
    }
  })

  it('in dark: the brand ink, and the text on a brand selection, read on every panel', () => {
    const ink = rgb(dark.foreground)
    const secondary = (panel: Rgb) => mix(ink, panel, 0.7)

    for (const panel of darkPanels) {
      const selected = mix(fill, panel, 0.25)

      expect(contrast(inkDark, panel)).toBeGreaterThanOrEqual(AA)
      expect(contrast(inkDark, selected)).toBeGreaterThanOrEqual(AA)
      expect(contrast(ink, selected)).toBeGreaterThanOrEqual(AA)
      expect(contrast(secondary(selected), selected)).toBeGreaterThanOrEqual(AA)
    }
  })
})

type Rgba = [number, number, number, number]

const PARSED_TOKENS = [raw, colorCss, bridgeCss, sidebarCss].flatMap(parseTokenCss)

function tokenTable(mode: 'dark' | 'light', accent: PortalAccent): Map<string, string> {
  const palette = mode === 'dark' ? dark : light

  const table = new Map<string, string>([
    ['--ui-base', palette.foreground],
    ['--ui-bg-chrome', palette.sidebarBackground ?? palette.background],
    ['--portal-skin-window', mode === 'dark' ? '#0a0a1a' : '#ededed']
  ])

  for (const token of PARSED_TOKENS) {
    const modeValue =
      mode === 'dark' ? (token.values.dark ?? token.values.base) : (token.values.light ?? token.values.base)

    if (modeValue !== undefined) {
      table.set(token.name, modeValue)
    }

    if (accent !== 'blue') {
      const accentOverride = token.overrides.find(override => override.condition === `[data-portal-accent='${accent}']`)

      if (accentOverride) {
        table.set(token.name, accentOverride.value)
      }
    }
  }

  return table
}

function splitTopLevelCommas(input: string): string[] {
  const parts: string[] = []
  let depth = 0
  let start = 0

  for (let i = 0; i < input.length; i += 1) {
    const ch = input[i]

    if (ch === '(') {
      depth += 1
    } else if (ch === ')') {
      depth -= 1
    } else if (ch === ',' && depth === 0) {
      parts.push(input.slice(start, i).trim())
      start = i + 1
    }
  }

  parts.push(input.slice(start).trim())

  return parts
}

function parseMixArg(part: string): { expr: string; pct: number | null } {
  const trailing = /^(.*)\s+([\d.]+)%$/.exec(part)

  if (trailing) {
    return { expr: trailing[1]!.trim(), pct: Number(trailing[2]) / 100 }
  }

  const leading = /^([\d.]+)%\s+(.*)$/.exec(part)

  if (leading) {
    return { expr: leading[2]!.trim(), pct: Number(leading[1]) / 100 }
  }

  return { expr: part, pct: null }
}

function evaluateCssColor(expr: string, table: Map<string, string>, seen = new Set<string>()): Rgba {
  const value = expr.trim()

  if (value === 'transparent') {
    return [0, 0, 0, 0]
  }

  if (/^#[0-9a-f]{3,6}$/i.test(value)) {
    const [r, g, b] = rgb(value.toLowerCase())

    return [r, g, b, 1]
  }

  const rgbSlash = /^rgb\(\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\/\s*([\d.]+)\s*\)$/.exec(value)

  if (rgbSlash) {
    return [Number(rgbSlash[1]), Number(rgbSlash[2]), Number(rgbSlash[3]), Number(rgbSlash[4])]
  }

  if (value.startsWith('var(') && value.endsWith(')')) {
    const [name, fallback] = splitTopLevelCommas(value.slice(4, -1))
    const resolved = table.get(name!)

    if (resolved === undefined) {
      if (fallback !== undefined) {
        return evaluateCssColor(fallback, table, seen)
      }

      throw new Error(`Unresolved CSS token ${name}`)
    }

    if (seen.has(name!)) {
      throw new Error(`Cyclic CSS token ${name}`)
    }

    const nextSeen = new Set(seen)
    nextSeen.add(name!)

    return evaluateCssColor(resolved, table, nextSeen)
  }

  if (value.startsWith('color-mix(') && value.endsWith(')')) {
    const [space, rawA, rawB] = splitTopLevelCommas(value.slice(10, -1))

    if (space !== 'in srgb' || !rawA || !rawB) {
      throw new Error(`Unsupported color-mix expression: ${value}`)
    }

    const a = parseMixArg(rawA)
    const b = parseMixArg(rawB)
    const p1 = a.pct ?? (b.pct === null ? 0.5 : 1 - b.pct)
    const p2 = b.pct ?? 1 - p1
    const sum = p1 + p2
    const w1 = p1 / sum
    const w2 = p2 / sum
    const c1 = evaluateCssColor(a.expr, table, seen)
    const c2 = evaluateCssColor(b.expr, table, seen)
    const premultAlpha = w1 * c1[3] + w2 * c2[3]

    if (premultAlpha === 0) {
      return [0, 0, 0, 0]
    }

    const alphaScale = Math.min(1, sum)

    return [
      (w1 * c1[3] * c1[0] + w2 * c2[3] * c2[0]) / premultAlpha,
      (w1 * c1[3] * c1[1] + w2 * c2[3] * c2[1]) / premultAlpha,
      (w1 * c1[3] * c1[2] + w2 * c2[3] * c2[2]) / premultAlpha,
      premultAlpha * alphaScale
    ]
  }

  throw new Error(`Unsupported CSS colour expression: ${value}`)
}

const formatRgba = ([r, g, b, a]: Rgba) =>
  `rgba(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)}, ${Number(a.toFixed(4))})`

const DARK_NAVY_SURFACES = [
  '--portal-surface-card',
  '--portal-settings-card',
  '--portal-surface-collection',
  '--portal-welcome-card',
  '--portal-composer-fill',
  '--portal-surface-stage-veil',
  '--portal-surface-stage-veil-conversation',
  '--portal-surface-stage',
  '--portal-sidebar-background',
  '--portal-sidebar-panel-background',
  '--portal-page-background',
  '--portal-surface-chrome',
  '--portal-surface-chrome-hover',
  '--portal-surface-chrome-pressed',
  '--portal-sidebar-agent-fill',
  '--portal-sidebar-agent-fill-open'
] as const

const LIGHT_SIDEBAR_AGENT_TOKENS = [
  '--portal-sidebar-agent-fill',
  '--portal-sidebar-agent-fill-open',
  '--portal-sidebar-agent-rule',
  '--portal-sidebar-agent-rule-open'
] as const

describe('navy surface accent invariance', () => {
  const darkBlue = tokenTable('dark', 'blue')
  const lightBlue = tokenTable('light', 'blue')
  const nonBlueAccents = PORTAL_ACCENTS.filter(accent => accent !== 'blue')

  const snapshot = (tokens: readonly string[], table: Map<string, string>) =>
    Object.fromEntries(tokens.map(token => [token, formatRgba(evaluateCssColor(`var(${token})`, table))]))

  it.each(nonBlueAccents)('keeps dark navy cards and panels on blue when %s accent is active', accent => {
    const active = tokenTable('dark', accent)

    expect(formatRgba(evaluateCssColor('var(--portal-surface-brand)', active))).not.toBe(
      formatRgba(evaluateCssColor('var(--portal-surface-brand)', darkBlue))
    )
    expect(formatRgba(evaluateCssColor('var(--portal-surface-brand-selected)', active))).not.toBe(
      formatRgba(evaluateCssColor('var(--portal-surface-brand-selected)', darkBlue))
    )
    expect(snapshot(DARK_NAVY_SURFACES, active)).toEqual(snapshot(DARK_NAVY_SURFACES, darkBlue))
  })

  it.each(nonBlueAccents)('keeps light sidebar agent slabs and rules on blue when %s accent is active', accent => {
    const active = tokenTable('light', accent)

    expect(snapshot(LIGHT_SIDEBAR_AGENT_TOKENS, active)).toEqual(snapshot(LIGHT_SIDEBAR_AGENT_TOKENS, lightBlue))
  })
})

describe('status attention amber contrast', () => {
  const resolveRgb = (token: string, mode: 'dark' | 'light'): Rgb => {
    const [r, g, b] = evaluateCssColor(`var(${token})`, tokenTable(mode, 'blue'))

    return [r, g, b]
  }

  it('meets AA (>= 4.5:1) on dark sidebar and panels', () => {
    const darkAttention = resolveRgb('--portal-status-attention', 'dark')
    const darkSidebarAmber = resolveRgb('--portal-sidebar-amber', 'dark')

    expect(darkSidebarAmber).toEqual(darkAttention)

    for (const panel of darkPanels) {
      expect(contrast(darkAttention, panel)).toBeGreaterThanOrEqual(AA)
    }
  })

  it('meets AA (>= 4.5:1) on light sidebar and panels', () => {
    const lightAttention = resolveRgb('--portal-status-attention', 'light')
    const lightSidebarAmber = resolveRgb('--portal-sidebar-amber', 'light')

    expect(lightSidebarAmber).toEqual(lightAttention)

    for (const panel of [...lightPanels, rgb('#eeeeee')]) {
      expect(contrast(lightAttention, panel)).toBeGreaterThanOrEqual(AA)
    }
  })

  it.each(['dark', 'light'] as const)(
    'resolves warning and waiting badge ink to --portal-status-attention in %s mode',
    mode => {
      const attention = resolveRgb('--portal-status-attention', mode)

      expect(resolveRgb('--portal-badge-warn-ink', mode)).toEqual(attention)
      expect(resolveRgb('--portal-badge-waiting-ink', mode)).toEqual(attention)
    }
  )

  it.each(['dark', 'light'] as const)(
    'meets AA (>= 4.5:1) over Overview 10% and hidden-row 9% attention tints in %s mode',
    mode => {
      const attention = resolveRgb('--portal-status-attention', mode)
      const sidebarAmber = resolveRgb('--portal-sidebar-amber', mode)
      const overviewGrounds = mode === 'dark' ? darkPanels : lightPanels
      const sidebarGround = mode === 'dark' ? darkWindow : rgb('#eeeeee')

      for (const ground of overviewGrounds) {
        expect(contrast(attention, mix(attention, ground, 0.1))).toBeGreaterThanOrEqual(AA)
      }

      expect(contrast(sidebarAmber, mix(sidebarAmber, sidebarGround, 0.09))).toBeGreaterThanOrEqual(AA)
    }
  )

  it.each(['dark', 'light'] as const)('keeps pending orange distinct from attention amber in %s mode', mode => {
    expect(resolveRgb('--portal-status-pending', mode)).not.toEqual(resolveRgb('--portal-status-attention', mode))
    expect(resolveRgb('--portal-sidebar-orange', mode)).not.toEqual(resolveRgb('--portal-sidebar-amber', mode))
  })
})

describe('interactive control border contrast (HADESK-309)', () => {
  const UI_AA = 3.0
  const interactiveStrokes = ['--portal-stroke-control', '--portal-stroke-field'] as const

  it.each(interactiveStrokes)('%s clears 3.0:1 against dark stage and card surfaces', token => {
    const table = tokenTable('dark', 'blue')
    const [r, g, b, a] = evaluateCssColor(`var(${token})`, table)

    for (const panel of darkPanels) {
      expect(contrast(mix([r, g, b], panel, a), panel)).toBeGreaterThanOrEqual(UI_AA)
    }
  })

  it.each(interactiveStrokes)('%s clears 3.0:1 against light stage and card surfaces', token => {
    const table = tokenTable('light', 'blue')
    const [r, g, b, a] = evaluateCssColor(`var(${token})`, table)

    for (const panel of lightPanels) {
      expect(contrast(mix([r, g, b], panel, a), panel)).toBeGreaterThanOrEqual(UI_AA)
    }
  })
})
