import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

import { parseTokenCss } from '@/lib/design-tokens'
import { PORTAL_ACCENTS, type PortalAccent } from '@/store/portal-accent'
import { portalTheme } from '@/themes/portal'

const tokenDir = dirname(fileURLToPath(import.meta.url))
const redesignDir = dirname(tokenDir)
const readTokenCss = (file: string) => readFileSync(join(tokenDir, file), 'utf8')

const rawCss = readTokenCss('raw.css')
const colorCss = readTokenCss('color.css')
const bridgeCss = readTokenCss('bridge.css')
const sidebarCss = readTokenCss('sidebar.css')
const controlsCss = readFileSync(join(redesignDir, 'portal-controls.css'), 'utf8')

type Rgb = [number, number, number]
type Rgba = [number, number, number, number]

const PARSED = [rawCss, colorCss, bridgeCss, sidebarCss].flatMap(parseTokenCss)

function hexToRgb(hex: string): Rgb {
  const full = hex.length === 4 ? `#${[...hex.slice(1)].map(c => c + c).join('')}` : hex

  return [1, 3, 5].map(i => parseInt(full.slice(i, i + 2), 16)) as Rgb
}

function relativeLuminance([r, g, b]: Rgb): number {
  const lin = (c: number) => {
    const v = c / 255

    return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4
  }

  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
}

function wcagContrast(a: Rgb, b: Rgb): number {
  const [hi, lo] = [relativeLuminance(a), relativeLuminance(b)].sort((x, y) => y - x)

  return (hi! + 0.05) / (lo! + 0.05)
}

/** APCA-W3 0.0.98G-4g perceptual lightness contrast (negative = light on dark). */
function apcaLc(text: Rgb, bg: Rgb): number {
  const yOf = ([r, g, b]: Rgb) =>
    0.2126729 * (r / 255) ** 2.4 + 0.7151522 * (g / 255) ** 2.4 + 0.072175 * (b / 255) ** 2.4

  let yt = yOf(text)
  let yb = yOf(bg)

  if (yt < 0.022) {
    yt += (0.022 - yt) ** 1.414
  }

  if (yb < 0.022) {
    yb += (0.022 - yb) ** 1.414
  }

  if (Math.abs(yb - yt) < 0.0005) {
    return 0
  }

  if (yb > yt) {
    const sapc = (yb ** 0.56 - yt ** 0.57) * 1.14

    return sapc < 0.1 ? 0 : (sapc - 0.027) * 100
  }

  const sapc = (yb ** 0.65 - yt ** 0.62) * 1.14

  return sapc > -0.1 ? 0 : (sapc + 0.027) * 100
}

function composite(fg: Rgba, bg: Rgb): Rgb {
  const a = fg[3]

  return [fg[0] * a + bg[0] * (1 - a), fg[1] * a + bg[1] * (1 - a), fg[2] * a + bg[2] * (1 - a)]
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

function buildTokenTable(mode: 'dark' | 'light', accent: PortalAccent = 'blue'): Map<string, string> {
  const palette = mode === 'dark' ? portalTheme.darkColors! : portalTheme.colors
  const table = new Map<string, string>([
    ['--ui-base', palette.foreground],
    ['--ui-bg-chrome', palette.sidebarBackground ?? palette.background],
    ['--portal-skin-window', mode === 'dark' ? '#0a0a1a' : '#ededed']
  ])

  for (const token of PARSED) {
    const modeValue =
      mode === 'dark' ? (token.values.dark ?? token.values.base) : (token.values.light ?? token.values.base)

    if (modeValue !== undefined) {
      table.set(token.name, modeValue)
    }

    if (accent !== 'blue') {
      const override = token.overrides.find(entry => entry.condition === `[data-portal-accent='${accent}']`)

      if (override) {
        table.set(token.name, override.value)
      }
    }
  }

  return table
}

function evalColor(expr: string, table: Map<string, string>, seen = new Set<string>()): Rgba {
  const value = expr.trim()

  if (value === 'transparent') {
    return [0, 0, 0, 0]
  }

  if (/^#[0-9a-f]{3,6}$/i.test(value)) {
    const [r, g, b] = hexToRgb(value.toLowerCase())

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
        return evalColor(fallback, table, seen)
      }

      throw new Error(`Unresolved token ${name}`)
    }

    if (seen.has(name!)) {
      throw new Error(`Cyclic token ${name}`)
    }

    const next = new Set(seen)
    next.add(name!)

    return evalColor(resolved, table, next)
  }

  if (value.startsWith('color-mix(') && value.endsWith(')')) {
    const [space, rawA, rawB] = splitTopLevelCommas(value.slice(10, -1))

    if (space !== 'in srgb' || !rawA || !rawB) {
      throw new Error(`Unsupported color-mix: ${value}`)
    }

    const a = parseMixArg(rawA)
    const b = parseMixArg(rawB)
    const p1 = a.pct ?? (b.pct === null ? 0.5 : 1 - b.pct)
    const p2 = b.pct ?? 1 - p1
    const sum = p1 + p2
    const w1 = p1 / sum
    const w2 = p2 / sum
    const c1 = evalColor(a.expr, table, seen)
    const c2 = evalColor(b.expr, table, seen)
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

  throw new Error(`Unsupported CSS colour: ${value}`)
}

const solid = (token: string, table: Map<string, string>, backdrop: Rgb = [0, 0, 0]): Rgb =>
  composite(evalColor(`var(${token})`, table), backdrop)

describe('dark surface elevation monotonicity', () => {
  it('lifts dark Portal surfaces strictly from canvas -> sidebar -> stage -> cards -> composer -> elevated', () => {
    const dark = buildTokenTable('dark')
    const canvas = solid('--portal-surface-canvas', dark)
    const sidebar = solid('--portal-sidebar-background', dark, canvas)
    const stage = solid('--portal-surface-stage', dark, canvas)
    const page = solid('--portal-page-background', dark, canvas)
    const card = solid('--portal-surface-card', dark, page)
    const settingsCard = solid('--portal-settings-card', dark, page)
    const collection = solid('--portal-surface-collection', dark, page)
    const composer = solid('--portal-composer-fill', dark, stage)
    const elevated = solid('--portal-surface-elevated', dark, page)

    expect(relativeLuminance(sidebar)).toBeGreaterThan(relativeLuminance(canvas))
    expect(relativeLuminance(stage)).toBeGreaterThan(relativeLuminance(sidebar))
    expect(relativeLuminance(card)).toBeGreaterThan(relativeLuminance(page))
    expect(relativeLuminance(settingsCard)).toBeGreaterThan(relativeLuminance(page))
    expect(relativeLuminance(collection)).toBeGreaterThan(relativeLuminance(page))
    expect(relativeLuminance(composer)).toBeGreaterThan(relativeLuminance(stage))
    expect(relativeLuminance(elevated)).toBeGreaterThan(relativeLuminance(card))
    expect(relativeLuminance(elevated)).toBeGreaterThan(relativeLuminance(stage))
    expect(relativeLuminance(elevated)).toBeGreaterThan(relativeLuminance(page))
  })

  it('keeps portalTheme.darkColors monotonically elevated from sidebar -> background -> card -> popover', () => {
    const c = portalTheme.darkColors!

    expect(relativeLuminance(hexToRgb(c.background))).toBeGreaterThan(relativeLuminance(hexToRgb(c.sidebarBackground!)))
    expect(relativeLuminance(hexToRgb(c.card))).toBeGreaterThan(relativeLuminance(hexToRgb(c.background)))
    expect(relativeLuminance(hexToRgb(c.popover))).toBeGreaterThan(relativeLuminance(hexToRgb(c.card)))
  })
})

describe('dark mode dual-gate contrast (WCAG 2.2 AA + APCA)', () => {
  const dark = buildTokenTable('dark')
  const canvas = solid('--portal-surface-canvas', dark)
  const stage = solid('--portal-surface-stage', dark, canvas)
  const page = solid('--portal-page-background', dark, canvas)
  const card = solid('--portal-surface-card', dark, page)
  const elevated = solid('--portal-surface-elevated', dark, page)
  const surfaces = [
    ['stage', stage],
    ['card', card],
    ['elevated', elevated]
  ] as const

  it.each(surfaces)('clears WCAG AA and APCA targets for text and chrome roles on %s', (_name, bg) => {
    const primary = solid('--portal-text-primary', dark, bg)
    const secondary = solid('--portal-text-secondary', dark, bg)
    const tertiary = solid('--portal-text-tertiary', dark, bg)
    const chrome = solid('--portal-text-chrome', dark, bg)
    const disabled = solid('--portal-text-disabled', dark, bg)

    expect(wcagContrast(primary, bg)).toBeGreaterThanOrEqual(7)
    expect(Math.abs(apcaLc(primary, bg))).toBeGreaterThanOrEqual(85)

    expect(wcagContrast(secondary, bg)).toBeGreaterThanOrEqual(4.5)
    expect(Math.abs(apcaLc(secondary, bg))).toBeGreaterThanOrEqual(60)

    expect(wcagContrast(tertiary, bg)).toBeGreaterThanOrEqual(4.5)
    expect(Math.abs(apcaLc(tertiary, bg))).toBeGreaterThanOrEqual(45)

    // Chrome labels ("View" button, rail controls) must pass AA instead of failing at 40% ink.
    expect(wcagContrast(chrome, bg)).toBeGreaterThanOrEqual(4.5)
    expect(Math.abs(apcaLc(chrome, bg))).toBeGreaterThanOrEqual(45)

    // Explicit disabled floor stays legible (>= APCA Lc 30) instead of collapsing under stacked opacity.
    expect(Math.abs(apcaLc(disabled, bg))).toBeGreaterThanOrEqual(30)
  })

  it('clears WCAG 1.4.11 (>= 3:1) for field borders and brightens on hover', () => {
    for (const bg of [stage, card]) {
      const fieldBorder = solid('--portal-stroke-field', dark, bg)
      const hoverBorder = solid('--portal-stroke-strong', dark, bg)

      expect(wcagContrast(fieldBorder, bg)).toBeGreaterThanOrEqual(3.0)
      expect(wcagContrast(hoverBorder, bg)).toBeGreaterThan(wcagContrast(fieldBorder, bg))
    }
  })

  it.each(PORTAL_ACCENTS)('keeps %s primary button readable at rest, hover, and active in dark mode', accent => {
    const table = buildTokenTable('dark', accent)
    const brandFill = solid('--portal-surface-brand', table, card)
    const brandHover = solid('--portal-surface-brand-hover', table, card)
    const brandPressed = solid('--portal-surface-brand-pressed', table, card)
    const onBrand = solid('--portal-text-on-brand', table, brandFill)
    const brandInk = solid('--portal-text-brand', table, card)

    expect(wcagContrast(onBrand, brandFill)).toBeGreaterThanOrEqual(4.5)
    expect(wcagContrast(onBrand, brandHover)).toBeGreaterThanOrEqual(4.5)
    expect(wcagContrast(onBrand, brandPressed)).toBeGreaterThanOrEqual(4.5)
    expect(wcagContrast(brandFill, card)).toBeGreaterThanOrEqual(3.0)
    expect(wcagContrast(brandInk, card)).toBeGreaterThanOrEqual(4.5)
    expect(Math.abs(apcaLc(brandInk, card))).toBeGreaterThanOrEqual(60)
  })

  it('paints primary default buttons with on-brand ink globally in Portal (rest, hover, and active)', () => {
    const baseRule = /:root\[data-shell='portal'\]\s+:is\(button,\s*a\)\[data-size\]\[data-variant\]\[data-variant='default'\]\s*\{([^}]*)\}/.exec(
      controlsCss
    )?.[1]
    const hoverRule = /:root\[data-shell='portal'\]\s+:is\(button,\s*a\)\[data-size\]\[data-variant\]\[data-variant='default'\]:hover\s*\{([^}]*)\}/.exec(
      controlsCss
    )?.[1]
    const activeRule = /:root\[data-shell='portal'\]\s+:is\(button,\s*a\)\[data-size\]\[data-variant\]\[data-variant='default'\]:active\s*\{([^}]*)\}/.exec(
      controlsCss
    )?.[1]

    expect(baseRule).toContain('background-color: var(--portal-surface-brand)')
    expect(baseRule).toContain('color: var(--portal-text-on-brand)')
    expect(hoverRule).toContain('color: var(--portal-text-on-brand)')
    expect(activeRule).toContain('color: var(--portal-text-on-brand)')
  })
})
