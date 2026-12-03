/**
 * Precision Studio ("Direction C") theme and OKLCH neutral surface derivation engine.
 *
 * Derives a complete, monotonic neutral surface ladder (`inset < canvas < sidebar < stage < card < elevated`),
 * text hierarchy, border hierarchy, and accent/focus tokens from any user-picked base colour and accent
 * colour across Light, Dark Default, Dark Dimmed, and Dark High Contrast.
 *
 * Guardrails (enforced by clamping, never failing):
 * - Low-chroma studio neutrals (OKLCH C <= 0.024 on dark default/dimmed, <= 0.014 on dark HC,
 *   <= 0.022 on light) so tinted picks (slate, warm stone, pine, indigo, plum) visibly colour
 *   the app canvas, left sidebar, stage, and cards while extreme picks (#ff0000, #00ff00, #0000ff)
 *   still yield a restrained, glare-free studio neutral tint.
 * - Strict monotonic surface elevation (`inset < canvas < sidebar < stage < card < elevated`).
 * - Dual-gate contrast verification: WCAG 2.2 AA (>= 4.5:1 text, >= 3.0:1 non-text/borders/brand fill)
 *   AND APCA-W3 0.0.98G-4g (|Lc| >= 85 primary, >= 60 secondary & brand ink, >= 42 tertiary, >= 30 disabled).
 */

import { contrastRatio, parseColor, relativeLuminance } from '@hermes/shared/color'

import type { PortalAccent } from '@/store/portal-accent'

import { hexToOklch, mixOklab, normalizeHex, oklchToHex, readableInk } from './color'
import type { DesktopTheme, DesktopThemeColors } from './types'

export const PRECISION_STUDIO_THEME_NAME = 'precision-studio'

export const DARK_VARIANTS = ['default', 'dimmed', 'high-contrast'] as const
export type DarkVariant = (typeof DARK_VARIANTS)[number]

export const DEFAULT_BASE_COLOR_ID = 'slate'
export const DEFAULT_BASE_COLOR_HEX = '#131822'
export const PRECISION_STUDIO_DEFAULT_ACCENT = '#4a6cf7'
export const CUSTOM_BASE_COLOR_PREFIX = 'custom:'

export interface BaseColorSwatch {
  id: string
  hex: string
  /** Slightly brighter preview swatch colour so dark base picks remain visibly distinct in swatch grids. */
  previewDark: string
  previewLight: string
}

export const BASE_COLOR_SWATCHES: readonly BaseColorSwatch[] = [
  { id: 'slate', hex: '#131822', previewDark: '#27344a', previewLight: '#cfd8e8' },
  { id: 'graphite', hex: '#161618', previewDark: '#303136', previewLight: '#d8d9de' },
  { id: 'warm-stone', hex: '#1d1a17', previewDark: '#42382f', previewLight: '#e3d9ce' },
  { id: 'pine', hex: '#131b17', previewDark: '#253d32', previewLight: '#cde0d6' },
  { id: 'indigo', hex: '#151624', previewDark: '#2c2f4f', previewLight: '#d4d6eb' },
  { id: 'plum', hex: '#1d161e', previewDark: '#422c45', previewLight: '#e2d2e5' }
] as const

export const BASE_COLOR_SWATCH_IDS: readonly string[] = BASE_COLOR_SWATCHES.map(swatch => swatch.id)

/** Canonical hexes for the Portal shell's eight accent swatches when paired with Precision Studio. */
export const PORTAL_ACCENT_HEX: Record<PortalAccent, string> = {
  blue: PRECISION_STUDIO_DEFAULT_ACCENT,
  violet: '#7c5cff',
  pink: '#d93d7a',
  red: '#d94848',
  orange: '#d96b27',
  yellow: '#eab308',
  green: '#22c55e',
  cyan: '#22d3ee'
}

export interface ResolvedBaseColor {
  /** Swatch id, `custom:#rrggbb`, or `null` when matching the default (`slate`). */
  id: null | string
  hex: string
}

/**
 * Resolve `default`, a swatch id (`slate`, `graphite`, `warm-stone`, `pine`, `indigo`, `plum`),
 * `#rrggbb`, or `custom:#rrggbb` into a canonical base colour. Returns `undefined` for invalid input.
 */
export function resolveBaseColorPick(value: string): ResolvedBaseColor | undefined {
  const trimmed = value.trim().toLowerCase()

  if (!trimmed || trimmed === 'default' || trimmed === DEFAULT_BASE_COLOR_ID) {
    return { id: null, hex: DEFAULT_BASE_COLOR_HEX }
  }

  const swatch = BASE_COLOR_SWATCHES.find(candidate => candidate.id === trimmed)

  if (swatch) {
    return { id: swatch.id, hex: swatch.hex }
  }

  const raw = trimmed.startsWith(CUSTOM_BASE_COLOR_PREFIX) ? trimmed.slice(CUSTOM_BASE_COLOR_PREFIX.length) : trimmed
  const hex = normalizeHex(raw)

  if (!hex) {
    return undefined
  }

  if (hex === DEFAULT_BASE_COLOR_HEX) {
    return { id: null, hex: DEFAULT_BASE_COLOR_HEX }
  }

  const matchingSwatch = BASE_COLOR_SWATCHES.find(candidate => candidate.hex === hex)

  if (matchingSwatch) {
    return { id: matchingSwatch.id, hex: matchingSwatch.hex }
  }

  return { id: `${CUSTOM_BASE_COLOR_PREFIX}${hex}`, hex }
}

// ─── APCA-W3 0.0.98G-4g contrast math ────────────────────────────────────────

function apcaLuminance(hex: string): number {
  const rgb = parseColor(hex)

  if (!rgb) {
    return 0
  }

  const [r, g, b] = rgb.map(channel => (channel / 255) ** 2.4)
  const y = 0.2126729 * r + 0.7151522 * g + 0.072175 * b

  return y < 0.022 ? y + (0.022 - y) ** 1.414 : y
}

/** Signed APCA-W3 0.0.98G-4g Lc value (`> 0` dark-on-light, `< 0` light-on-dark). */
export function apcaLc(fgHex: string, bgHex: string): number {
  const txtY = apcaLuminance(fgHex)
  const bgY = apcaLuminance(bgHex)

  if (Math.abs(bgY - txtY) < 0.0005) {
    return 0
  }

  if (bgY > txtY) {
    const sapc = (bgY ** 0.56 - txtY ** 0.57) * 1.14

    return sapc < 0.1 ? 0 : (sapc - 0.027) * 100
  }

  const sapc = (bgY ** 0.65 - txtY ** 0.62) * 1.14

  return sapc > -0.1 ? 0 : (sapc + 0.027) * 100
}

function meetsDualGate(fg: string, surfaces: readonly string[], minWcag: number, minApca: number): boolean {
  return surfaces.every(
    surface => (contrastRatio(fg, surface) ?? 0) >= minWcag && Math.abs(apcaLc(fg, surface)) >= minApca
  )
}

/**
 * Walk OKLCH lightness (and gently taper chroma near extremes if needed) away from `surfaces`
 * until `fgHex` satisfies both WCAG 2.2 `minWcag` and APCA `minApca` on every surface in `surfaces`.
 */
export function clampDualContrast(
  fgHex: string,
  surfaces: readonly string[],
  mode: 'light' | 'dark',
  minWcag: number,
  minApca: number
): string {
  if (meetsDualGate(fgHex, surfaces, minWcag, minApca)) {
    return fgHex
  }

  const lch = hexToOklch(fgHex)

  if (!lch) {
    return mode === 'dark' ? '#ffffff' : '#0b0d11'
  }

  const dir = mode === 'dark' ? 1 : -1

  for (let step = 1; step <= 80; step += 1) {
    const l = Math.min(0.995, Math.max(0.02, lch.l + dir * step * 0.012))
    // Taper chroma slightly near pure white/black so extreme hues reach high Lc cleanly.
    const edgeFactor = l > 0.88 || l < 0.18 ? Math.max(0.15, 1 - step * 0.015) : 1
    const candidate = oklchToHex({ l, c: lch.c * edgeFactor, h: lch.h })

    if (meetsDualGate(candidate, surfaces, minWcag, minApca)) {
      return candidate
    }

    if ((dir > 0 && l >= 0.995) || (dir < 0 && l <= 0.02)) {
      break
    }
  }

  return mode === 'dark' ? '#ffffff' : '#0b0d11'
}

// ─── Surface ladder derivation ───────────────────────────────────────────────

export interface PrecisionSurfaceLadder {
  inset: string
  canvas: string
  sidebar: string
  stage: string
  card: string
  control: string
  elevated: string
}

interface LadderSpec {
  l: readonly [number, number, number, number, number, number, number]
  maxChroma: number
  minTintedChroma: number
  chromaScale: number
}

const DARK_LADDER_SPECS: Record<DarkVariant, LadderSpec> = {
  // Matches TOKENS.md Precision Studio Dark (`#0d0f13` → `#111318` → `#14171d` → `#171b22` → `#1d222b` → `#242a35`)
  default: {
    l: [0.162, 0.184, 0.206, 0.226, 0.254, 0.284, 0.316],
    maxChroma: 0.024,
    minTintedChroma: 0.016,
    chromaScale: 0.34
  },
  // Matches TOKENS.md Dark Dimmed (`#14171c` → `#1c2128` → `#22272e` → `#272d36` → `#2d333b`)
  dimmed: {
    l: [0.205, 0.232, 0.256, 0.278, 0.304, 0.332, 0.362],
    maxChroma: 0.024,
    minTintedChroma: 0.016,
    chromaScale: 0.34
  },
  // Matches TOKENS.md Dark High Contrast (`#050608` → `#0a0c10` → `#0f1217` → `#141820` → `#1c212c`)
  'high-contrast': {
    l: [0.095, 0.135, 0.172, 0.205, 0.244, 0.282, 0.322],
    maxChroma: 0.014,
    minTintedChroma: 0.009,
    chromaScale: 0.2
  }
}

const LIGHT_LADDER_SPEC: LadderSpec = {
  // Crisp monotonic paper elevation: inset < canvas < sidebar < stage < card < elevated
  l: [0.916, 0.938, 0.958, 0.976, 0.99, 0.946, 1.0],
  maxChroma: 0.022,
  minTintedChroma: 0.014,
  chromaScale: 0.26
}

function extractNeutralTint(baseHex: string, spec: LadderSpec): { c: number; h: number } {
  const normalized = normalizeHex(baseHex) ?? DEFAULT_BASE_COLOR_HEX
  const lch = hexToOklch(normalized)

  if (!lch || lch.c < 0.006) {
    return { c: 0, h: lch?.h ?? 255 }
  }

  const c = Math.min(spec.maxChroma, Math.max(spec.minTintedChroma, lch.c * spec.chromaScale))

  return { c, h: lch.h }
}

/**
 * Derive a strictly monotonic, low-chroma neutral surface ladder from any base colour.
 * In dark mode: `inset < canvas < sidebar < stage < card < control < elevated`.
 * In light mode: `inset < canvas < sidebar < stage < card < elevated` (with `control` subtly recessed on cards).
 */
export function deriveSurfaceLadder(
  baseHex: string,
  mode: 'light' | 'dark',
  variant: DarkVariant = 'default'
): PrecisionSurfaceLadder {
  const spec = mode === 'dark' ? DARK_LADDER_SPECS[variant] : LIGHT_LADDER_SPEC
  const { c, h } = extractNeutralTint(baseHex, spec)

  // Keep tint clearly visible across canvas, left sidebar, stage, and cards while tapering only near pure white.
  const rungMultipliers = mode === 'dark' ? [0.85, 0.92, 0.96, 1.0, 1.0, 1.0, 1.0] : [1.0, 0.95, 0.88, 0.72, 0.45, 0.9, 0.16]

  const buildRung = (index: number, lOverride?: number): string => {
    const l = lOverride ?? spec.l[index]
    const rungC = Math.min(spec.maxChroma, c * rungMultipliers[index])

    return oklchToHex({ l, c: rungC, h })
  }

  const keys = ['inset', 'canvas', 'sidebar', 'stage', 'card', 'control', 'elevated'] as const

  const result: Record<(typeof keys)[number], string> = {
    inset: buildRung(0),
    canvas: buildRung(1),
    sidebar: buildRung(2),
    stage: buildRung(3),
    card: buildRung(4),
    control: buildRung(5),
    elevated: buildRung(6)
  }

  // Enforce strict monotonic luminance along the elevation chain against any sRGB rounding edge case.
  const monotonicChain: readonly (keyof PrecisionSurfaceLadder)[] =
    mode === 'dark'
      ? ['inset', 'canvas', 'sidebar', 'stage', 'card', 'control', 'elevated']
      : ['inset', 'canvas', 'sidebar', 'stage', 'card', 'elevated']

  for (let i = 1; i < monotonicChain.length; i += 1) {
    const prevKey = monotonicChain[i - 1]
    const currKey = monotonicChain[i]
    const prevLum = relativeLuminance(result[prevKey]) ?? 0
    let currLum = relativeLuminance(result[currKey]) ?? 0

    if (currLum <= prevLum + 0.0005) {
      const baseLch = hexToOklch(result[currKey]) ?? { l: spec.l[i], c, h }

      for (let step = 1; step <= 20; step += 1) {
        const nextHex = oklchToHex({ ...baseLch, l: Math.min(1, baseLch.l + step * 0.006) })
        const nextLum = relativeLuminance(nextHex) ?? 0

        if (nextLum > prevLum + 0.0005) {
          result[currKey] = nextHex
          currLum = nextLum

          break
        }
      }
    }
  }

  return result
}

// ─── Complete Precision Studio palette derivation ────────────────────────────

export interface PrecisionTextTokens {
  primary: string
  secondary: string
  tertiary: string
  disabled: string
}

export interface PrecisionBorderTokens {
  hairline: string
  edge: string
  control: string
  field: string
  strong: string
}

export interface PrecisionBrandTokens {
  fill: string
  hover: string
  pressed: string
  onBrand: string
  ink: string
  focusRing: string
  focusKnockout: string
  selectionBg: string
  selectionBorder: string
}

export interface PrecisionDerivedPalette {
  mode: 'light' | 'dark'
  variant: DarkVariant
  baseHex: string
  accentHex: string
  surfaces: PrecisionSurfaceLadder
  text: PrecisionTextTokens
  borders: PrecisionBorderTokens
  brand: PrecisionBrandTokens
  themeColors: DesktopThemeColors
}

function deriveHcDarkBrandFill(
  accentLch: { l: number; c: number; h: number },
  panelSurfaces: readonly string[]
): { fill: string; onBrand: string } {
  // High Contrast dark uses inverted M3 Tone 80 brand fill with near-black ink for >= 7:1 AAA contrast.
  const onBrand = '#08090c'
  const seed = oklchToHex({ l: Math.max(0.78, accentLch.l), c: Math.min(accentLch.c, 0.16), h: accentLch.h })
  const lifted = clampDualContrast(seed, [...panelSurfaces, onBrand], 'dark', 4.5, 60)
  const fill = clampDualContrast(lifted, [onBrand], 'dark', 7.0, 75)

  return { fill, onBrand }
}

function searchStandardBrandFill(
  accentLch: { l: number; c: number; h: number },
  panelSurfaces: readonly string[],
  mode: 'light' | 'dark'
): string {
  const startL =
    mode === 'dark' ? Math.min(0.84, Math.max(0.56, accentLch.l)) : Math.max(0.32, Math.min(0.56, accentLch.l))

  const okFill = (hex: string): boolean => {
    const ink = readableInk(hex)
    const panelsOk = panelSurfaces.every(surface => (contrastRatio(hex, surface) ?? 0) >= 3.0)
    const inkOk = (contrastRatio(hex, ink) ?? 0) >= 4.5 && Math.abs(apcaLc(ink, hex)) >= 60

    return panelsOk && inkOk
  }

  const initial = oklchToHex({ l: startL, c: accentLch.c, h: accentLch.h })

  if (okFill(initial)) {
    return initial
  }

  const preferDeepFirst = mode === 'light' || accentLch.l < 0.72

  for (let delta = 1; delta <= 45; delta += 1) {
    const deeper = Math.max(mode === 'dark' ? 0.44 : 0.18, startL - delta * 0.012)
    const lighter = Math.min(mode === 'dark' ? 0.95 : 0.72, startL + delta * 0.012)
    const candidates = preferDeepFirst ? [deeper, lighter] : [lighter, deeper]

    for (const l of candidates) {
      const probe = oklchToHex({ l, c: accentLch.c, h: accentLch.h })

      if (okFill(probe)) {
        return probe
      }
    }
  }

  return mode === 'dark' ? '#7aa2ff' : '#2647d9'
}

function stepInteractiveBrandFill(
  fill: string,
  fillLch: { l: number; c: number; h: number },
  onBrand: string,
  deltas: readonly [number, number],
  minInkOnFill: number,
  minApcaOnFill: number
): string {
  for (const delta of deltas) {
    const probe = oklchToHex({
      l: Math.min(0.96, Math.max(0.16, fillLch.l + delta)),
      c: fillLch.c,
      h: fillLch.h
    })

    if (
      (contrastRatio(probe, onBrand) ?? 0) >= minInkOnFill &&
      Math.abs(apcaLc(onBrand, probe)) >= minApcaOnFill - 2
    ) {
      return probe
    }
  }

  return fill
}

function deriveBrandTokens(
  accentHex: string,
  surfaces: PrecisionSurfaceLadder,
  mode: 'light' | 'dark',
  variant: DarkVariant
): PrecisionBrandTokens {
  const normalized = normalizeHex(accentHex) ?? PRECISION_STUDIO_DEFAULT_ACCENT
  const accentLch = hexToOklch(normalized) ?? { l: 0.56, c: 0.2, h: 263 }
  const isHcDark = mode === 'dark' && variant === 'high-contrast'
  const panelSurfaces = [surfaces.sidebar, surfaces.stage, surfaces.card, surfaces.elevated]
  const minInkOnFill = isHcDark ? 7.0 : 4.5
  const minApcaOnFill = isHcDark ? 75 : 60

  const primaryFill = isHcDark
    ? deriveHcDarkBrandFill(accentLch, panelSurfaces)
    : (() => {
        const fill = searchStandardBrandFill(accentLch, panelSurfaces, mode)

        return { fill, onBrand: readableInk(fill) }
      })()

  const { fill, onBrand } = primaryFill
  const fillLch = hexToOklch(fill) ?? accentLch
  const preferBrightHover = onBrand === '#161616' || onBrand === '#08090c'
  const sign = preferBrightHover ? 1 : -1

  const hover = stepInteractiveBrandFill(
    fill,
    fillLch,
    onBrand,
    [sign * 0.045, -sign * 0.04],
    minInkOnFill,
    minApcaOnFill
  )

  const pressed = stepInteractiveBrandFill(
    fill,
    fillLch,
    onBrand,
    [sign * 0.08, -sign * 0.07],
    minInkOnFill,
    minApcaOnFill
  )

  const inkSeed = oklchToHex({
    l: mode === 'dark' ? Math.max(0.74, accentLch.l) : Math.min(0.46, accentLch.l),
    c: Math.min(accentLch.c, mode === 'dark' ? 0.16 : 0.2),
    h: accentLch.h
  })

  const ink = clampDualContrast(inkSeed, panelSurfaces, mode, isHcDark ? 7.0 : 4.5, isHcDark ? 75 : 60)

  const focusSeed = oklchToHex({
    l: mode === 'dark' ? Math.max(0.72, accentLch.l) : Math.min(0.5, accentLch.l),
    c: Math.min(accentLch.c, 0.18),
    h: accentLch.h
  })

  const focusRing = clampDualContrast(
    focusSeed,
    [surfaces.canvas, ...panelSurfaces],
    mode,
    isHcDark ? 4.5 : 3.0,
    isHcDark ? 60 : 45
  )

  return {
    fill,
    hover,
    pressed,
    onBrand,
    ink,
    focusRing,
    focusKnockout: surfaces.canvas,
    selectionBg: mixOklab(surfaces.stage, fill, mode === 'dark' ? 0.18 : 0.12),
    selectionBorder: mixOklab(surfaces.stage, fill, mode === 'dark' ? 0.45 : 0.35)
  }
}

interface ContrastProfile {
  primaryL: number
  secondaryL: number
  tertiaryL: number
  disabledL: number
  primaryMin: readonly [number, number]
  secondaryMin: readonly [number, number]
  tertiaryMin: readonly [number, number]
  disabledMin: readonly [number, number]
  fieldL: number
  strongL: number
  fieldMin: readonly [number, number]
  strongMin: readonly [number, number]
}

const CONTRAST_PROFILES: Record<'light' | 'dark' | 'dark-hc', ContrastProfile> = {
  light: {
    primaryL: 0.16,
    secondaryL: 0.38,
    tertiaryL: 0.48,
    disabledL: 0.59,
    primaryMin: [9.0, 85],
    secondaryMin: [5.5, 60],
    tertiaryMin: [4.5, 44],
    disabledMin: [2.3, 30],
    fieldL: 0.56,
    strongL: 0.46,
    fieldMin: [3.0, 22],
    strongMin: [3.6, 30]
  },
  dark: {
    primaryL: 0.945,
    secondaryL: 0.785,
    tertiaryL: 0.675,
    disabledL: 0.56,
    primaryMin: [9.0, 85],
    secondaryMin: [5.5, 60],
    tertiaryMin: [4.5, 44],
    disabledMin: [2.3, 30],
    fieldL: 0.56,
    strongL: 0.64,
    fieldMin: [3.0, 22],
    strongMin: [3.6, 30]
  },
  'dark-hc': {
    primaryL: 0.985,
    secondaryL: 0.86,
    tertiaryL: 0.76,
    disabledL: 0.62,
    primaryMin: [12.0, 95],
    secondaryMin: [7.5, 75],
    tertiaryMin: [5.5, 55],
    disabledMin: [3.2, 36],
    fieldL: 0.64,
    strongL: 0.72,
    fieldMin: [4.5, 38],
    strongMin: [6.0, 48]
  }
}

function deriveTextTokens(
  surfaces: readonly string[],
  mode: 'light' | 'dark',
  profile: ContrastProfile,
  tintC: number,
  tintH: number
): PrecisionTextTokens {
  const c = Math.min(tintC, 0.008)

  return {
    primary: clampDualContrast(
      oklchToHex({ l: profile.primaryL, c: c * 0.6, h: tintH }),
      surfaces,
      mode,
      profile.primaryMin[0],
      profile.primaryMin[1]
    ),
    secondary: clampDualContrast(
      oklchToHex({ l: profile.secondaryL, c, h: tintH }),
      surfaces,
      mode,
      profile.secondaryMin[0],
      profile.secondaryMin[1]
    ),
    tertiary: clampDualContrast(
      oklchToHex({ l: profile.tertiaryL, c, h: tintH }),
      surfaces,
      mode,
      profile.tertiaryMin[0],
      profile.tertiaryMin[1]
    ),
    disabled: clampDualContrast(
      oklchToHex({ l: profile.disabledL, c: c * 0.8, h: tintH }),
      surfaces,
      mode,
      profile.disabledMin[0],
      profile.disabledMin[1]
    )
  }
}

function deriveBorderTokens(
  surfaces: PrecisionSurfaceLadder,
  mode: 'light' | 'dark',
  isHcDark: boolean,
  profile: ContrastProfile,
  tintC: number,
  tintH: number
): PrecisionBorderTokens {
  const borderSurfaces = [surfaces.sidebar, surfaces.stage, surfaces.card, surfaces.elevated]
  const c = Math.min(tintC, 0.01)

  const hairline = isHcDark
    ? clampDualContrast(oklchToHex({ l: 0.44, c, h: tintH }), borderSurfaces, mode, 2.2, 15)
    : oklchToHex({ l: mode === 'dark' ? 0.305 : 0.88, c, h: tintH })

  const edge = isHcDark
    ? clampDualContrast(oklchToHex({ l: 0.48, c, h: tintH }), borderSurfaces, mode, 2.6, 20)
    : oklchToHex({ l: mode === 'dark' ? 0.34 : 0.84, c, h: tintH })

  const control = isHcDark
    ? clampDualContrast(oklchToHex({ l: 0.58, c, h: tintH }), borderSurfaces, mode, 3.8, 32)
    : clampDualContrast(
        oklchToHex({ l: mode === 'dark' ? 0.41 : 0.75, c, h: tintH }),
        [surfaces.stage, surfaces.card],
        mode,
        1.6,
        10
      )

  return {
    hairline,
    edge,
    control,
    field: clampDualContrast(
      oklchToHex({ l: profile.fieldL, c, h: tintH }),
      borderSurfaces,
      mode,
      profile.fieldMin[0],
      profile.fieldMin[1]
    ),
    strong: clampDualContrast(
      oklchToHex({ l: profile.strongL, c, h: tintH }),
      borderSurfaces,
      mode,
      profile.strongMin[0],
      profile.strongMin[1]
    )
  }
}

/**
 * Derive the full Precision Studio token set + `DesktopThemeColors` for any `(baseHex, accentHex, mode, variant)`.
 */
export function derivePrecisionPalette(
  baseHex: string,
  accentHex: string,
  mode: 'light' | 'dark',
  variant: DarkVariant = 'default'
): PrecisionDerivedPalette {
  const normalizedBase = normalizeHex(baseHex) ?? DEFAULT_BASE_COLOR_HEX
  const normalizedAccent = normalizeHex(accentHex) ?? PRECISION_STUDIO_DEFAULT_ACCENT
  const effectiveVariant: DarkVariant = mode === 'dark' ? variant : 'default'
  const isHcDark = mode === 'dark' && effectiveVariant === 'high-contrast'
  const surfaces = deriveSurfaceLadder(normalizedBase, mode, effectiveVariant)
  const spec = mode === 'dark' ? DARK_LADDER_SPECS[effectiveVariant] : LIGHT_LADDER_SPEC
  const { c: tintC, h: tintH } = extractNeutralTint(normalizedBase, spec)
  const profileKey = mode === 'light' ? 'light' : isHcDark ? 'dark-hc' : 'dark'
  const profile = CONTRAST_PROFILES[profileKey]

  const textSurfaces = [surfaces.canvas, surfaces.sidebar, surfaces.stage, surfaces.card, surfaces.elevated]
  const text = deriveTextTokens(textSurfaces, mode, profile, tintC, tintH)
  const borders = deriveBorderTokens(surfaces, mode, isHcDark, profile, tintC, tintH)
  const brand = deriveBrandTokens(normalizedAccent, surfaces, mode, effectiveVariant)

  const destructive = clampDualContrast(
    mode === 'dark' ? '#f87171' : '#c62828',
    [surfaces.sidebar, surfaces.stage, surfaces.card, surfaces.elevated],
    mode,
    4.5,
    50
  )

  const themeColors: DesktopThemeColors = {
    background: surfaces.stage,
    foreground: text.primary,
    card: surfaces.card,
    cardForeground: text.primary,
    muted: surfaces.control,
    mutedForeground: text.secondary,
    popover: surfaces.elevated,
    popoverForeground: text.primary,
    primary: brand.ink,
    primaryForeground: readableInk(brand.ink),
    secondary: surfaces.control,
    secondaryForeground: text.primary,
    accent: brand.selectionBg,
    accentForeground: text.primary,
    border: borders.edge,
    input: borders.field,
    ring: brand.focusRing,
    midground: brand.fill,
    midgroundForeground: brand.onBrand,
    destructive,
    destructiveForeground: readableInk(destructive),
    sidebarBackground: surfaces.sidebar,
    sidebarBorder: borders.hairline,
    userBubble: surfaces.card,
    userBubbleBorder: borders.edge
  }

  return {
    mode,
    variant: effectiveVariant,
    baseHex: normalizedBase,
    accentHex: normalizedAccent,
    surfaces,
    text,
    borders,
    brand,
    themeColors
  }
}

/**
 * Build the scoped CSS variable override block injected via `DesktopTheme.customCSS` when
 * Precision Studio is active. Overrides only `--portal-*` surface/text/stroke/brand/focus tokens
 * without touching other themes, skins, or plugins.
 */
export function buildPrecisionStudioCustomCSS(palette: PrecisionDerivedPalette): string {
  const { surfaces, text, borders, brand, mode, variant } = palette
  const isDark = mode === 'dark'
  const isHc = isDark && variant === 'high-contrast'

  const shadowFloating = isDark
    ? '0 8px 24px rgb(0 0 0 / 0.48), 0 0 0 1px ' + borders.control
    : '0 8px 24px rgb(15 23 42 / 0.12), 0 0 0 1px ' + borders.control

  const topHighlight = isDark && !isHc ? 'inset 0 1px 0 0 rgb(255 255 255 / 0.06)' : 'none'
  const activeNavBg = mixOklab(surfaces.sidebar, brand.fill, isDark ? 0.16 : 0.11)
  const controlHover = mixOklab(surfaces.control, text.primary, isDark ? 0.08 : 0.06)
  const controlPressed = mixOklab(surfaces.control, text.primary, isDark ? 0.14 : 0.11)
  const hoverRow = mixOklab(surfaces.sidebar, text.primary, isDark ? 0.06 : 0.05)

  return [
    `:root[data-shell='portal'][data-custom-skin],`,
    `:root[data-shell='portal'][data-custom-skin].dark,`,
    `:root[data-shell='portal'][data-custom-skin]:not(.dark) {`,
    `  --portal-skin-window: ${surfaces.canvas};`,
    `  --portal-surface-canvas: ${surfaces.canvas};`,
    `  --ui-bg-chrome: ${surfaces.canvas};`,
    `  --portal-sidebar-background: ${surfaces.sidebar};`,
    `  --portal-sidebar-panel-background: ${surfaces.sidebar};`,
    `  --portal-page-sidebar-background: ${surfaces.sidebar};`,
    `  --ui-bg-sidebar: ${surfaces.sidebar};`,
    `  --ui-sidebar-surface-background: ${surfaces.sidebar};`,
    `  --portal-surface-stage: ${surfaces.stage};`,
    `  --portal-surface-stage-veil: ${surfaces.stage};`,
    `  --portal-surface-stage-veil-conversation: ${surfaces.stage};`,
    `  --portal-page-background: ${surfaces.stage};`,
    `  --ui-chat-surface-background: ${surfaces.stage};`,
    `  --ui-editor-surface-background: ${surfaces.stage};`,
    `  --portal-surface-card: ${surfaces.card};`,
    `  --portal-settings-card: ${surfaces.card};`,
    `  --portal-surface-collection: ${surfaces.card};`,
    `  --portal-composer-fill: ${surfaces.card};`,
    `  --portal-surface-elevated: ${surfaces.elevated};`,
    `  --ui-bg-elevated: ${surfaces.elevated};`,
    `  --ui-bg-card: ${surfaces.card};`,
    `  --portal-surface-inset: ${surfaces.inset};`,
    `  --portal-surface-control: ${surfaces.control};`,
    `  --portal-surface-control-hover: ${controlHover};`,
    `  --portal-surface-control-pressed: ${controlPressed};`,
    `  --portal-surface-chrome: ${surfaces.control};`,
    `  --portal-surface-chrome-hover: ${controlHover};`,
    `  --portal-surface-chrome-pressed: ${controlPressed};`,
    `  --portal-status-chip-fill: ${surfaces.control};`,
    `  --portal-surface-brand-selected: ${brand.selectionBg};`,
    `  --portal-surface-nav-active: ${activeNavBg};`,
    `  --portal-welcome-card: ${surfaces.card};`,
    `  --portal-choice-rim: ${surfaces.card};`,
    `  --portal-sidebar-hover: ${hoverRow};`,
    `  --portal-sidebar-row-selected: ${activeNavBg};`,
    `  --portal-sidebar-agent-fill: ${surfaces.card};`,
    `  --portal-sidebar-agent-fill-open: ${surfaces.control};`,
    `  --portal-sidebar-agent-rule: ${borders.hairline};`,
    `  --portal-sidebar-agent-rule-open: ${borders.control};`,
    `  --portal-text-primary: ${text.primary};`,
    `  --portal-text-secondary: ${text.secondary};`,
    `  --portal-text-tertiary: ${text.tertiary};`,
    `  --portal-text-quaternary: ${text.tertiary};`,
    `  --portal-text-chrome: ${text.tertiary};`,
    `  --portal-text-disabled: ${text.disabled};`,
    `  --portal-text-brand: ${brand.ink};`,
    `  --portal-text-on-brand: ${brand.onBrand};`,
    `  --portal-surface-brand: ${brand.fill};`,
    `  --portal-surface-brand-hover: ${brand.hover};`,
    `  --portal-surface-brand-pressed: ${brand.pressed};`,
    `  --portal-surface-brand-tint: ${brand.selectionBg};`,
    `  --portal-stroke-hairline: ${borders.hairline};`,
    `  --portal-stroke-divider: ${borders.hairline};`,
    `  --portal-stroke-edge: ${borders.edge};`,
    `  --portal-stroke-card: ${borders.edge};`,
    `  --portal-stroke-control: ${borders.control};`,
    `  --portal-stroke-field: ${borders.field};`,
    `  --portal-stroke-strong: ${borders.strong};`,
    `  --portal-stroke-brand: ${brand.selectionBorder};`,
    `  --portal-focus-ring-color: ${brand.focusRing};`,
    `  --portal-focus-ring-knockout: ${brand.focusKnockout};`,
    `  --portal-shadow-floating: ${shadowFloating};`,
    `  --portal-highlight-top: ${topHighlight};`,
    `  --ui-text-primary: ${text.primary};`,
    `  --ui-text-secondary: ${text.secondary};`,
    `  --ui-text-tertiary: ${text.tertiary};`,
    `  --ui-text-quaternary: ${text.disabled};`,
    `}`,
    `/* Precision Studio: replace the rainbow spectrum composer edge with a quiet studio hairline`,
    `   at rest and a single-colour brand accent indicator on focus/drag; Portal stays untouched. */`,
    `:root[data-shell='portal'][data-custom-skin] .portal-composer-edge {`,
    `  height: 1px;`,
    `  opacity: 0.72;`,
    `  background: var(--portal-stroke-control);`,
    `}`,
    `:root[data-shell='portal'][data-custom-skin] [data-slot='composer-root']:focus-within .portal-composer-edge,`,
    `:root[data-shell='portal'][data-custom-skin] [data-slot='composer-root'][data-drag-active] .portal-composer-edge {`,
    `  height: 2px;`,
    `  opacity: 1;`,
    `  background: var(--portal-surface-brand);`,
    `}`
  ].join('\n')
}

const PRECISION_LIGHT_TERMINAL: NonNullable<DesktopTheme['terminal']> = {
  foreground: '#171c26',
  black: '#1e2430',
  red: '#c62828',
  green: '#15803d',
  yellow: '#a16207',
  blue: '#2554d4',
  magenta: '#7e22ce',
  cyan: '#0e7490',
  white: '#525c70',
  brightBlack: '#475063',
  brightRed: '#dc2626',
  brightGreen: '#16a34a',
  brightYellow: '#ca8a04',
  brightBlue: '#3b6ef5',
  brightMagenta: '#9333ea',
  brightCyan: '#0891b2',
  brightWhite: '#7c869c'
}

const PRECISION_DARK_TERMINAL: NonNullable<DesktopTheme['darkTerminal']> = {
  foreground: '#eef1f6',
  black: '#3e4656',
  red: '#f87171',
  green: '#4ade80',
  yellow: '#fbbf24',
  blue: '#7aa2ff',
  magenta: '#c084fc',
  cyan: '#38bdf8',
  white: '#b8c0d0',
  brightBlack: '#68738a',
  brightRed: '#fca5a5',
  brightGreen: '#86efac',
  brightYellow: '#fde047',
  brightBlue: '#9cbaff',
  brightMagenta: '#d8b4fe',
  brightCyan: '#7dd3fc',
  brightWhite: '#ffffff'
}

/** Build a complete `DesktopTheme` for Precision Studio from `(baseHex, accentHex, mode, variant)`. */
export function buildPrecisionStudioTheme(options?: {
  accentHex?: string
  baseHex?: string
  mode?: 'light' | 'dark'
  variant?: DarkVariant
}): DesktopTheme {
  const baseHex = options?.baseHex ?? DEFAULT_BASE_COLOR_HEX
  const accentHex = options?.accentHex ?? PRECISION_STUDIO_DEFAULT_ACCENT
  const mode = options?.mode ?? 'dark'
  const variant = options?.variant ?? 'default'

  const lightPalette = derivePrecisionPalette(baseHex, accentHex, 'light', 'default')
  const darkPalette = derivePrecisionPalette(baseHex, accentHex, 'dark', variant)
  const activePalette = mode === 'dark' ? darkPalette : lightPalette

  return {
    name: PRECISION_STUDIO_THEME_NAME,
    label: 'Precision Studio',
    description: 'Neutral slate elevation, WCAG/APCA calibrated contrast, customisable base & dark variants',
    colors: lightPalette.themeColors,
    darkColors: darkPalette.themeColors,
    terminal: PRECISION_LIGHT_TERMINAL,
    darkTerminal: PRECISION_DARK_TERMINAL,
    customCSS: buildPrecisionStudioCustomCSS(activePalette)
  }
}

/** Static default Precision Studio preset registered in `BUILTIN_THEMES`. */
export const precisionStudioTheme: DesktopTheme = buildPrecisionStudioTheme()
