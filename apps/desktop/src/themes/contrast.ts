/**
 * WCAG AA contrast auditing and OKLCH-preserving enforcement for desktop themes (HADESK-309).
 *
 * Baseline:
 * - Normal text: >= 4.5:1
 * - Large text, icons, focus rings, and interactive control borders: >= 3.0:1
 */

import { contrastRatio, mix, parseColor, relativeLuminance, toHex } from '@hermes/shared/color'

import { ensureContrastOklch, normalizeHex, readableInk } from './color'
import type { DesktopTheme, DesktopThemeColors } from './types'

export const WCAG_AA_TEXT = 4.5
export const WCAG_AA_UI = 3.0

export type ContrastRole = 'text' | 'ui'

export interface ContrastIssue {
  background: string
  backgroundKey: string
  foreground: string
  foregroundKey: string
  minRatio: number
  ratio: number
  role: ContrastRole
}

export interface ThemeContrastReport {
  hasUnverifiableCustomCss: boolean
  issues: {
    dark: ContrastIssue[]
    light: ContrastIssue[]
  }
  passing: boolean
  /** Palette keys whose declared value is not a color this audit can measure. */
  unverifiable: {
    dark: string[]
    light: string[]
  }
}

const COLOR_MIX_SRGB_RE =
  /^color-mix\(\s*in\s+srgb\s*,\s*([^,\s]+)\s+([\d.]+)%\s*,\s*([^)\s]+)\s*\)$/i

/** `rgb()` / `rgba()` with optional alpha, comma- or space-separated (CSS Color 4). */
const RGB_FN_RE = /^rgba?\(\s*([\d.]+)\s*[,\s]\s*([\d.]+)\s*[,\s]\s*([\d.]+)\s*(?:[,/]\s*([\d.]+%?)\s*)?\)$/i

/** Compose a foreground's alpha over an opaque backdrop. */
function flattenAlpha(rgb: readonly number[], alpha: number, backdrop: string): null | string {
  const base = parseColor(backdrop)

  if (!base || !Number.isFinite(alpha)) {
    return null
  }

  const a = Math.min(1, Math.max(0, alpha))

  return toHex([
    base[0]! + (rgb[0]! - base[0]!) * a,
    base[1]! + (rgb[1]! - base[1]!) * a,
    base[2]! + (rgb[2]! - base[2]!) * a
  ])
}

/**
 * Resolve a literal hex/rgb color or simple `color-mix(in srgb, a pct%, b)` over a backdrop.
 *
 * Alpha survives the trip: `#rgba`, `#rrggbbaa`, `rgba()` and `color-mix()` results are
 * flattened over `backdrop`, because a theme that paints 10% ink is measured as what the
 * eye sees, not as its opaque hue. `null` means "not a color this audit can measure" and
 * the caller reports it as unverifiable instead of passing it.
 */
export function resolveColorHex(value: unknown, backdrop = '#ffffff'): string | null {
  if (typeof value !== 'string') {
    return null
  }

  const trimmed = value.trim()

  if (!trimmed) {
    return null
  }

  const opaqueBackdrop = normalizeHex(backdrop, '#000000') ?? '#ffffff'
  const lower = trimmed.toLowerCase()

  if (lower === 'transparent') {
    return opaqueBackdrop
  }

  // normalizeHex also flattens #rgba / #rrggbbaa and expands #rgb shorthand.
  const direct = normalizeHex(trimmed, opaqueBackdrop)

  if (direct) {
    return direct
  }

  const rgbMatch = RGB_FN_RE.exec(trimmed)

  if (rgbMatch) {
    const channels = [rgbMatch[1], rgbMatch[2], rgbMatch[3]].map(Number)

    if (channels.some(channel => !Number.isFinite(channel) || channel < 0 || channel > 255)) {
      return null
    }

    const rawAlpha = rgbMatch[4]
    const alpha =
      rawAlpha === undefined
        ? 1
        : rawAlpha.endsWith('%')
          ? Number(rawAlpha.slice(0, -1)) / 100
          : Number(rawAlpha)

    return flattenAlpha(channels, alpha, opaqueBackdrop)
  }

  const mixMatch = COLOR_MIX_SRGB_RE.exec(trimmed)

  if (!mixMatch) {
    return null
  }

  const [, leftRaw, pctRaw, rightRaw] = mixMatch
  const pct = Number(pctRaw) / 100

  if (!Number.isFinite(pct) || pct < 0 || pct > 1) {
    return null
  }

  const left = leftRaw.toLowerCase() === 'transparent' ? backdrop : resolveColorHex(leftRaw, backdrop)
  const right = rightRaw.toLowerCase() === 'transparent' ? backdrop : resolveColorHex(rightRaw, backdrop)

  if (!left || !right) {
    return null
  }

  // `mix(a, b, t)` moves from `a` toward `b` by `t`, so `left pct%` + `right (1-pct)%` is `mix(right, left, pct)`.
  return mix(right, left, pct)
}

function checkPair(
  issues: ContrastIssue[],
  unverifiable: string[],
  foregroundKey: string,
  foregroundValue: unknown,
  backgroundKey: string,
  backgroundValue: unknown,
  role: ContrastRole,
  fallbackBackdrop: string
): void {
  const bg = resolveColorHex(backgroundValue, fallbackBackdrop)
  const fg = resolveColorHex(foregroundValue, bg ?? fallbackBackdrop)

  // A declared value the audit cannot measure must not pass silently: the
  // theme is reported as unverifiable instead of "AA compliant". That includes
  // non-strings — a stored or contributed palette can carry one, and painting
  // it would be junk, but dropping it from the audit silently would let the
  // picker call the theme compliant.
  const declares = (value: unknown) => value !== undefined && !(typeof value === 'string' && !value.trim())

  if (declares(foregroundValue) && !fg) {
    unverifiable.push(foregroundKey)
  }

  if (declares(backgroundValue) && !bg) {
    unverifiable.push(backgroundKey)
  }

  if (!fg || !bg) {
    return
  }

  const ratio = contrastRatio(fg, bg)
  const minRatio = role === 'text' ? WCAG_AA_TEXT : WCAG_AA_UI

  if (ratio !== null && ratio + 0.01 < minRatio) {
    issues.push({
      background: bg,
      backgroundKey,
      foreground: fg,
      foregroundKey,
      minRatio,
      ratio: Number(ratio.toFixed(2)),
      role
    })
  }
}

/** Audit one palette (`colors` or `darkColors`) against WCAG AA text (4.5:1) and UI (3.0:1) baselines. */
export function auditThemeColors(colors: DesktopThemeColors, unverifiable: string[] = []): ContrastIssue[] {
  const issues: ContrastIssue[] = []
  const bg = resolveColorHex(colors.background, '#000000') ?? '#000000'
  const sidebar = colors.sidebarBackground ?? colors.background
  const midground = colors.midground ?? colors.ring
  const midgroundFg =
    colors.midgroundForeground ??
    (resolveColorHex(midground, bg) ? readableInk(resolveColorHex(midground, bg)!) : undefined)

  const pair = (
    foregroundKey: string,
    foregroundValue: unknown,
    backgroundKey: string,
    backgroundValue: unknown,
    role: ContrastRole
  ) =>
    checkPair(issues, unverifiable, foregroundKey, foregroundValue, backgroundKey, backgroundValue, role, bg)

  // Normal text pairs (>= 4.5:1)
  pair('foreground', colors.foreground, 'background', colors.background, 'text')
  pair('foreground', colors.foreground, 'sidebarBackground', sidebar, 'text')
  pair('cardForeground', colors.cardForeground, 'card', colors.card, 'text')
  pair('popoverForeground', colors.popoverForeground, 'popover', colors.popover, 'text')
  pair('mutedForeground', colors.mutedForeground, 'background', colors.background, 'text')
  pair('mutedForeground', colors.mutedForeground, 'card', colors.card, 'text')
  pair('mutedForeground', colors.mutedForeground, 'muted', colors.muted, 'text')
  pair('secondaryForeground', colors.secondaryForeground, 'secondary', colors.secondary, 'text')
  pair('accentForeground', colors.accentForeground, 'accent', colors.accent, 'text')
  pair('primaryForeground', colors.primaryForeground, 'primary', colors.primary, 'text')
  pair('midgroundForeground', midgroundFg, 'midground', midground, 'text')
  pair('destructiveForeground', colors.destructiveForeground, 'destructive', colors.destructive, 'text')

  // Non-text UI, icons, focus rings (>= 3.0:1)
  pair('primary', colors.primary, 'background', colors.background, 'ui')
  pair('primary', colors.primary, 'card', colors.card, 'ui')
  pair('primary', colors.primary, 'sidebarBackground', sidebar, 'ui')
  pair('ring', colors.ring, 'background', colors.background, 'ui')
  pair('ring', colors.ring, 'card', colors.card, 'ui')
  pair('midground', midground, 'background', colors.background, 'ui')
  pair('midground', midground, 'sidebarBackground', sidebar, 'ui')
  pair('destructive', colors.destructive, 'background', colors.background, 'ui')
  pair('destructive', colors.destructive, 'card', colors.card, 'ui')

  return issues
}

function clampAgainstSurfaces(color: string, surfaces: readonly string[], min: number): string {
  let current = color

  for (const surface of surfaces) {
    current = ensureContrastOklch(current, surface, min)
  }

  return current
}

function enforceOnFill(
  fill: string,
  foreground: string | undefined,
  darkBg: boolean
): { fill: string; foreground: string | undefined } {
  const fgHex = resolveColorHex(foreground, fill)
  const ratio = fgHex ? (contrastRatio(fgHex, fill) ?? 0) : 0

  if (ratio + 0.01 >= WCAG_AA_TEXT) {
    return { fill, foreground }
  }

  let ink = readableInk(fill)
  let adjustedFill = fill

  if ((contrastRatio(ink, adjustedFill) ?? 0) + 0.01 < WCAG_AA_TEXT) {
    ink = darkBg ? '#161616' : '#ffffff'
    adjustedFill = ensureContrastOklch(adjustedFill, ink, WCAG_AA_TEXT)
  }

  return { fill: adjustedFill, foreground: ink }
}

interface ResolvedSurfaces {
  accent: string
  bg: string
  card: string
  darkBg: boolean
  muted: string
  popover: string
  secondary: string
  sidebar: string
}

function resolveSurfaces(colors: DesktopThemeColors): ResolvedSurfaces {
  const bg = resolveColorHex(colors.background, '#000000') ?? '#000000'

  return {
    accent: resolveColorHex(colors.accent, bg) ?? bg,
    bg,
    card: resolveColorHex(colors.card, bg) ?? bg,
    darkBg: (relativeLuminance(bg) ?? 0) < 0.5,
    muted: resolveColorHex(colors.muted, bg) ?? bg,
    popover: resolveColorHex(colors.popover, bg) ?? bg,
    secondary: resolveColorHex(colors.secondary, bg) ?? bg,
    sidebar: resolveColorHex(colors.sidebarBackground ?? colors.background, bg) ?? bg
  }
}

function enforceTextContrast(next: DesktopThemeColors, surfaces: ResolvedSurfaces): void {
  const { accent, bg, card, muted, popover, secondary, sidebar } = surfaces
  const fgHex = resolveColorHex(next.foreground, bg)

  if (fgHex) {
    next.foreground = clampAgainstSurfaces(fgHex, [bg, sidebar], WCAG_AA_TEXT)
  }

  const cardFgHex = resolveColorHex(next.cardForeground, card)

  if (cardFgHex) {
    next.cardForeground = ensureContrastOklch(cardFgHex, card, WCAG_AA_TEXT)
  }

  const popoverFgHex = resolveColorHex(next.popoverForeground, popover)

  if (popoverFgHex) {
    next.popoverForeground = ensureContrastOklch(popoverFgHex, popover, WCAG_AA_TEXT)
  }

  const mutedFgHex = resolveColorHex(next.mutedForeground, bg)

  if (mutedFgHex) {
    next.mutedForeground = clampAgainstSurfaces(mutedFgHex, [bg, card, muted], WCAG_AA_TEXT)
  }

  const secFgHex = resolveColorHex(next.secondaryForeground, secondary)

  if (secFgHex) {
    next.secondaryForeground = ensureContrastOklch(secFgHex, secondary, WCAG_AA_TEXT)
  }

  const accFgHex = resolveColorHex(next.accentForeground, accent)

  if (accFgHex) {
    next.accentForeground = ensureContrastOklch(accFgHex, accent, WCAG_AA_TEXT)
  }
}

/**
 * Enforce WCAG AA contrast on a dynamic/imported/AI-generated palette by nudging OKLCH lightness
 * only where a pair fails. Compliant palettes pass through unchanged.
 */
export function enforceThemeColors(colors: DesktopThemeColors): DesktopThemeColors {
  if (auditThemeColors(colors).length === 0) {
    return colors
  }

  const surfaces = resolveSurfaces(colors)
  const { bg, card, darkBg, sidebar } = surfaces
  const next: DesktopThemeColors = { ...colors }

  enforceTextContrast(next, surfaces)

  const primaryHex = resolveColorHex(next.primary, bg)

  if (primaryHex) {
    const enforced = enforceOnFill(
      clampAgainstSurfaces(primaryHex, [bg, card, sidebar], WCAG_AA_UI),
      next.primaryForeground,
      darkBg
    )

    next.primary = enforced.fill

    if (enforced.foreground !== undefined) {
      next.primaryForeground = enforced.foreground
    }
  }

  const ringHex = resolveColorHex(next.ring, bg)

  if (ringHex) {
    next.ring = clampAgainstSurfaces(ringHex, [bg, card], WCAG_AA_UI)
  }

  const midgroundSource = next.midground ?? next.ring
  const midgroundHex = resolveColorHex(midgroundSource, bg)

  if (midgroundHex) {
    const clampedMid = clampAgainstSurfaces(midgroundHex, [bg, sidebar], WCAG_AA_UI)
    const enforced = enforceOnFill(clampedMid, next.midgroundForeground, darkBg)

    if (next.midground !== undefined || enforced.fill !== next.ring) {
      next.midground = enforced.fill
    }

    if (enforced.foreground !== undefined) {
      next.midgroundForeground = enforced.foreground
    }
  }

  const destHex = resolveColorHex(next.destructive, bg)

  if (destHex) {
    const enforced = enforceOnFill(
      clampAgainstSurfaces(destHex, [bg, card], WCAG_AA_UI),
      next.destructiveForeground,
      darkBg
    )

    next.destructive = enforced.fill

    if (enforced.foreground !== undefined) {
      next.destructiveForeground = enforced.foreground
    }
  }

  return next
}

/** Audit a whole DesktopTheme (both palettes, plus any declared value it cannot measure). */
export function auditDesktopTheme(theme: DesktopTheme): ThemeContrastReport {
  const lightUnverifiable: string[] = []
  const darkUnverifiable: string[] = []
  const light = auditThemeColors(theme.colors, lightUnverifiable)
  const dark = theme.darkColors ? auditThemeColors(theme.darkColors, darkUnverifiable) : []
  const hasUnverifiableCustomCss = typeof theme.customCSS === 'string' && Boolean(theme.customCSS.trim())

  return {
    hasUnverifiableCustomCss,
    issues: { dark, light },
    passing: light.length === 0 && dark.length === 0,
    unverifiable: {
      dark: [...new Set(darkUnverifiable)],
      light: [...new Set(lightUnverifiable)]
    }
  }
}
