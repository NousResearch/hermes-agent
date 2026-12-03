/**
 * WCAG AA contrast auditing and OKLCH-preserving enforcement for desktop themes (HADESK-309).
 *
 * Baseline:
 * - Normal text: >= 4.5:1
 * - Large text, icons, focus rings, and interactive control borders: >= 3.0:1
 */

import { contrastRatio, mix, parseColor, relativeLuminance, toHex } from '@hermes/shared/color'

import { ensureContrastOklch, readableInk } from './color'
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
}

const COLOR_MIX_SRGB_RE =
  /^color-mix\(\s*in\s+srgb\s*,\s*([^,\s]+)\s+([\d.]+)%\s*,\s*([^)\s]+)\s*\)$/i

/** Resolve a literal hex/rgb color or simple `color-mix(in srgb, a pct%, b)` over a backdrop. */
export function resolveColorHex(value: string | undefined, backdrop = '#ffffff'): string | null {
  if (!value) {
    return null
  }

  const trimmed = value.trim()
  const direct = parseColor(trimmed)

  if (direct) {
    return toHex(direct)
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
  foregroundKey: string,
  foregroundValue: string | undefined,
  backgroundKey: string,
  backgroundValue: string | undefined,
  role: ContrastRole,
  fallbackBackdrop: string
): void {
  const bg = resolveColorHex(backgroundValue, fallbackBackdrop)
  const fg = resolveColorHex(foregroundValue, bg ?? fallbackBackdrop)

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
export function auditThemeColors(colors: DesktopThemeColors): ContrastIssue[] {
  const issues: ContrastIssue[] = []
  const bg = resolveColorHex(colors.background, '#000000') ?? '#000000'
  const sidebar = colors.sidebarBackground ?? colors.background
  const midground = colors.midground ?? colors.ring
  const midgroundFg = colors.midgroundForeground ?? (resolveColorHex(midground, bg) ? readableInk(resolveColorHex(midground, bg)!) : undefined)

  // Normal text pairs (>= 4.5:1)
  checkPair(issues, 'foreground', colors.foreground, 'background', colors.background, 'text', bg)
  checkPair(issues, 'foreground', colors.foreground, 'sidebarBackground', sidebar, 'text', bg)
  checkPair(issues, 'cardForeground', colors.cardForeground, 'card', colors.card, 'text', bg)
  checkPair(issues, 'popoverForeground', colors.popoverForeground, 'popover', colors.popover, 'text', bg)
  checkPair(issues, 'mutedForeground', colors.mutedForeground, 'background', colors.background, 'text', bg)
  checkPair(issues, 'mutedForeground', colors.mutedForeground, 'card', colors.card, 'text', bg)
  checkPair(issues, 'mutedForeground', colors.mutedForeground, 'muted', colors.muted, 'text', bg)
  checkPair(issues, 'secondaryForeground', colors.secondaryForeground, 'secondary', colors.secondary, 'text', bg)
  checkPair(issues, 'accentForeground', colors.accentForeground, 'accent', colors.accent, 'text', bg)
  checkPair(issues, 'primaryForeground', colors.primaryForeground, 'primary', colors.primary, 'text', bg)
  checkPair(issues, 'midgroundForeground', midgroundFg, 'midground', midground, 'text', bg)
  checkPair(issues, 'destructiveForeground', colors.destructiveForeground, 'destructive', colors.destructive, 'text', bg)

  // Non-text UI, icons, focus rings (>= 3.0:1)
  checkPair(issues, 'primary', colors.primary, 'background', colors.background, 'ui', bg)
  checkPair(issues, 'primary', colors.primary, 'card', colors.card, 'ui', bg)
  checkPair(issues, 'primary', colors.primary, 'sidebarBackground', sidebar, 'ui', bg)
  checkPair(issues, 'ring', colors.ring, 'background', colors.background, 'ui', bg)
  checkPair(issues, 'ring', colors.ring, 'card', colors.card, 'ui', bg)
  checkPair(issues, 'midground', midground, 'background', colors.background, 'ui', bg)
  checkPair(issues, 'midground', midground, 'sidebarBackground', sidebar, 'ui', bg)
  checkPair(issues, 'destructive', colors.destructive, 'background', colors.background, 'ui', bg)
  checkPair(issues, 'destructive', colors.destructive, 'card', colors.card, 'ui', bg)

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

/** Audit a whole DesktopTheme (light + dark palettes + unverifiable customCSS flag). */
export function auditDesktopTheme(theme: DesktopTheme): ThemeContrastReport {
  const light = auditThemeColors(theme.colors)
  const dark = theme.darkColors ? auditThemeColors(theme.darkColors) : []
  const hasUnverifiableCustomCss = Boolean(theme.customCSS?.trim())

  return {
    hasUnverifiableCustomCss,
    issues: { dark, light },
    passing: light.length === 0 && dark.length === 0
  }
}
