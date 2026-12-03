/**
 * Per-panel surface colour derivation for the layout editor.
 *
 * Stores user intent (base swatch id or `custom:#rrggbb`), never a baked light/dark hex, and
 * derives a complete local surface ladder (surface, raised, inset, border, text tiers, focus ring)
 * via the same Precision Studio OKLCH engine and dual-gate WCAG AA + APCA guardrails.
 *
 * Output is applied as scoped CSS custom properties directly on `[data-tree-group]` so all
 * descendants (sidebar rows, tool rows, code blocks, file tree, browser chrome, terminal chrome,
 * overview cards, review diffs, preview & plugin panes) inherit cleanly with zero per-component hacks.
 */

import { mixOklab, normalizeHex } from './color'
import {
  BASE_COLOR_SWATCHES,
  CUSTOM_BASE_COLOR_PREFIX,
  type DarkVariant,
  derivePrecisionPalette,
  PRECISION_STUDIO_DEFAULT_ACCENT,
  type PrecisionDerivedPalette
} from './precision-studio'

const FOLLOW_THEME_TOKENS = new Set(['', 'follow', 'default', 'none', 'theme'])

/**
 * Normalize a raw pane colour pick into a canonical stored intent (`swatch.id` or `custom:#rrggbb`),
 * or `null` for "Follow theme" / invalid input.
 *
 * Unlike Precision Studio's global default where `'slate'` collapses to `null`, a per-pane pick
 * keeps `'slate'` explicit so a user on Portal or Graphite can tint an individual pane Slate.
 */
export function normalizePaneColorPick(raw: unknown): null | string {
  if (typeof raw !== 'string') {
    return null
  }

  const trimmed = raw.trim().toLowerCase()

  if (FOLLOW_THEME_TOKENS.has(trimmed)) {
    return null
  }

  const swatch = BASE_COLOR_SWATCHES.find(candidate => candidate.id === trimmed)

  if (swatch) {
    return swatch.id
  }

  const candidateHex = trimmed.startsWith(CUSTOM_BASE_COLOR_PREFIX)
    ? trimmed.slice(CUSTOM_BASE_COLOR_PREFIX.length)
    : trimmed

  const hex = normalizeHex(candidateHex)

  if (!hex) {
    return null
  }

  const byHex = BASE_COLOR_SWATCHES.find(candidate => candidate.hex === hex)

  return byHex ? byHex.id : `${CUSTOM_BASE_COLOR_PREFIX}${hex}`
}

/** Resolve a canonical or raw pane colour pick to `#rrggbb`, or `null` when unset/invalid. */
export function resolvePaneColorHex(pick: null | string | undefined): null | string {
  const normalized = normalizePaneColorPick(pick)

  if (!normalized) {
    return null
  }

  const swatch = BASE_COLOR_SWATCHES.find(candidate => candidate.id === normalized)

  if (swatch) {
    return swatch.hex
  }

  return normalized.startsWith(CUSTOM_BASE_COLOR_PREFIX)
    ? normalized.slice(CUSTOM_BASE_COLOR_PREFIX.length)
    : null
}

/** Mode-appropriate preview colour for edit-mode swatch triggers and chips. */
export function paneColorPreviewSwatch(
  pick: null | string | undefined,
  mode: 'light' | 'dark',
  variant: DarkVariant = 'default'
): null | string {
  const normalized = normalizePaneColorPick(pick)

  if (!normalized) {
    return null
  }

  const swatch = BASE_COLOR_SWATCHES.find(candidate => candidate.id === normalized)

  if (swatch) {
    return mode === 'dark' ? swatch.previewDark : swatch.previewLight
  }

  const hex = resolvePaneColorHex(normalized)

  if (!hex) {
    return null
  }

  const palette = derivePrecisionPalette(hex, PRECISION_STUDIO_DEFAULT_ACCENT, mode, variant)

  return mode === 'dark' ? palette.surfaces.elevated : palette.surfaces.inset
}

/** Derive the full Precision Studio guarded palette for a single pane pick in the active mode. */
export function derivePaneSurfacePalette(
  pick: null | string | undefined,
  mode: 'light' | 'dark',
  variant: DarkVariant = 'default',
  accentHex: string = PRECISION_STUDIO_DEFAULT_ACCENT
): null | PrecisionDerivedPalette {
  const hex = resolvePaneColorHex(pick)

  if (!hex) {
    return null
  }

  return derivePrecisionPalette(hex, accentHex, mode, variant)
}

export interface PaneSurfaceVarOptions {
  accentHex?: string
  /** True for the left chat sidebar pane (`sessions`), whose base rung is `sidebar` rather than `stage`. */
  isSidebarPane?: boolean
  mode: 'light' | 'dark'
  variant?: DarkVariant
}

/**
 * Derive scoped CSS custom properties to set directly on a `[data-tree-group]` container.
 * Returns `null` when `pick` is unset/invalid ("Follow theme").
 */
export function derivePaneSurfaceVars(
  pick: null | string | undefined,
  options: PaneSurfaceVarOptions
): null | Record<string, string> {
  const palette = derivePaneSurfacePalette(
    pick,
    options.mode,
    options.variant ?? 'default',
    options.accentHex ?? PRECISION_STUDIO_DEFAULT_ACCENT
  )

  if (!palette) {
    return null
  }

  const { surfaces, text, borders, brand, mode } = palette
  const isDark = mode === 'dark'
  const paneBg = options.isSidebarPane ? surfaces.sidebar : surfaces.stage
  const controlHover = mixOklab(surfaces.control, text.primary, isDark ? 0.08 : 0.06)
  const controlPressed = mixOklab(surfaces.control, text.primary, isDark ? 0.14 : 0.11)
  const hoverRow = mixOklab(paneBg, text.primary, isDark ? 0.06 : 0.05)
  const activeNavBg = mixOklab(paneBg, brand.fill, isDark ? 0.16 : 0.11)

  return {
    '--pane-surface-bg': paneBg,
    '--artwork-veil': paneBg,
    '--portal-surface-canvas': surfaces.canvas,
    '--portal-sidebar-background': surfaces.sidebar,
    '--portal-sidebar-panel-background': paneBg,
    '--portal-page-sidebar-background': surfaces.sidebar,
    '--portal-surface-stage': surfaces.stage,
    '--portal-surface-stage-veil': paneBg,
    '--portal-surface-stage-veil-conversation': paneBg,
    '--portal-page-background': paneBg,
    '--portal-surface-card': surfaces.card,
    '--portal-settings-card': surfaces.card,
    '--portal-surface-collection': surfaces.card,
    '--portal-composer-fill': surfaces.card,
    '--portal-surface-elevated': surfaces.elevated,
    '--portal-surface-inset': surfaces.inset,
    '--portal-surface-control': surfaces.control,
    '--portal-surface-control-hover': controlHover,
    '--portal-surface-control-pressed': controlPressed,
    '--portal-surface-chrome': surfaces.control,
    '--portal-surface-chrome-hover': controlHover,
    '--portal-surface-chrome-pressed': controlPressed,
    '--portal-sidebar-hover': hoverRow,
    '--portal-sidebar-row-selected': activeNavBg,
    '--portal-sidebar-agent-fill': surfaces.card,
    '--portal-sidebar-agent-fill-open': surfaces.control,
    '--portal-sidebar-agent-rule': borders.hairline,
    '--portal-sidebar-agent-rule-open': borders.control,
    '--portal-text-primary': text.primary,
    '--portal-text-secondary': text.secondary,
    '--portal-text-tertiary': text.tertiary,
    '--portal-text-quaternary': text.tertiary,
    '--portal-text-chrome': text.tertiary,
    '--portal-text-disabled': text.disabled,
    '--portal-stroke-hairline': borders.hairline,
    '--portal-stroke-divider': borders.hairline,
    '--portal-stroke-edge': borders.edge,
    '--portal-stroke-card': borders.edge,
    '--portal-stroke-control': borders.control,
    '--portal-stroke-field': borders.field,
    '--portal-stroke-strong': borders.strong,
    '--portal-focus-ring-color': brand.focusRing,
    '--portal-focus-ring-knockout': paneBg,
    '--ui-editor-surface-background': paneBg,
    '--ui-chat-surface-background': paneBg,
    '--ui-sidebar-surface-background': paneBg,
    '--ui-bg-chrome': surfaces.canvas,
    '--ui-bg-sidebar': surfaces.sidebar,
    '--ui-bg-card': surfaces.card,
    '--ui-bg-elevated': surfaces.elevated,
    '--ui-text-primary': text.primary,
    '--ui-text-secondary': text.secondary,
    '--ui-text-tertiary': text.tertiary,
    '--ui-text-quaternary': text.disabled,
    '--ui-stroke-primary': borders.control,
    '--ui-stroke-secondary': borders.edge,
    '--background': paneBg,
    '--foreground': text.primary,
    '--card': surfaces.card,
    '--card-foreground': text.primary,
    '--muted': surfaces.control,
    '--muted-foreground': text.secondary,
    '--popover': surfaces.elevated,
    '--popover-foreground': text.primary,
    '--border': borders.edge,
    '--input': borders.field,
    '--ring': brand.focusRing,
    '--sidebar': paneBg,
    '--sidebar-border': borders.hairline
  }
}
