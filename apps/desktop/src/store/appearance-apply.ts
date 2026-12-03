/**
 * What `set_theme` and its picker cards change: accent, light/dark mode and
 * layout preset, validated as a whole before anything is applied so an
 * unknown layout never leaves a new accent half-applied.
 *
 * Accent persists through `persistAccent` and mode through `requestMode`
 * (both drained by the ThemeProvider); a layout applies through the same
 * registry the layout picker reads, switching Simple/Advanced to the preset's
 * tier first because Simple only shows its two sidebar presets.
 */

import { isLayoutNode } from '@/components/pane-shell/tree/model'
import { layoutPresetTier, LAYOUTS_AREA } from '@/components/pane-shell/tree/presets'
import { registry } from '@/contrib/registry'
import { matchesQuery } from '@/hooks/use-media-query'
import { ACCENT_SWATCH_IDS, resolveAccentPick, type ResolvedAccent } from '@/themes/accents'
import { persistBaseColor } from '@/themes/base-color'
import type { ThemeMode } from '@/themes/context'
import { persistAccent } from '@/themes/persist-accent'
import {
  BASE_COLOR_SWATCH_IDS,
  DARK_VARIANTS,
  type DarkVariant,
  resolveBaseColorPick,
  type ResolvedBaseColor
} from '@/themes/precision-studio'
import { requestMode } from '@/themes/request'

import { isDarkVariant, persistDarkVariant } from './dark-variant'
import { $interfaceMode, setInterfaceMode } from './interface-mode'
import { applyDesktopLayoutPreset, openLayoutPickPanes } from './pane-focus'

export const THEME_MODES: readonly ThemeMode[] = ['light', 'dark', 'system']

export interface AppearanceValues {
  accent?: string
  baseColor?: string
  darkVariant?: DarkVariant
  layout?: string
  mode?: ThemeMode
}

/** What was applied, in the ids the agent reads: `accent`/`baseColor` is a swatch id, `custom:#rrggbb`, or null for default. */
export interface AppliedAppearance {
  accent?: null | string
  baseColor?: null | string
  darkVariant?: DarkVariant
  layout?: string
  mode?: ThemeMode
}

export type AppearanceAnswer =
  { applied: AppliedAppearance; success: true } | { available: string[]; error: string; success: false }

const listedLayoutIds = (): string[] =>
  registry
    .getArea(LAYOUTS_AREA)
    .filter(entry => isLayoutNode(entry.data))
    .map(entry => entry.id)

// Mono is black on a light surface and white on a dark one: resolve against the surface the pick lands on.
function paintsDark(mode: ThemeMode | undefined): boolean {
  if (mode === 'system') {
    return matchesQuery('(prefers-color-scheme: dark)')
  }

  return mode === undefined ? document.documentElement.classList.contains('dark') : mode === 'dark'
}

// The first-run demo layout is borrowed (components/onboarding/first-run/intro.ts registers this): a
// committed layout ends it first, so a Simple/Advanced switch saves the user's own layout, not the demo.
let releaseBorrowedLayout = (): void => {}

export function onLayoutCommit(release: () => void): void {
  releaseBorrowedLayout = release
}

function applyLayout(id: string): void {
  releaseBorrowedLayout()

  // A user's saved layouts are Advanced, like the layout picker's Custom section.
  const mode = layoutPresetTier(id) === 'simple' ? 'simple' : 'advanced'

  if ($interfaceMode.get() !== mode) {
    setInterfaceMode(mode)
  }

  if (applyDesktopLayoutPreset(id)) {
    openLayoutPickPanes(id)
  }
}

export function applyAppearance(values: AppearanceValues): AppearanceAnswer {
  if (values.mode !== undefined && !THEME_MODES.includes(values.mode)) {
    return { available: [...THEME_MODES], error: `Unknown mode "${values.mode}".`, success: false }
  }

  let accent: ResolvedAccent | undefined

  if (values.accent !== undefined) {
    accent = resolveAccentPick(values.accent, paintsDark(values.mode))

    if (!accent) {
      return { available: [...ACCENT_SWATCH_IDS, 'theme'], error: `Unknown accent "${values.accent}".`, success: false }
    }
  }

  let baseColor: ResolvedBaseColor | undefined

  if (values.baseColor !== undefined) {
    baseColor = resolveBaseColorPick(values.baseColor)

    if (!baseColor) {
      return {
        available: [...BASE_COLOR_SWATCH_IDS, 'default'],
        error: `Unknown base color "${values.baseColor}".`,
        success: false
      }
    }
  }

  if (values.darkVariant !== undefined && !isDarkVariant(values.darkVariant)) {
    return {
      available: [...DARK_VARIANTS],
      error: `Unknown dark variant "${values.darkVariant}".`,
      success: false
    }
  }

  if (values.layout !== undefined && !listedLayoutIds().includes(values.layout)) {
    return { available: listedLayoutIds(), error: `Unknown layout "${values.layout}".`, success: false }
  }

  const applied: AppliedAppearance = {}

  if (values.mode !== undefined) {
    requestMode(values.mode)
    applied.mode = values.mode
  }

  if (accent) {
    persistAccent(accent.hex)
    applied.accent = accent.id
  }

  if (baseColor) {
    persistBaseColor(baseColor.id)
    applied.baseColor = baseColor.id
  }

  if (values.darkVariant !== undefined) {
    persistDarkVariant(values.darkVariant)
    applied.darkVariant = values.darkVariant
  }

  if (values.layout !== undefined) {
    applyLayout(values.layout)
    applied.layout = values.layout
  }

  return { applied, success: true }
}
