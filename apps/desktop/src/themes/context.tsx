/**
 * Desktop theme context.
 *
 * Applies the active theme as CSS custom properties on :root so every
 * Tailwind utility that references a color or font-family token picks up
 * the change automatically.
 *
 * Mode (light/dark/system) controls brightness; skin controls accent.
 * The two are persisted independently. Shift+X toggles light/dark.
 */

import { ensureContrast, mix, parseColor } from '@hermes/shared/color'
import { useStore } from '@nanostores/react'
import { createContext, type ReactNode, useCallback, useContext, useEffect, useMemo, useState } from 'react'

import { $registryVersion } from '@/contrib/registry'
import { matchesQuery, useMediaQuery } from '@/hooks/use-media-query'
import { persistString, persistStringRecord, storedString, storedStringRecord } from '@/lib/storage'
import {
  $darkVariantVersion,
  activeDarkVariant,
  DARK_VARIANT_STORAGE_KEYS,
  notifyDarkVariantStorageChange,
  persistDarkVariant,
  storedDarkVariant as readStoredDarkVariant
} from '@/store/dark-variant'
import { recordFeatureUse } from '@/store/desktop-metrics'
import { $portalAccent, type PortalAccent } from '@/store/portal-accent'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $connection } from '@/store/session'
import { $portalShell, usePortalShell } from '@/store/shell-variant'
import { setAppearance } from '@/store/translucency'

import { $accentOverride } from './accent-override'
import {
  $backendCustomCSS,
  $backendThemes,
  $pendingSkinApply,
  localDisplaySkinName,
  localDisplaySkinProfile
} from './backend-sync'
import {
  $baseColorOverride,
  $baseColorVersion,
  activeBaseColor,
  BASE_COLOR_STORAGE_KEYS,
  notifyBaseColorStorageChange,
  persistBaseColor
} from './base-color'
import { writeBootPalette } from './boot-palette'
import { $chatFontFamily, chosenChatFontFamily, resolveChatFontFamily } from './chat-font'
import { harmonize, normalizeHex, readableInk } from './color'
import {
  buildPrecisionStudioTheme,
  type DarkVariant,
  PORTAL_ACCENT_HEX,
  PRECISION_STUDIO_DEFAULT_ACCENT,
  PRECISION_STUDIO_THEME_NAME,
  type ResolvedBaseColor
} from './precision-studio'
import {
  BUILTIN_THEME_LIST,
  DEFAULT_TYPOGRAPHY,
  defaultSkinName,
  nousTheme,
  PORTAL_SKIN_NAME,
  RETIRED_SKINS,
  skinInShell
} from './presets'
import { $pendingModeApply } from './request'
import { retintTheme } from './retint'
import type { DesktopTheme, DesktopThemeColors, DesktopThemeTypography } from './types'
import { $userThemes, listAllThemes, resolveTheme } from './user-themes'

// Legacy global skin (pre per-profile themes). Still the inheritance fallback
// for any profile without its own assignment, so single-profile users and old
// installs are unaffected.
const SKIN_KEY = 'hermes-desktop-theme-v2'
const MODE_KEY = 'hermes-desktop-mode-v1'
// Per-profile skin + light/dark mode assignments: { [profileKey]: value }. A
// profile inherits the global default until it's given its own appearance.
const PROFILE_SKINS_KEY = 'hermes-desktop-profile-themes-v1'
const PROFILE_MODES_KEY = 'hermes-desktop-profile-modes-v1'
// Last active profile, recorded so the boot-time paint can pick that profile's
// theme before the gateway reports which profile actually launched.
const LAST_PROFILE_KEY = 'hermes-desktop-active-profile-v1'

export type ThemeMode = 'light' | 'dark' | 'system'

const INJECTED_FONT_URLS = new Set<string>()

const resolveMode = (mode: ThemeMode, systemDark = matchesQuery('(prefers-color-scheme: dark)')): 'light' | 'dark' =>
  mode === 'system' ? (systemDark ? 'dark' : 'light') : mode

const normalizeSkin = (name: string | null, portalShell = $portalShell.get()): string =>
  name && resolveTheme(name) && !RETIRED_SKINS.has(name) && skinInShell(name, portalShell)
    ? name
    : defaultSkinName(portalShell)

/**
 * A stored mode, or `system` when there isn't one.
 *
 * A fresh profile follows the OS. Defaulting to `light` meant someone whose
 * desktop is dark got a white window on first launch and had to go find the
 * setting — and with per-appearance translucency it also handed them light's
 * much heavier tint, tuned for a bright desktop they don't have.
 */
const normalizeMode = (value: string | null): ThemeMode =>
  value === 'light' || value === 'dark' || value === 'system' ? value : 'system'

// ─── Per-profile appearance persistence ─────────────────────────────────────
// Skin and mode are each stored per profile. "default" isn't a real profile —
// it *is* the legacy global slot, so it reads/writes the global directly. Named
// profiles get their own entry and fall back to that global until assigned, so
// unassigned profiles and pre-per-profile installs stay on the global value.
// Named assigns also mirror into the global slot so a Bot Mode gateway hop onto
// a never-themed bot inherits the look the user just picked (#101216).
// Persists from stored (write-on-read). Idempotent. No-op when records disagree.
const promoteUnanimousLegacy = (record: string, legacy: string): void => {
  if (storedString(legacy) != null) {
    return
  }

  const values = Object.values(storedStringRecord(record)).filter(Boolean)

  if (values.length === 0) {
    return
  }

  const unique = [...new Set(values)]

  if (unique.length === 1) {
    persistString(legacy, unique[0])
  }
}

const profilePref = <T extends string>(record: string, legacy: string, normalize: (v: string | null) => T) => {
  const stored = (profile: string): string | null => {
    promoteUnanimousLegacy(record, legacy)

    return storedStringRecord(record)[profile] ?? storedString(legacy)
  }

  return {
    /** The pick as written, un-normalized. */
    stored,
    resolve: (profile: string): T => normalize(stored(profile)),
    assign: (profile: string, value: T): void => {
      if (profile === 'default') {
        persistString(legacy, value)
      } else {
        persistStringRecord(record, { ...storedStringRecord(record), [profile]: value })
        persistString(legacy, value)
      }
    }
  }
}

export const skinPref = profilePref(PROFILE_SKINS_KEY, SKIN_KEY, normalizeSkin)
export const modePref = profilePref(PROFILE_MODES_KEY, MODE_KEY, normalizeMode)

// The bridge's local skin is only a fallback for the profile this window booted
// into. A desktop-side pick remains the source of truth, and switching to a
// different profile cannot borrow a skin from this machine's initial profile.
const readBootProfileKey = () => normalizeProfileKey(storedString(LAST_PROFILE_KEY))
const BOOT_PROFILE_KEY = typeof window === 'undefined' ? 'default' : (localDisplaySkinProfile ?? readBootProfileKey())

// Provider state keeps the raw pick so a name nothing resolves YET (a backend
// skin the gateway hasn't seeded on this launch) isn't flattened to the default
// for the rest of the session — it paints as soon as the registry can resolve it.
// Null is "no pick": normalizeSkin resolves it to the shell's default at paint
// time, so it follows a live shell flip.
const storedSkin = (profile: string): null | string =>
  skinPref.stored(profile) ?? (profile === BOOT_PROFILE_KEY ? localDisplaySkinName : null)

/** The live profile's committed theme: what the ThemeProvider paints without a preview. */
export const committedTheme = (): DesktopTheme =>
  resolveTheme(normalizeSkin(storedSkin(normalizeProfileKey($activeGatewayProfile.get())))) ?? nousTheme

/** Everything a peer window could change that this one has to repaint for. */
const APPEARANCE_KEYS = new Set([SKIN_KEY, PROFILE_SKINS_KEY, MODE_KEY, PROFILE_MODES_KEY])

const rememberActiveProfileKey = (profile: string) => persistString(LAST_PROFILE_KEY, profile)

// ─── Color math (for synthesised light variants of dark-only skins) ────────
// mix / ensureContrast live in @hermes/shared/color (shared with the TUI);
// readableInk in ./color pins the desktop's near-black ink.

function synthLightColors(seed: DesktopTheme): DesktopThemeColors {
  const accent = seed.colors.ring || seed.colors.primary
  const soft = mix('#ffffff', accent, 0.1)
  const softer = mix('#ffffff', accent, 0.06)
  const border = mix('#ececef', accent, 0.14)
  const midground = seed.colors.midground ?? accent

  return {
    background: '#ffffff',
    foreground: '#161616',
    card: '#ffffff',
    cardForeground: '#161616',
    muted: softer,
    mutedForeground: mix('#6b6b70', accent, 0.16),
    popover: '#ffffff',
    popoverForeground: '#161616',
    primary: accent,
    primaryForeground: readableInk(accent),
    secondary: soft,
    secondaryForeground: mix('#2a2a2a', accent, 0.34),
    accent: soft,
    accentForeground: mix('#2a2a2a', accent, 0.34),
    border,
    input: mix('#e2e2e6', accent, 0.18),
    ring: accent,
    midground,
    midgroundForeground: readableInk(midground),
    destructive: '#b94a3a',
    destructiveForeground: '#ffffff',
    sidebarBackground: mix('#fafafa', accent, 0.05),
    sidebarBorder: border,
    userBubble: soft,
    userBubbleBorder: border
  }
}

/** Returns the seed palette for a given skin + mode (no overrides applied). */
export function getBaseColors(skinName: string, mode: 'light' | 'dark'): DesktopThemeColors {
  return paletteFor(resolveTheme(skinName) ?? nousTheme, mode)
}

function paletteFor(seed: DesktopTheme, mode: 'light' | 'dark'): DesktopThemeColors {
  if (mode === 'dark') {
    return seed.darkColors ?? seed.colors
  }

  return seed.darkColors ? seed.colors : synthLightColors(seed)
}

// A backend skin named `default`/`mono`/… keeps the desktop's own palette
// (never shadowed — see ingestBackendSkin), but its customCSS is carried
// separately in $backendCustomCSS. The seed's own customCSS (non-built-in
// backend skins) wins when both exist.
const customCSSOf = (seed: DesktopTheme): string | undefined => seed.customCSS ?? $backendCustomCSS.get()[seed.name]

function deriveFrom(seed: DesktopTheme, mode: 'light' | 'dark'): DesktopTheme {
  return {
    ...seed,
    name: `${seed.name}-${mode}`,
    label: `${seed.label} ${mode === 'light' ? 'Light' : 'Dark'}`,
    description: `${seed.label} ${mode} palette`,
    colors: paletteFor(seed, mode),
    customCSS: customCSSOf(seed)
  }
}

/** The theme a saved accent was retinted from; any other theme is its own base. */
export const accentBase = (theme: DesktopTheme): DesktopTheme =>
  (theme.accentOf && resolveTheme(theme.accentOf)) || theme

const isPrecisionSeed = (seed: DesktopTheme): boolean =>
  (seed.accentOf ?? seed.name) === PRECISION_STUDIO_THEME_NAME

function resolvePrecisionAccentHex(
  seed: DesktopTheme,
  accentOverride: null | string,
  portalAccent: PortalAccent,
  portalShell: boolean
): string {
  if (accentOverride) {
    return normalizeHex(accentOverride) ?? PRECISION_STUDIO_DEFAULT_ACCENT
  }

  const prefix = `${PRECISION_STUDIO_THEME_NAME}-accent-`

  if (seed.accentOf === PRECISION_STUDIO_THEME_NAME && seed.name.startsWith(prefix)) {
    const parsed = normalizeHex(seed.name.slice(prefix.length))

    if (parsed) {
      return parsed
    }
  }

  if (portalShell) {
    return PORTAL_ACCENT_HEX[portalAccent]
  }

  return PRECISION_STUDIO_DEFAULT_ACCENT
}

function resolveDynamicTheme(
  seed: DesktopTheme,
  mode: 'light' | 'dark',
  options: {
    accentOverride: null | string
    baseHex: string
    darkVariant: DarkVariant
    portalAccent: PortalAccent
    portalShell: boolean
  }
): DesktopTheme {
  if (!isPrecisionSeed(seed)) {
    return options.accentOverride === null
      ? deriveFrom(seed, mode)
      : deriveFrom(accentedTheme(seed, options.accentOverride), mode)
  }

  const accentHex = resolvePrecisionAccentHex(seed, options.accentOverride, options.portalAccent, options.portalShell)

  const built = buildPrecisionStudioTheme({
    accentHex,
    baseHex: options.baseHex,
    mode,
    variant: options.darkVariant
  })

  const extraBackendCSS = $backendCustomCSS.get()[PRECISION_STUDIO_THEME_NAME]
  const customCSS = extraBackendCSS ? `${built.customCSS}\n${extraBackendCSS}` : built.customCSS

  return deriveFrom(
    {
      ...built,
      name: seed.name,
      label: seed.label,
      accentOf: seed.accentOf,
      customCSS
    },
    mode
  )
}

/**
 * `theme` with only its accent moved to `accent`, both modes painted exactly as the live accent preview
 * paints them. Every other colour and the CSS stay the base's. One `<base>-accent-<hex>` copy per base and
 * colour: user themes are shared by every profile, so a copy per base alone let one profile's accent
 * overwrite another's. The base's own accent returns the base itself.
 */
export function accentedTheme(theme: DesktopTheme, accent: string): DesktopTheme {
  const base = accentBase(theme)
  const hex = normalizeHex(accent)

  if (base.name === PRECISION_STUDIO_THEME_NAME) {
    if (!hex || hex === normalizeHex(PRECISION_STUDIO_DEFAULT_ACCENT)) {
      return base
    }

    const baseHex = activeBaseColor().hex
    const variant = activeDarkVariant(matchesQuery('(prefers-contrast: more)'))
    const built = buildPrecisionStudioTheme({ accentHex: hex, baseHex, mode: 'dark', variant })

    return {
      ...built,
      name: `${base.name}-accent-${hex.slice(1)}`,
      label: `${base.label} · ${hex}`,
      accentOf: base.name
    }
  }

  if (!hex || hex === normalizeHex(base.colors.primary)) {
    return base
  }

  const tint = (mode: 'light' | 'dark') => retintTheme({ ...base, colors: paletteFor(base, mode) }, hex).colors

  return {
    ...base,
    name: `${base.name}-accent-${hex.slice(1)}`,
    label: `${base.label} · ${hex}`,
    accentOf: base.name,
    colors: tint('light'),
    darkColors: tint('dark'),
    customCSS: customCSSOf(base)
  }
}

/**
 * Some palettes intentionally keep a bright background even when
 * `mode === 'dark'`, so we shouldn't apply the `.dark` class. Decide from
 * the actual background luminance.
 */
function renderedModeFor(colors: DesktopThemeColors, mode: 'light' | 'dark'): 'light' | 'dark' {
  const rgb = parseColor(colors.background)

  if (!rgb) {
    return mode
  }

  const [r, g, b] = rgb.map(v => v / 255)

  return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5 ? 'light' : 'dark'
}

// ─── CSS application ────────────────────────────────────────────────────────

// Per-mode mix knobs. Light/dark fallbacks live in styles.css `:root` /
// `:root.dark`; setting them inline keeps active-skin overrides surviving
// the boot-time paint.
// styles.css --theme-neutral-chrome — keep in sync.
const NEUTRAL_CHROME = { light: '#f3f3f3', dark: '#0d0d0e' } as const

// The one foreground --dt-primary-solid is built to carry. Fixed rather than
// measured: the surface is derived to suit IT, not the other way round.
// styles.css --dt-primary-solid-foreground fallback — keep in sync.
const PRIMARY_SOLID_FOREGROUND = '#fcfcfc'

const chromeBackground = (background: string, isDark: boolean) =>
  mix(background, NEUTRAL_CHROME[isDark ? 'dark' : 'light'], isDark ? 0.26 : 0.08)

const mixesFor = (isDark: boolean): Record<string, string> => ({
  '--theme-mix-chrome': isDark ? '74%' : '92%',
  '--theme-mix-sidebar': '100%',
  '--theme-mix-card': isDark ? '38%' : '22%',
  '--theme-mix-elevated': isDark ? '46%' : '28%',
  '--theme-mix-bubble': isDark ? '46%' : '0%'
})

const TYPOGRAPHY_KNOB_VARS = {
  baseSize: '--dt-base-size',
  lineHeight: '--dt-line-height',
  letterSpacing: '--dt-letter-spacing'
} as const

/** The person's own face on a variable of its own, unset while they use the theme's. `--dt-font-sans`
 *  already leads with it; a shell that names its own faces ahead of the theme's (the redesign's
 *  Mona Sans and Oswald, tokens/type.css) reads this one so the choice leads those too. */
function applyChosenFont(root: HTMLElement, chatFontFamily: string) {
  const chosen = chosenChatFontFamily(chatFontFamily)

  if (chosen) {
    root.style.setProperty('--dt-font-chosen', chosen)
  } else {
    root.style.removeProperty('--dt-font-chosen')
  }
}

// Optional typography knobs. They are the ONLY vars applyTheme may paint
// inline conditionally: styles.css declares the same fallbacks on :root, so
// a theme that stops providing one must drop the inline value — otherwise
// the previous skin's size/leading/tracking sticks across a switch (#41766).
function applyTypographyKnobs(root: HTMLElement, typo: Partial<DesktopThemeTypography>) {
  for (const [key, cssVar] of Object.entries(TYPOGRAPHY_KNOB_VARS) as [keyof typeof TYPOGRAPHY_KNOB_VARS, string][]) {
    const value = typo[key]

    if (value) {
      root.style.setProperty(cssVar, value)
    } else {
      root.style.removeProperty(cssVar)
    }
  }
}

/** A live Light/Dark switch swaps every colour token at once; a control whose `color` eases (hover
 *  returns, chrome buttons) would spend its transition passing through the new background, so its
 *  label reads blank for a frame. Transitions stand down until the new mode has painted. */
function holdTransitionsThroughModeSwitch(root: HTMLElement, rendered: 'dark' | 'light') {
  if (!root.dataset.hermesMode || root.dataset.hermesMode === rendered) {
    return
  }

  root.dataset.themeSwitching = ''
  requestAnimationFrame(() => requestAnimationFrame(() => delete root.dataset.themeSwitching))
}

function syncDarkVariantAttribute(
  root: HTMLElement,
  theme: DesktopTheme,
  skinName: string,
  isDark: boolean,
  darkVariant: DarkVariant
) {
  const isPrecision = (theme.accentOf ?? skinName) === PRECISION_STUDIO_THEME_NAME

  if (isPrecision && isDark && darkVariant !== 'default') {
    root.dataset.hermesDarkVariant = darkVariant
  } else {
    delete root.dataset.hermesDarkVariant
  }
}

function applyTheme(
  theme: DesktopTheme,
  mode: 'light' | 'dark',
  chatFontFamily = $chatFontFamily.get(),
  darkVariant: DarkVariant = 'default'
) {
  if (typeof document === 'undefined') {
    return
  }

  const root = document.documentElement
  const c = theme.colors
  const typo = { ...DEFAULT_TYPOGRAPHY, ...nousTheme.typography, ...theme.typography }
  const rendered = renderedModeFor(c, mode)
  const isDark = rendered === 'dark'
  const midground = c.midground ?? c.ring
  const skinName = theme.name.endsWith(`-${mode}`) ? theme.name.slice(0, -mode.length - 1) : theme.name
  // The Portal palette is the only skin that owns the redesign's Figma token layer. Every other skin
  // — a VS Code Marketplace theme, a local YAML skin, a plugin theme, another built-in — paints the
  // shell out of its own seeds. The attribute is the CSS switch (tokens/color.css,
  // portal-artwork.css) and is absent for the default Portal skin, so its dark and light modes stay
  // exactly as drawn. An accent-retinted copy of Portal is still Portal (it only moves the accent).
  const customSkin = (theme.accentOf ?? skinName) !== PORTAL_SKIN_NAME

  holdTransitionsThroughModeSwitch(root, rendered)
  root.style.setProperty('color-scheme', rendered)
  root.dataset.hermesTheme = skinName
  root.dataset.hermesMode = rendered
  syncDarkVariantAttribute(root, theme, skinName, isDark, darkVariant)

  if (customSkin) {
    root.dataset.customSkin = ''
  } else {
    delete root.dataset.customSkin
  }

  root.classList.toggle('dark', isDark)

  // Translucency is tuned per appearance, and "appearance" means the palette
  // actually painted — a skin that keeps a bright surface in "dark" wants
  // light's tint. Publishing from here covers the boot paint too, so the very
  // first resolved state main is told about is already the right one.
  setAppearance(rendered)

  // Brand seeds feed every glass + shadcn token via `color-mix()` in styles.css.
  const seeds: Record<string, string> = {
    '--theme-foreground': c.foreground,
    '--theme-primary': c.primary,
    '--theme-secondary': c.secondary,
    '--theme-accent-soft': c.accent,
    '--theme-midground': midground,
    '--theme-warm': c.primary,
    '--theme-background-seed': c.background,
    '--theme-sidebar-seed': c.sidebarBackground ?? c.background,
    '--theme-card-seed': c.card,
    '--theme-elevated-seed': c.popover,
    '--theme-bubble-seed': c.userBubble ?? c.popover
  }

  // shadcn/Tailwind tokens that aren't derived from the seed chain.
  const palette: Record<string, string> = {
    '--dt-primary-foreground': c.primaryForeground,
    '--dt-secondary-foreground': c.secondaryForeground,
    '--dt-accent-foreground': c.accentForeground,
    '--dt-border': c.border,
    '--dt-input': c.input,
    '--dt-ring': c.ring,
    '--dt-muted': c.muted,
    '--dt-midground-foreground': c.midgroundForeground ?? readableInk(midground),
    // A LOUD fill of the brand colour, for the rare surface that has to read as
    // the app speaking rather than as chrome. `primary` alone can't do that job:
    // a pale accent (imported VS Code themes love a pastel pink) is a perfectly
    // valid primary, and the honest `primaryForeground` for it is near-black —
    // so the "loud" surface comes out a pastel card with dark text on it,
    // whispering. Deepening the hue until the LIGHT foreground clears AA keeps
    // one look across every theme: no-ops on an accent that is already deep,
    // and only ever darkens, so the hue survives.
    '--dt-primary-solid': ensureContrast(c.primary, PRIMARY_SOLID_FOREGROUND, 4.5),
    '--dt-primary-solid-foreground': PRIMARY_SOLID_FOREGROUND,
    '--dt-composer-ring': c.composerRing ?? midground,
    '--dt-destructive': c.destructive,
    '--dt-destructive-foreground': c.destructiveForeground,
    '--dt-sidebar-border': c.sidebarBorder ?? c.border,
    '--dt-user-bubble-border': c.userBubbleBorder ?? c.border,
    // Semantic success, bent toward the accent so it settles into the palette
    // instead of clashing with it. A green accent barely moves it (see
    // `harmonize`); a blue one turns the sidebar's finished dots teal rather
    // than leaving eight emerald spots fighting the theme.
    '--ui-success': harmonize('#10b981', midground, 0.25),
    '--dt-font-sans': resolveChatFontFamily(chatFontFamily, typo.fontSans),
    '--dt-font-mono': typo.fontMono,
    '--noise-opacity-mul': isDark ? 'calc(0.04 / 0.21)' : 'calc(0.34 / 0.21)'
  }

  for (const [k, v] of Object.entries({ ...seeds, ...mixesFor(isDark), ...palette })) {
    root.style.setProperty(k, v)
  }

  applyChosenFont(root, chatFontFamily)
  applyTypographyKnobs(root, typo)

  const chromeBg = chromeBackground(c.background, isDark)

  window.hermesDesktop?.setTitleBarTheme?.({
    background: chromeBg,
    foreground: c.foreground
  })

  // Raw (non-JSON) keys read by the inline pre-paint script in index.html —
  // they let a brand-new window paint the themed background on its very first
  // frame, before this module has even loaded.
  try {
    window.localStorage.setItem('hermes-boot-background', chromeBg)
    window.localStorage.setItem('hermes-boot-color-scheme', rendered)
  } catch {
    // Storage may be unavailable (private mode / quota); the inline script
    // falls back to prefers-color-scheme.
  }

  writeBootPalette({
    background: chromeBg,
    foreground: c.foreground,
    accent: midground,
    accentForeground: palette['--dt-midground-foreground']
  })

  if (typo.fontUrl && !INJECTED_FONT_URLS.has(typo.fontUrl)) {
    const link = document.createElement('link')
    link.rel = 'stylesheet'
    link.href = typo.fontUrl
    link.dataset.hermesThemeFont = 'true'
    document.head.appendChild(link)
    INJECTED_FONT_URLS.add(typo.fontUrl)
  }

  // Inject / clear customCSS from the skin (mirrors web/src/themes/context.tsx).
  // A theme carries the optional customCSS field; we inject/remove a single
  // <style> tag to keep the DOM clean and avoid stale rules on switch.
  const cssId = 'hermes-desktop-custom-css'
  let cssEl = document.getElementById(cssId) as HTMLStyleElement | null
  const customCSS = theme.customCSS?.trim()

  if (!customCSS) {
    if (cssEl) {
      cssEl.remove()
    }
  } else {
    if (!cssEl) {
      cssEl = document.createElement('style')
      cssEl.id = cssId
      cssEl.dataset.hermesSkinCSS = 'true'
      document.head.appendChild(cssEl)
    }

    cssEl.textContent = customCSS
  }
}

// Pin Electron's nativeTheme to the app's mode so the NATIVE window chrome
// (macOS vibrancy material, titlebar, pre-paint background) matches the app
// theme instead of the OS appearance. An explicit light/dark pick is forced;
// 'system' stays 'system' so prefers-color-scheme keeps tracking the OS.
const syncNativeTheme = (pref: ThemeMode, rendered: 'light' | 'dark') =>
  window.hermesDesktop?.setNativeTheme?.(pref === 'system' ? 'system' : rendered)

// Boot-time paint to avoid a flash before <ThemeProvider> mounts. Use the last
// active profile's appearance so a non-default profile relaunch paints its own
// skin + light/dark mode.
if (typeof window !== 'undefined') {
  const profile = BOOT_PROFILE_KEY
  const pref = modePref.resolve(profile)
  const resolved = resolveMode(pref)
  const bootSkinName = normalizeSkin(storedSkin(profile))
  const bootSeed = { ...(resolveTheme(bootSkinName) ?? nousTheme), name: bootSkinName }
  const bootVariant = activeDarkVariant(matchesQuery('(prefers-contrast: more)'), profile)

  const theme = resolveDynamicTheme(bootSeed, resolved, {
    accentOverride: null,
    baseHex: activeBaseColor(profile).hex,
    darkVariant: bootVariant,
    portalAccent: $portalAccent.get(),
    portalShell: $portalShell.get()
  })

  applyTheme(theme, resolved, $chatFontFamily.get(), bootVariant)
  syncNativeTheme(pref, renderedModeFor(theme.colors, resolved))
}

// ─── Context ────────────────────────────────────────────────────────────────

export interface ThemeContextValue {
  theme: DesktopTheme
  themeName: string
  /** What an unchosen skin resolves to in this shell (see defaultSkinName). */
  defaultThemeName: string
  mode: ThemeMode
  /** The light/dark switch the user picked. */
  resolvedMode: 'light' | 'dark'
  /**
   * The mode actually painted, derived from the active background's luminance.
   * Differs from `resolvedMode` for skins that keep a bright surface in "dark"
   * (or vice-versa). Surface-bound UI (e.g. the terminal palette) should key off
   * this so it matches what's on screen instead of inverting.
   */
  renderedMode: 'light' | 'dark'
  /** Committed base colour for Precision Studio (id is swatch id, `custom:#rrggbb`, or null for default slate). */
  baseColor: ResolvedBaseColor
  /** Effective dark-mode contrast variant (`default` | `dimmed` | `high-contrast`), including OS prefers-contrast fallback. */
  darkVariant: DarkVariant
  /** Explicitly persisted dark variant (`null` when following default / OS `prefers-contrast: more`). */
  storedDarkVariant: DarkVariant | null
  availableThemes: Array<{ name: string; label: string; description: string }>
  setTheme: (name: string) => void
  setMode: (mode: ThemeMode) => void
  setBaseColor: (value: null | string) => void
  setDarkVariant: (variant: DarkVariant | null) => void
  /**
   * Paint a theme with an explicit light/dark, without persistence. This is
   * the highlight preview for the palette. A commit (`setTheme`) or
   * `clearThemePreview` repaints the committed appearance.
   */
  previewTheme: (name: string, mode: 'light' | 'dark') => void
  clearThemePreview: () => void
}

const SKIN_LIST = BUILTIN_THEME_LIST.filter(({ name }) => skinInShell(name, false)).map(
  ({ name, label, description }) => ({ name, label, description })
)

const ThemeContext = createContext<ThemeContextValue>({
  theme: nousTheme,
  themeName: defaultSkinName(false),
  defaultThemeName: defaultSkinName(false),
  mode: 'light',
  resolvedMode: 'light',
  renderedMode: 'light',
  baseColor: { id: null, hex: '#131822' },
  darkVariant: 'default',
  storedDarkVariant: null,
  availableThemes: SKIN_LIST,
  setTheme: () => {},
  setMode: () => {},
  setBaseColor: () => {},
  setDarkVariant: () => {},
  previewTheme: () => {},
  clearThemePreview: () => {}
})

export function ThemeProvider({ children }: { children: ReactNode }) {
  // Skin + mode are assigned per profile; the active profile drives which
  // appearance shows. Single-profile users only ever see "default", so their
  // behavior is unchanged.
  const activeGatewayProfile = useStore($activeGatewayProfile)
  const connection = useStore($connection)
  // Before a gateway descriptor exists, the bridge is the only authoritative
  // profile for this window. Once one arrives, follow the live route as usual.
  const profileKey = normalizeProfileKey(connection?.profile ?? (connection ? activeGatewayProfile : BOOT_PROFILE_KEY))

  // Built-ins + user-installed + registry-contributed themes. Reactive so an
  // import or a plugin registration shows up live in the palette, settings
  // grid, and `/skin` without a reload.
  const userThemes = useStore($userThemes)
  const backendThemes = useStore($backendThemes)
  const backendCustomCSS = useStore($backendCustomCSS)
  const registryVersion = useStore($registryVersion)

  const portalShell = usePortalShell()

  const availableThemes = useMemo(
    () =>
      listAllThemes()
        .filter(({ name }) => skinInShell(name, portalShell))
        .map(({ name, label, description }) => ({
          name,
          label,
          description
        })),
    // userThemes + backendThemes + registryVersion ARE listAllThemes' reactivity.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [portalShell, userThemes, backendThemes, registryVersion]
  )

  const [themeName, setThemeNameState] = useState<null | string>(() =>
    typeof window === 'undefined' ? null : storedSkin(BOOT_PROFILE_KEY)
  )

  const [mode, setModeState] = useState<ThemeMode>(() =>
    typeof window === 'undefined' ? 'system' : modePref.resolve(BOOT_PROFILE_KEY)
  )

  // Follow profile switches: paint the profile's assigned skin + mode and
  // remember it for the next boot's first paint.
  useEffect(() => {
    rememberActiveProfileKey(profileKey)
    setThemeNameState(storedSkin(profileKey))
    setModeState(modePref.resolve(profileKey))
  }, [profileKey])

  // Appearance is per-profile localStorage, and every desktop window is another
  // renderer on the same origin — so a switch made in the HUD (or any peer
  // window) only ever repainted the window it was made in. `storage` fires in
  // the OTHER windows, which is exactly the set that needs to catch up.
  useEffect(() => {
    const onStorage = (event: StorageEvent) => {
      if (event.key) {
        if (BASE_COLOR_STORAGE_KEYS.has(event.key)) {
          notifyBaseColorStorageChange()

          return
        }

        if (DARK_VARIANT_STORAGE_KEYS.has(event.key)) {
          notifyDarkVariantStorageChange()

          return
        }

        if (!APPEARANCE_KEYS.has(event.key)) {
          return
        }
      } else {
        notifyBaseColorStorageChange()
        notifyDarkVariantStorageChange()
      }

      const live = normalizeProfileKey($activeGatewayProfile.get())

      setThemeNameState(storedSkin(live))
      setModeState(modePref.resolve(live))
    }

    window.addEventListener('storage', onStorage)

    return () => window.removeEventListener('storage', onStorage)
  }, [])

  const systemDark = useMediaQuery('(prefers-color-scheme: dark)')
  const prefersMoreContrast = useMediaQuery('(prefers-contrast: more)')
  const resolvedMode = resolveMode(mode, systemDark)

  const baseColorOverride = useStore($baseColorOverride)
  const baseColorVersion = useStore($baseColorVersion)
  const darkVariantVersion = useStore($darkVariantVersion)
  const portalAccent = useStore($portalAccent)

  const baseColor = useMemo(
    () => activeBaseColor(profileKey),
    // baseColorVersion is the storage reactivity token.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [profileKey, baseColorVersion]
  )

  const storedDarkVariant = useMemo(
    () => readStoredDarkVariant(profileKey),
    // darkVariantVersion is the storage reactivity token.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [profileKey, darkVariantVersion]
  )

  const darkVariant = useMemo(
    () => activeDarkVariant(prefersMoreContrast, profileKey),
    // darkVariantVersion is the storage reactivity token.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [prefersMoreContrast, profileKey, darkVariantVersion]
  )

  // Transient highlight preview (palette theme picker). It is never
  // persisted. A commit or an explicit clear returns the paint to the
  // committed appearance.
  const [preview, setPreview] = useState<{ name: string; mode: 'light' | 'dark' } | null>(null)

  // The committed skin, resolved against the CURRENT registry — so a stored
  // backend skin that failed to resolve at boot paints once the gateway seeds it.
  const committedName = useMemo(
    () => normalizeSkin(themeName, portalShell),
    // normalizeSkin resolves through the merged registry and the shell's default;
    // the stores are its reactivity.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [themeName, portalShell, userThemes, backendThemes, registryVersion]
  )

  const paintedName = preview ? preview.name : committedName
  const paintedMode = preview ? preview.mode : resolvedMode

  // Unsaved accent preview (dev picker, onboarding accent card). `null` returns
  // the theme untouched.
  const accentOverride = useStore($accentOverride)
  const effectiveBaseHex = baseColorOverride ?? baseColor.hex

  // Painted from the same theme persistAccent / persistBaseColor save, so committing changes nothing on screen.
  const paintedTheme = useMemo(() => {
    const seed = { ...(resolveTheme(paintedName) ?? nousTheme), name: paintedName }

    return resolveDynamicTheme(seed, paintedMode, {
      accentOverride,
      baseHex: effectiveBaseHex,
      darkVariant,
      portalAccent,
      portalShell
    })
    // userThemes + backendThemes + backendCustomCSS + registryVersion ARE resolveTheme's reactivity.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    paintedName,
    paintedMode,
    accentOverride,
    effectiveBaseHex,
    darkVariant,
    portalAccent,
    portalShell,
    userThemes,
    backendThemes,
    backendCustomCSS,
    registryVersion
  ])

  // What actually gets painted (matches the `.dark` class applyTheme toggles).
  const renderedMode = useMemo(() => renderedModeFor(paintedTheme.colors, paintedMode), [paintedTheme, paintedMode])

  // The chat face rides on the theme paint: the config-backed family is layered
  // in front of the theme's own stack, so an empty value is exactly the theme.
  const chatFontFamily = useStore($chatFontFamily)

  useEffect(
    () => applyTheme(paintedTheme, paintedMode, chatFontFamily, darkVariant),
    [paintedTheme, paintedMode, chatFontFamily, darkVariant]
  )

  // Keep the native window appearance pinned to the app theme (vibrancy
  // material, titlebar, new-window pre-paint background).
  useEffect(() => syncNativeTheme(mode, renderedMode), [mode, renderedMode])

  // Assign to whichever profile is live right now (read fresh so the callbacks
  // stay stable across profile switches).
  const liveProfile = () => normalizeProfileKey($activeGatewayProfile.get())

  const setTheme = useCallback((name: string) => {
    const next = normalizeSkin(name)
    recordFeatureUse('skins')
    setPreview(null)
    setThemeNameState(next)
    skinPref.assign(liveProfile(), next)
  }, [])

  const setMode = useCallback((next: ThemeMode) => {
    recordFeatureUse('skins')
    setPreview(null)
    setModeState(next)
    modePref.assign(liveProfile(), next)
  }, [])

  const setBaseColor = useCallback((next: null | string) => {
    recordFeatureUse('skins')
    persistBaseColor(next, liveProfile())
  }, [])

  const setDarkVariant = useCallback((next: DarkVariant | null) => {
    recordFeatureUse('skins')
    persistDarkVariant(next, liveProfile())
  }, [])

  const previewTheme = useCallback((name: string, previewMode: 'light' | 'dark') => {
    setPreview(resolveTheme(name) ? { name, mode: previewMode } : null)
  }, [])

  const clearThemePreview = useCallback(() => setPreview(null), [])

  // Drain a backend-driven skin switch (Hermes authoring/activating a skin from a
  // prompt, or `/skin` on another surface). setTheme persists it per profile, so
  // the choice sticks like any manual pick.
  const pendingSkin = useStore($pendingSkinApply)

  useEffect(() => {
    if (pendingSkin) {
      setTheme(pendingSkin)
      $pendingSkinApply.set(null)
    }
  }, [pendingSkin, setTheme])

  // Same door for light/dark/system (set_theme from the agent).
  const pendingMode = useStore($pendingModeApply)

  useEffect(() => {
    if (pendingMode) {
      setMode(pendingMode)
      $pendingModeApply.set(null)
    }
  }, [pendingMode, setMode])

  // The light/dark toggle (Shift+X by default) is owned by the keybind runtime
  // (`appearance.toggleMode`) so it shows up in the hotkey map and is rebindable.

  const value = useMemo<ThemeContextValue>(
    () => ({
      theme: paintedTheme,
      themeName: committedName,
      defaultThemeName: defaultSkinName(portalShell),
      mode,
      resolvedMode,
      renderedMode,
      baseColor,
      darkVariant,
      storedDarkVariant,
      availableThemes,
      setTheme,
      setMode,
      setBaseColor,
      setDarkVariant,
      previewTheme,
      clearThemePreview
    }),
    [
      paintedTheme,
      committedName,
      portalShell,
      mode,
      resolvedMode,
      renderedMode,
      baseColor,
      darkVariant,
      storedDarkVariant,
      availableThemes,
      setTheme,
      setMode,
      setBaseColor,
      setDarkVariant,
      previewTheme,
      clearThemePreview
    ]
  )

  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>
}

export const useTheme = (): ThemeContextValue => useContext(ThemeContext)
