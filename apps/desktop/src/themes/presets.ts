/**
 * Built-in desktop themes. Names match the CLI skins / dashboard presets.
 * Add new themes here — no code changes needed elsewhere.
 */

import { THEME_PRESET_PALETTES } from '@hermes/shared'

import { portalTheme } from './portal'
import type { DesktopTheme, DesktopThemeTypography } from './types'

// Color-emoji fonts to append to every stack as a last resort. None of the UI
// text/mono fonts carry emoji glyphs, so without this emoji render as tofu
// boxes on platforms whose default text font lacks them (e.g. Linux/#40364).
// Covers macOS, Windows, Linux, plus the `emoji` generic for anything else.
export const EMOJI_FALLBACK = '"Apple Color Emoji", "Segoe UI Emoji", "Segoe UI Symbol", "Noto Color Emoji", emoji'

const SYSTEM_SANS =
  '"Segoe WPC", "Segoe UI", -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", system-ui, sans-serif, ' +
  EMOJI_FALLBACK

// Keep the bundled JetBrains Mono first in every mono fallback chain. Several
// theme display fonts (Courier Prime, IBM Plex Mono) do not cover Vietnamese /
// Latin Extended glyphs; falling directly to platform UI fonts makes code
// blocks visibly non-monospace. JetBrains Mono is bundled with the app and
// covers those glyphs, while the Linux fallbacks catch distros without it.
const SYSTEM_MONO =
  '"JetBrains Mono", "Cascadia Code", "Cascadia Mono", "DejaVu Sans Mono", "Liberation Mono", "Noto Sans Mono", ' +
  '"Noto Mono", "SF Mono", ui-monospace, Menlo, Monaco, Consolas, monospace, ' +
  EMOJI_FALLBACK

export const DEFAULT_TYPOGRAPHY: DesktopThemeTypography = { fontSans: SYSTEM_SANS, fontMono: SYSTEM_MONO }

// ---------------------------------------------------------------------------
// Brand-inspired built-in themes
// ---------------------------------------------------------------------------

export const microsoftTheme: DesktopTheme = {
  name: 'microsoft',
  label: 'Microsoft',
  description: 'Clean Microsoft 365 blue on white',
  ...THEME_PRESET_PALETTES.microsoft,
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO
  }
}

export const appleTheme: DesktopTheme = {
  name: 'apple',
  label: 'Apple',
  description: 'Soft silver and San Francisco blue',
  ...THEME_PRESET_PALETTES.apple,
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO
  }
}

export const googleTheme: DesktopTheme = {
  name: 'google',
  label: 'Google',
  description: 'Material Design with Google Blue',
  ...THEME_PRESET_PALETTES.google,
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO
  }
}

export const chatgptTheme: DesktopTheme = {
  name: 'chatgpt',
  label: 'ChatGPT',
  description: 'OpenAI green on clean chat surfaces',
  ...THEME_PRESET_PALETTES.chatgpt,
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO
  }
}

export const claudeTheme: DesktopTheme = {
  name: 'claude',
  label: 'Claude',
  description: 'Warm beige with Anthropic orange',
  ...THEME_PRESET_PALETTES.claude,
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO
  }
}

export const grokTheme: DesktopTheme = {
  name: 'grok',
  label: 'Grok',
  description: 'Stark black and white — xAI minimalism',
  ...THEME_PRESET_PALETTES.grok,
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO
  }
}

export const githubTheme: DesktopTheme = {
  name: 'github',
  label: 'GitHub',
  description: 'GitHub Light Default and Dark Default',
  ...THEME_PRESET_PALETTES.github,
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO
  }
}

export const midnightTheme: DesktopTheme = {
  name: 'midnight',
  label: 'Midnight',
  description: 'Deep blue-violet with cool accents',
  ...THEME_PRESET_PALETTES.midnight,
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO
  }
}

/**
 * Noir — pure black and graphite, every surface a true neutral. Dark is the reason it exists:
 * #000000 window canvas, #09090b stage and sidebar, #141416 floating surfaces, with no hue mixed
 * into any of them. The light pair is the same discipline at the other end (white window, zinc
 * neutrals). It is a custom skin like every non-Portal theme, so the redesign paints it from these
 * seeds through [data-custom-skin] with no special case.
 */
export const noirTheme: DesktopTheme = {
  name: 'noir',
  label: 'Noir',
  description: 'Pure black and graphite — a true neutral, zero tint',
  colors: {
    background: '#fafafa',
    foreground: '#181818',
    card: '#ffffff',
    cardForeground: '#181818',
    muted: '#f4f4f4',
    mutedForeground: '#525252',
    popover: '#ffffff',
    popoverForeground: '#181818',
    primary: '#181818',
    primaryForeground: '#fafafa',
    secondary: '#e4e4e4',
    secondaryForeground: '#181818',
    accent: '#f4f4f4',
    accentForeground: '#181818',
    border: '#d4d4d4',
    input: '#e4e4e4',
    ring: '#181818',
    destructive: '#b91c1c',
    destructiveForeground: '#ffffff',
    sidebarBackground: '#f4f4f4',
    sidebarBorder: '#e4e4e4',
    userBubble: '#f4f4f4',
    userBubbleBorder: '#e4e4e4'
  },
  darkColors: {
    background: '#09090b',
    foreground: '#f5f5f5',
    card: '#101010',
    cardForeground: '#f5f5f5',
    muted: '#181818',
    mutedForeground: '#a1a1a1',
    popover: '#141416',
    popoverForeground: '#f5f5f5',
    primary: '#fafafa',
    primaryForeground: '#09090b',
    secondary: '#1f1f1f',
    secondaryForeground: '#e4e4e4',
    accent: '#232323',
    accentForeground: '#f5f5f5',
    border: '#272727',
    input: '#333333',
    ring: '#fafafa',
    destructive: '#f87171',
    destructiveForeground: '#09090b',
    sidebarBackground: '#09090b',
    sidebarBorder: '#1f1f1f',
    userBubble: '#141416',
    userBubbleBorder: '#141416'
  },
  // The redesign's window canvas (rails and band) is the one surface the theme's background seed does
  // not reach: Portal supplies it as --portal-skin-window and Noir keeps the promise of its name.
  customCSS: `
    :root {
      --portal-skin-window: #ffffff;
    }
    :root.dark {
      --portal-skin-window: #000000;
    }
  `
}

export const slateTheme: DesktopTheme = {
  name: 'slate',
  label: 'Slate',
  description: 'Cool slate blue — focused and professional',
  ...THEME_PRESET_PALETTES.slate,
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO
  }
}

export const forestTheme: DesktopTheme = {
  name: 'forest',
  label: 'Forest',
  description: 'Warm, low-contrast forest greens',
  ...THEME_PRESET_PALETTES.forest,
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO
  }
}

export const unitalkTheme: DesktopTheme = {
  name: 'unitalk',
  label: 'Unitalk',
  description: 'Warm paper & magenta — the Unitalk brand',
  ...THEME_PRESET_PALETTES.unitalk,
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO
  }
}

export const BUILTIN_THEMES: Record<string, DesktopTheme> = {
  microsoft: microsoftTheme,
  apple: appleTheme,
  google: googleTheme,
  chatgpt: chatgptTheme,
  claude: claudeTheme,
  grok: grokTheme,
  portal: portalTheme,
  github: githubTheme,
  midnight: midnightTheme,
  noir: noirTheme,
  slate: slateTheme,
  forest: forestTheme,
  unitalk: unitalkTheme
}

export const BUILTIN_THEME_LIST = Object.values(BUILTIN_THEMES)

/** Skin used when nothing is persisted or the persisted name is retired. */
export const DEFAULT_SKIN_NAME = 'unitalk'

/** The redesigned shell's out-of-the-box skin: its Figma palette. */
export const PORTAL_SKIN_NAME = 'portal'

/** Preserve the Unitalk default in both shells without changing an explicit pick. */
export function defaultSkinName(_portalShell: boolean): string {
  return DEFAULT_SKIN_NAME
}

/** Whether `name` belongs to this shell's skin set. The Portal skin is the redesign's own
 *  palette: classic neither lists nor paints it (its picker is main's), so a stored Portal pick
 *  reads as "no pick" there — classic paints its default and the pick returns with the redesign. */
export function skinInShell(name: string, portalShell: boolean): boolean {
  return portalShell || name !== PORTAL_SKIN_NAME
}

/** Names that no longer resolve to a skin of their own. A stored pick of one
 *  falls back to DEFAULT_SKIN_NAME, and a cached backend theme under one is
 *  dropped. */
export const RETIRED_SKINS = new Set<string>()
