/**
 * Built-in desktop themes. Names match the CLI skins / dashboard presets.
 * Add new themes here — no code changes needed elsewhere.
 *
 * The palette-bearing skins (nous, catppuccin, everforest, solarized) are forks
 * of their VS Code originals, converted by `buildThemeFromMarketplace` (see
 * ./install.ts) from the extensions below — the same path a Marketplace import
 * takes, so each is identical to installing the extension by hand and costs the
 * user neither the download nor the install step.
 *
 *   nous       ← github.github-vscode-theme   (Light Default / Dark Default)
 *   catppuccin ← Catppuccin.catppuccin-vsc    (Latte / Mocha)
 *   everforest ← sainnhe.everforest
 *   solarized  ← ryanolsonx.solarized
 *
 * Re-convert marketplace forks from the upstream extension rather than
 * hand-editing hexes; hand edits drift from upstream silently and can't be
 * re-derived. `nous-alt` is first-party — do not re-derive it from GitHub.
 */

import { THEME_PRESET_PALETTES } from '@hermes/shared'

import { EMOJI_FALLBACK, THAI_SANS_FALLBACK } from './font-stacks'
import { skinToDesktopTheme } from './skin'
import type { DesktopTheme, DesktopThemeTypography } from './types'

export { EMOJI_FALLBACK, THAI_SANS_FALLBACK } from './font-stacks'

const SYSTEM_SANS =
  '"Segoe WPC", "Segoe UI", -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", ' +
  `${THAI_SANS_FALLBACK}, system-ui, sans-serif, ` +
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

/**
 * Nous — the canonical OPEN-VERSE desktop identity, forked from the GitHub VS Code
 * theme (github.github-vscode-theme). Light is GitHub Light Default, dark is
 * GitHub Dark Default, both converted through the same path a Marketplace
 * install takes, so the palette here is byte-identical to importing the
 * extension yourself.
 *
 * Typography stays OPEN-VERSE's own: a VS Code theme carries no font opinion, and
 * these are the stacks every skin has been rendering with.
 */
/**
 * GitHub — the upstream palette, unmodified.
 *
 * `nous` is a fork of this with its own accent, so shipping both keeps the
 * original available on its own terms instead of only existing as the thing
 * nous diverged from. Everything but the accent family is identical between
 * them; separate presets are what let nous's accent move without silently
 * redefining what "GitHub" means.
 */
export const githubTheme: DesktopTheme = {
  name: 'github',
  label: 'GitHub',
  description: 'GitHub Light Default and Dark Default',
  ...THEME_PRESET_PALETTES.github,
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO,
    fontUrl: 'https://fonts.googleapis.com/css2?family=Courier+Prime:wght@400;700&display=swap'
  },
  terminal: {
    foreground: '#1f2328',
    black: '#24292f',
    red: '#cf222e',
    green: '#116329',
    yellow: '#4d2d00',
    blue: '#0969da',
    magenta: '#8250df',
    cyan: '#1b7c83',
    white: '#6e7781',
    brightBlack: '#57606a',
    brightRed: '#a40e26',
    brightGreen: '#1a7f37',
    brightYellow: '#633c01',
    brightBlue: '#218bff',
    brightMagenta: '#a475f9',
    brightCyan: '#3192aa',
    brightWhite: '#8c959f'
  },
  darkTerminal: {
    foreground: '#e6edf3',
    black: '#484f58',
    red: '#ff7b72',
    green: '#3fb950',
    yellow: '#d29922',
    blue: '#58a6ff',
    magenta: '#bc8cff',
    cyan: '#39c5cf',
    white: '#b1bac4',
    brightBlack: '#6e7681',
    brightRed: '#ffa198',
    brightGreen: '#56d364',
    brightYellow: '#e3b341',
    brightBlue: '#79c0ff',
    brightMagenta: '#d2a8ff',
    brightCyan: '#56d4dd',
    brightWhite: '#ffffff'
  }
}

/** Catppuccin — Latte in light, Mocha in dark (Catppuccin.catppuccin-vsc). */

/**
 * Nous — the canonical OPEN-VERSE desktop identity: GitHub's chrome carrying Nous
 * blue. Forked from github.github-vscode-theme (Light Default / Dark Default),
 * with only the accent family re-seeded; every neutral is upstream's.
 *
 * Two seeds, one blue. `#0053FD` is the brand color and reads at 5.4:1 on the
 * light sidebar, but only 3.6:1 on the near-black dark one — so dark carries
 * `#4a84fe`, the same hue (263°) lifted to clear AA at 5.9:1. The soft
 * surfaces below are mixed from those seeds in OKLab, which is what keeps a
 * saturated blue from drifting violet on its way to white.
 */
export const nousTheme: DesktopTheme = {
  name: 'nous',
  label: 'Nous',
  description: 'GitHub chrome, Nous blue accent',
  ...THEME_PRESET_PALETTES.nous,
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO,
    fontUrl: 'https://fonts.googleapis.com/css2?family=Courier+Prime:wght@400;700&display=swap'
  },
  terminal: {
    foreground: '#1f2328',
    black: '#24292f',
    red: '#cf222e',
    green: '#116329',
    yellow: '#4d2d00',
    blue: '#0969da',
    magenta: '#8250df',
    cyan: '#1b7c83',
    white: '#6e7781',
    brightBlack: '#57606a',
    brightRed: '#a40e26',
    brightGreen: '#1a7f37',
    brightYellow: '#633c01',
    brightBlue: '#218bff',
    brightMagenta: '#a475f9',
    brightCyan: '#3192aa',
    brightWhite: '#8c959f'
  },
  darkTerminal: {
    foreground: '#e6edf3',
    black: '#484f58',
    red: '#ff7b72',
    green: '#3fb950',
    yellow: '#d29922',
    blue: '#58a6ff',
    magenta: '#bc8cff',
    cyan: '#39c5cf',
    white: '#b1bac4',
    brightBlack: '#6e7681',
    brightRed: '#ffa198',
    brightGreen: '#56d364',
    brightYellow: '#e3b341',
    brightBlue: '#79c0ff',
    brightMagenta: '#d2a8ff',
    brightCyan: '#56d4dd',
    brightWhite: '#ffffff'
  }
}

/** Catppuccin — Latte in light, Mocha in dark (Catppuccin.catppuccin-vsc). */
export const catppuccinTheme: DesktopTheme = {
  name: 'catppuccin',
  label: 'Catppuccin',
  description: 'Soothing pastels — Latte and Mocha',
  ...THEME_PRESET_PALETTES.catppuccin,
  terminal: {
    foreground: '#4c4f69',
    cursor: '#dc8a78',
    selectionBackground: '#acb0be',
    black: '#5c5f77',
    red: '#d20f39',
    green: '#40a02b',
    yellow: '#df8e1d',
    blue: '#1e66f5',
    magenta: '#ea76cb',
    cyan: '#179299',
    white: '#acb0be',
    brightBlack: '#6c6f85',
    brightRed: '#de293e',
    brightGreen: '#49af3d',
    brightYellow: '#eea02d',
    brightBlue: '#456eff',
    brightMagenta: '#fe85d8',
    brightCyan: '#2d9fa8',
    brightWhite: '#bcc0cc'
  },
  darkTerminal: {
    foreground: '#cdd6f4',
    cursor: '#f5e0dc',
    selectionBackground: '#585b70',
    black: '#45475a',
    red: '#f38ba8',
    green: '#a6e3a1',
    yellow: '#f9e2af',
    blue: '#89b4fa',
    magenta: '#f5c2e7',
    cyan: '#94e2d5',
    white: '#a6adc8',
    brightBlack: '#585b70',
    brightRed: '#f37799',
    brightGreen: '#89d88b',
    brightYellow: '#ebd391',
    brightBlue: '#74a8fc',
    brightMagenta: '#f2aede',
    brightCyan: '#6bd7ca',
    brightWhite: '#bac2de'
  }
}

/** Everforest — warm, low-contrast forest greens (sainnhe.everforest). */
export const everforestTheme: DesktopTheme = {
  name: 'everforest',
  label: 'Everforest',
  description: 'Warm, low-contrast forest greens',
  ...THEME_PRESET_PALETTES.everforest,
  terminal: {
    foreground: '#5c6a72',
    cursor: '#5c6a72',
    black: '#5c6a72',
    red: '#f85552',
    green: '#8da101',
    yellow: '#dfa000',
    blue: '#3a94c5',
    magenta: '#df69ba',
    cyan: '#35a77c',
    white: '#939f91',
    brightBlack: '#5c6a72',
    brightRed: '#f85552',
    brightGreen: '#8da101',
    brightYellow: '#dfa000',
    brightBlue: '#3a94c5',
    brightMagenta: '#df69ba',
    brightCyan: '#35a77c',
    brightWhite: '#f4f0d9'
  },
  darkTerminal: {
    foreground: '#d3c6aa',
    cursor: '#d3c6aa',
    black: '#343f44',
    red: '#e67e80',
    green: '#a7c080',
    yellow: '#dbbc7f',
    blue: '#7fbbb3',
    magenta: '#d699b6',
    cyan: '#83c092',
    white: '#d3c6aa',
    brightBlack: '#859289',
    brightRed: '#e67e80',
    brightGreen: '#a7c080',
    brightYellow: '#dbbc7f',
    brightBlue: '#7fbbb3',
    brightMagenta: '#d699b6',
    brightCyan: '#83c092',
    brightWhite: '#d3c6aa'
  }
}

/** Solarized — Ethan Schoonover's fixed-contrast pair (ryanolsonx.solarized). */
export const solarizedTheme: DesktopTheme = {
  name: 'solarized',
  label: 'Solarized',
  description: 'Fixed-contrast light and dark',
  ...THEME_PRESET_PALETTES.solarized,
  terminal: {
    foreground: '#657b83',
    black: '#657b83',
    red: '#dc322f',
    green: '#859900',
    yellow: '#b58900',
    blue: '#268bd2',
    magenta: '#d33682',
    cyan: '#2aa198',
    white: '#eee8d5',
    brightBlack: '#657b83',
    brightRed: '#cb4b16',
    brightGreen: '#859900',
    brightYellow: '#657b83',
    brightBlue: '#839496',
    brightMagenta: '#6c71c4',
    brightCyan: '#93a1a1',
    brightWhite: '#eee8d5'
  },
  darkTerminal: {
    foreground: '#839496',
    cursor: '#ffffff',
    selectionBackground: '#ffffff40',
    black: '#14181d',
    red: '#dc322f',
    green: '#859900',
    yellow: '#b58900',
    blue: '#268bd2',
    magenta: '#d33682',
    cyan: '#2aa198',
    white: '#e5e5e5',
    brightBlack: '#676767',
    brightRed: '#dc322f',
    brightGreen: '#859900',
    brightYellow: '#b58900',
    brightBlue: '#268bd2',
    brightMagenta: '#d33682',
    brightCyan: '#2aa198',
    brightWhite: '#e5e5e5'
  }
}

/**
 * Nous Alt — the hand-authored Nous from before the GitHub fork. Light is
 * glass neutrals with brand blue; dark is cream on mission-blue.
 */
export const nousAltTheme: DesktopTheme = {
  name: 'nous-alt',
  label: 'Nous Alt',
  description: 'Glass neutrals, cream on mission-blue',
  ...THEME_PRESET_PALETTES['nous-alt'],
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO,
    fontUrl: 'https://fonts.googleapis.com/css2?family=Courier+Prime:wght@400;700&display=swap'
  }
}

// The converter's input: the keys it reads from `hermes_cli/skin_engine.py`'s
// `default` skin. Light is that skin's `light_colors` overlay (its goldenrod
// ladder for white backgrounds; `banner_border` is not overridden there) with
// one change: the ink. The CLI's `#5C4718` is a single-weight terminal color,
// but Desktop sets secondary and tertiary text at 74% / 54% of it, which left
// them at 4.2:1 / 2.7:1. A deeper ink of the same brown gives 6.5:1 / 3.5:1,
// the levels Nous Light has.
const CLASSIC_DARK_SKIN_COLORS = {
  status_bar_bg: '#1a1a2e',
  banner_text: '#FFF8DC',
  ui_accent: '#FFBF00',
  banner_border: '#CD7F32',
  banner_dim: '#B8860B',
  ui_error: '#ef5350',
  completion_menu_bg: '#1a1a2e'
}

const CLASSIC_LIGHT_SKIN_COLORS = {
  status_bar_bg: '#F5F5F5',
  banner_text: '#2B2109',
  ui_accent: '#D89B04',
  banner_border: '#CD7F32',
  banner_dim: '#B8860B',
  ui_error: '#C62828',
  completion_menu_bg: '#F5F5F5'
}

const classicPalette = (colors: Record<string, string>) => skinToDesktopTheme({ name: 'classic', colors })!.colors

/**
 * Classic OPEN-VERSE — the CLI's stock `default` skin (gold on navy), offered as a
 * Desktop pick under its OWN id. Never `default`: stock config ships
 * `display.skin: default`, and Desktop reads that as "no pick" (→ nous), so a
 * user only ever gets Classic by choosing it (#76579). Both palettes go through
 * the converter a backend skin takes, so each mode paints what the CLI paints
 * in a dark or light terminal.
 */
export const classicTheme: DesktopTheme = {
  name: 'classic',
  label: 'Classic OPEN-VERSE',
  description: "Gold on navy, the CLI's original look",
  colors: classicPalette(CLASSIC_LIGHT_SKIN_COLORS),
  darkColors: classicPalette(CLASSIC_DARK_SKIN_COLORS)
}

/**
 * Midnight — deep blue-violet, near-monotone. Dark only: it has no light
 * palette because the whole idea is the dark end of the spectrum.
 */
export const midnightTheme: DesktopTheme = {
  name: 'midnight',
  label: 'Midnight',
  description: 'Deep blue-violet with cool accents',
  ...THEME_PRESET_PALETTES.midnight,
  typography: {
    fontMono: `"JetBrains Mono", ${SYSTEM_MONO}`,
    fontUrl: 'https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&display=swap'
  }
}

export const emberTheme: DesktopTheme = {
  name: 'ember',
  label: 'Ember',
  description: 'Warm crimson and bronze — forge vibes',
  ...THEME_PRESET_PALETTES.ember,
  typography: {
    fontMono: `"IBM Plex Mono", ${SYSTEM_MONO}`,
    fontUrl: 'https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;700&display=swap'
  }
}

/** Clean grayscale. Matches the CLI mono skin and dashboard mono theme. */
export const monoTheme: DesktopTheme = {
  name: 'mono',
  label: 'Mono',
  description: 'Clean grayscale — minimal and focused',
  ...THEME_PRESET_PALETTES.mono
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

/** Neon green on black. Matches the CLI cyberpunk skin and dashboard theme. */
export const cyberpunkTheme: DesktopTheme = {
  name: 'cyberpunk',
  label: 'Cyberpunk',
  description: 'Neon green on black — matrix terminal',
  ...THEME_PRESET_PALETTES.cyberpunk,
  typography: {
    fontMono: `"Courier New", Courier, ${SYSTEM_MONO}`,
    fontSans: `"Courier New", Courier, ${THAI_SANS_FALLBACK}, ${SYSTEM_MONO}`
  }
}

/**
 * OPEN-VERSE v2.0.6 — the only two desktop themes.
 *
 *   cosmic  Deep cosmic black/navy with crimson-red + electric-blue neon. Default.
 *   slate   Dark slate glassmorphism with muted steel/teal glow and sky-blue accents.
 *
 * Both are dark-first. `colors` and `darkColors` carry the same palette so the
 * appearance mode toggle can never paint a light shell outside the brand.
 */
export const cosmicTheme: DesktopTheme = {
  name: 'cosmic',
  label: 'Cosmic',
  description: 'Deep cosmic navy with crimson red and electric blue neon',
  colors: {
    background: '#05070D',
    foreground: '#F3F6FF',
    card: '#0B1121',
    cardForeground: '#F3F6FF',
    muted: '#121A2E',
    mutedForeground: '#98A4C2',
    popover: '#090D18',
    popoverForeground: '#F3F6FF',
    primary: '#FF3B4E',
    primaryForeground: '#FFFFFF',
    secondary: '#1A2440',
    secondaryForeground: '#DCE6FF',
    accent: '#16233F',
    accentForeground: '#D7EEFF',
    border: '#1B2744',
    input: '#243252',
    ring: '#38BDF8',
    destructive: '#FF5B5B',
    destructiveForeground: '#FFFFFF',
    sidebarBackground: '#070B16',
    sidebarBorder: '#141E36',
    userBubble: '#101A32',
    userBubbleBorder: '#1E2E52'
  },
  darkColors: {
    background: '#05070D',
    foreground: '#F3F6FF',
    card: '#0B1121',
    cardForeground: '#F3F6FF',
    muted: '#121A2E',
    mutedForeground: '#98A4C2',
    popover: '#090D18',
    popoverForeground: '#F3F6FF',
    primary: '#FF3B4E',
    primaryForeground: '#FFFFFF',
    secondary: '#1A2440',
    secondaryForeground: '#DCE6FF',
    accent: '#16233F',
    accentForeground: '#D7EEFF',
    border: '#1B2744',
    input: '#243252',
    ring: '#38BDF8',
    destructive: '#FF5B5B',
    destructiveForeground: '#FFFFFF',
    sidebarBackground: '#070B16',
    sidebarBorder: '#141E36',
    userBubble: '#101A32',
    userBubbleBorder: '#1E2E52'
  },
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO
  },
  terminal: {
    foreground: '#F3F6FF',
    cursor: '#FF3B4E',
    selectionBackground: 'rgba(255, 59, 78, 0.35)',
    black: '#0B1121',
    red: '#FF3B4E',
    green: '#22C55E',
    yellow: '#F59E0B',
    blue: '#3B82F6',
    magenta: '#8B5CF6',
    cyan: '#38BDF8',
    white: '#DCE6FF',
    brightBlack: '#6D7899',
    brightRed: '#FF6B6B',
    brightGreen: '#4ADE80',
    brightYellow: '#FBBF24',
    brightBlue: '#60A5FA',
    brightMagenta: '#A78BFA',
    brightCyan: '#7DD3FC',
    brightWhite: '#FFFFFF'
  },
  customCSS: `
    :root {
      --ui-bg-chrome: #070B16;
      --ui-bg-elevated: #0D1426;
      --portal-skin-window: #05070D;
      --ov-ambient:
        radial-gradient(1100px 620px at 12% 4%, rgba(37, 99, 235, 0.24), transparent 62%),
        radial-gradient(1000px 620px at 92% 92%, rgba(255, 45, 85, 0.18), transparent 62%),
        radial-gradient(760px 480px at 50% 44%, rgba(124, 58, 237, 0.10), transparent 70%);
    }
    :root.dark {
      --ui-bg-chrome: #070B16;
      --ui-bg-elevated: #0D1426;
      --portal-skin-window: #05070D;
    }
    :root[data-hermes-theme="cosmic"] #root {
      background-image: var(--ov-ambient);
      background-attachment: fixed;
    }
  `
}

export const slateTheme: DesktopTheme = {
  name: 'slate',
  label: 'Slate',
  description: 'Dark slate glassmorphism with sky-blue accents',
  colors: {
    background: '#0D1117',
    foreground: '#F1F5F9',
    card: '#12151C',
    cardForeground: '#F1F5F9',
    muted: '#161B24',
    mutedForeground: '#94A3B8',
    popover: '#11151D',
    popoverForeground: '#F1F5F9',
    primary: '#38BDF8',
    primaryForeground: '#08121D',
    secondary: '#1B212C',
    secondaryForeground: '#E2E8F0',
    accent: '#18202C',
    accentForeground: '#BAE6FD',
    border: '#242C3A',
    input: '#2A3444',
    ring: '#38BDF8',
    destructive: '#F87171',
    destructiveForeground: '#160A0A',
    sidebarBackground: '#0B0F15',
    sidebarBorder: '#1C232E',
    userBubble: '#151B25',
    userBubbleBorder: '#253041'
  },
  darkColors: {
    background: '#0D1117',
    foreground: '#F1F5F9',
    card: '#12151C',
    cardForeground: '#F1F5F9',
    muted: '#161B24',
    mutedForeground: '#94A3B8',
    popover: '#11151D',
    popoverForeground: '#F1F5F9',
    primary: '#38BDF8',
    primaryForeground: '#08121D',
    secondary: '#1B212C',
    secondaryForeground: '#E2E8F0',
    accent: '#18202C',
    accentForeground: '#BAE6FD',
    border: '#242C3A',
    input: '#2A3444',
    ring: '#38BDF8',
    destructive: '#F87171',
    destructiveForeground: '#160A0A',
    sidebarBackground: '#0B0F15',
    sidebarBorder: '#1C232E',
    userBubble: '#151B25',
    userBubbleBorder: '#253041'
  },
  typography: {
    fontSans: SYSTEM_SANS,
    fontMono: SYSTEM_MONO
  },
  terminal: {
    foreground: '#F1F5F9',
    cursor: '#38BDF8',
    selectionBackground: 'rgba(56, 189, 248, 0.32)',
    black: '#12151C',
    red: '#F87171',
    green: '#34D399',
    yellow: '#FBBF24',
    blue: '#38BDF8',
    magenta: '#818CF8',
    cyan: '#2DD4BF',
    white: '#CBD5E1',
    brightBlack: '#64748B',
    brightRed: '#FCA5A5',
    brightGreen: '#6EE7B7',
    brightYellow: '#FDE68A',
    brightBlue: '#7DD3FC',
    brightMagenta: '#A5B4FC',
    brightCyan: '#5EEAD4',
    brightWhite: '#F8FAFC'
  },
  customCSS: `
    :root {
      --ui-bg-chrome: #0B0F15;
      --ui-bg-elevated: rgba(255, 255, 255, 0.06);
      --portal-skin-window: #0D1117;
      --ov-ambient:
        radial-gradient(1000px 600px at 12% 0%, rgba(56, 189, 248, 0.12), transparent 62%),
        radial-gradient(900px 560px at 90% 100%, rgba(45, 212, 191, 0.10), transparent 62%);
    }
    :root.dark {
      --ui-bg-chrome: #0B0F15;
      --ui-bg-elevated: rgba(255, 255, 255, 0.06);
      --portal-skin-window: #0D1117;
    }
    :root[data-hermes-theme="slate"] #root {
      background-image: var(--ov-ambient);
      background-attachment: fixed;
    }
    :root[data-hermes-theme="slate"] [data-slot="card"],
    :root[data-hermes-theme="slate"] .glass-surface {
      background-color: rgba(255, 255, 255, 0.06);
      border-color: rgba(255, 255, 255, 0.12);
      backdrop-filter: blur(14px);
    }
  `
}

/** Only the two OPEN-VERSE themes are offered. Everything else is retired. */
export const BUILTIN_THEMES: Record<string, DesktopTheme> = {
  cosmic: cosmicTheme,
  slate: slateTheme
}

export const BUILTIN_THEME_LIST = Object.values(BUILTIN_THEMES)

/** Skin used when nothing is persisted or the persisted name is retired. */
export const DEFAULT_SKIN_NAME = 'cosmic'

/** The redesigned shell's out-of-the-box skin: the same Cosmic default. */
export const PORTAL_SKIN_NAME = 'cosmic'

/** Every unchosen or retired pick resolves to Cosmic. */
export function defaultSkinName(_portalShell: boolean): string {
  return DEFAULT_SKIN_NAME
}

/** Only Cosmic and Slate belong to the OPEN-VERSE app. */
export function skinInShell(name: string, _portalShell: boolean): boolean {
  return name === 'cosmic' || name === 'slate'
}

/** Names that no longer resolve to a skin of their own. A stored pick of one
 *  falls back to DEFAULT_SKIN_NAME (Cosmic). All former Hermes built-ins are
 *  retired alongside the legacy CLI skins so nothing external can re-enter
 *  the selector. */
export const RETIRED_SKINS = new Set([
  'nous-light',
  'default',
  'gold',
  'portal',
  'nous',
  'github',
  'catppuccin',
  'everforest',
  'solarized',
  'nous-alt',
  'classic',
  'midnight',
  'ember',
  'mono',
  'noir',
  'cyberpunk'
])
