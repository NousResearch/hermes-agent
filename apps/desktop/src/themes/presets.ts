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
import { portalTheme } from './portal'
import { skinToDesktopTheme } from './skin'
import type { DesktopTheme, DesktopThemeColors, DesktopThemeTypography } from './types'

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
 * Nous — the canonical Hermes desktop identity, forked from the GitHub VS Code
 * theme (github.github-vscode-theme). Light is GitHub Light Default, dark is
 * GitHub Dark Default, both converted through the same path a Marketplace
 * install takes, so the palette here is byte-identical to importing the
 * extension yourself.
 *
 * Typography stays Hermes's own: a VS Code theme carries no font opinion, and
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
 * Nous — the canonical Hermes desktop identity: GitHub's chrome carrying Nous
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
 * Classic Hermes — the CLI's stock `default` skin (gold on navy), offered as a
 * Desktop pick under its OWN id. Never `default`: stock config ships
 * `display.skin: default`, and Desktop reads that as "no pick" (→ nous), so a
 * user only ever gets Classic by choosing it (#76579). Both palettes go through
 * the converter a backend skin takes, so each mode paints what the CLI paints
 * in a dark or light terminal.
 */
export const classicTheme: DesktopTheme = {
  name: 'classic',
  label: 'Classic Hermes',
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

/** Cool slate blue for developers. Matches the CLI slate skin. */
export const slateTheme: DesktopTheme = {
  name: 'slate',
  label: 'Slate',
  description: 'Cool slate blue — focused developer theme',
  ...THEME_PRESET_PALETTES.slate,
  typography: {
    fontMono: `"JetBrains Mono", ${SYSTEM_MONO}`
  }
}

const PAPER_GRAY_CSS =
    ':root{' +
    '--ui-chat-bubble-background:var(--theme-bubble-seed);' +
    '--ui-chat-bubble-opaque-background:var(--theme-bubble-seed);' +
    '}' +
    'html:not(.dark){' +
    '--ui-bg-input:#BDB9AF;' +
    '--ui-bg-elevated:#BDB9AF !important;' +
    '--ui-bg-editor:#C4C0B6 !important;' +
    '--dt-card:#BDB9AF !important;' +
    '--dt-popover:color-mix(in srgb,#BDB9AF 96%,transparent) !important;' +
    '}' +
    'html.dark{' +
    '--ui-bg-input:#262626;' +
    '--ui-bg-elevated:#202020 !important;' +
    '--dt-card:#202020 !important;' +
    '--dt-popover:color-mix(in srgb,#202020 96%,transparent) !important;' +
    '}' +
    // Element-scoped composer rules redeclare --composer-fill and beat :root.
    'html:not(.dark) [data-slot="composer-root"],html:not(.dark) [data-hud-shell] [data-slot="composer-root"],html:not(.dark) [data-slot="composer-dock"]:is(:hover,:focus-within) [data-slot="composer-root"]{' +
    '--composer-fill:color-mix(in srgb,#BDB9AF 92%,transparent) !important;' +
    '}' +
    'html.dark [data-slot="composer-root"],html.dark [data-hud-shell] [data-slot="composer-root"],html.dark [data-slot="composer-dock"]:is(:hover,:focus-within) [data-slot="composer-root"]{' +
    '--composer-fill:color-mix(in srgb,#2A2A2A 94%,transparent) !important;' +
    '}' +
    // Sidebar section labels: darker accent in light (6.28:1), light accent in dark.
    'html:not(.dark) [data-slot="sidebar-group"] .group\\/section-label{color:#5A2416 !important;--theme-primary:#5A2416;}' +
    'html.dark [data-slot="sidebar-group"] .group\\/section-label{color:#7DB9FF !important;--theme-primary:#4DA3FF;}' +
    // Placeholders default to 54% alpha (4.8:1 dark, 3.5:1 light); lift to 72% dark / 70% light.
    'html.dark input::placeholder,html.dark textarea::placeholder{color:color-mix(in srgb,#F0F0F0 72%,transparent) !important;}' +
    'html:not(.dark) input::placeholder,html:not(.dark) textarea::placeholder{color:color-mix(in srgb,#191816 80%,transparent) !important;}' +
    // Paper light code: darken comment, red and purple tokens for the dim code panel (Paper only).
    'html:not(.dark) .aui-shiki span[style*="#57606a"]{color:#434A52 !important;}' +
    'html:not(.dark) .aui-shiki span[style*="#cf222e"]{color:#901720 !important;}' +
    'html:not(.dark) .aui-shiki span[style*="#8250df"]{color:#583697 !important;}' +
    'html:not(.dark) .aui-shiki span[style*="#0550ae"]{color:#044699 !important;}' +
    'html:not(.dark) .aui-shiki span[style*="#953800"]{color:#833100 !important;}' +
    'html:not(.dark) .aui-shiki span[style*="#116329"]{color:#0E5724 !important;}' +
    // Paper dark code: lift the dim comment token (github-dark-dimmed #768390) for the dark code panel (Paper only).
    'html.dark .aui-shiki span[style*="#768390" i]{color:#9AA7B3 !important;}' +
    // Paper dark boundaries: the default strokes are accent-tinted and about 1.3:1 against the page, so
    // code panels, tables and inputs vanish. Neutral strokes at 2.7-4.3:1, a code panel that steps
    // off the page, a bordered code card and a visible table header (Paper dark only; light is unchanged).
    'html.dark{--ui-stroke-primary:#7A7A7A !important;--ui-stroke-secondary:#666666 !important;--ui-stroke-tertiary:#5A5A5A !important;--ui-bg-editor:#252525 !important;}' +
    'html.dark [data-slot="code-card"]{border:1px solid var(--ui-stroke-secondary);}' +
    'html.dark .aui-md-table th{background:rgba(255,255,255,0.07) !important;}' +
    'html:not(.dark){--ui-text-tertiary:color-mix(in srgb,#191816 80%,transparent) !important;--color-muted-foreground:color-mix(in srgb,#191816 80%,transparent) !important;--dt-muted-foreground:color-mix(in srgb,#191816 80%,transparent) !important;}html.dark{--ui-text-tertiary:color-mix(in srgb,#F0F0F0 68%,transparent) !important;--color-muted-foreground:color-mix(in srgb,#F0F0F0 68%,transparent) !important;--dt-muted-foreground:color-mix(in srgb,#F0F0F0 68%,transparent) !important;}'

// Paper Warm: the earlier, warmer light palette. Same structure as Paper Gray with its
// surface, accent and code-token colors swapped; the dark rules are identical.
const PAPER_WARM_CSS = PAPER_GRAY_CSS.replaceAll('#BDB9AF', '#CCC5B8')
  .replaceAll('#C4C0B6', '#D3CDC0')
  .replaceAll('#5A2416', '#6E3020')
  .replaceAll('#901720', '#8F0B20')
  .replaceAll('#583697', '#5A32A3')
  .replaceAll('#191816 80%', '#191816 70%')
  .replace('html:not(.dark) .aui-shiki span[style*="#0550ae"]{color:#044699 !important;}', '')
  .replace('html:not(.dark) .aui-shiki span[style*="#953800"]{color:#833100 !important;}', '')
  .replace('html:not(.dark) .aui-shiki span[style*="#116329"]{color:#0E5724 !important;}', '')

/**
 * Paper - dimmed warm gray-brown paper (no near-white surfaces) with a terracotta accent, lifted from the
 * headphone-showdown reference page the user picked. Broad surfaces sit on the
 * paper tone so long sessions stay low-glare; every text pair is WCAG AA+. Ships a dimmed light and a dark palette.
 * Tokens without a reference source are marked derived.
 */
const PAPER_LIGHT_COLORS: DesktopThemeColors = {
  background: '#B4B0A6', // dimmed warm gray-brown paper; no surface approaches white
  foreground: '#191816',
  card: '#BDB9AF',
  cardForeground: '#191816',
  muted: '#B8B1A3', // derived: one step darker than the paper tone
  mutedForeground: '#25241F',
  popover: '#BDB9AF',
  popoverForeground: '#191816',
  primary: '#5A2416',
  primaryForeground: '#FFFFFF', // derived: reference has no buttons
  secondary: '#BFB0A3',
  secondaryForeground: '#514D46',
  accent: '#BFB0A3',
  accentForeground: '#5A2416',
  border: '#8F8B82',
  input: '#8F8B82',
  ring: '#5A2416',
  midground: '#5A2416',
  destructive: '#5A2416', // derived: dark accent doubles as the danger hue
  destructiveForeground: '#FFFFFF',
  sidebarBackground: '#B8B1A3', // derived: reference page has no sidebar
  sidebarBorder: '#8F8B82',
  userBubble: '#BFB0A3', // derived: reference has no chat UI
  userBubbleBorder: '#A39587'
}

/** Dark counterpart: same warm terracotta family on a dim rose-black canvas. */
const PAPER_WARM_LIGHT_COLORS: DesktopThemeColors = {
  ...PAPER_LIGHT_COLORS,
  background: '#C2BBAD',
  card: '#CCC5B8',
  mutedForeground: '#3E3A34',
  popover: '#CCC5B8',
  primary: '#6E3020',
  secondary: '#CEBBAC',
  accent: '#CEBBAC',
  accentForeground: '#6E3020',
  border: '#A59E8F',
  input: '#A59E8F',
  ring: '#6E3020',
  midground: '#6E3020',
  destructive: '#6E3020',
  sidebarBorder: '#A59E8F',
  userBubble: '#CEBBAC',
  userBubbleBorder: '#B39F8F'
}

const PAPER_DARK_COLORS: DesktopThemeColors = {
  background: '#161616',
  foreground: '#F0F0F0',
  card: '#202020',
  cardForeground: '#F0F0F0',
  muted: '#1B1B1B',
  mutedForeground: '#B4B4B4',
  popover: '#202020',
  popoverForeground: '#F0F0F0',
  primary: '#4DA3FF',
  primaryForeground: '#06121F',
  secondary: '#2E2E2E',
  secondaryForeground: '#E6E6E6',
  accent: '#2E2E2E',
  accentForeground: '#7DB9FF',
  border: '#404040',
  input: '#404040',
  ring: '#4DA3FF',
  midground: '#4DA3FF',
  destructive: '#D0705F',
  destructiveForeground: '#241611',
  sidebarBackground: '#1B1B1B',
  sidebarBorder: '#404040',
  userBubble: '#2E2E2E',
  userBubbleBorder: '#505050'
}

export const paperTheme: DesktopTheme = {
  name: 'paper',
  label: 'Paper Gray',
  description: 'Dimmed gray paper with a terracotta light accent and a blue dark accent, no near-white surfaces',
  colors: PAPER_LIGHT_COLORS,
  // Declaring darkColors marks this a both-modes skin so paletteFor never
  // routes paper through synthLightColors(). Light mode paints the dimmed warm
  // paper palette, dark mode paints the dim warm dark palette, chosen by the
  // native Light / Dark / System mode control.
  darkColors: PAPER_DARK_COLORS,
  typography: {
    fontSans:
      `"Avenir Next", "Segoe UI", ${THAI_SANS_FALLBACK}, system-ui, -apple-system, sans-serif, ` + EMOJI_FALLBACK,
    fontMono: SYSTEM_MONO
  },
  // The design defaults paint chat bubbles, text inputs and elevated surfaces
  // near-white regardless of the skin's seeds, so claim them here, per mode.
  // Scoped to this skin: customCSS is injected only while paper is active.
  customCSS: PAPER_GRAY_CSS
}

/** Paper Warm: the earlier warm-cream light palette; shares Paper Gray's dark palette and typography. */
export const paperWarmTheme: DesktopTheme = {
  ...paperTheme,
  name: 'paper-warm',
  label: 'Paper Warm',
  description: 'Warm cream paper with a terracotta light accent and a blue dark accent, low-glare for long sessions',
  colors: PAPER_WARM_LIGHT_COLORS,
  customCSS: PAPER_WARM_CSS
}

export const BUILTIN_THEMES: Record<string, DesktopTheme> = {
  portal: portalTheme,
  nous: nousTheme,
  github: githubTheme,
  catppuccin: catppuccinTheme,
  everforest: everforestTheme,
  solarized: solarizedTheme,
  'nous-alt': nousAltTheme,
  classic: classicTheme,
  midnight: midnightTheme,
  ember: emberTheme,
  mono: monoTheme,
  noir: noirTheme,
  slate: slateTheme,
  cyberpunk: cyberpunkTheme,
  paper: paperTheme,
  'paper-warm': paperWarmTheme
}

export const BUILTIN_THEME_LIST = Object.values(BUILTIN_THEMES)

/** Skin used when nothing is persisted or the persisted name is retired. */
export const DEFAULT_SKIN_NAME = 'nous'

/** The redesigned shell's out-of-the-box skin: its Figma palette. */
export const PORTAL_SKIN_NAME = 'portal'

/** The skin a window paints without an explicit pick. The default follows the
 *  shell, so flipping the redesign repaints an unchosen skin and leaves a chosen
 *  one alone; nothing is persisted by the flip itself. */
export function defaultSkinName(portalShell: boolean): string {
  return portalShell ? PORTAL_SKIN_NAME : DEFAULT_SKIN_NAME
}

/** Whether `name` belongs to this shell's skin set. The Portal skin is the redesign's own
 *  palette: classic neither lists nor paints it (its picker is main's), so a stored Portal pick
 *  reads as "no pick" there — classic paints its default and the pick returns with the redesign. */
export function skinInShell(name: string, portalShell: boolean): boolean {
  return portalShell || name !== PORTAL_SKIN_NAME
}

/** Names that no longer resolve to a skin of their own. A stored pick of one
 *  falls back to DEFAULT_SKIN_NAME, and a cached backend theme under one is
 *  dropped (the reverted #130015 build cached the CLI `default` skin as a
 *  second "Classic Hermes"). */
export const RETIRED_SKINS = new Set(['nous-light', 'default', 'gold'])
