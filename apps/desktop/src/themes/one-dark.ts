import type { DesktopTerminalPalette, DesktopTheme, DesktopThemeColors } from './types'

// Runtime-only provenance: a user-installed theme named one-dark is not our preset.
// Object spreads preserve the symbol; JSON deliberately does not persist it.
const ONE_DARK = Symbol('one-dark-pro')
type OneDarkTheme = DesktopTheme & { [ONE_DARK]?: boolean }

export const isOneDark = (theme: DesktopTheme): boolean => (theme as OneDarkTheme)[ONE_DARK] === true

export const themeAccent = (theme: DesktopTheme): string =>
  isOneDark(theme) ? (theme.colors.midground ?? theme.colors.accent) : theme.colors.primary

const COLORS: DesktopThemeColors = {
  background: '#282c34',
  foreground: '#abb2bf',
  card: '#21252b',
  cardForeground: '#abb2bf',
  popover: '#21252b',
  popoverForeground: '#abb2bf',
  muted: '#2c313a',
  mutedForeground: '#7f848e',
  primary: '#404754',
  primaryForeground: '#abb2bf',
  secondary: '#2c313a',
  secondaryForeground: '#abb2bf',
  accent: '#e06c75',
  accentForeground: '#282c34',
  midground: '#e06c75',
  midgroundForeground: '#282c34',
  border: '#181a1f',
  input: '#1d1f23',
  ring: '#3e4452',
  composerRing: '#3e4452',
  destructive: '#e06c75',
  destructiveForeground: '#282c34',
  sidebarBackground: '#282c34',
  sidebarBorder: '#181a1f',
  userBubble: '#2c313a',
  userBubbleBorder: '#3e4452'
}

const TERMINAL: DesktopTerminalPalette = {
  foreground: '#d7dae0',
  cursor: '#61afef',
  selectionBackground: 'rgba(97, 175, 239, 0.4)',
  black: '#282c34',
  red: '#e06c75',
  green: '#98c379',
  yellow: '#e5c07b',
  blue: '#61afef',
  magenta: '#c678dd',
  cyan: '#56b6c2',
  white: '#abb2bf',
  brightBlack: '#8a919e',
  brightRed: '#ef8b93',
  brightGreen: '#b1d696',
  brightYellow: '#f0d199',
  brightBlue: '#82c2f5',
  brightMagenta: '#d699e8',
  brightCyan: '#74cad5',
  brightWhite: '#e6e6e6'
}

/** The theme's renderer-only CSS, delivered as its customCSS (the Portal skin's
 *  own pattern: themes/context injects and clears one <style> per theme, so no
 *  stylesheet file ships and the desktop token guard keeps zero findings).
 *  Scoped to the exact-palette marker (data-hermes-palette) — every other
 *  theme and the classic shell read nothing here. */
export const ONE_DARK_CSS = /* css */ `/* One Dark Pro renderer-only surfaces. */

/* The redesign's surface roles paint portal-brand navy (black/blue veils over
   the canvas) whatever the skin, and bridge.css re-points the shared --ui-*
   surface names at them under data-shell='portal'. Under One Dark Pro they
   must read the Atom UI palette instead. Values are the One Dark Pro UI
   reference: rails, sidebar, panels and overlays #21252b; the content stage
   and page bodies #282c34; hover #2c313a; pressed #3e4452. Layout, geometry
   and every other skin stay untouched — the marker is set and cleared by
   themes/context's exact-palette machinery (data-hermes-palette). */
:root[data-shell='portal'][data-hermes-palette='one-dark'] {
  --portal-skin-window: #21252b;
  --portal-surface-canvas: #21252b;
  --portal-sidebar-background: #21252b;
  --portal-page-sidebar-background: #21252b;
  --portal-sidebar-panel-background: #21252b;
  --portal-surface-stage-veil: #282c34;
  --portal-surface-stage-veil-conversation: #282c34;
  --portal-surface-stage: #282c34;
  --portal-page-background: #282c34;
  --portal-surface-elevated: #21252b;
  --portal-surface-card: #21252b;
  --portal-settings-card: #21252b;
  --portal-welcome-card: #21252b;
  --portal-surface-collection: #21252b;
  --portal-composer-fill: #1d1f23;
  --portal-surface-chrome: #21252b;
  --portal-surface-chrome-hover: #2c313a;
  --portal-surface-chrome-pressed: #3e4452;
  /* The artwork states re-point the canvas after the token rules (their
     selectors outrank this block), so the grounds themselves carry One Dark's
     window: portal-artwork.css computes them as navy (white/black/blue mixes,
     ~#0d0d1b) whatever the skin. */
  --portal-artwork-ground-vanilla: #21252b;
  --portal-artwork-ground-wing: #21252b;
  --portal-artwork-ground-photo: #21252b;
  --portal-artwork-ground-karborn: #21252b;
  --portal-artwork-ground-light: #21252b;
}

/* The composer's spectrum edge is the portal brand's rainbow (accent → red
   #aa1515 → yellow #ddd61c). One Dark Pro's focus signal is a single accent
   line — the same live salmon tab underline the theme previews. The focus
   opacity states stay upstream's. */
:root[data-shell='portal'][data-hermes-palette='one-dark'] .portal-composer-edge {
  background: var(--pane-tab-active-accent);
}

/* The classic row band (--ui-row-active-background = the slate #2c313a) reads
   blue against the warm One Dark surfaces, so the selected conversation card
   destoys. Under the portal shell the redesign's own selected-row language is
   the neutral ink ladder (--portal-surface-selected, raw.css ink-10; hover one
   rung below), so the interaction fills follow it. Re-pointed at body level:
   themes/context writes these tokens inline on :root, which no root rule can
   outrank (the same seam bridge.css uses for --ui-success). Scoped to the
   one-dark marker — every other theme keeps its own bands. */
:root[data-shell='portal'][data-hermes-palette='one-dark'] body {
  --ui-row-hover-background: var(--portal-raw-ink-4);
  --ui-row-active-background: var(--portal-surface-selected);
  --ui-row-open-background: color-mix(in srgb, var(--portal-surface-selected) 28%, transparent);
  --ui-control-hover-background: var(--portal-raw-ink-8);
  --ui-control-active-background: var(--portal-raw-ink-10);
}

/* The sidebar/content seam must read as one continuous thread next to the
   zone rails' --ui-stroke-* lines, so the base translucency is replaced by
   the Atom border color. html:root outranks the :root.dark redefinition
   later in styles.css without relying on import order. */
html:root[data-hermes-palette='one-dark'] {
  --sidebar-edge-border: #181a1f;
}

/* Explicit theme colors, not a global change to the glass/input defaults.
   The marker is runtime provenance, not a user theme's name or slug prefix. */
:root[data-hermes-palette='one-dark']
  :is(
    .desktop-input-chrome,
    [data-slot='search-field'],
    [data-slot='command-input-wrapper'],
    [data-slot='composer-surface'],
    .ui-prompt-input__container
  ) {
  background: #1d1f23;
}

/* Empty searches normally fade their entire wrapper, including the fill. */
:root[data-hermes-palette='one-dark'] [data-slot='search-field'] {
  opacity: 1;
}

:root[data-hermes-palette='one-dark']
  :is(
    [data-slot='popover-content'],
    [data-slot='dropdown-menu-content'],
    [data-slot='dropdown-menu-sub-content'],
    [data-slot='context-menu-content'],
    [data-slot='context-menu-sub-content'],
    [data-slot='select-content']
  ) {
  background: #21252b;
}

/* The composer defines this locally for scroll/hover states. A root-only
   override would lose there and leave its backing/docked surfaces translucent. */
:root[data-hermes-palette='one-dark'],
:root[data-hermes-palette='one-dark'] [data-slot='composer-root'],
:root[data-hermes-palette='one-dark'] [data-slot='composer-root'][data-thread-scrolled-up],
:root[data-hermes-palette='one-dark']
  [data-slot='composer-dock']:is(:hover, :focus-within)
  [data-slot='composer-root'][data-thread-scrolled-up] {
  --composer-fill: #1d1f23;
}

:root[data-hermes-palette='one-dark'] .desktop-input-chrome:not([aria-invalid='true']) {
  border-color: #181a1f;
}

:root[data-hermes-palette='one-dark'] .desktop-input-chrome[aria-invalid='true'] {
  border-color: #e06c75;
}

/* Input's own selection utilities otherwise beat the document selection. */
:root[data-hermes-palette='one-dark'] ::selection {
  background: rgba(97, 175, 239, 0.4);
  color: #e6e6e6;
}

/* Code-block copy control: icon reads as normal text, hover hands the
   highlight to the Atom blue, and the button stays a quiet surface. */
:root[data-hermes-palette='one-dark'] [data-slot='code-card'] > button {
  color: #abb2bf;
  background: transparent;
}

:root[data-hermes-palette='one-dark'] [data-slot='code-card'] > button:hover,
:root[data-hermes-palette='one-dark'] [data-slot='code-card'] > button:focus-visible {
  color: #e06c75;
  background: #3e4451;
}

/* One Dark Pro formatted answer typography: red headings, orange strong,
   blue links, neutral #abb2bf list markers, purple checkboxes. */
:root[data-hermes-palette='one-dark'] .prose {
  --tw-prose-bullets: #abb2bf;
  --tw-prose-counters: #abb2bf;
}
:root[data-hermes-palette='one-dark'] .aui-md.prose :is(h1,h2,h3,h4,h5,h6) {
  color: #e06c75;
}
:root[data-hermes-palette='one-dark'] .aui-md.prose :is(strong,b) {
  color: #d19a66;
}
:root[data-hermes-palette='one-dark'] .aui-md.prose a {
  color: #61afef;
}
:root[data-hermes-palette='one-dark'] .aui-md.prose :is(ul,ol) > li::marker {
  color: #abb2bf;
}
:root[data-hermes-palette='one-dark'] .aui-md.prose input[type='checkbox'] {
  accent-color: #c678dd;
}

/* Titlebar toggles (sidebar show/hide among them) read too faint over the
   One Dark chrome: the ghost tool button inherits muted-foreground
   (#7f848e, ~3.1:1 on #282c34 at the class's 85% alpha). Lift the token
   inside the tool clusters to the One Dark UI gray (#9da5b4, ~4.5:1
   blended) — colors only; the hover step-up to --color-foreground and
   every geometry/hit area stay upstream. */
:root[data-hermes-palette='one-dark'] [data-titlebar-cluster] {
  --dt-muted-foreground: #9da5b4;
}

/* HyperX Sun on the live "Thinking" label: white → yellow → red, one letter
   per loop. The component sets --d/--delay per letter; this theme only owns
   the wave itself. */
@keyframes od-sun {
  0%,100% { color:#e63b2e; text-shadow:0 0 2px #e63b2e66 }
  30%     { color:#ff8c1a; text-shadow:0 0 4px #ff8c1a88 }
  55%     { color:#ffd23f; text-shadow:0 0 6px #ffd23faa }
  75%     { color:#fff7e0; text-shadow:0 0 8px #fff7e0cc }
}

:root[data-hermes-palette='one-dark'] .od-sun > span {
  animation: od-sun var(--d) ease-in-out var(--delay) infinite;
}

@media (prefers-reduced-motion: reduce) {
  :root[data-hermes-palette='one-dark'] .od-sun > span {
    animation: none;
    color: #ffd23f;
    text-shadow: none;
  }
}

/* Chats area — state-coded cards, no colored fills (Maintainer preference,
   02/12/2026): the agent orb keeps its per-agent identity but remapped to the
   One Dark palette (the portal Figma masks — #0000f2 electric blue et al. —
   are not Atom colors). Cards read by border, not fill: transparent by
   default, green when the agent's machine is online, salmon on the selected
   agent. Tokens only — --portal-orb-mask-* (re-pointed to the theme's own
   palette), --pane-tab-active-accent, --portal-status-online, #181a1f.
   Selected comes after online so it wins when an agent is both. */
:root[data-shell='portal'][data-hermes-palette='one-dark'] {
  --portal-orb-mask-blue: #61afef;
  --portal-orb-mask-violet: #c678dd;
  --portal-orb-mask-pink: #e06c75;
  --portal-orb-mask-red: #e06c75;
  --portal-orb-mask-orange: #d19a66;
  --portal-orb-mask-yellow: #e5c07b;
  --portal-orb-mask-green: #98c379;
  --portal-orb-mask-cyan: #56b6c2;
}

/* Final state system (Maintainer + @design, 07/12/2026): selection lives on
   the base slot, presence on the dot. The card shell ([data-slot='agent-heading'])
   loses its inset ring, CRT texture and fill under One Dark — transparent
   ground, no border at rest (the upstream outer contour separates; a hairline
   would double-line). The ONLY state channel is a 2px slot pinned to the
   bottom edge via ::after (absolute, straight corners — the shell's
   overflow:hidden clips it to the card's rounding, exactly the session-row
   pattern): transparent at rest (slot reserved → zero layout shift between
   states), var(--portal-stroke-strong) on hover, var(--pane-tab-active-accent)
   on the selected agent. Same language as the conversation tabs, which
   already paint bottom-only salmon via the same token. Presence stays
   upstream: .portal-machine-state — var(--portal-status-online) green when
   connected, neutral var(--ui-text-tertiary) otherwise. Focus ring untouched:
   upstream keeps the keyboard outline on the heading's :focus-visible. */
:root[data-shell='portal'][data-hermes-palette='one-dark'] .portal-sidebar [data-slot='agent-heading'] {
  --portal-agent-card-fill: transparent;
  --portal-agent-card-hover: transparent;
  --portal-sidebar-agent-texture-opacity: 0;
  box-shadow: var(--portal-sidebar-agent-shadow);
}

:root[data-shell='portal'][data-hermes-palette='one-dark'] .portal-sidebar [data-slot='agent-heading']::after {
  content: '';
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  height: 2px;
  background: transparent;
  pointer-events: none;
}

:root[data-shell='portal'][data-hermes-palette='one-dark'] .portal-sidebar [data-slot='agent-heading']:hover::after {
  background: var(--portal-stroke-strong);
}

/* The upstream active-agent highlight is a WAAPI-stroked SVG rect
   (.portal-agent-outline, rx=9, var(--portal-text-brand)) that sits inside
   the shell with its own rounding — the internal rectangular border the
   Maintainer rejected. Under One Dark the card's selection is the bottom
   underline only, so the SVG ring goes off. */
:root[data-shell='portal'][data-hermes-palette='one-dark'] .portal-agent-outline {
  display: none;
}

:root[data-shell='portal'][data-hermes-palette='one-dark'] .portal-sidebar [data-slot='agent-heading'][data-active-agent]::after {
  background: var(--pane-tab-active-accent);
}
`

/** Used only for a backend skin, never for an arbitrary installed theme. */
export function oneDarkTheme(theme: DesktopTheme): DesktopTheme {
  const colors = { ...COLORS }
  const terminal = { ...TERMINAL }

  // Catalog mini-preview: the theme tells the appearance page how it actually
  // looks in the app — syntax lines plus the live salmon tab underline.
  return {
    ...theme,
    [ONE_DARK]: true,
    colors,
    darkColors: colors,
    terminal,
    darkTerminal: terminal,
    previewSyntax: ['#61afef', '#98c379', '#5c6370'],
    previewSidebar: '#21252b',
    previewAccentUnderline: '#e06c75',
    // The theme carries its surfaces; a skin's own CSS (a user skin file, or a
    // saved install's) stays theirs and wins the field.
    customCSS: theme.customCSS?.trim() || ONE_DARK_CSS
  } as OneDarkTheme
}

/** Closed renderer policy, not an extensible or persisted CSS-variable bag. */
export function oneDarkProperties(c: DesktopThemeColors): Record<string, string> {
  return {
    '--ui-bg-chrome': c.background,
    '--ui-bg-sidebar': c.sidebarBackground ?? c.background,
    '--ui-bg-editor': c.card,
    '--ui-terminal-surface-background': c.card,
    '--ui-bg-elevated': c.popover,
    '--ui-bg-card': c.card,
    '--ui-bg-input': c.input,
    '--ui-bg-primary': c.primary,
    '--ui-bg-secondary': c.secondary,
    '--ui-bg-tertiary': c.muted,
    '--ui-bg-quaternary': c.muted,
    '--ui-bg-quinary': c.muted,
    '--ui-text-primary': c.foreground,
    '--ui-text-secondary': c.mutedForeground,
    '--ui-text-tertiary': c.mutedForeground,
    '--ui-text-quaternary': c.mutedForeground,
    '--ui-stroke-primary': c.border,
    '--ui-stroke-secondary': c.border,
    '--ui-stroke-tertiary': c.border,
    '--ui-stroke-quaternary': c.border,
    '--ui-row-hover-background': c.muted,
    '--ui-row-active-background': c.muted,
    '--ui-row-open-background': c.muted,
    '--ui-control-hover-background': c.muted,
    '--ui-control-active-background': c.muted,
    '--ui-chat-bubble-background': c.userBubble ?? c.muted,
    '--ui-chat-bubble-opaque-background': c.userBubble ?? c.muted,
    '--ui-selection-background': c.muted,
    '--ui-success': '#98c379',
    '--ui-warning': '#d19a66',
    '--dt-card-foreground': c.cardForeground,
    '--dt-popover': c.popover,
    '--dt-popover-foreground': c.popoverForeground,
    '--dt-muted-foreground': c.mutedForeground,
    // Desktop uses --dt-input for strokes as well as checkbox borders.
    '--dt-input': c.border,
    // The active pane tab's 2px underline follows the accent, not the
    // neutral primary, so it lines up with the sidebar seam's highlight.
    '--pane-tab-active-accent': c.accent,
    '--dt-primary-solid': c.primary,
    '--dt-primary-solid-foreground': c.primaryForeground
  }
}
