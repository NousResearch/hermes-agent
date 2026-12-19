import type { DesktopTheme } from './types'

/**
 * Troi — the soft blue → peach → lavender shell (the "breathing" gradient,
 * made a first-class skin; t_14bfe457).
 *
 * One calm, lit surface: sky-blue at the top exhaling into peach at the
 * bottom-left and lavender-purple at the bottom-right, with a near-white
 * glow opening at the upper-right. Subtle, not screaming — the ramp stops
 * sit close in lightness so the window reads as one softly lit sky, never
 * as color bands; the same "single lit surface, zero divider lines"
 * grammar as `gradient` and `aurora`, in the breadth register instead of
 * the depth one. Light mode is the airy morning original; dark mode runs
 * the same hue path at dusk depth (deep slate-blue → plum-lavender
 * corners, warm-white ink) so night owls keep the calm.
 *
 * Implementation is CSS-only, like `aurora`: the palette seeds paint the
 * shared --dt/--theme tokens, and the customCSS re-points the redesign's
 * own token levers (`--artwork-over`, `--portal-surface-stage-veil`,
 * `--portal-stroke-divider`, the sidebar tokens in
 * redesign/tokens/sidebar.css) so behavior — active rows, unread badges,
 * search, drag reorder, the scroll fade — is untouched. Scoped to
 * `[data-hermes-theme='iris']`, so no other skin changes by a pixel.
 *
 * A11y: in light mode the ink is a deep slate-plum (#2e3346), which clears
 * WCAG AA on the sky-blue ramp top (≈5.5:1), on the peach floor (≈8.3:1)
 * and on the lavender corner (≈5.8:1) — and every surface veiled with the
 * near-white seed (sidebar/stage veils mix the seed at 26–45%) only gains
 * contrast from there. In dark mode the warm-white ink (#eef0f7) clears
 * AA ≥7:1 across the dusk ramp (≈10.4:1 on the deep slate-blue window
 * seed, ≈10.2:1 under the plum corner). The focus ring keeps full contrast
 * (slate-blue light / lavender dark), and no new motion is introduced —
 * the shell's existing reduced-motion handling keeps applying.
 */
export const irisTheme: DesktopTheme = {
  name: 'iris',
  label: 'Troi',
  description: 'Soft dawn — sky-blue into peach and lavender, one breathing surface',
  colors: {
    // Light mode IS the morning: airy ramp, deep slate-plum ink, calm blue accent.
    background: '#f7f5f2',
    foreground: '#2e3346',
    card: '#fdfbf9',
    cardForeground: '#2e3346',
    muted: '#efece8',
    mutedForeground: '#5a5470',
    popover: '#fcfaf7',
    popoverForeground: '#2e3346',
    primary: '#4a7ba6',
    primaryForeground: '#fdfbfc',
    secondary: '#e9e4ea',
    secondaryForeground: '#2e3346',
    accent: '#d8c4e8',
    accentForeground: '#2e3346',
    border: '#ddd7e2',
    input: '#e9e4ea',
    ring: '#4a7ba6',
    destructive: '#b3372f',
    destructiveForeground: '#fdfbfc',
    sidebarBackground: '#f4f1ee',
    sidebarBorder: '#ddd7e2',
    userBubble: '#ece7f0',
    userBubbleBorder: '#ddd7e2'
  },
  darkColors: {
    // The dusk pair: the same hue path at night depth — deep slate-blue
    // surfaces, warm-white ink, lavender accent.
    background: '#1a2b44',
    foreground: '#eef0f7',
    card: '#1f2c46',
    cardForeground: '#eef0f7',
    muted: '#202b45',
    mutedForeground: '#b3aed2',
    popover: '#243052',
    popoverForeground: '#eef0f7',
    primary: '#b0a8ea',
    primaryForeground: '#1b1730',
    secondary: '#2b3050',
    secondaryForeground: '#eef0f7',
    accent: '#483f74',
    accentForeground: '#eef0f7',
    border: '#333a5e',
    input: '#333a5e',
    ring: '#b0a8ea',
    destructive: '#e25563',
    destructiveForeground: '#1b1730',
    sidebarBackground: '#1a2b44',
    sidebarBorder: '#333a5e',
    userBubble: '#2b3050',
    userBubbleBorder: '#2b3050'
  },
  customCSS: `
    /* ── The canvas: one breathing sky behind every pane ──────────────────────
       --artwork-over is the artwork stack's top, full-bleed layer, so the sky
       needs no geometry of its own: it flows edge to edge under the sidebar
       veil, the stage veil and the rails. The sky is painted as a stack — a
       vertical blue ramp, a peach exhale anchored bottom-left, a lavender one
       bottom-right, and a near-white glow opening at the upper-right — held
       deliberately close in lightness so it reads as one lit surface, not
       bands. The window seed holds the deep slate-blue end in dark mode and
       the airy paper end's stalk in light, so the boot paint, popovers
       cropped mid-sky and the titlebar all agree with it. */
    :root[data-hermes-theme='iris'] {
      --portal-skin-window: #1a2b44;
      --artwork-over:
        radial-gradient(
          120% 90% at 88% 6%,
          color-mix(in srgb, #dfe6f2 30%, transparent) 0%,
          transparent 46%
        ),
        radial-gradient(
          110% 100% at 2% 102%,
          #4a3a5e 0%,
          transparent 52%
        ),
        radial-gradient(
          110% 100% at 98% 102%,
          #2b2f5c 0%,
          transparent 55%
        ),
        linear-gradient(
          178deg,
          #193a55 0%,
          #23395a 34%,
          #334064 66%,
          #3d3160 100%
        );
      --artwork-over-blend: normal;

      /* Veils become faint cool breaths over the sky instead of near-opaque
         flats, so the light carries through the stage and the chats column. */
      --portal-surface-stage-veil: color-mix(in srgb, #1a2b44 22%, transparent);
      --portal-surface-stage-veil-conversation: color-mix(in srgb, #1a2b44 14%, transparent);
      --portal-sidebar-panel-background: color-mix(in srgb, #1a2b44 16%, transparent);
      --portal-sidebar-background: color-mix(in srgb, #1a2b44 26%, transparent);

      /* Zero dividing lines: the hairlines between panes stand down entirely.
         Floating menus and the strong control stroke keep theirs — a popover
         with no edge is unreadable over the same sky. */
      --portal-stroke-divider: transparent;
      --portal-stroke-hairline: transparent;
      --portal-stroke-edge: transparent;

      /* The band and rails stay translucent dusk-blue so the gradient reads
         through; nav ink is already the theme's warm white. */
      --portal-surface-chrome: color-mix(in srgb, #1a2b44 38%, transparent);
      --portal-surface-chrome-hover: color-mix(in srgb, #1a2b44 52%, transparent);
      --portal-surface-chrome-pressed: color-mix(in srgb, #1a2b44 64%, transparent);
      --portal-rail-fill-hover: color-mix(in srgb, #eef0f7 10%, transparent);
      --portal-rail-fill-selected: color-mix(in srgb, #eef0f7 16%, transparent);

      /* Presence stays a status color, not a brand color. */
      --portal-status-online: #7fbf6a;
      --portal-orb-ring: color-mix(in srgb, #eef0f7 25%, transparent);
    }

    /* Light mode IS the morning: sky-blue top → peach bottom-left → lavender
       bottom-right, near-white glow upper-right, veils lightening toward
       paper. Stops are kept close in lightness so nothing shouts. */
    :root:not(.dark)[data-hermes-theme='iris'] {
      --portal-skin-window: #f7f5f2;
      --artwork-over:
        radial-gradient(
          120% 90% at 88% 6%,
          color-mix(in srgb, #ffffff 85%, transparent) 0%,
          transparent 50%
        ),
        radial-gradient(
          110% 100% at 2% 102%,
          #f6c9ab 0%,
          transparent 58%
        ),
        radial-gradient(
          110% 100% at 98% 102%,
          #b9a7e2 0%,
          transparent 60%
        ),
        linear-gradient(
          178deg,
          #7fb3d4 0%,
          #a4b9d8 36%,
          #d5c4dc 70%,
          #ecd2c8 100%
        );
      --portal-surface-stage-veil: color-mix(in srgb, #fdfbf9 30%, transparent);
      --portal-surface-stage-veil-conversation: color-mix(in srgb, #fdfbf9 18%, transparent);
      --portal-sidebar-panel-background: color-mix(in srgb, #fdfbf9 26%, transparent);
      --portal-sidebar-background: color-mix(in srgb, #fdfbf9 45%, transparent);
      --portal-surface-chrome: color-mix(in srgb, #fdfbf9 55%, transparent);
      --portal-surface-chrome-hover: color-mix(in srgb, #f7f5f2 72%, transparent);
      --portal-surface-chrome-pressed: color-mix(in srgb, #f7f5f2 88%, transparent);
    }

    /* ── The chats column: clean rows on the sky ──────────────────────────────
       Same grammar as the aurora/gradient skins: rows keep their fills (that
       IS the active/unread/hover behavior) but lose the card boxes; the open
       row is a soft lit wash. Tokens are the sidebar's own. */
    :root[data-shell='portal'][data-hermes-theme='iris'] {
      --portal-sidebar-row-selected: color-mix(in srgb, #eef0f7 9%, transparent);
      --portal-sidebar-row-hover-rule: color-mix(in srgb, #eef0f7 16%, transparent);
      --portal-sidebar-card: transparent;
      --portal-sidebar-machine-fill: color-mix(in srgb, #eef0f7 4%, transparent);
      --portal-sidebar-agent-fill: color-mix(in srgb, #eef0f7 5%, transparent);
      --portal-sidebar-agent-fill-open: color-mix(in srgb, #b0a8ea 14%, transparent);
      --portal-sidebar-agent-shadow: 0 2px 12px color-mix(in srgb, #000000 32%, transparent);

      /* Breathing room: captions/sections get one step more air; row pitch is
         left alone so density and drag hit areas stay exact. */
      --portal-sidebar-section-gap: 0.75rem;
      --portal-sidebar-label-bottom: 0.625rem;
      --portal-sidebar-chat-fill-gap: 0.1875rem;
    }

    :root:not(.dark)[data-shell='portal'][data-hermes-theme='iris'] {
      --portal-sidebar-row-selected: color-mix(in srgb, #2e3346 7%, transparent);
      --portal-sidebar-row-hover-rule: color-mix(in srgb, #2e3346 22%, transparent);
      --portal-sidebar-machine-fill: color-mix(in srgb, #2e3346 4%, transparent);
      --portal-sidebar-agent-fill: color-mix(in srgb, #2e3346 4%, transparent);
      --portal-sidebar-agent-fill-open: color-mix(in srgb, #7a6cc0 18%, transparent);
      --portal-sidebar-agent-shadow: 0 2px 12px color-mix(in srgb, #334064 22%, transparent);
    }

    /* The sidebar's search field is the underline variant; on the iris sky it
       rests as a pill — a soft translucent fill, generous side air, no
       baseline. Chrome only: focus still rings with the theme's ring token. */
    :root[data-shell='portal'][data-hermes-theme='iris'] .portal-sidebar [data-slot='search-field'][data-variant='underline'] {
      border-bottom: 0;
      border-radius: 999px;
      background: color-mix(in srgb, #eef0f7 7%, transparent);
      padding-inline: 0.875rem;
      padding-block: 0.125rem;
    }

    :root:not(.dark)[data-shell='portal'][data-hermes-theme='iris'] .portal-sidebar [data-slot='search-field'][data-variant='underline'] {
      background: color-mix(in srgb, #ffffff 62%, transparent);
    }
  `
}
