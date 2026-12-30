import { createContext } from 'react'

import type { HermesConnection } from '@/global'

/** Dynamic `--titlebar-tools-width` delivered directly to `ChatHeader` instead of
 *  as an inherited CSS custom property on the root wrapper around the entire app
 *  subtree (where changing it on sidebar/right-panel toggles restyled every node). */
export const TitlebarToolsWidthContext = createContext<string | undefined>(undefined)

export const TITLEBAR_HEIGHT = 34
/** Browser touch chrome: the band (and the controls flush in it) are 44px
 *  touch targets, not Electron's compact band. */
export const TOUCH_TITLEBAR_HEIGHT = 44
/** The redesign has no band across the window: the workspace frame starts this far under the window
 *  top (tokens/space.css `--portal-workspace-inset-top`) and nothing sits above it. Electron still
 *  seats native window controls in its own 60px band (electron/window-chrome.ts); the global rail's
 *  `--portal-rail-top` keeps its buttons clear of the macOS lights. */
export const PORTAL_WORKSPACE_INSET_TOP = 6
/** Mirror of tokens/space.css `--portal-rail-top` (4.9375rem at a 16px root): the global rail drags
 *  from the window top down to its first destination, deeper than the inset strip or a zone header. */
export const PORTAL_RAIL_TOP_DRAG = 79
/** Overlay headers paint 3px past the classic band (`OverlayView`: 0.1875rem) and drag with it. */
const TITLEBAR_DRAG_OVERHANG = 3
/** The Engineer-mode chat bar at the top of the chat column: 48px, in flow, inside the frame. */
export const PORTAL_CHAT_BAR_HEIGHT = 48

/** The trailing footprint of the renderer-drawn caption cluster (app/shell/window-controls.tsx):
 *  three 2.875rem buttons, the frame's 0.375rem trailing inset, and the 1px the cluster sits
 *  inside the frame's perimeter stroke (portal-shell.css seats it on the stroke's inner edge so
 *  its 14px corner is concentric with the card's 15px one). Published in rem, not px, so the
 *  header/sheet reservation scales with the same root font size as the DOM cluster and the
 *  portal's own rem tokens — 145 CSS px at the 16px default (144 + the 1px stroke seat). */
export const WINDOW_CONTROLS_RESERVE_CSS = 'calc(3 * 2.875rem + 0.375rem + 1px)'
/** Compact/classic caption band height (the cluster's own 2.125rem) in the same rem basis. */
export const WINDOW_CONTROLS_TOP_CSS = '2.125rem'

export interface TitlebarBandInput {
  portal: boolean
  /** A coarse pointer on the browser host (`$touchPointer`): native Desktop never reports one. */
  touch: boolean
}

/** The window's titlebar band height: classic 34 (touch 44); the redesign has no band, only the
 *  workspace frame's inset, so its body-portalled readers pin to that inset. */
export function titlebarBandHeight({ portal, touch }: TitlebarBandInput): number {
  if (!portal) {
    return touch ? TOUCH_TITLEBAR_HEIGHT : TITLEBAR_HEIGHT
  }

  return PORTAL_WORKSPACE_INSET_TOP
}

/**
 * How far down the window's native drag chrome reaches. Electron hit-tests
 * `-webkit-app-region: drag` regions through the DOM stack, so a fixed/portalled surface that
 * overlaps one moves the window instead of taking the click — even with `no-drag` and a higher
 * z-index. Surfaces that can sit anywhere in the window (the floating pet) clamp below this line.
 */
export function windowTopDragInset({ portal, touch }: TitlebarBandInput): number {
  if (portal) {
    // The rail's top drag strip is deeper than the inset strip and the zone header under it.
    return PORTAL_RAIL_TOP_DRAG
  }

  return titlebarBandHeight({ portal, touch }) + TITLEBAR_DRAG_OVERHANG
}

/** How far down from the window top the redesign's window controls reach, in CSS px. Native controls
 *  report their own clearance (`nativeTop`: main's nativeChrome.top, the macOS lights plus their
 *  gap). The redesign seats the self-drawn Windows/Linux cluster inside the workspace card, spanning
 *  its chat bar (portal-shell.css: 6px inset + 1px stroke + 48px), deeper than the 34px band main
 *  reports. */
export function windowControlsBottom({
  customControls,
  nativeTop
}: {
  customControls: boolean
  nativeTop: number
}): number {
  return customControls ? PORTAL_WORKSPACE_INSET_TOP + 1 + PORTAL_CHAT_BAR_HEIGHT : nativeTop
}

/** Permanent native drag target beside a top-edge tab strip. */
export const TITLEBAR_DRAG_HANDLE_WIDTH = 48
export const MACOS_TRAFFIC_LIGHTS_HEIGHT = 14
/** Titlebar tool hit target (both axes). */
export const TITLEBAR_CONTROL_SIZE = 24
/** Codicon glyph box in titlebar clusters — optical match to traffic-light row. */
export const TITLEBAR_ICON_SIZE = 13.9
export const TITLEBAR_ICON_BADGE_SCALE = 0.65
export const TITLEBAR_CONTROL_OFFSET_X = 74
export const TITLEBAR_CONTROL_HEIGHT = TITLEBAR_CONTROL_SIZE
export const TITLEBAR_CONTROLS_TOP = (TITLEBAR_HEIGHT - TITLEBAR_CONTROL_HEIGHT) / 2

/** Inline font-size for titlebar Codicons — beats unlayered codicon.css `font: 16px`. */
export function titlebarIconSizeCss(scale = 1): string {
  return `${TITLEBAR_ICON_SIZE * scale}px`
}

export const TITLEBAR_FALLBACK_WINDOW_BUTTON_X = 12
// Preserve other platforms' first paint until native window state arrives.
const TITLEBAR_NON_MAC_FALLBACK_WINDOW_BUTTON_X = 24
// Edge inset used when no left-side native controls take up that space —
// Windows/Linux (native overlay is on the right) and macOS fullscreen
// (traffic lights are hidden). Matches the right-cluster's 0.75rem padding.
export const TITLEBAR_EDGE_INSET = 14

// macOS Tahoe = Darwin 25+. Keep in sync with electron/titlebar-overlay-width.ts.
export const MACOS_TAHOE_DARWIN_MAJOR = 25

// macOS traffic-light row only: nudge the left toolbar cluster down to sit on
// the same optical center as the native buttons on pre-Tahoe macOS. null
// windowButtonPosition means Windows/Linux, macOS fullscreen, or Tahoe.
export const TITLEBAR_MAC_TRAFFIC_LIGHTS_Y_NUDGE = 'calc(var(--spacing) * 0.9)'

export interface TitlebarChromeContext {
  darwinMajor?: number
  isFullscreen?: boolean
  windowButtonPosition?: HermesConnection['windowButtonPosition']
}

export function titlebarControlsYNudge({
  darwinMajor = 0,
  isFullscreen = false,
  windowButtonPosition
}: TitlebarChromeContext = {}): string {
  if (isFullscreen || windowButtonPosition === null || darwinMajor >= MACOS_TAHOE_DARWIN_MAJOR) {
    return '0px'
  }

  return TITLEBAR_MAC_TRAFFIC_LIGHTS_Y_NUDGE
}

/** Whether the band's trailing cluster runs to the window's end: no caption buttons hold that
 *  corner (macOS keeps its lights at the start; the browser has none; Windows/Linux/WSLg reserve
 *  the renderer-drawn cluster's 144px reservation). */
export const bandEndsAtWindow = (nativeOverlayWidth: number): boolean => nativeOverlayWidth <= 0

/** Right-cluster inset — WCO width when present; macOS fullscreen matches left edge inset. The
 *  renderer-drawn caption cluster is a rem-sized DOM surface, so `customWindowControls` reserves
 *  its footprint in rem (a measured native overlay keeps CSS px). */
export function titlebarToolsRightCss(
  nativeOverlayWidth: number,
  { darwinMajor = 0, isFullscreen = false }: Pick<TitlebarChromeContext, 'darwinMajor' | 'isFullscreen'> = {},
  customWindowControls = false
): string {
  if (customWindowControls && !isFullscreen) {
    return WINDOW_CONTROLS_RESERVE_CSS
  }

  if (nativeOverlayWidth > 0) {
    return `${nativeOverlayWidth}px`
  }

  if (isFullscreen && darwinMajor > 0) {
    return `${TITLEBAR_EDGE_INSET}px`
  }

  return '0.75rem'
}

// Titlebar palette only. All sizing/radius/cursor/centering come from the
// shared <Button size="icon-titlebar"> (used polymorphically via asChild) —
// Button is the single source of button styling.
export const titlebarButtonClass =
  'text-muted-foreground/85 hover:bg-(--ui-control-hover-background) hover:text-foreground'

/** Shared flex shell for left/right/pane titlebar tool rows. Classic leaves
 *  `--titlebar-control-gap` unset, so its 24px buttons abut; the redesign
 *  spaces its 30px chrome buttons. */
export const titlebarToolClusterClass =
  'fixed z-70 flex flex-row items-center gap-(--titlebar-control-gap) pointer-events-auto select-none [-webkit-app-region:no-drag]'

/** Width reserved for N titlebar tool buttons, each with its trailing gap (so
 *  a cluster laid beside another keeps the same spacing between them). */
export function titlebarToolsWidthCss(toolCount: number): string {
  return `calc(${toolCount} * (var(--titlebar-control-size) + var(--titlebar-control-gap, 0px)))`
}

export const titlebarHeaderBaseClass =
  'pointer-events-none relative z-3 flex h-(--titlebar-height) w-full min-w-0 shrink-0 items-center justify-start gap-3 overflow-hidden border-b border-(--ui-stroke-tertiary) bg-(--ui-chat-surface-background) px-[max(0.75rem,var(--titlebar-content-inset,0rem))] pr-[calc(var(--titlebar-tools-right,0.75rem)+var(--titlebar-tools-width,0px)+0.75rem)]'

// Title row inside the header — must stay in the flex truncate chain.
export const titlebarHeaderTitleClass = 'min-w-0 flex-1 overflow-hidden'

export const titlebarHeaderShadowClass =
  "after:pointer-events-none after:absolute after:left-0 after:right-0 after:top-full after:h-4 after:bg-linear-to-b after:from-(--ui-chat-surface-background) after:to-transparent after:content-['']"

/** Where Classic's left tool cluster starts. `nativeChrome.start` is main's zoom-corrected
 *  reservation for the macOS lights: at 100% zoom it is 78 CSS px (the fixed 12 + 74 offset wins),
 *  but a zoomed-out window reports a larger CSS-px reservation (104 at 75%) that the offset alone
 *  no longer covers, so the cluster clamps to whichever is further right. */
export function titlebarControlsPosition(
  windowButtonPosition: HermesConnection['windowButtonPosition'] | undefined,
  isFullscreen = false,
  nativeChromeStart?: number
) {
  const top = Math.max(0, TITLEBAR_CONTROLS_TOP)

  // No left-side native controls to dodge:
  //   - Windows/Linux/WSLg: the renderer-drawn min/max/close sit on the right.
  //   - macOS fullscreen: traffic lights are hidden.
  // In both cases, pin the cluster to the edge with a small inset.
  if (windowButtonPosition === null || isFullscreen) {
    return { left: TITLEBAR_EDGE_INSET, top }
  }

  const isMac = typeof navigator !== 'undefined' && /mac/i.test(navigator.platform)
  const fallbackX = isMac ? TITLEBAR_FALLBACK_WINDOW_BUTTON_X : TITLEBAR_NON_MAC_FALLBACK_WINDOW_BUTTON_X

  const baseLeft = (windowButtonPosition?.x ?? fallbackX) + TITLEBAR_CONTROL_OFFSET_X
  const safeStart = typeof nativeChromeStart === 'number' && Number.isFinite(nativeChromeStart) ? nativeChromeStart : 0

  return { left: Math.max(baseLeft, safeStart), top }
}

/** Rebind panel measurements after titlebar nodes or their positions change. */
export const TITLEBAR_CHROME_CHANGED_EVENT = 'hermes:titlebar-chrome-changed'

/** Width of the redesign's left rail column: `--portal-rail-width` (tokens/space.css) in px. */
export const PORTAL_RAIL_WIDTH = 80
/** Band controls clear macOS traffic lights, which Electron seats from x 23 whatever the rail's
 *  width: Figma's breadcrumb starts its Back/Forward group at x = 150 (navigation 16292:15284). */
export const PORTAL_BAND_LEAD_MAC = 150
/** The same, in a compact window: the lights do not move, and the band there starts at x = 90. */
export const PORTAL_BAND_LEAD_MAC_COMPACT = 90
/** With no native lights on the left (Windows/Linux and the browser report no position, macOS
 *  fullscreen hides them), controls align with the sidebar and page-nav text inset, 20px into the
 *  frame. */
export const PORTAL_BAND_LEAD_PLAIN = PORTAL_RAIL_WIDTH + 20

/** Whether native window controls occupy the top of the rail column: macOS traffic lights, unless
 *  fullscreen hides them. Windows/Linux (their caption buttons sit at the right) and the browser
 *  report no position. A connection not yet reported falls back by platform, as
 *  titlebarControlsPosition does. */
export function windowLightsInRail(
  windowButtonPosition: HermesConnection['windowButtonPosition'] | undefined,
  isFullscreen = false,
  isMac = typeof navigator !== 'undefined' && /mac/i.test(navigator.platform)
): boolean {
  if (isFullscreen || windowButtonPosition === null) {
    return false
  }

  return Boolean(windowButtonPosition) || isMac
}

/** Where the redesign band's left control cluster starts, in window px. Every left-cluster control
 *  (page Back, sidebar toggle, …) starts here via `--portal-band-start`; nothing positions itself
 *  per page. A compact window has no rail column, so the cluster moves in by the rail's width. */
export function portalBandLeadingInset(
  windowButtonPosition: HermesConnection['windowButtonPosition'] | undefined,
  isFullscreen = false,
  isMac = typeof navigator !== 'undefined' && /mac/i.test(navigator.platform),
  compact = false
): number {
  if (windowLightsInRail(windowButtonPosition, isFullscreen, isMac)) {
    return compact ? PORTAL_BAND_LEAD_MAC_COMPACT : PORTAL_BAND_LEAD_MAC
  }

  return PORTAL_BAND_LEAD_PLAIN - (compact ? PORTAL_RAIL_WIDTH : 0)
}
