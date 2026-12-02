// The titlebar band each app window's native chrome is laid out for. The
// renderer draws the band (src/app/shell/titlebar.ts, same numbers); main
// places the macOS traffic lights and sizes the Windows/Linux caption overlay
// to match it, from the shell choice in the machine's shared UI preferences
// (ui-preferences.ts) — read at window creation so the first paint is right,
// and re-applied when the choice changes.

import { PORTAL_SHELL_RELEASE_ENABLED } from '../../shared/src/portal-shell-flag'

/** Shared-preferences key of the redesign opt-out (src/store/shell-variant.ts). */
export const SHELL_CHOICE_KEY = 'hermes.desktop.agentShell.v1'
/** Classic: Electron's compact band. */
export const CLASSIC_TITLEBAR_HEIGHT = 34
/** Redesign macOS traffic-light rail band (Figma's 60px header, 906:19463). */
export const PORTAL_TITLEBAR_HEIGHT = 60
/** Redesign Windows/Linux WCO band above the rounded workspace frame. */
export const PORTAL_OVERLAY_HEIGHT = CLASSIC_TITLEBAR_HEIGHT
/** Native traffic-light cluster height on macOS. */
export const MACOS_TRAFFIC_LIGHTS_HEIGHT = 14

/** Windows that render the app shell follow the shell choice; the popped-out
 *  Browser keeps the classic layout in every mode (as the renderer does). */
export type WindowChromeKind = 'browser' | 'chat'

/** The redesign is on unless the release kill switch is off or the user rolled it back
 *  (`'false'`), matching the renderer's `$portalPreferred`. */
export function portalShellPreferred(
  values: Readonly<Record<string, string>> | null | undefined,
  enabled: boolean = PORTAL_SHELL_RELEASE_ENABLED
): boolean {
  return enabled && values?.[SHELL_CHOICE_KEY] !== 'false'
}

export function windowTitlebarHeight({ kind, portal }: { kind: WindowChromeKind; portal: boolean }): number {
  return portal && kind === 'chat' ? PORTAL_TITLEBAR_HEIGHT : CLASSIC_TITLEBAR_HEIGHT
}

/** Native titlebar overlay height per platform. macOS traffic lights live in the
 *  60px rail band; Windows/Linux caption buttons occupy a dedicated 34px band
 *  above the rounded Portal frame so hover boxes never overhang the card edge or
 *  overlap full-page plugin headers. */
export function windowTitlebarOverlayHeight({
  isMac,
  kind,
  portal
}: {
  isMac: boolean
  kind: WindowChromeKind
  portal: boolean
}): number {
  if (portal && kind === 'chat') {
    return isMac ? PORTAL_TITLEBAR_HEIGHT : PORTAL_OVERLAY_HEIGHT
  }

  return CLASSIC_TITLEBAR_HEIGHT
}

/** Traffic lights vertically centred in the band, and horizontally centred
 *  inside the 80px global rail (58px macOS cluster at x = 11 leaves 11px on
 *  both sides, aligned with the 48px rail buttons centred at x = 40). */
export function windowButtonPosition(titlebarHeight: number): { x: number; y: number } {
  return {
    x: titlebarHeight === PORTAL_TITLEBAR_HEIGHT ? 11 : 12,
    y: Math.round(titlebarHeight / 2 - MACOS_TRAFFIC_LIGHTS_HEIGHT / 2)
  }
}
