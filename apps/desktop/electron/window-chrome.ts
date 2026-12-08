// The titlebar band each app window's native chrome is laid out for. The
// renderer draws the band (src/app/shell/titlebar.ts, same numbers); main
// places the macOS traffic lights and sizes the macOS overlay band, while
// Windows/Linux/WSLg draw their own 34px caption cluster in the renderer
// (src/app/shell/window-controls.tsx). The shell choice comes from the machine's
// shared UI preferences (ui-preferences.ts) — read at window creation so the
// first paint is right, and re-applied when the choice changes.

import { PORTAL_SHELL_RELEASE_ENABLED } from '../../shared/src/portal-shell-flag'

/** Shared-preferences key of the redesign opt-out (src/store/shell-variant.ts). */
export const SHELL_CHOICE_KEY = 'hermes.desktop.agentShell.v1'
/** Electron's compact band. The redesign dropped its 60px header, so its windows keep this one too. */
export const CLASSIC_TITLEBAR_HEIGHT = 34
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

/** Traffic lights vertically centred in the band, and horizontally centred
 *  inside the 80px global rail (58px macOS cluster at x = 11 leaves 11px on
 *  both sides, aligned with the 48px rail buttons centred at x = 40). */
export function windowButtonPosition({ kind, portal }: { kind: WindowChromeKind; portal: boolean }) {
  return {
    x: portal && kind === 'chat' ? 11 : 12,
    y: Math.round(CLASSIC_TITLEBAR_HEIGHT / 2 - MACOS_TRAFFIC_LIGHTS_HEIGHT / 2)
  }
}
