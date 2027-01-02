/**
 * `hermes://hud/summon[?profile=KEY]` — the launcher-side HUD summon contract
 * (#127228). A compositor keybind or launcher spawns the URL to reach the
 * warm HUD without first foregrounding Desktop.
 *
 * The route is matched on the PARSED link ({kind, name, params}) that main's
 * handleDeepLink already computes for every deep link. That keeps the scheme
 * rules (production `hermes://`, plus the `hermes-dev://` twin in dev) in one
 * place and makes `hud/summon-extra` a different route, not a prefix match.
 */

export type ParsedDeepLink = { kind: string; name: string; params: Record<string, string> }

/** Exact `hud` / `summon` route match on the parsed link. */
export function isHudSummonDeepLink(link: ParsedDeepLink | null | undefined): link is ParsedDeepLink {
  return !!link && link.kind === 'hud' && link.name === 'summon'
}

/** The optional `profile` query parameter, or null for the primary profile. */
export function hudSummonProfile(params: Record<string, unknown> | null | undefined): string | null {
  const profile = params?.profile

  return typeof profile === 'string' && profile.trim() ? profile.trim() : null
}

interface HudSummonDeps {
  /** BrowserWindows cannot be created before the app is ready. */
  appReady: boolean
  /** Hand the link to the boot queue; main flushes it exactly once after boot. */
  queue: (link: ParsedDeepLink) => void
  summon: (profile: string | null) => void
}

/**
 * Routes a parsed deep link as a HUD summon. Returns false when the link is
 * not a summon, so the caller continues with renderer delivery unchanged.
 *
 * There is deliberately no "activate the main window" dependency: the summon
 * reaches the HUD directly, and the main window keeps whatever state the
 * launcher found it in (foreground, behind another app, minimized, hidden).
 */
export function routeHudSummon(link: ParsedDeepLink | null | undefined, deps: HudSummonDeps): boolean {
  if (!isHudSummonDeepLink(link)) {
    return false
  }

  if (!deps.appReady) {
    deps.queue(link)

    return true
  }

  deps.summon(hudSummonProfile(link.params))

  return true
}

export interface HudMainWindowState {
  isDestroyed: () => boolean
  isVisible: () => boolean
  isMinimized: () => boolean
}

/**
 * Whether closing the HUD must bring the main window back.
 *
 * Armed for a window that is on screen (visible, including behind another
 * app) or minimized: the HUD hides the app window itself, so that window
 * needs a surface back (#88513). NOT armed for a tray-hidden window: the
 * user (or the launcher) left Desktop hidden on purpose and the tray icon
 * remains its way back — restoring would expose the window the summon was
 * meant to skip.
 */
export function hudCloseRestoresMainWindow(mainWindow: HudMainWindowState | null | undefined): boolean {
  if (!mainWindow || mainWindow.isDestroyed()) {
    return false
  }

  return mainWindow.isVisible() || mainWindow.isMinimized()
}
