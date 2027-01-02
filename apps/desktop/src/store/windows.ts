import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { isBrowserHostedDesktop } from '@/lib/platform'
import { isTouchOnlyDevice } from '@/lib/touch-interaction'

import { notifyError } from './notifications'
import type { SessionProfileRoute } from './session-request-router'

// Window flag set by the Electron main process when it opens a standalone
// session window (see electron/main.ts buildSessionWindowUrl). It rides in the
// query string BEFORE the HashRouter '#', so we read it from location.search,
// never from the router. A "secondary" window renders a single chat without the
// global session sidebar or the install / onboarding overlays.
const SECONDARY_WINDOW_FLAG = 'secondary'

let secondaryWindowCache: boolean | null = null

export function isSecondaryWindow(): boolean {
  if (secondaryWindowCache !== null) {
    return secondaryWindowCache
  }

  let result = false

  try {
    result = new URLSearchParams(window.location.search).get('win') === SECONDARY_WINDOW_FLAG
  } catch {
    result = false
  }

  secondaryWindowCache = result

  return result
}

let watchWindowCache: boolean | null = null

// A "hud" window is HUD mode: the chrome-free floating chat. Unlike the pet
// overlay / quick entry it is a FULL app renderer with its own gateway — the
// flag only tells the shell to render the slim floating layout (composer +
// scrollback) instead of the pane tree, so the composer it shows is the real
// one. Read from location.search for the same reason as the flag above.
let hudWindowCache: boolean | null = null

export function isHudWindow(): boolean {
  if (hudWindowCache !== null) {
    return hudWindowCache
  }

  let result = false

  try {
    result = new URLSearchParams(window.location.search).get('win') === 'hud'
  } catch {
    result = false
  }

  hudWindowCache = result

  return result
}

// A "watch" window spectates a session that is being driven elsewhere (a
// running subagent). It resumes lazily — the gateway registers history + a
// transport for the live mirror without building an agent, so opening it is
// cheap even while the backend is busy running the delegation.
export function isWatchWindow(): boolean {
  if (watchWindowCache !== null) {
    return watchWindowCache
  }

  let result = false

  try {
    result = new URLSearchParams(window.location.search).get('watch') === '1'
  } catch {
    result = false
  }

  watchWindowCache = result

  return result
}

// A "browser" window is a popped-out in-app Browser: the same webview +
// address bar as the docked tab, in its own OS window. The tab id rides
// `?tab=` next to `win=browser` (before the hash, same contract as secondary).
let browserWindowCache: boolean | null = null

export function isBrowserWindow(): boolean {
  if (browserWindowCache !== null) {
    return browserWindowCache
  }

  let result = false

  try {
    result = new URLSearchParams(window.location.search).get('win') === 'browser'
  } catch {
    result = false
  }

  browserWindowCache = result

  return result
}

export function windowBrowserTabId(): null | string {
  try {
    return new URLSearchParams(window.location.search).get('tab')?.trim() || null
  } catch {
    return null
  }
}

// True for any window that is NOT the primary app instance — a secondary
// session window, the HUD, or a popped-out Browser. Single-claim channels
// (the quick-entry capture bridge, the pet overlay control bridge) and the
// install/onboarding overlays belong to the primary alone.
export const isAuxiliaryWindow = (): boolean => isSecondaryWindow() || isHudWindow() || isBrowserWindow()

// A full peer window renders the ordinary app shell against the backend that
// Electron already has running. It is not an auxiliary/specialized renderer,
// but it must not replay the primary window's app-launch source restoration
// after boot and silently re-home itself to another registered gateway.
export function isPeerInstanceWindow(search = typeof window === 'undefined' ? '' : window.location.search): boolean {
  try {
    return new URLSearchParams(search).get('peer') === '1'
  } catch {
    return false
  }
}

// The one window that runs the first-run intro and holds the boot overlay for it: not an auxiliary
// renderer, not a full peer (⌘⇧N) and not a subagent watcher.
export const isMainWindow = (): boolean => !isAuxiliaryWindow() && !isPeerInstanceWindow() && !isWatchWindow()

/** The app's own window, launched onto this machine: what it kept from the last launch is its own
 *  (`localProfile`, from the main process), so it can show that before a gateway answers. */
export const launchesOnThisMachine = (): boolean => isMainWindow() && Boolean(window.hermesDesktop?.localProfile)

// Set by Electron only for an explicit "Open profile in new window". An
// ordinary ⌘⇧N peer also carries profile/connectionId (its boot seed) but not
// this marker, so a later device/profile selection stays the New-session
// default there (#115102).
export function isProfilePinnedWindow(search = typeof window === 'undefined' ? '' : window.location.search): boolean {
  try {
    return new URLSearchParams(search).get('profileWindow') === '1'
  } catch {
    return false
  }
}

// The profile a helper window (the HUD) was asked to boot against, carried in
// the query string by the main process (see hudUrl). The HUD is a full app
// renderer that otherwise adopts the PRIMARY backend's profile — wrong the
// moment the conversation it was opened on belongs to another profile
// (#82285). Empty/absent means "no override": boot adopts the primary as
// before, so ordinary windows and single-profile users are untouched.
// Not cached: it is read a handful of times per boot and staying cache-free
// keeps it honest under test.
export function windowProfileOverride(): null | string {
  try {
    return new URLSearchParams(window.location.search).get('profile')?.trim() || null
  } catch {
    return null
  }
}

// The registry connection a peer was launched against, paired with
// windowProfileOverride(). Electron writes `connectionId=` (empty) for a
// registry-local route, which reads back as null here.
export function windowConnectionOverride(): null | string {
  try {
    return new URLSearchParams(window.location.search).get('connectionId')?.trim() || null
  } catch {
    return null
  }
}

const RESTARTED = 'restarted'

/** This window restarted on one gateway (restartOnConnection), so its launch preference has no say. */
export function isRestartedWindow(): boolean {
  return new URLSearchParams(window.location.search).get(RESTARTED) === '1'
}

/** Reload this window without the gateway it was opened on. */
export const reloadWithoutLaunchRoute = (): void => restartWindow(null)

/** Reload this window on *connectionId*, on the profile every gateway has. */
export const restartOnConnection = (connectionId: string): void => restartWindow(connectionId)

/** Reload this window where it is, keeping a profile pin to that gateway and profile. No id: the gateway
 *  that profile is routed to. */
export function restartInPlace(connectionId: null | string, profile: string): void {
  if (isProfilePinnedWindow() && windowConnectionOverride() === connectionId && windowProfileOverride() === profile) {
    window.location.reload()
  } else {
    restartWindow(connectionId, profile, true)
  }
}

/** Electron keeps its own record of the window's gateway, and a profile-less boot follows it, so set
 *  that along with the address. `location.replace`, as a native window is file://. */
function restartWindow(connectionId: null | string, profile = 'default', keep = Boolean(connectionId)): void {
  window.hermesDesktop?.setActiveConnectionRoute?.(
    keep ? { connectionId, profile, registryScoped: Boolean(connectionId) } : null
  )
  const url = new URL(window.location.href)

  for (const param of ['profile', 'connectionId', 'profileWindow', RESTARTED]) {
    url.searchParams.delete(param)
  }

  if (connectionId || (window.hermesDesktop?.remoteOnlyBackend && isMainWindow())) {
    url.searchParams.set(RESTARTED, '1')
  }

  // Replacing an address that already ends in a #route with itself never leaves the page.
  if (url.href === window.location.href) {
    window.location.reload()
  } else {
    window.location.replace(url)
  }
}

// Explicit (connectionId, profile) owner route carried by a secondary session
// pop-out URL (`?win=secondary&connectionId=<id>&profile=<profile>`). Cache-free
// like windowProfileOverride() so tests and location changes stay honest.
export function secondaryWindowOwnerRoute(
  search = typeof window === 'undefined' ? '' : window.location.search
): { connectionId: string; profile: string } | null {
  try {
    const params = new URLSearchParams(search)

    if (params.get('win') !== SECONDARY_WINDOW_FLAG) {
      return null
    }

    const connectionId = params.get('connectionId')?.trim() || ''

    if (!connectionId) {
      return null
    }

    return { connectionId, profile: params.get('profile')?.trim() || 'default' }
  } catch {
    return null
  }
}

export function relayedWindowOwnerRoute(
  search = typeof window === 'undefined' ? '' : window.location.search
): { connectionId: string; profile: string } | null {
  const secondary = secondaryWindowOwnerRoute(search)

  if (secondary) {
    return secondary
  }

  try {
    const params = new URLSearchParams(search)

    if (params.get('peer') !== '1' || params.get('profileWindow') !== '1') {
      return null
    }

    const connectionId = params.get('connectionId')?.trim() || ''

    if (!connectionId || connectionId === LOCAL_CONNECTION_ID) {
      return null
    }

    return { connectionId, profile: params.get('profile')?.trim() || 'default' }
  } catch {
    return null
  }
}

// True when running inside the Electron desktop shell (the preload bridge is
// present). The "open in new window" affordance is desktop-only.
export function canOpenSessionWindow(): boolean {
  return typeof window !== 'undefined' && typeof window.hermesDesktop?.openSessionWindow === 'function'
}

// True when the shell can open a full peer app window (⌘⇧N / "New Window").
// The Webapp on a phone shows one window at a time, so it offers none.
export function canOpenNewWindow(): boolean {
  return (
    typeof window !== 'undefined' && typeof window.hermesDesktop?.openWindow === 'function' && !isTouchOnlyDevice()
  )
}

type DesktopBridge = Window['hermesDesktop']

// The shell's call that pops the in-app Browser into its own OS window, or
// undefined where there is none (outside Electron, the Webapp's bridge).
function browserWindowOpener(): DesktopBridge['openBrowserWindow'] {
  const open = typeof window === 'undefined' ? undefined : window.hermesDesktop?.openBrowserWindow

  return typeof open === 'function' ? open : undefined
}

// The shell's call that hands a session to the user's own terminal emulator,
// or undefined where there is none (outside Electron, the Webapp's bridge).
function sessionTerminalOpener(): DesktopBridge['openSessionInTerminal'] {
  const open = typeof window === 'undefined' ? undefined : window.hermesDesktop?.openSessionInTerminal

  return typeof open === 'function' ? open : undefined
}

// True when the shell can pop the in-app Browser into its own OS window.
export function canOpenBrowserWindow(): boolean {
  return browserWindowOpener() !== undefined
}

// True when the shell can hand a session to the user's own terminal emulator.
// Desktop-only, and a REMOTE connection is excluded by the caller: the terminal
// we'd open is on this machine, but the session lives on the remote host.
export function canOpenSessionInTerminal(): boolean {
  return sessionTerminalOpener() !== undefined
}

type WindowOpenResult = { ok: boolean; error?: string } | undefined

// Run a window-open bridge call, surfacing any failure as a toast. Shared by the
// session pop-out and the new-window opener.
async function runWindowOpen(call: () => Promise<WindowOpenResult>, failMessage: string): Promise<boolean> {
  try {
    const result = await call()

    if (!result?.ok) {
      notifyError(new Error(result?.error || 'unknown error'), failMessage)

      return false
    }

    return true
  } catch (err) {
    // A failure that may yet be undone names its toast so it can take it down (the Webapp's
    // blocked pop-out, whose window can still open late).
    const id = (err as { notificationId?: unknown } | null)?.notificationId
    notifyError(err, failMessage, typeof id === 'string' ? { id } : {})

    return false
  }
}

// Open (or focus) a standalone OS window for a single chat session. No-ops
// gracefully outside Electron so callers can wire it unconditionally.
// `watch: true` opens a spectator window (lazy resume, live-mirror stream).
// The window is a full renderer that adopts the PRIMARY backend unless told
// otherwise, so the session's exact owner route (connectionId + profile) rides
// along: a bare profile is not enough on a remote registry — the new window
// would dial the local pool and 4007 on the remote-owned id (#120213). An
// unlisted subagent child is routed via its parent surface
// (`parentSessionId`), because a child lives on the backend that spawned it;
// with no owner anywhere it inherits the profile the user is looking at
// (#82768, #61286).
export async function openSessionInNewWindow(
  sessionId: string,
  opts?: { watch?: boolean; parentSessionId?: null | string; ownerRoute?: SessionProfileRoute }
): Promise<void> {
  if (!sessionId || !canOpenSessionWindow()) {
    return
  }

  // Lazy imports: `./profile` subscribes to the API client on load, so a
  // static import here would drag it into every page that opens windows.
  const [{ $activeGatewayProfile, normalizeProfileKey }, { $connection }, { isSessionOwnerRoute }] =
    await Promise.all([import('./profile'), import('./session'), import('./session-request-router')])

  await runWindowOpen(async () => {
    // The resolver imports session-states, whose initialization reads this
    // window store. Keep that cycle lazy; an explicit owner needs no resolver.
    const owner = opts?.ownerRoute ??
      await (await import('@/app/session/hooks/use-session-actions/utils')).resolveSessionOwner(opts?.parentSessionId || sessionId)

    const profile = normalizeProfileKey(
      isSessionOwnerRoute(owner) ? owner.profile : (owner ?? $activeGatewayProfile.get())
    )

    const ambientConnectionId = isBrowserHostedDesktop()
      ? $connection.get()?.connectionId?.trim() || windowConnectionOverride()
      : null
    const fallbackConnectionId =
      ambientConnectionId && ambientConnectionId !== LOCAL_CONNECTION_ID ? ambientConnectionId : null
    const connectionId = isSessionOwnerRoute(owner) ? owner.connectionId : fallbackConnectionId

    return window.hermesDesktop.openSessionWindow(sessionId, { watch: opts?.watch, profile, connectionId })
  }, 'Could not open chat in a new window')
}

// Open a new full-chrome app window — a peer instance of the primary that
// renders the complete app against the shared backend. No-ops outside Electron.
export async function openNewWindow(route?: { connectionId: null | string; profile: string }): Promise<void> {
  if (!canOpenNewWindow()) {
    return
  }

  await runWindowOpen(() => window.hermesDesktop.openWindow(route), 'Could not open a new window')
}

/** Pop the in-app Browser into its own OS window. Returns whether the
 *  window opened so the caller can dock the tab again on failure. */
export async function openBrowserInNewWindow(tabId: string): Promise<boolean> {
  const openBrowserWindow = browserWindowOpener()

  if (!tabId || !openBrowserWindow) {
    return false
  }

  return runWindowOpen(() => openBrowserWindow(tabId), 'Could not pop out browser')
}

// Resume a session in the user's own terminal emulator, running the TUI there.
// `cwd` starts the shell in the session's workspace; `profile` pins the runtime
// to the profile that owns the session. No-ops gracefully outside Electron.
export async function openSessionInTerminal(
  sessionId: string,
  opts?: { cwd?: string; profile?: string }
): Promise<void> {
  const openInTerminal = sessionTerminalOpener()

  if (!sessionId || !openInTerminal) {
    return
  }

  await runWindowOpen(() => openInTerminal(sessionId, opts), 'Could not open chat in a terminal')
}
