// Quitting with a turn in flight kills the backend mid-tool-call: the work is
// lost, and anything the agent had half-written to disk stays half-written.
// Renderers publish what they're running; the main process asks before it lets
// that go. The decision + copy live here (pure, testable) so main.ts only owns
// the IPC and the dialog call.
//
// That's only true for a backend the app owns: an SSH-managed server the app
// starts and stops. The local profile gateway is attached, not owned (`hermes
// gateway ensure`): it keeps cron, messaging adapters and the in-flight turn
// running after the app quits, exactly like a remote URL or Hermes Cloud
// backend, so those prompts say so instead of warning about lost work (#79579).

const MAX_LISTED = 4
const MAX_TITLE_CHARS = 80

/**
 * One dialog bullet per chat. A chat that has no title yet is named by its
 * first prompt (as in the sidebar), which can run long or span lines; either
 * would break the bullet list, so fold whitespace and clip.
 */
function listedTitle(title: string): string {
  const flat = title.replace(/\s+/g, ' ').trim()
  const chars = [...flat]

  if (chars.length <= MAX_TITLE_CHARS) {
    return flat
  }

  const head = chars.slice(0, MAX_TITLE_CHARS - 1).join('')

  return `${head.trimEnd()}…`
}

export interface ActiveWork {
  /** Titles of sessions running a turn. Untitled sessions contribute a count only. */
  titles: string[]
  /** Running turns, including untitled ones — always >= titles.length. */
  count: number
}

export const NO_ACTIVE_WORK: ActiveWork = { count: 0, titles: [] }

/** Coerce an IPC payload from an untrusted renderer into an ActiveWork. */
export function normalizeActiveWork(payload: unknown): ActiveWork {
  if (!payload || typeof payload !== 'object') {
    return NO_ACTIVE_WORK
  }

  const raw = payload as { count?: unknown; titles?: unknown }

  const titles = Array.isArray(raw.titles)
    ? raw.titles
        .filter((title): title is string => typeof title === 'string')
        .map(listedTitle)
        .filter(Boolean)
    : []

  const count = typeof raw.count === 'number' && Number.isFinite(raw.count) ? Math.max(0, Math.floor(raw.count)) : 0

  return { count: Math.max(count, titles.length), titles }
}

/** Merge every window's report into one. Windows can show the same session. */
export function mergeActiveWork(reports: Iterable<ActiveWork>): ActiveWork {
  const titles: string[] = []
  let count = 0

  for (const report of reports) {
    count = Math.max(count, report.count)

    for (const title of report.titles) {
      if (!titles.includes(title)) {
        titles.push(title)
      }
    }
  }

  return { count: Math.max(count, titles.length), titles }
}

export interface QuitPrompt {
  /** [cancel, confirm]: index 0 keeps the app open, index 1 quits. */
  buttons: readonly [string, string]
  detail: string
  message: string
}

export interface BackendOwnershipInput {
  /**
   * Backends this app stops when it quits: spawned local children plus
   * SSH-managed servers, across the primary and every pooled profile.
   */
  ownedBackendCount: number
  /** What the primary profile resolves to; null means the local profile gateway (attached, not owned). */
  primaryRouteKind: 'cloud' | 'remote' | 'ssh' | null
  /** The primary SSH route is attached to its host's own gateway, which outlives the app. */
  primarySshAttached?: boolean
}

/**
 * Whether quitting takes the agent down with the app. Only SSH backends are
 * started and stopped by the app, and not one attached to its host's own gateway. The local gateway, a remote URL and a cloud
 * backend all outlive it; but any server the app itself manages (another
 * window's SSH connection) might be where the turn is running, so it counts.
 */
export function backendOwnedByApp({
  ownedBackendCount,
  primaryRouteKind,
  primarySshAttached = false
}: BackendOwnershipInput): boolean {
  return (primaryRouteKind === 'ssh' && !primarySshAttached) || ownedBackendCount > 0
}

export interface QuitBackendPicture {
  owned: boolean
  /** Where the primary profile's agent runs: this computer's gateway, or another machine. */
  place: 'local' | 'remote'
}

export function quitBackendPictureFor(input: BackendOwnershipInput): QuitBackendPicture {
  return { owned: backendOwnedByApp(input), place: input.primaryRouteKind === null ? 'local' : 'remote' }
}

/** What the confirmation can say about the work that outlives the app. */
export interface QuitSurvival {
  /** Where a backend the app does not own runs: this computer's gateway, or another machine. */
  backendPlace?: 'local' | 'remote'
  /** Terminal tabs open in the app; their shells are children of the app and stop with it. */
  terminalTabs?: number
}

// Verified live on Linux: closing the last window quits the app, the attached
// local gateway keeps running (it is not the app's child), a cron job still
// fires afterwards, and a terminal tab's shell exits with the app. Model
// downloads, the local model server and subagents all run inside that gateway.
function survivalLines(backendOwned: boolean, { backendPlace, terminalTabs = 0 }: QuitSurvival): string[] {
  const lines: string[] = []

  if (backendOwned) {
    lines.push('Quitting stops the agent mid-turn. Any work it has not finished writing is lost.')
  } else if (backendPlace === 'local') {
    lines.push(
      "This computer's Hermes gateway keeps running these chats and their subagents, scheduled jobs, model downloads, and a loaded local model until it has been idle for 15 minutes."
    )
  } else {
    lines.push(
      'The connected machine keeps running these chats, their subagents and its scheduled jobs. Quitting does not cancel them; reconnect later to see the results.'
    )
  }

  if (terminalTabs > 0) {
    lines.push(
      terminalTabs === 1
        ? 'Stops with Hermes: 1 terminal tab and anything running in it.'
        : `Stops with Hermes: ${terminalTabs} terminal tabs and anything running in them.`
    )
  }

  return lines
}

/**
 * The confirmation to show, or null when quitting should just proceed.
 *
 * `quittingForHandoff` covers the update / swap / uninstall relaunches: those
 * are the app replacing itself, not the user walking away, and a modal there
 * would strand the detached script waiting on a PID that never exits.
 *
 * `backendOwned` (see backendOwnedByApp) picks the copy: an owned backend dies
 * with the app, a remote/cloud one keeps working after it closes.
 */
export function quitPromptFor(
  work: ActiveWork,
  quittingForHandoff: boolean,
  backendOwned: boolean = true,
  survival: QuitSurvival = {}
): null | QuitPrompt {
  if (quittingForHandoff || work.count < 1) {
    return null
  }

  const listed = work.titles.slice(0, MAX_LISTED)
  const remaining = work.count - listed.length
  const lines = listed.map(title => `• ${title}`)

  if (remaining > 0) {
    lines.push(remaining === 1 ? '• 1 more' : `• ${remaining} more`)
  }

  return {
    buttons: backendOwned ? ['Keep Running', 'Quit Anyway'] : ['Cancel', 'Quit'],
    detail: [lines.join('\n'), lines.length > 0 ? '' : null, survivalLines(backendOwned, survival).join('\n\n')]
      .filter(line => line !== null)
      .join('\n')
      .trim(),
    message: work.count === 1 ? 'Hermes is still working on 1 chat.' : `Hermes is still working on ${work.count} chats.`
  }
}

/**
 * Whether a window's 'close' event should be intercepted to show the
 * active-work confirmation.
 *
 * On Windows and Linux, closing the last window triggers app.quit() →
 * before-quit, but by then the renderer's webContents is already destroyed
 * and its entry has been removed from the active-work map — so the existing
 * before-quit guard finds nothing and the app exits silently. Intercepting
 * 'close' instead catches the guard while the work data is still live.
 *
 * macOS is excluded: closing the primary window there is the standard
 * "window stays in Dock" gesture, not a quit, and prompting on it would
 * block a normal workflow. Chat windows other than the final one are also
 * excluded because closing them does not stop the application or its work.
 */
export function shouldGuardWindowClose(
  work: ActiveWork,
  quittingForHandoff: boolean,
  isMac: boolean,
  hasOtherChatWindows: boolean
): boolean {
  if (isMac || quittingForHandoff || hasOtherChatWindows || work.count < 1) {
    return false
  }

  return true
}
