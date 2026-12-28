// Per-window renderer lifecycle diagnostics + crash recovery (#81290).
//
// The desktop app renders one Chromium renderer per window (primary, secondary
// session windows, full instance windows, and the small helper overlays), but
// renderer-lifecycle listeners used to be attached ONLY to the primary window:
// a dead peer renderer produced no log line and no recovery, leaving the user
// with a permanently black window and nothing in desktop.log. This module
// attaches the same lifecycle wiring to every window, keyed by a `kind` label,
// with an injected reload policy so the pure decision logic stays Electron-free
// and unit-testable (mirroring windows-sandbox-fallback.ts / session-windows.ts).
//
// Policy (matches the primary window's previous behavior, generalized):
// - `render-process-gone` with reason `crashed`/`oom`/`killed` on a live window
//   → bounded reload (rolling crash-loop guard shared across ALL windows).
//   Live-window `killed` covers external SIGTERM / OOM watchdogs; user close
//   still short-circuits via `isDestroyed`, and an app quit/update handoff via
//   `isIntentionalTeardown` (expected teardown). Once the budget is spent, a
//   live window hands off to `onRendererTerminated` so it ends on a visible
//   recovery affordance rather than a dead window.
// - `render-process-gone` with other reasons (`launch-failed`, `clean-exit`,
//   unknown) → log only.
// - `unresponsive` → log only (no reload; Chromium usually follows with
//   render-process-gone, and forcing a reload while the main thread is wedged
//   can make things worse).
// - `did-fail-load` on the MAIN frame → log only by default. With
//   `reloadOnFailedLoad` enabled (primary window), a main-frame failure with a
//   real error code (e.g. a torn renderer bundle after an update, ERR_FILE_NOT_FOUND)
//   gets a BOUNDED auto-reload through the same shared rolling budget — the
//   white screen self-heals when the failure was transient (file lock, AV
//   scan) — and once the budget is exhausted the window surfaces a VISIBLE
//   error page via `onFailedLoadBudgetExhausted` instead of staying blank
//   forever. `ERR_ABORTED` (-3) is expected (a navigation superseded by
//   another) and never reloads.
//
// Console-message capture is deliberately NOT here: renderer-log.ts owns it
// (per-window labels, boundary-report formatting). Keeping one owner avoids
// double-logging on windows that have both, and keeps third-party pages
// (OAuth/portal windows, which install this helper for process events) from
// spilling their console output — potentially tokens/PII — into desktop.log.

import { type LoadErrorWindowLike, loadRendererLoadErrorPage, type RendererLoadErrorDetails } from './renderer-load-error-page'

export interface RendererLifecycleDetails {
  reason?: string
  exitCode?: number | string | undefined
  isDestroyed?: boolean
}

export interface RendererLifecycleEvent {
  kind: string
  event: 'render-process-gone' | 'unresponsive' | 'did-fail-load'
  reason?: string
  exitCode?: number | string | undefined
  isDestroyed?: boolean
  /** did-fail-load: only main-frame failures are meaningful (issue point 4). */
  isMainFrame?: boolean
  /** did-fail-load: the Chromium error code (e.g. -3 = ERR_ABORTED). */
  errorCode?: number | string | undefined
  /** did-fail-load: the URL that failed. */
  url?: string
}

export interface ReloadPolicyDecision {
  reload: boolean
  /** Why reload was refused, when it was. */
  suppressedReason?: 'crash-loop' | 'expected-teardown' | 'unrecoverable-reason'
  /**
   * The reload budget is exhausted and the window must not stay blank: the
   * caller should surface a visible error (load the renderer error page)
   * instead of silently doing nothing. Only ever true when `reload` is false.
   */
  surfaceError?: boolean
}

export interface FailedLoadDetails {
  /** Electron `did-fail-load` errorCode (negative Chromium codes, e.g. -3 = ERR_ABORTED). */
  errorCode?: number | string | undefined
  /** did-fail-load: only main-frame failures are meaningful (issue point 4). */
  isMainFrame?: boolean
  /** did-fail-load: the URL that failed. */
  url?: string
}

export interface WindowRendererLifecycleOptions {
  /** Stable label used in log lines: 'main' | 'secondary' | 'instance' |
   *  'overlay' | 'quick' | 'wake'. */
  kind: string
  callbacks: {
    log: (message: string) => void
    /** Omitted → log-only mode (helper windows never reload). */
    reload?: () => void
    /** A true result means a relaunch or specialized error page handled the crash loop. */
    onCrashLoopSuppressed?: (details?: RendererLifecycleDetails) => boolean | void
    /** Called when a main-frame load failure has exhausted the reload budget
     *  (`reloadOnFailedLoad`): the window would otherwise stay blank, so the
     *  caller should load a visible error page in its place. */
    onFailedLoadBudgetExhausted?: (details?: FailedLoadDetails) => void
    /** Called when a LIVE window's renderer is gone and will not be reloaded:
     *  an unrecoverable reason (`launch-failed`, unknown), or a recoverable one
     *  (`crashed`/`oom`/`killed`) after the crash-loop budget is spent. This is
     *  the caller's chance to surface WHY instead of a silent loss (#116472). */
    onRendererTerminated?: (details?: RendererLifecycleDetails) => void
  }
  /** True while the app is deliberately tearing windows down (quit, update
   *  handoff). A renderer killed then is expected teardown even though its
   *  window may still report live, so it is never reloaded or surfaced. */
  isIntentionalTeardown?: () => boolean
  /** Rolling crash-loop window, ms. Defaults to 60_000 (RENDERER_RELOAD_WINDOW_MS). */
  reloadWindowMs?: number
  /** Max reloads per rolling window. Defaults to 3 (RENDERER_RELOAD_MAX). */
  reloadMax?: number
  /** Shared per-process reload budget. Omitted → per-window budget (tests). */
  recentReloadTimesRef?: { current: number[] }
  /** Enable bounded auto-reload + visible-error surfacing for main-frame
   *  `did-fail-load` (primary content windows; off by default so OAuth/portal
   *  windows loading remote URLs never auto-reload into a loop). */
  reloadOnFailedLoad?: boolean
  /** Observes every render-process-gone on a live window (not user close or
   *  intentional teardown) with Electron's raw `details.reason`. */
  onRendererGone?: (reason: unknown) => void
  now?: () => number
}

/** Minimal structural surface of BrowserWindow / webContents used here. */
export interface LifecycleWindowLike {
  isDestroyed(): boolean
  webContents: {
    on(event: string, listener: (...args: any[]) => void): unknown
    reload?(): void
    removeListener?(event: string, listener: (...args: any[]) => void): unknown
  }
}

const DEFAULT_RELOAD_WINDOW_MS = 60_000
const DEFAULT_RELOAD_MAX = 3
const TERMINATED_SURFACE_COOLDOWN_MS = 10_000

const RECOVERABLE_REASONS = new Set(['crashed', 'oom', 'killed'])

// A failure of the recovery document itself must not start another loop.
export function createRendererRecovery(win: LifecycleWindowLike & LoadErrorWindowLike) {
  let recovering = false
  win.webContents.on('did-start-navigation', details => {
    if (details.isMainFrame && !details.isSameDocument && !details.url.startsWith('data:')) {
      recovering = false
    }
  })

  return (details: RendererLoadErrorDetails) => {
    if (recovering || win.isDestroyed()) {
      return
    }
    recovering = true
    void loadRendererLoadErrorPage(win, details)
  }
}

interface PeerWindow extends LoadErrorWindowLike {
  destroy(): void
  isDestroyed(): boolean
  isVisible(): boolean
  once(event: 'show', listener: () => void): unknown
  webContents: LifecycleWindowLike['webContents'] & { reload(): void }
}

export function peerRendererCallbacks(
  win: PeerWindow,
  reloadUrl: string,
  log: (message: string) => void
): WindowRendererLifecycleOptions['callbacks'] {
  let shown = win.isVisible()
  win.once('show', () => {
    shown = true
  })

  const showRecovery = createRendererRecovery(win)
  const recover = (errorDescription: string, errorCode?: number | string) => {
    if (shown) {
      showRecovery({ errorDescription, errorCode, reloadUrl })
    } else if (!win.isDestroyed()) {
      // No surface ever appeared. Let the usual closed handlers release the
      // registry entry so reopening the route starts a fresh window.
      win.destroy()
    }
  }

  return {
    log,
    reload: () => win.webContents.reload(),
    onRendererTerminated: details =>
      recover(`The desktop UI process stopped (${details?.reason || 'unknown'}). Reload to continue.`, details?.exitCode),
    onFailedLoadBudgetExhausted: details => recover('The desktop UI failed to load repeatedly.', details?.errorCode)
  }
}

function safeNow(now: (() => number) | undefined): number {
  return typeof now === 'function' ? now() : Date.now()
}

function isWithin(timestamp: number, now: number, windowMs: number): boolean {
  return now - timestamp < windowMs
}

/** Drop reload timestamps outside the rolling window. Mutates + returns. */
export function pruneReloadTimes(times: number[], now: number, windowMs: number): number[] {
  return times.filter(timestamp => isWithin(timestamp, now, windowMs))
}

/** Record a reload attempt timestamp. Mutates + returns. */
export function pushReloadTime(times: number[], now: number): number[] {
  times.push(now)

  return times
}

/**
 * Decide whether a render-process-gone event should reload its window.
 *
 * Reload for `crashed`/`oom`/`killed` on a live window, bounded by the shared
 * rolling crash-loop budget. Expected teardown still short-circuits first via
 * `isDestroyed` (user close reports `killed` with a destroyed window). Other
 * unrecoverable/unknown reasons remain log-only.
 */
export function shouldReloadAfterRendererGone(details: {
  reason?: string
  isDestroyed?: boolean
  recentReloadTimes: number[]
  reloadWindowMs?: number
  reloadMax?: number
  now?: () => number
}): ReloadPolicyDecision {
  if (details.isDestroyed) {
    return { reload: false, suppressedReason: 'expected-teardown' }
  }

  const reason = String(details.reason || '')

  if (!RECOVERABLE_REASONS.has(reason)) {
    return { reload: false, suppressedReason: 'unrecoverable-reason' }
  }

  const windowMs = details.reloadWindowMs ?? DEFAULT_RELOAD_WINDOW_MS
  const max = details.reloadMax ?? DEFAULT_RELOAD_MAX
  const now = safeNow(details.now)
  const recent = pruneReloadTimes(details.recentReloadTimes, now, windowMs)

  if (recent.length >= max) {
    return { reload: false, suppressedReason: 'crash-loop' }
  }

  return { reload: true }
}

/**
 * Decide whether a main-frame `did-fail-load` should reload its window.
 *
 * The primary window's old policy was log-only: a repeatable startup failure
 * would boot-loop. That left a torn renderer bundle (a post-update state:
 * index.html and its chunks from different generations) as a permanent white
 * screen with nothing but a desktop.log line. This policy instead:
 *
 * - never reloads sub-frame failures (page-internal assets fail all the time);
 * - never reloads ERR_ABORTED (-3) — a navigation superseded by another load
 *   is expected, not a failure;
 * - reloads other main-frame failures with the SAME bounded rolling budget as
 *   render-process-gone, so a transient failure (AV lock, busy file) heals
 *   itself while a repeatable one stops after `reloadMax` attempts;
 * - when the budget is exhausted, sets `surfaceError` so the caller can put a
 *   visible error page in the window instead of leaving it blank.
 */
export function shouldReloadAfterFailedLoad(details: {
  errorCode?: number | string | undefined
  isMainFrame?: boolean
  recentReloadTimes: number[]
  reloadWindowMs?: number
  reloadMax?: number
  now?: () => number
}): ReloadPolicyDecision {
  if (details.isMainFrame !== true) {
    return { reload: false, suppressedReason: 'unrecoverable-reason' }
  }

  // -3 = ERR_ABORTED: the load was superseded (navigation, redirect, stop
  // button). Never a reason to reload.
  if (String(details.errorCode) === '-3') {
    return { reload: false, suppressedReason: 'expected-teardown' }
  }

  const windowMs = details.reloadWindowMs ?? DEFAULT_RELOAD_WINDOW_MS
  const max = details.reloadMax ?? DEFAULT_RELOAD_MAX
  const now = safeNow(details.now)
  const recent = pruneReloadTimes(details.recentReloadTimes, now, windowMs)

  if (recent.length >= max) {
    return { reload: false, suppressedReason: 'crash-loop', surfaceError: true }
  }

  return { reload: true }
}

/**
 * One log line per renderer lifecycle event, e.g.
 *   [renderer:secondary] render-process-gone reason=crashed exitCode=3
 * Sanitizes unknown fields and annotates expected teardown so a support bundle
 * reads as a story, not a pile of question marks.
 */
export function describeRendererLifecycleEvent(event: RendererLifecycleEvent): string {
  const kind = String(event.kind || '?')

  if (event.event === 'unresponsive') {
    return `[renderer:${kind}] webContents became unresponsive`
  }

  if (event.event === 'did-fail-load') {
    const code = event.errorCode === undefined ? '?' : String(event.errorCode)
    const url = String(event.url || '?')

    return `[renderer:${kind}] did-fail-load code=${code} url=${url}`
  }

  const reason = String(event.reason || '?')
  const exitCode = event.exitCode === undefined ? '?' : String(event.exitCode)
  const teardown = event.isDestroyed && reason === 'killed' ? ' (expected teardown)' : ''

  return `[renderer:${kind}] render-process-gone reason=${reason} exitCode=${exitCode}${teardown}`
}

/**
 * Attach renderer lifecycle listeners to a window. Returns a dispose() that
 * removes every listener (window recreation must not stack handlers).
 *
 * `reload` is never invoked synchronously inside the event handler: Electron
 * warns about re-entrant webContents calls, and the primary window's previous
 * implementation deferred via setImmediate for the same reason.
 */
export function installWindowRendererLifecycle(
  win: LifecycleWindowLike,
  options: WindowRendererLifecycleOptions
): () => void {
  const kind = options.kind
  const { log, reload, onCrashLoopSuppressed, onRendererTerminated } = options.callbacks
  const reloadWindowMs = options.reloadWindowMs ?? DEFAULT_RELOAD_WINDOW_MS
  const reloadMax = options.reloadMax ?? DEFAULT_RELOAD_MAX
  const now = options.now
  const budgetRef = options.recentReloadTimesRef ?? { current: [] }
  const contents = win.webContents
  let lastSurfaceAt: number | null = null

  // One recovery surface per cooldown window. The caller's hooks load an error
  // page with `loadURL`; when the renderer cannot launch (`launch-failed`, e.g.
  // the zygote is gone) or crashes on that page too, the load emits
  // `render-process-gone` again, so surfacing on every event is an unbounded
  // hot loop. A suppressed event starts no load, which ends it.
  const surfaceTerminated = (details?: RendererLifecycleDetails, crashLoop = false) => {
    const nowMs = safeNow(now)

    if (lastSurfaceAt !== null && nowMs - lastSurfaceAt < TERMINATED_SURFACE_COOLDOWN_MS) {
      log(`[renderer:${kind}] the recovery page's own renderer was lost too; not loading it again`)

      return
    }

    lastSurfaceAt = nowMs

    if (crashLoop) {
      onCrashLoopSuppressed?.(details)
    }

    onRendererTerminated?.(details)
  }

  // A page actually finished loading: the next renderer loss is a new episode
  // and may surface immediately, not after the cooldown.
  const onDidFinishLoad = () => {
    lastSurfaceAt = null
  }

  const onRendererGone = (_event: unknown, details?: RendererLifecycleDetails) => {
    const destroyed = win.isDestroyed() || options.isIntentionalTeardown?.() === true

    log(describeRendererLifecycleEvent({ kind, event: 'render-process-gone', ...details, isDestroyed: destroyed }))

    if (!destroyed && options.onRendererGone) {
      try {
        options.onRendererGone(details?.reason)
      } catch {
        // An observer never changes the recovery path.
      }
    }

    const nowMs = safeNow(now)
    const recent = pruneReloadTimes(budgetRef.current, nowMs, reloadWindowMs)

    budgetRef.current.length = 0
    budgetRef.current.push(...recent)

    const decision = shouldReloadAfterRendererGone({
      reason: details?.reason,
      isDestroyed: destroyed,
      recentReloadTimes: budgetRef.current,
      reloadWindowMs,
      reloadMax,
      now: () => nowMs
    })

    if (!decision.reload) {
      if (decision.suppressedReason === 'crash-loop') {
        log(
          `[renderer:${kind}] suppressing reload: ${budgetRef.current.length} crashes within ${reloadWindowMs}ms (likely a crash loop)`
        )
        if (onCrashLoopSuppressed?.(details) === true) {
          return
        }
        // The budget is spent and the window is still live: end on the caller's
        // recovery affordance, not a dead window (#85048).
        surfaceTerminated(details, true)

        return
      }

      // A live window whose renderer was lost to an unrecoverable reason (e.g.
      // launch-failed). The loss must not be silent — let the caller surface WHY (#116472).
      if (decision.suppressedReason === 'unrecoverable-reason' && !destroyed) {
        log(
          `[renderer:${kind}] renderer terminated while live (reason=${String(details?.reason || 'unknown')}` +
            `${details?.exitCode === undefined ? '' : `, exitCode=${String(details.exitCode)}`}); not reloading`
        )
        surfaceTerminated(details)
      }

      return
    }

    if (typeof reload !== 'function') {
      return
    }

    pushReloadTime(budgetRef.current, nowMs)

    // Deferred: never reload from inside the event handler (see above).
    setImmediate(() => {
      if (win.isDestroyed() || options.isIntentionalTeardown?.() === true) {
        return
      }

      try {
        reload()
      } catch (error) {
        log(`[renderer:${kind}] reload after crash failed: ${error instanceof Error ? error.message : String(error)}`)
        onRendererTerminated?.(details)
      }
    })
  }

  const onUnresponsive = () => {
    log(describeRendererLifecycleEvent({ kind, event: 'unresponsive' }))
  }

  const onDidFailLoad = (
    _event: unknown,
    errorCode: unknown,
    _errorDescription: unknown,
    validatedURL: unknown,
    isMainFrame?: unknown
  ) => {
    if (isMainFrame !== true) {
      return
    }

    const code = typeof errorCode === 'number' ? errorCode : String(errorCode ?? '')

    log(
      describeRendererLifecycleEvent({
        kind,
        event: 'did-fail-load',
        errorCode: code,
        url: String(validatedURL ?? '')
      })
    )

    // Default policy is log-only (helper windows, remote OAuth pages). Only
    // windows that opt in get bounded auto-reload + visible-error surfacing.
    if (!options.reloadOnFailedLoad || win.isDestroyed() || options.isIntentionalTeardown?.()) {
      return
    }

    const nowMs = safeNow(now)
    const recent = pruneReloadTimes(budgetRef.current, nowMs, reloadWindowMs)

    budgetRef.current.length = 0
    budgetRef.current.push(...recent)

    const decision = shouldReloadAfterFailedLoad({
      errorCode: code,
      isMainFrame: true,
      recentReloadTimes: budgetRef.current,
      reloadWindowMs,
      reloadMax,
      now: () => nowMs
    })

    if (!decision.reload) {
      if (decision.surfaceError) {
        log(
          `[renderer:${kind}] suppressing reload: ${budgetRef.current.length} failed loads within ${reloadWindowMs}ms; surfacing visible error instead of a blank window`
        )
        options.callbacks.onFailedLoadBudgetExhausted?.({
          errorCode: code,
          isMainFrame: true,
          url: String(validatedURL ?? '')
        })
      }

      return
    }

    if (typeof reload !== 'function') {
      return
    }

    pushReloadTime(budgetRef.current, nowMs)

    // Deferred: never reload from inside the event handler (see above).
    setImmediate(() => {
      if (win.isDestroyed() || options.isIntentionalTeardown?.() === true) {
        return
      }

      try {
        reload()
      } catch (error) {
        log(`[renderer:${kind}] reload after failed load: ${error instanceof Error ? error.message : String(error)}`)
      }
    })
  }

  contents.on('render-process-gone', onRendererGone)
  contents.on('unresponsive', onUnresponsive)
  contents.on('did-fail-load', onDidFailLoad)
  contents.on('did-finish-load', onDidFinishLoad)

  let disposed = false

  return () => {
    if (disposed) {
      return
    }

    disposed = true

    if (typeof contents.removeListener === 'function') {
      contents.removeListener('render-process-gone', onRendererGone)
      contents.removeListener('unresponsive', onUnresponsive)
      contents.removeListener('did-fail-load', onDidFailLoad)
      contents.removeListener('did-finish-load', onDidFinishLoad)
    }
  }
}
