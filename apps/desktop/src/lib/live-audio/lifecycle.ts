// iOS WebKit suspends or "interrupts" an AudioContext and mutes the microphone
// track whenever the page backgrounds, the screen locks or a call arrives, and
// the resume() promise can hang forever instead of settling. This module watches
// those signals for a live voice session and walks a bounded resume ladder; it
// never ends the session. When the ladder is exhausted it asks the owner to show
// "Tap to resume" (a user gesture is the only thing iOS reliably honours), and a
// gesture-driven resume goes through `resumeFromGesture`, which calls
// `context.resume()` synchronously so the call stays inside the activation.

export const DEFAULT_RESUME_LADDER_MS: readonly number[] = [0, 500, 1000, 2000]
export const DEFAULT_RESUME_ATTEMPT_TIMEOUT_MS = 1500

export interface LiveAudioLifecycleOptions {
  context: AudioContext
  tracks: () => MediaStreamTrack[]
  socketOpen: () => boolean
  /** Context suspended/interrupted or a mic track ended/muted. Fires once per pause. */
  onPause: (reason: 'context' | 'track') => void
  /** Context running again and the mic tracks live. */
  onResumed: () => void
  /**
   * A mic track ended; the owner rebuilds its capture graph and answers whether
   * it succeeded. A failure keeps the session paused behind "Tap to resume".
   */
  onRebuildCapture: () => Promise<boolean> | boolean
  /**
   * The AudioContext is closed and cannot be revived. The owner recreates the
   * context, player, capture graph and a new watcher; this watcher is spent.
   */
  onContextClosed: () => Promise<void> | void
  /** Foreground found the socket not open. */
  onReconnect: () => Promise<void> | void
  /**
   * `true` once when the ladder is exhausted or a rebuild fails and the owner should
   * show "Tap to resume". `false` once when that state clears after validated
   * recovery (ladder, foreground or gesture). Never `false` without a prior `true`.
   */
  onNeedsResume: (needed: boolean) => void
  /**
   * Pause state inherited from the watcher this one replaces after a closed-context
   * rebuild, so the first healthy check settles it (`onNeedsResume(false)`, `onResumed`)
   * instead of leaving the session paused.
   */
  initial?: LiveAudioLifecycleState
  resumeLadderMs?: readonly number[]
  resumeAttemptTimeoutMs?: number
  doc?: Document
  win?: Window
  nav?: Navigator
}

export interface LiveAudioLifecycleState {
  needsResume: boolean
  paused: boolean
}

export interface LiveAudioLifecycle {
  /**
   * Tap-to-resume: calls `context.resume()` synchronously, supersedes any
   * automatic ladder pass and settles the session. Overlapping taps share one
   * settlement promise.
   */
  resumeFromGesture(): Promise<boolean>
  /**
   * One single-flight pass: resume ladder, capture rebuild and the resumed
   * signal. The owner calls it once capture is owned so a context that is
   * already suspended or a track already muted/ended pauses instead of
   * silently "listening".
   */
  check(): Promise<void>
  /** Current pause state, for handing to a replacement watcher. */
  state(): LiveAudioLifecycleState
  dispose(): void
}

type LadderOutcome = 'closed' | 'exhausted' | 'running' | 'superseded'

// Safari reports 'interrupted', a value lib.dom's AudioContextState does not know.
const DOWN_STATES: ReadonlySet<string> = new Set(['interrupted', 'suspended'])

const TRACK_EVENTS = ['ended', 'mute', 'unmute'] as const

function reportFailure(error: unknown) {
  console.warn('[live-audio] lifecycle check failed', error)
}

export function watchLiveAudioLifecycle(options: LiveAudioLifecycleOptions): LiveAudioLifecycle {
  const { context, onContextClosed, onNeedsResume, onPause, onReconnect, onRebuildCapture, onResumed, socketOpen, tracks } = options
  const doc = options.doc ?? document
  const win = options.win ?? window
  const nav = options.nav ?? navigator
  const ladder = options.resumeLadderMs ?? DEFAULT_RESUME_LADDER_MS
  const attemptTimeoutMs = options.resumeAttemptTimeoutMs ?? DEFAULT_RESUME_ATTEMPT_TIMEOUT_MS

  let disposed = false
  let paused = options.initial?.paused ?? false
  let needsResume = options.initial?.needsResume ?? false
  let closedHandled = false
  let checking: Promise<void> | null = null
  // A lifecycle event that lands while a check is running; one follow-up covers any number of them.
  let recheck = false
  // A check requested while a gesture settlement runs; it is replayed once after the gesture ends.
  let gestureRecheck = false
  let rebuilding: Promise<boolean> | null = null
  let gesture: Promise<boolean> | null = null
  // Bumped by a gesture so an automatic ladder pass that is mid-flight stands down.
  let epoch = 0
  let reconnecting: Promise<void> | null = null
  let sentinel: WakeLockSentinel | null = null
  let wakeRequesting = false
  // A foreground (visible pageshow/visibilitychange) arrived while a wake-lock request was pending.
  let wakeRetry = false

  const attachedTracks = new Set<MediaStreamTrack>()
  const cancelTimers = new Set<() => void>()
  const openAttempts = new Set<() => void>()

  const contextState = (): string => context.state
  const isForeground = () => doc.visibilityState === 'visible'
  const hasEndedTrack = () => tracks().some(track => track.readyState === 'ended')
  const hasMutedTrack = () => tracks().some(track => track.muted)

  function pause(reason: 'context' | 'track') {
    if (disposed || paused) {
      return
    }

    paused = true
    onPause(reason)
  }

  // Resolves after `ms`, or immediately on dispose so a pending ladder unwinds.
  function wait(ms: number): Promise<void> {
    if (ms <= 0) {
      return Promise.resolve()
    }

    return new Promise(resolve => {
      const timer = setTimeout(done, ms)

      function done() {
        clearTimeout(timer)
        cancelTimers.delete(done)
        resolve()
      }

      cancelTimers.add(done)
    })
  }

  // Starts `context.resume()` synchronously and settles when it does, rejects or
  // the timeout elapses; a hung iOS promise must not hold the ladder.
  function attemptResume(): Promise<void> {
    const attempt = context.resume()

    return new Promise(resolve => {
      const timer = setTimeout(done, attemptTimeoutMs)

      function done() {
        clearTimeout(timer)
        cancelTimers.delete(done)
        openAttempts.delete(done)
        resolve()
      }

      cancelTimers.add(done)
      openAttempts.add(done)
      // The state is re-read after every attempt, so a rejection adds nothing.
      attempt.then(done, done)
    })
  }

  async function climbLadder(): Promise<LadderOutcome> {
    const mine = epoch

    for (const delay of ladder) {
      await wait(delay)

      if (disposed || mine !== epoch) {
        return 'superseded'
      }

      const before = contextState()

      if (before === 'closed' || before === 'running') {
        return before
      }

      await attemptResume()

      const after = contextState()

      if (disposed || mine !== epoch) {
        return 'superseded'
      }

      if (after === 'closed' || after === 'running') {
        return after
      }
    }

    return 'exhausted'
  }

  function rebuildCapture(): Promise<boolean> {
    // `.finally` always runs asynchronously, so a synchronous throw cannot clear the slot before it is set.
    rebuilding ??= (async () => onRebuildCapture())()
      .catch(error => {
        reportFailure(error)

        return false
      })
      .finally(() => {
        rebuilding = null
      })

    return rebuilding
  }

  function askForTap() {
    if (!needsResume) {
      needsResume = true
      onNeedsResume(true)
    }
  }

  // Everything awaited above can change under us, so health is re-read before
  // the session is declared resumed.
  async function settle() {
    if (hasEndedTrack()) {
      const rebuilt = await rebuildCapture()

      syncTracks()

      if (disposed) {
        return
      }

      // The context can be closed by the browser while the rebuild awaited.
      if (contextState() === 'closed') {
        await handleClosed()

        return
      }

      if (!rebuilt) {
        askForTap()

        return
      }
    }

    // Down again or a track still unhealthy: the statechange/track events drive the next pass.
    if (disposed || DOWN_STATES.has(contextState()) || contextState() === 'closed') {
      return
    }

    // A muted track is still an interruption; its unmute event finishes the resume.
    if (hasEndedTrack() || hasMutedTrack()) {
      return
    }

    if (needsResume) {
      needsResume = false
      onNeedsResume(false)
    }

    if (paused) {
      paused = false
      onResumed()
    }
  }

  async function handleClosed() {
    // The statechange, the ladder and an in-flight rebuild can all see the same closure; the owner is told once.
    if (closedHandled) {
      return
    }

    closedHandled = true
    pause('context')
    await onContextClosed()
  }

  async function runCheck() {
    syncTracks()

    const state = contextState()

    if (state === 'closed') {
      await handleClosed()

      return
    }

    const down = DOWN_STATES.has(state)

    if (down) {
      pause('context')
    } else if (hasEndedTrack() || hasMutedTrack()) {
      pause('track')
    } else if (!paused && !needsResume) {
      return
    }

    if (down) {
      const outcome = await climbLadder()

      if (disposed || outcome === 'superseded') {
        return
      }

      if (outcome === 'closed') {
        await handleClosed()

        return
      }

      if (outcome === 'exhausted') {
        askForTap()

        return
      }
    }

    await settle()
  }

  async function runChecks() {
    try {
      do {
        recheck = false
        await runCheck()
      } while (recheck && !disposed)
    } finally {
      // Cleared in the same continuation as the last `recheck` read: clearing it a microtask
      // later (a `.finally` on the caller) lets an event queue against a finished loop.
      checking = null
    }
  }

  function check(): Promise<void> {
    if (disposed) {
      return Promise.resolve()
    }

    if (gesture) {
      gestureRecheck = true

      return gesture.then(() => undefined)
    }

    if (checking) {
      recheck = true

      return checking
    }

    const running = runChecks()

    checking = running

    return running
  }

  async function settleGesture(wasDown: boolean): Promise<boolean> {
    await attemptResume()

    const state = contextState()

    if (disposed) {
      return false
    }

    if (state === 'closed') {
      await handleClosed()

      return false
    }

    if (state !== 'running') {
      pause('context')
      askForTap()

      return false
    }

    if (wasDown) {
      pause('context')
    }

    await settle()

    return !paused && !needsResume
  }

  function resumeFromGesture(): Promise<boolean> {
    if (disposed) {
      return Promise.resolve(false)
    }

    if (gesture) {
      // A second tap is a fresh activation; the settlement stays single.
      context.resume().catch(() => undefined)

      return gesture
    }

    epoch += 1

    for (const end of [...cancelTimers]) {
      end()
    }

    const wasDown = DOWN_STATES.has(contextState())

    // attemptResume starts context.resume() synchronously: iOS only honours it inside the activation.
    const settled = settleGesture(wasDown).finally(() => {
      gesture = null

      const needsFollowUp = gestureRecheck

      gestureRecheck = false

      if (needsFollowUp && !disposed) {
        void check().catch(reportFailure)
      }
    })

    gesture = settled

    return settled
  }

  function reconnectIfClosed() {
    if (socketOpen()) {
      return
    }

    reconnecting ??= (async () => onReconnect())().finally(() => {
      reconnecting = null
    })

    reconnecting.catch(reportFailure)
  }

  function foreground() {
    reconnectIfClosed()
    check().catch(reportFailure)
  }

  async function acquireWakeLock() {
    const wakeLock: WakeLock | undefined = nav.wakeLock

    if (sentinel?.released) {
      releaseSentinel(sentinel)
      sentinel = null
    }

    if (!wakeLock || sentinel || disposed || !isForeground()) {
      return
    }

    if (wakeRequesting) {
      wakeRetry = true

      return
    }

    wakeRequesting = true
    wakeRetry = false

    try {
      const next = await wakeLock.request('screen')

      // The page can hide or the sentinel be revoked while the request was pending.
      if (disposed || !isForeground() || next.released) {
        releaseSentinel(next)
      } else {
        next.addEventListener('release', onWakeRelease)
        sentinel = next
      }
    } catch {
      // Best effort: low battery, a denied policy or no support must not affect the voice session.
    } finally {
      wakeRequesting = false
    }

    // A foreground landed mid-request, possibly after the grant was discarded as hidden.
    if (wakeRetry) {
      wakeRetry = false
      await acquireWakeLock()
    }
  }

  function releaseSentinel(target: WakeLockSentinel) {
    target.removeEventListener('release', onWakeRelease)
    // Best effort: a sentinel the browser already released rejects here.
    target.release().catch(() => undefined)
  }

  function onWakeRelease() {
    sentinel = null
  }

  function onVisibilityChange() {
    if (!isForeground()) {
      return
    }

    acquireWakeLock().catch(reportFailure)
    foreground()
  }

  function onPageShow(event: Event) {
    if (isForeground()) {
      acquireWakeLock().catch(reportFailure)
    }

    // Only a bfcache restore resumes a page that was frozen; the first load is not a foreground.
    if ((event as PageTransitionEvent).persisted) {
      foreground()
    }
  }

  function onContextStateChange() {
    if (DOWN_STATES.has(contextState())) {
      pause('context')
    } else {
      // The context left the down state on its own; a hung resume() must not hold the ladder for its timeout.
      for (const end of [...openAttempts]) {
        end()
      }
    }

    check().catch(reportFailure)
  }

  function onTrackMute() {
    pause('track')
  }

  function onTrackUnmute() {
    check().catch(reportFailure)
  }

  function onTrackEnded() {
    pause('track')
    check().catch(reportFailure)
  }

  const trackHandlers: Record<(typeof TRACK_EVENTS)[number], () => void> = {
    ended: onTrackEnded,
    mute: onTrackMute,
    unmute: onTrackUnmute
  }

  // The owner swaps tracks when it rebuilds capture, so listeners follow tracks()
  // rather than the set seen at start.
  function syncTracks() {
    const current = new Set(tracks())

    for (const track of attachedTracks) {
      if (!current.has(track)) {
        detachTrack(track)
      }
    }

    for (const track of current) {
      if (!attachedTracks.has(track)) {
        attachedTracks.add(track)

        for (const type of TRACK_EVENTS) {
          track.addEventListener(type, trackHandlers[type])
        }
      }
    }
  }

  function detachTrack(track: MediaStreamTrack) {
    attachedTracks.delete(track)

    for (const type of TRACK_EVENTS) {
      track.removeEventListener(type, trackHandlers[type])
    }
  }

  function dispose() {
    if (disposed) {
      return
    }

    disposed = true
    doc.removeEventListener('visibilitychange', onVisibilityChange)
    win.removeEventListener('pageshow', onPageShow)
    context.removeEventListener('statechange', onContextStateChange)

    for (const track of [...attachedTracks]) {
      detachTrack(track)
    }

    for (const cancel of [...cancelTimers]) {
      cancel()
    }

    if (sentinel) {
      releaseSentinel(sentinel)
      sentinel = null
    }
  }

  doc.addEventListener('visibilitychange', onVisibilityChange)
  win.addEventListener('pageshow', onPageShow)
  context.addEventListener('statechange', onContextStateChange)
  syncTracks()
  acquireWakeLock().catch(reportFailure)

  return { check, dispose, resumeFromGesture, state: () => ({ needsResume, paused }) }
}
