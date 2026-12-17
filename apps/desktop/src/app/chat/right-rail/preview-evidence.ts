/**
 * PREVIEW EVIDENCE RECORDER — a plain, local walkthrough of the selected
 * Browser tab for review: still frames on a fixed cadence, the step markers the
 * user adds, and the source revision the tab was tested against.
 *
 * Privacy rules this module owns (the panel only renders them):
 * - Explicit and bounded: nothing records until the user starts it, and every
 *   recording stops itself at a frame, duration or byte cap.
 * - Account entry pauses capture and fails closed. Before AND after every
 *   frame the guest page is inspected; a visible password / one-time-code /
 *   card field, a frame the page cannot see into, a changed page address, a
 *   tab or window that is not on screen, or an inspection that does not
 *   answer cleanly all drop the frame.
 * - Settle before resuming. After any withheld frame or a page change, one
 *   clean tick passes without a capture, so a bitmap painted before the form
 *   went away (a card number, a code) never reaches the replay.
 * - Addresses keep origin and path only: query strings and fragments carry
 *   sign-in codes and tokens.
 * - Local only. Frames live in this window's memory; nothing here uploads,
 *   attaches or writes them anywhere.
 * - Cancel discards everything, including a capture still in flight.
 */

export const EVIDENCE_LIMITS = {
  intervalMs: 1_000,
  maxBytes: 48 * 1024 * 1024,
  maxDurationMs: 120_000,
  maxFrames: 120,
  maxStepLabel: 140,
  maxSteps: 50
} as const

export type EvidenceLimits = { [K in keyof typeof EVIDENCE_LIMITS]: number }

export type EvidenceStatus = 'discarded' | 'idle' | 'paused' | 'recording' | 'stopped'

export type EvidenceEndReason =
  | 'guest-gone'
  | 'left-tab'
  | 'limit-bytes'
  | 'limit-duration'
  | 'limit-frames'
  | 'stopped'

export interface EvidenceFrame {
  at: number
  dataUrl: string
  url: string
}

export interface EvidenceStep {
  at: number
  /** Index of the next frame at the time of marking (the step's first frame). */
  frame: number
  label: string
}

export interface EvidenceSnapshot {
  bytes: number
  endReason: EvidenceEndReason | null
  endedAt: number | null
  frames: readonly EvidenceFrame[]
  /** Frames withheld because the page showed account entry or could not be checked. */
  heldBack: number
  revision: null | string
  startedAt: number | null
  status: EvidenceStatus
  steps: readonly EvidenceStep[]
}

/** What the recorder needs from the selected Browser tab's guest. */
export interface EvidenceGuest {
  /** PNG data URL of the visible page. */
  capture: () => Promise<string>
  /** Runs `EVIDENCE_ACCOUNT_ENTRY_PROBE` in the page; resolves its value. */
  inspect: (code: string) => Promise<unknown>
  /** The page address right now ('' when unknown). */
  url: () => string
  /** Whether the guest is on screen right now: 'hidden' holds the frame
   *  (inactive tab, minimised window), 'gone' ends the recording (the tab's
   *  page was replaced or closed). Omitted = always shown. */
  presence?: () => EvidencePresence
}

export type EvidencePresence = 'gone' | 'hidden' | 'shown'

/**
 * Pins the guest to the `<webview>` element mounted when recording starts.
 * The pane swaps the element when it rebuilds the page, so a different (or
 * detached) element is a different guest: 'gone'. A minimised or occluded
 * window, an inactive tab layer, or a zero-size host is 'hidden'.
 */
export function withEvidencePresence(
  guest: EvidenceGuest | null,
  current: () => Element | null,
  hiddenLayer: (element: Element) => boolean,
  doc: Pick<Document, 'visibilityState'> = document
): EvidenceGuest | null {
  const pinned = current()

  if (!guest || !pinned) {
    return null
  }

  return {
    ...guest,
    presence: () => {
      if (current() !== pinned || !pinned.isConnected) {
        return 'gone'
      }

      const rect = pinned.getBoundingClientRect()

      if (doc.visibilityState !== 'visible' || rect.width <= 0 || rect.height <= 0 || hiddenLayer(pinned)) {
        return 'hidden'
      }

      return 'shown'
    }
  }
}

/** Origin + path of a page address; '' for anything unparsable. */
export function evidenceUrl(url: string): string {
  try {
    const parsed = new URL(url)

    return parsed.origin === 'null' ? `${parsed.protocol}${parsed.pathname}` : `${parsed.origin}${parsed.pathname}`
  } catch {
    return ''
  }
}

/**
 * Guest-side check, built by concatenation (no template literal) so it stays
 * a constant string. Reports whether any visible field asks for account
 * secrets, and how many visible frames the page itself cannot inspect.
 *
 * One bounded walk covers the page, every open shadow root, and every
 * readable frame at any nesting depth (frames inside frames, frames inside
 * shadow roots, shadow roots inside frames). A visible frame whose document
 * cannot be read, at any depth, counts as opaque. Past the walk's bounds
 * (roots, elements, frame depth) the answer is "sensitive": fail closed.
 * Closed shadow roots are invisible to page script and cannot be checked.
 */
export const EVIDENCE_ACCOUNT_ENTRY_PROBE =
  '(() => {' +
  'const SENSITIVE = \'input[type="password" i], input[autocomplete~="current-password" i],' +
  ' input[autocomplete~="new-password" i], input[autocomplete~="one-time-code" i], input[autocomplete^="cc-" i]\';' +
  'const FRAMES = "iframe, frame, embed, object";' +
  'const MAX_ROOTS = 500, MAX_ELEMENTS = 100000, MAX_FRAME_DEPTH = 8;' +
  'const visible = el => { const r = el.getBoundingClientRect(); const view = el.ownerDocument.defaultView;' +
  ' const s = (view || window).getComputedStyle(el);' +
  ' return r.width > 0 && r.height > 0 && s.visibility !== "hidden" && s.display !== "none" };' +
  'const blocked = { sensitive: true, opaqueFrames: 0 };' +
  'const roots = [[document, 0]];' +
  'let elements = 0, opaqueFrames = 0;' +
  'for (let i = 0; i < roots.length; i++) {' +
  ' if (roots.length > MAX_ROOTS) return blocked;' +
  ' const [root, depth] = roots[i];' +
  ' for (const el of root.querySelectorAll("*")) {' +
  '  if (++elements > MAX_ELEMENTS) return blocked;' +
  '  if (el.shadowRoot) roots.push([el.shadowRoot, depth]);' +
  '  if (el.matches(SENSITIVE) && visible(el)) return { sensitive: true, opaqueFrames };' +
  '  if (!el.matches(FRAMES) || !visible(el)) continue;' +
  '  let doc = null;' +
  '  try { doc = el.contentDocument } catch { doc = null }' +
  '  if (!doc) { opaqueFrames++; continue }' +
  '  if (depth >= MAX_FRAME_DEPTH) return blocked;' +
  '  roots.push([doc, depth + 1]) } }' +
  'return { sensitive: false, opaqueFrames, url: location.href };' +
  '})()'

/** True only for a clean answer: no account fields, no opaque frames, same page. */
export function accountEntryClear(result: unknown, expectedUrl: string): boolean {
  if (!result || typeof result !== 'object') {
    return false
  }

  const probe = result as { opaqueFrames?: unknown; sensitive?: unknown; url?: unknown }

  return (
    probe.sensitive === false && probe.opaqueFrames === 0 && typeof probe.url === 'string' && probe.url === expectedUrl
  )
}

export interface EvidenceRecorder {
  cancel: () => void
  mark: (label: string) => boolean
  snapshot: () => EvidenceSnapshot
  start: (revision: null | string) => void
  stop: (reason?: EvidenceEndReason) => void
  /** Take at most one frame; overlapping calls are ignored. */
  tick: () => Promise<void>
}

export function createEvidenceRecorder(options: {
  guest: EvidenceGuest
  limits?: Partial<EvidenceLimits>
  now?: () => number
  onChange?: (snapshot: EvidenceSnapshot) => void
}): EvidenceRecorder {
  const limits = { ...EVIDENCE_LIMITS, ...options.limits }
  const now = options.now ?? Date.now
  let frames: EvidenceFrame[] = []
  let steps: EvidenceStep[] = []
  let bytes = 0
  let heldBack = 0
  let status: EvidenceStatus = 'idle'
  let revision: null | string = null
  let startedAt: null | number = null
  let endedAt: null | number = null
  let endReason: EvidenceEndReason | null = null
  // Bumped by start/stop/cancel so a capture that resolves later is dropped.
  let generation = 0
  let inFlight = false
  // Set after a withheld frame or a page change: the next clean tick only re-arms.
  let settle = false
  let lastUrl = ''

  const snapshot = (): EvidenceSnapshot => ({
    bytes,
    endReason,
    endedAt,
    frames,
    heldBack,
    revision,
    startedAt,
    status,
    steps
  })

  const changed = () => options.onChange?.(snapshot())
  const live = () => status === 'recording' || status === 'paused'

  const stop = (reason: EvidenceEndReason = 'stopped') => {
    if (!live()) {
      return
    }

    generation++
    status = 'stopped'
    endedAt = now()
    endReason = reason
    changed()
  }

  const clearForAccountEntry = async (url: string): Promise<boolean> => {
    try {
      return accountEntryClear(await options.guest.inspect(EVIDENCE_ACCOUNT_ENTRY_PROBE), url)
    } catch {
      return false
    }
  }

  const presence = (): EvidencePresence => {
    try {
      return options.guest.presence?.() ?? 'shown'
    } catch {
      return 'gone'
    }
  }

  const hold = (counted: boolean) => {
    if (counted) {
      heldBack++
    }

    settle = true
    status = 'paused'
    changed()
  }

  const captureVisibleFrame = async (ticket: number, url: string): Promise<string | null> => {
    let dataUrl: string | null

    try {
      dataUrl = await options.guest.capture()
    } catch {
      if (ticket === generation) {
        stop('guest-gone')
      }

      return null
    }

    // Navigation, tab switches and cancellation can race both asynchronous reads.
    const stillVisible = () => ticket === generation && options.guest.url() === url && presence() === 'shown'

    if (!dataUrl || !stillVisible() || !(await clearForAccountEntry(url))) {
      return null
    }

    return stillVisible() ? dataUrl : null
  }

  const tick = async () => {
    if (!live() || inFlight) {
      return
    }

    if (startedAt !== null && now() - startedAt >= limits.maxDurationMs) {
      return stop('limit-duration')
    }

    const ticket = generation
    const url = options.guest.url()
    const seen = presence()

    if (seen === 'gone') {
      return stop('guest-gone')
    }

    if (seen === 'hidden') {
      return hold(true)
    }

    inFlight = true

    try {
      const pageChanged = Boolean(lastUrl) && url !== lastUrl
      lastUrl = url
      let dataUrl: null | string = null

      if (url && (await clearForAccountEntry(url)) && ticket === generation) {
        if (settle || pageChanged) {
          // Clean now, but the last paint may predate it: capture next tick.
          settle = false

          return
        }

        dataUrl = await captureVisibleFrame(ticket, url)
      }

      if (ticket !== generation) {
        return
      }

      if (!dataUrl) {
        return hold(true)
      }

      if (bytes + dataUrl.length > limits.maxBytes) {
        return stop('limit-bytes')
      }

      frames = [...frames, { at: now(), dataUrl, url: evidenceUrl(url) }]
      bytes += dataUrl.length
      status = 'recording'

      if (frames.length >= limits.maxFrames) {
        return stop('limit-frames')
      }

      changed()
    } finally {
      if (ticket === generation || !live()) {
        inFlight = false
      }
    }
  }

  return {
    cancel: () => {
      generation++
      inFlight = false
      settle = false
      lastUrl = ''
      frames = []
      steps = []
      bytes = 0
      heldBack = 0
      revision = null
      startedAt = null
      endedAt = null
      endReason = null
      status = 'discarded'
      changed()
    },
    mark: label => {
      const text = label.trim().slice(0, limits.maxStepLabel)

      if (!live() || !text || steps.length >= limits.maxSteps) {
        return false
      }

      steps = [...steps, { at: now(), frame: frames.length, label: text }]
      changed()

      return true
    },
    snapshot,
    start: nextRevision => {
      generation++
      inFlight = false
      settle = false
      lastUrl = ''
      frames = []
      steps = []
      bytes = 0
      heldBack = 0
      revision = nextRevision
      startedAt = now()
      endedAt = null
      endReason = null
      status = 'recording'
      changed()
    },
    stop,
    tick
  }
}
