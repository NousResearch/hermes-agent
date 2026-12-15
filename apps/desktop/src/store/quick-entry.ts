/**
 * Quick Entry (renderer side) — the mini composer's own state, and the
 * primary window's bridge back into the real prompt-submit path.
 *
 * The quick window carries NO gateway connection: it hands its text to the main
 * process, which forwards it to the primary renderer, which sends it through the
 * SAME `submitText` the normal composer uses (see
 * app/contrib/hooks/use-quick-entry-bridge). There is no second submit path and
 * no new gateway RPC.
 *
 * The device-local preference (enabled + shortcut) is authoritative in the MAIN
 * process — it owns the OS registration and must restore it on a cold launch
 * without the renderer ever visiting Settings. This module treats what the
 * bridge returns as the truth and caches it for the settings UI, same authority
 * split as keep-awake.
 */

import { atom } from 'nanostores'

export interface QuickEntryState {
  enabled: boolean
  /** null before the first read; the settings row shows a skeleton until then. */
  registered: boolean | null
  /** Why the OS shortcut isn't live: taken by another app, or unusable. */
  error: null | QuickEntryRegistrationError
  shortcut: string
}

export type QuickEntryRegistrationError = 'invalid' | 'taken'

export interface QuickEntryStatus {
  enabled: boolean
  error: null | QuickEntryRegistrationError
  registered: boolean
  shortcut: string
}

export const QUICK_ENTRY_DEFAULT_SHORTCUT = 'CommandOrControl+Shift+Space'

export const $quickEntry = atom<QuickEntryState>({
  enabled: true,
  error: null,
  registered: null,
  shortcut: QUICK_ENTRY_DEFAULT_SHORTCUT
})

function applyStatus(status: QuickEntryStatus | undefined): void {
  if (!status) {
    return
  }

  $quickEntry.set({
    enabled: status.enabled === true,
    error: status.error ?? null,
    registered: status.registered === true,
    shortcut: typeof status.shortcut === 'string' && status.shortcut ? status.shortcut : QUICK_ENTRY_DEFAULT_SHORTCUT
  })
}

type QuickEntryBridge = NonNullable<Window['hermesDesktop']['quickEntry']>

/** The shell's Quick Entry settings call, or undefined where there is none
 *  (outside Electron, the Webapp's bridge). */
function quickEntrySettingsCall<K extends 'getSettings' | 'setSettings'>(name: K): QuickEntryBridge[K] | undefined {
  const call = typeof window === 'undefined' ? undefined : window.hermesDesktop?.quickEntry?.[name]

  return typeof call === 'function' ? call : undefined
}

/** True when the shell exposes the Quick Entry capability (desktop only). */
export function canUseQuickEntry(): boolean {
  return quickEntrySettingsCall('getSettings') !== undefined
}

/** Read the live registration state into the store (Settings mount). */
export async function loadQuickEntrySettings(): Promise<void> {
  const getSettings = quickEntrySettingsCall('getSettings')

  if (!getSettings) {
    return
  }

  try {
    applyStatus(await getSettings())
  } catch {
    // A failed read leaves the store as-is; the row keeps its last known copy.
  }
}

/**
 * Write a preference and adopt whatever the main process reports back — a
 * rejected shortcut or an already-taken chord comes back as an error state
 * instead of a silently-lost setting.
 */
export async function saveQuickEntrySettings(patch: { enabled?: boolean; shortcut?: string }): Promise<void> {
  const setSettings = quickEntrySettingsCall('setSettings')

  if (!setSettings) {
    return
  }

  // Optimistic: paint the intent immediately, then let the authoritative reply
  // (which knows whether the OS accepted it) get the last word.
  const previous = $quickEntry.get()
  $quickEntry.set({ ...previous, ...patch, registered: previous.registered })

  try {
    applyStatus(await setSettings(patch))
  } catch {
    $quickEntry.set(previous)
  }
}

// ── Quick window submit state machine ───────────────────────────────────────

/** A recent session the quick window can target (pushed by the primary). */
export interface QuickEntrySessionOption {
  id: string
  title: string
}

/** Send into whatever chat the main window currently has in front. */
export const QUICK_TARGET_CURRENT = 'current'
/** Start a brand-new session for this prompt. */
export const QUICK_TARGET_NEW = 'new'

/**
 * The primary renderer's push into the quick window: is the gateway usable, and
 * which recent sessions can be targeted. The quick window has NO gateway of its
 * own, so this pushed copy is its only view of backend truth — it starts
 * disconnected (input disabled) until the first push proves otherwise.
 */
export interface QuickEntryStatePush {
  locale?: string
  connected: boolean
  /** The chat in front of the primary window right now. */
  current?: null | QuickEntryRecipient
  sessions: QuickEntrySessionOption[]
}

/** Exactly which chat a staged file goes to: the stored chat in front, the
 *  machine (gateway connection) serving it and the agent (profile). */
export interface QuickEntryRecipient {
  agent: string
  /** Stored (or runtime, before the first save) session id; null = new draft. */
  chat: null | string
  machine: string
  machineLabel?: string
  title?: string
}

export function sameQuickEntryRecipient(a: null | QuickEntryRecipient | undefined, b: null | QuickEntryRecipient | undefined) {
  return !!a && !!b && a.chat === b.chat && a.machine === b.machine && a.agent === b.agent
}

/** "Chat title · agent · machine" for the recipient line and errors. */
export function quickEntryRecipientName(recipient: QuickEntryRecipient, untitled: string) {
  return [recipient.title || untitled, recipient.agent, recipient.machineLabel || recipient.machine].join(' · ')
}

/** Validate an untrusted recipient (IPC wire) into the typed shape, or null. */
export function parseQuickEntryRecipient(raw: unknown): null | QuickEntryRecipient {
  const r = typeof raw === 'object' && raw !== null ? (raw as Record<string, unknown>) : null

  if (!r || typeof r.agent !== 'string' || typeof r.machine !== 'string' || (r.chat !== null && typeof r.chat !== 'string')) {
    return null
  }

  return {
    agent: r.agent,
    chat: r.chat,
    machine: r.machine,
    ...(typeof r.machineLabel === 'string' ? { machineLabel: r.machineLabel } : {}),
    ...(typeof r.title === 'string' ? { title: r.title } : {})
  }
}

/** A window image main captured for this Quick Entry and resolved at submit. */
export interface QuickEntryWindowImage {
  label: string
  path: string
}

/** The picked window as Quick Entry shows it before sending. */
export interface QuickEntryWindowAttachment {
  /** Main's single-use, owner-bound handle; never a path. */
  id: string
  label: string
  preview: string
}

/** A file dropped on Quick Entry: main holds the local path behind this
 *  handle, and nothing is uploaded until the user sends. */
export interface QuickEntryFileAttachment {
  id: string
  label: string
}

/** What a quick-window submit carries back to the primary renderer. */
export interface QuickEntrySubmitPayload {
  /** QUICK_TARGET_CURRENT, QUICK_TARGET_NEW, or a stored session id. */
  target: string
  text: string
  /** Quick window → main: the reviewed window capture to send with the text. */
  windowAttachment?: string
  /** Quick window → main: handles of the staged files to send with the text. */
  fileAttachments?: string[]
  /** Main → primary renderer: that capture, resolved by main. */
  image?: QuickEntryWindowImage
  /** Main → primary renderer: the staged files, re-checked on disk by main. */
  files?: QuickEntryWindowImage[]
  /** The chat the files were pinned to at drop; the primary refuses the send
   *  when a different chat, machine or agent is in front now. */
  recipient?: QuickEntryRecipient
}

export interface QuickEntrySubmitResult {
  correlationId?: string
  ok: boolean
  code?: string
  message?: string
  /** Labels of staged files that were gone from disk at send. */
  missing?: string[]
  retryable?: boolean
  sessionId?: string | null
  runtimeSessionId?: string | null
}

/**
 * The quick window's own composer state. Deliberately a tiny pure reducer: the
 * behavior that would actually break a user — an empty submit must not send but
 * must still not hide the window, a real submit clears the draft AND hides, a
 * double-fire while already submitting must not send twice, and a dead gateway
 * must disable sending entirely — is the part worth proving, and none of it
 * needs React or Electron.
 */
export interface QuickComposerState {
  /** Last pushed gateway truth. False (the initial value) disables submit. */
  connected: boolean
  /** Latest pushed chat in front of the primary window. */
  current: null | QuickEntryRecipient
  draft: string
  /** Files staged locally for the next send; they stay until it succeeds. */
  files: QuickEntryFileAttachment[]
  /** Bumped every time the surface is cleared (dismiss, blur, fresh summon),
   *  so a file stage still resolving from an earlier summon is refused. */
  generation: number
  /** Drops of this generation still being staged in main. Send waits for
   *  them, so Enter can never go out with only part of a drop. */
  staging: number
  /** Recent sessions the picker offers, pushed by the primary renderer. */
  sessions: QuickEntrySessionOption[]
  /** True between a send and its acknowledgement. Blocks a double-send. */
  submitting: boolean
  /** Inline delivery failure retained with the draft until retry. */
  error: null | string
  /** Local correlation for ignoring an acknowledgement from an older submit. */
  pendingSubmitId: number | null
  /** Text of the in-flight submit, kept so a late failure can restore it. */
  lastSubmitText: string
  /** A failure whose generation no longer owns the window. The next summon
   *  restores this text instead of silently dropping the prompt. */
  orphanedFailure: null | { message: string; text: string }
  /** A submit whose outcome is UNKNOWN (relay timeout): the backend may still
   *  have accepted it. Kept so a late acknowledgement can reconcile, and never
   *  presented as retryable until non-acceptance is proven. */
  unknownSubmitId: number | null
  unknownCorrelationId?: string
  /** The chat staged files were pinned to when the first one was dropped. */
  recipient: null | QuickEntryRecipient
  /** Where a submit lands: current / new / a stored session id. */
  target: string
  /** Whether the window should be visible. False asks the shell to hide. */
  visible: boolean
  /** A window capture the user reviewed; it goes with the next submit only. */
  window: null | QuickEntryWindowAttachment
  /** The last submit carried a capture. Main spends it on receipt, so a failed
   *  send cannot reuse it: the surface asks to attach the window again. */
  windowSpent: boolean
}

export type QuickComposerEvent =
  | { type: 'blur' }
  | { type: 'dismiss' }
  | { type: 'edit'; draft: string }
  | { type: 'shown' }
  | { type: 'state'; connected: boolean; current?: null | QuickEntryRecipient; sessions: QuickEntrySessionOption[] }
  | { type: 'submit'; submitId?: number }
  | { type: 'submit-error'; message: string; submitId: number }
  | { correlationId?: string; message: string; submitId: number; type: 'submit-unknown' }
  | { correlationId?: string; message: string; ok: boolean; type: 'late-result'; uncertain?: boolean }
  | { type: 'submit-ok'; submitId: number }
  | { type: 'target'; target: string }
  | { type: 'window'; window: null | QuickEntryWindowAttachment }
  | { type: 'file'; file: QuickEntryFileAttachment; generation?: number }
  | { type: 'file-remove'; id: string }
  | { delta: 1 | -1; generation: number; type: 'staging' }

export function isQuickEntryUnconfirmed(result: QuickEntrySubmitResult) {
  return result.code === 'timeout' || result.code === 'delivery-unknown' ||
    (result.retryable === false && (result.code === 'submit-failed' || result.code === 'submit-identity-mismatch'))
}

/**
 * Map a relay result to the composer event that reconciles it. A timeout is an
 * UNKNOWN outcome — the prompt may already be accepted — so it must never be
 * mapped to a retryable failure.
 */
export function quickEntryResultEvent(result: QuickEntrySubmitResult, submitId: number): QuickComposerEvent {
  if (result.ok) {
    return { submitId, type: 'submit-ok' }
  }

  if (isQuickEntryUnconfirmed(result)) {
    return {
      correlationId: result.correlationId,
      message: result.message || 'Hermes has not confirmed the prompt yet — it may still be delivered.',
      submitId,
      type: 'submit-unknown'
    }
  }

  return {
    message: result.message || 'Quick Entry could not deliver the prompt.',
    submitId,
    type: 'submit-error'
  }
}

export interface QuickComposerTransition {
  /** Payload to send through the real prompt-submit path, or null for none. */
  send: null | QuickEntrySubmitPayload
  state: QuickComposerState
}

export const initialQuickComposerState: QuickComposerState = {
  // Disconnected until the primary renderer's first push proves otherwise — a
  // capture window that accepts text it can never deliver is a lie.
  connected: false,
  current: null,
  draft: '',
  error: null,
  files: [],
  generation: 0,
  lastSubmitText: '',
  orphanedFailure: null,
  pendingSubmitId: null,
  recipient: null,
  sessions: [],
  staging: 0,
  submitting: false,
  target: QUICK_TARGET_CURRENT,
  unknownSubmitId: null,
  visible: true,
  window: null,
  windowSpent: false
}

// Blur while awaiting delivery keeps this generation. If its rejection arrives
// while hidden, the next summon must still show the text and spent-image hint.
// A normal dismissal clears both the draft and error, so it cannot resurrect one.
function ownsDraft(state: QuickComposerState) {
  return state.submitting || state.unknownSubmitId !== null || (state.error !== null && state.draft !== '' && !state.window)
}

/** A send is in flight or its outcome is unknown: the draft is read-only. */
export function quickEntryBusy(state: QuickComposerState) {
  return state.submitting || state.unknownSubmitId !== null
}

/** The target picker is locked offline, while busy, and while a window capture
 *  or staged files are pinned to the chat in front. */
export function quickTargetLocked(state: QuickComposerState) {
  return !state.connected || state.window !== null || state.files.length > 0 || quickEntryBusy(state)
}

/** A drop may only stage while "Current chat" is the chosen destination and
 *  the primary has said which chat that is: a drop never changes the target. */
export function quickEntryCanStageFile(state: QuickComposerState) {
  return state.connected && state.target === QUICK_TARGET_CURRENT && state.current !== null && !quickEntryBusy(state)
}

export function quickTargetAvailable(target: string, sessions: QuickEntrySessionOption[]) {
  return target === QUICK_TARGET_CURRENT || target === QUICK_TARGET_NEW || sessions.some(session => session.id === target)
}

function canSubmitQuickDraft(state: QuickComposerState, text: string) {
  return Boolean(text) && state.connected && quickTargetAvailable(state.target, state.sessions) &&
    state.unknownSubmitId === null && state.staging === 0 && (!state.submitting || text !== state.lastSubmitText)
}

export function quickComposerReducer(state: QuickComposerState, event: QuickComposerEvent): QuickComposerTransition {
  switch (event.type) {
    case 'blur':
    case 'dismiss': {
      // Escape / focus loss discards a surface with nothing unresolved. A submit
      // already handed to main keeps its correlation and draft: the promise
      // still resolves, and a late failure must be able to restore the text.
      const unresolved = state.submitting || (event.type === 'blur' && state.unknownSubmitId !== null)

      return {
        send: null,
        state: unresolved
          ? { ...state, visible: false }
          : {
              ...state,
              draft: '',
              error: null,
              files: [],
              generation: state.generation + 1,
              lastSubmitText: '',
              orphanedFailure: null,
              pendingSubmitId: null,
              recipient: null,
              staging: 0,
              submitting: false,
              target: QUICK_TARGET_CURRENT,
              unknownSubmitId: null,
              visible: false,
              window: null,
              windowSpent: false
            }
      }
    }

    case 'edit': {
      return { send: null, state: { ...state, draft: event.draft } }
    }

    case 'shown': {
      // Re-summoned. With a submit unresolved the window reconnects to the SAME
      // generation and shows the text still being delivered. Otherwise the
      // surface is fresh — except that a failure whose generation lost the
      // window hands its text back rather than dropping it.
      if (ownsDraft(state)) {
        return { send: null, state: { ...state, visible: true } }
      }

      return {
        send: null,
        state: {
          ...state,
          draft: state.orphanedFailure?.text ?? '',
          error: state.orphanedFailure?.message ?? null,
          files: [],
          generation: state.generation + 1,
          lastSubmitText: '',
          orphanedFailure: null,
          pendingSubmitId: null,
          recipient: null,
          staging: 0,
          submitting: false,
          target: QUICK_TARGET_CURRENT,
          unknownSubmitId: null,
          visible: true,
          window: null,
          windowSpent: false
        }
      }
    }

    case 'state': {
      return { send: null, state: adoptStatePush(state, event) }
    }

    case 'submit': {
      const text = state.draft.trim()

      // Nothing to send — or nowhere to send it (gateway down): stay open and
      // keep the draft so a stray Enter can't make the text vanish. Re-entering
      // changed text supersedes the pending generation; an unknown outcome never
      // invites a second delivery attempt.
      if (!canSubmitQuickDraft(state, text)) {
        return { send: null, state }
      }

      return {
        send: submitPayload(state, text),
        // Wait for main's result before clearing or hiding the capture window (#85590).
        state: {
          ...state,
          error: null,
          // If changed text supersedes an unresolved generation, retain the
          // older prompt: its late failure must hand that text back later.
          lastSubmitText: state.submitting ? state.lastSubmitText : text,
          pendingSubmitId: event.submitId ?? null,
          submitting: true,
          window: null,
          windowSpent: state.window !== null
        }
      }
    }

    case 'submit-ok': {
      // The owning generation — or a submit whose outcome was unknown — clears
      // the surface. A late success for a superseded generation is still good
      // news, but it must not wipe the draft the window now owns.
      const owner = state.pendingSubmitId === event.submitId || state.unknownSubmitId === event.submitId

      return event.submitId > 0 && owner
        ? {
            send: null,
            state: {
              ...state,
              draft: '',
              error: null,
              files: [],
              lastSubmitText: '',
              // A successful newer generation does not erase an older
              // generation's already-recorded late failure.
              orphanedFailure: state.orphanedFailure,
              pendingSubmitId: null,
              recipient: null,
              submitting: false,
              unknownSubmitId: null,
              visible: false,
              window: null,
              windowSpent: false
            }
          }
        : { send: null, state }
    }

    case 'submit-unknown': {
      if (event.submitId <= 0 || state.pendingSubmitId !== event.submitId) {
        return { send: null, state }
      }

      // Delivery is UNCONFIRMED, not failed: keep the draft, keep the
      // correlation, and never present this as retryable.
      return {
        send: null,
        state: {
          ...state,
          error: event.message,
          pendingSubmitId: null,
          submitting: false,
          unknownSubmitId: event.submitId,
          unknownCorrelationId: event.correlationId,
          visible: true
        }
      }
    }

    case 'late-result': {
      return reconcileLateResult(state, event)
    }

    case 'submit-error': {
      if (event.submitId > 0 && state.pendingSubmitId === event.submitId) {
        return {
          send: null,
          state: {
            ...state,
            error: event.message,
            lastSubmitText: '',
            pendingSubmitId: null,
            submitting: false,
            visible: true
          }
        }
      }

      if (event.submitId > 0 && state.unknownSubmitId === event.submitId) {
        // Non-acceptance is now proven: drop the unknown correlation so a
        // retry is legitimate, and keep the text.
        return {
          send: null,
          state: { ...state, error: event.message, lastSubmitText: '', unknownSubmitId: null }
        }
      }

      // Late failure whose generation no longer owns the window: keep the text
      // for the next summon and surface the message now if nothing else has.
      return {
        send: null,
        state: {
          ...state,
          error: state.error ?? event.message,
          orphanedFailure: state.lastSubmitText
            ? { message: event.message, text: state.lastSubmitText }
            : state.orphanedFailure,
          lastSubmitText: ''
        }
      }
    }

    default: {
      return { send: null, state: pickReducer(state, event) }
    }
  }
}

// A reconnect must not redirect a retry to a different chat. Keep the original
// selection until it returns or the user explicitly changes it.
function adoptStatePush(
  state: QuickComposerState,
  event: Extract<QuickComposerEvent, { type: 'state' }>
): QuickComposerState {
  const keepTarget = ownsDraft(state) || (event.connected && quickTargetAvailable(state.target, event.sessions))

  return {
    ...state,
    connected: event.connected,
    current: event.current ?? null,
    sessions: event.sessions,
    target: keepTarget ? state.target : QUICK_TARGET_CURRENT
  }
}

// Only a matching timeout owns this surface. Reuse the normal result transitions
// so a stale or ambiguous acknowledgement cannot turn into permission to retry.
function reconcileLateResult(
  state: QuickComposerState,
  event: Extract<QuickComposerEvent, { type: 'late-result' }>
): QuickComposerTransition {
  const submitId = state.unknownSubmitId
  if (submitId === null || event.correlationId !== state.unknownCorrelationId) {
    return { send: null, state }
  }
  if (event.uncertain) {
    return { send: null, state: { ...state, error: event.message } }
  }

  return quickComposerReducer(
    { ...state, unknownCorrelationId: undefined },
    event.ok ? { type: 'submit-ok', submitId } : { type: 'submit-error', message: event.message, submitId }
  )
}

// A window capture goes to the chat in front, so the target is pinned there
// while one is attached, and the capture rides the next submit only.
function pickReducer(state: QuickComposerState, event: QuickComposerEvent): QuickComposerState {
  // Staged files go to the chat in front, pinned (chat, machine, agent) at the
  // first drop. A drop never moves a destination the user picked: with any
  // other target selected it is refused, and the picker locks while files stay.
  if (event.type === 'file') {
    const stale = event.generation !== undefined && event.generation !== state.generation

    if (stale || !quickEntryCanStageFile(state) || state.files.some(file => file.id === event.file.id)) {
      return state
    }

    return { ...state, error: null, files: [...state.files, event.file], recipient: state.recipient ?? state.current }
  }

  if (event.type === 'staging') {
    return event.generation === state.generation
      ? { ...state, staging: Math.max(0, state.staging + event.delta) }
      : state
  }

  if (event.type === 'file-remove') {
    const files = state.files.filter(file => file.id !== event.id)

    return { ...state, files, recipient: files.length ? state.recipient : null }
  }

  if (event.type === 'window') {
    return {
      ...state,
      target: event.window ? QUICK_TARGET_CURRENT : state.target,
      window: event.window,
      windowSpent: false
    }
  }

  return event.type === 'target' && !state.window && !state.files.length ? { ...state, target: event.target } : state
}

function submitPayload(state: QuickComposerState, text: string): QuickEntrySubmitPayload {
  const files = state.files.length
    ? { fileAttachments: state.files.map(file => file.id), ...(state.recipient ? { recipient: state.recipient } : {}) }
    : {}

  return state.window
    ? { ...files, target: QUICK_TARGET_CURRENT, text, windowAttachment: state.window.id }
    : state.files.length
      ? { ...files, target: QUICK_TARGET_CURRENT, text }
      : { target: state.target, text }
}

// ── Primary-renderer bridge ────────────────────────────────────────────────

let submitHandler: ((payload: QuickEntrySubmitPayload & { correlationId: string }) => void) | null = null
let unsubscribeSubmit: (() => void) | null = null

/**
 * Register the handler that turns a quick-window submit into a real send. The
 * primary window routes it by target: current chat → `submitText`, a stored
 * session id → resume + submit, new → fresh draft + submit.
 */
export function setQuickEntrySubmitHandler(
  fn: ((payload: QuickEntrySubmitPayload & { correlationId: string }) => void) | null
): void {
  submitHandler = fn
}

function normalizeSubmitPayload(raw: unknown): null | QuickEntrySubmitPayload {
  // Tolerate the v1 bare-string wire shape (an older quick window after a
  // partial update) by treating it as "send to the current chat".
  if (typeof raw === 'string') {
    return raw.trim() ? { target: QUICK_TARGET_CURRENT, text: raw } : null
  }

  if (!raw || typeof raw !== 'object') {
    return null
  }

  const record = raw as Record<string, unknown>
  const text = typeof record.text === 'string' ? record.text : ''

  if (!text.trim()) {
    return null
  }

  const image = record.image as Partial<QuickEntryWindowImage> | null | undefined
  const recipient = parseQuickEntryRecipient(record.recipient)
  const files = Array.isArray(record.files)
    ? (record.files as Partial<QuickEntryWindowImage>[]).filter(
        (file): file is QuickEntryWindowImage => typeof file?.path === 'string' && !!file.path && typeof file.label === 'string'
      )
    : []

  return {
    target: typeof record.target === 'string' && record.target ? record.target : QUICK_TARGET_CURRENT,
    text,
    ...(typeof image?.path === 'string' && image.path && typeof image.label === 'string'
      ? { image: { label: image.label, path: image.path } }
      : {}),
    ...(files.length ? { files } : {}),
    ...(recipient ? { recipient } : {})
  }
}

/**
 * Wire the quick-window → primary-renderer submit channel once. Returns a
 * disposer. Idempotent — a second call while wired is a no-op.
 */
export function initQuickEntryBridge(): () => void {
  const api = typeof window === 'undefined' ? undefined : window.hermesDesktop?.quickEntry

  if (!api?.onSubmit || unsubscribeSubmit) {
    return () => {}
  }

  unsubscribeSubmit = api.onSubmit(raw => {
    const payload = normalizeSubmitPayload(raw)

    if (payload && typeof raw === 'object' && raw !== null) {
      const correlationId = (raw as unknown as Record<string, unknown>).correlationId

      if (typeof correlationId === 'string') {
        submitHandler?.({ ...payload, correlationId })
      }
    }
  })

  return () => {
    unsubscribeSubmit?.()
    unsubscribeSubmit = null
  }
}
