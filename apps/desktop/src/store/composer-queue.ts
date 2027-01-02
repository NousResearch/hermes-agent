import { randomUuid, SLASH_COMMAND_RE } from '@hermes/shared'
import { atom } from 'nanostores'

import { translateNow } from '@/i18n'

import {
  type ComposerAttachment,
  draftHasTerminalChips,
  freshDraftScope,
  isFreshDraftScope,
  revokeAttachmentPreviewUrls,
  revokeDiscardedAttachmentPreviews
} from './composer'
import { connectionWire } from './connection-wire'
import { draftedSession } from './drafted-sessions'
import { dismissNotification, notify } from './notifications'
import type { ReplyTarget } from './reply-target'
import { $connection } from './session'
import { knownOwnerForSession } from './session-states'

/** The owner's connection admits queued input, attachments and rewinds when it negotiated the
 *  canonical session wire, local or remote; a legacy peer's queue stays in the renderer. */
export function serverOwnsComposerQueue(sessionId: string | null | undefined): boolean {
  const owner = knownOwnerForSession(sessionId)
  const route = owner && typeof owner === 'object' ? owner : null
  const connection = $connection.get()
  const wire = connectionWire(route ?? connection)

  if (wire) { return wire === 'canonical' }

  // Before the owner's socket is ready: a local owner is a native dial, and so is a window whose
  // own socket carries the native-dial marker.
  if (route?.mode === 'local') { return true }

  if (route && route.connectionId !== connection?.connectionId) { return false }

  return Boolean(connection?.wsUrl && new URL(connection.wsUrl).searchParams.has('native_dial'))
}

export interface RemoveQueuedPromptOptions {
  /**
   * When true, leave blob: preview URLs alive because submit/optimistic now
   * owns the snapshot (drain handoff). Default false = entry discarded.
   */
  retainPreviewUrls?: boolean
}

export interface QueuedPromptEntry {
  id: string
  serverStatus?: string
  /** Owner check window translated once to this viewer's clock. Expiry never releases the hold. */
  detachedHold?: { deadline: number; duration: number; firstDetectedAt: number }
  /** The queued-row verbs the owner serves for a server row (`steer`, `replace`, `send_next`); none from an
   *  owner that predates them. Projected from the pending snapshot, never set locally. */
  serverControls?: string[]
  /** The owner queued this itself (a background-process result, a plugin or bot wake): not the user's words. */
  automatic?: boolean
  text: string
  /** What the queue panel and the sent bubble show, when it differs from the
   *  text the agent receives. A queued `/skill` invocation carries the whole
   *  expanded skill body as `text` — the UI shows the invocation instead.
   *  A queued `@terminal:` chip keeps the chip form here (and in `text`); the
   *  fenced selection payload lives only in the runtime map. */
  displayText?: string
  /** A hidden note (a setup line for the model) parked while the turn ran. The panel
   *  shows a neutral label and the drain submits it hidden again. */
  displayKind?: 'hidden'
  /** Opaque backend reference for a generated resume, resolved only when this turn drains. */
  goalResume?: string
  /** Consecutive auto-drain attempts that rejected this entry, persisted with
   *  the queue so a restart does not replay the whole retry ladder (and its
   *  exhaustion notice) for a session that is just as dead as before (#98015).
   *  A user gesture — manual send, redirect, queueing a fresh prompt — clears
   *  it, exactly like the composer's in-process counter. */
  drainFailures?: number
  /** Its last send may have arrived on a machine too old to recognise a repeat: only the user sends it again. */
  deliveryUnknown?: boolean
  /** A spoken request that failed (always with `deliveryUnknown`): only the user's Send sends it, and a Send that
   *  fails leaves it here. `unconfirmed`: Hermes may already have it. */
  undelivered?: 'not_sent' | 'unconfirmed'
  /** The submission id a local entry drains under once its words or attachments were edited (else
   *  `id`). The first drain may already be admitted with its ack lost: under that id the edit would
   *  read as the original's retry and settle as delivered without ever running. */
  submissionId?: string
  /** On a batch head: the members' submission ids (head first) its first send went out with. A retry
   *  whose ack was lost resends that exact batch, so an entry queued after it never changes it. */
  drainBatch?: string[]
  interruptTurn?: boolean
  /** The message this queued prompt replies to; sent as `reply_to` when it drains. */
  replyTo?: ReplyTarget
  attachments: ComposerAttachment[]
  queuedAt: number
}

/** The `submission_id` a queued entry is sent (and matched against the owner's admissions) under. */
export const queuedSubmissionId = (entry: Pick<QueuedPromptEntry, 'id' | 'submissionId'>): string =>
  entry.submissionId ?? entry.id

export interface EnqueueQueuedPromptPayload {
  interruptTurn?: boolean
  /** Stable id to reuse (a canonical submission id), else one is minted. */
  id?: string
  text: string
  attachments: ComposerAttachment[]
  displayText?: string
  displayKind?: 'hidden'
  /** Opaque backend reference for a generated resume, resolved only when this turn drains. */
  goalResume?: string
  /** Quote-reply target captured when the draft was queued (HADESK-838). */
  replyTo?: ReplyTarget
  /** Fenced `@terminal` transport. Runtime-only; never written to localStorage. */
  frozenTransport?: string
}

export type ResolvedQueuedPromptTransport =
  { ok: true; transportText: string; displayText?: string } | { ok: false; reason: 'missing-terminal-payload' }

/**
 * Frozen terminal transport for queued entries, keyed by stable `queuedPromptId`.
 * Memory-only on purpose: persisting selection CONTENTS in
 * `hermes.desktop.composerQueue.v1` would survive renderer restart as stale
 * secrets-adjacent terminal output, and label reuse after reload cannot
 * reconstruct the original pane (#77078).
 */
const frozenQueuedTransportById = new Map<string, string>()

export const getFrozenQueuedTransport = (id: string): string | undefined => frozenQueuedTransportById.get(id)

export const setFrozenQueuedTransport = (id: string, transportText: string): void => {
  const trimmed = transportText.trim()

  if (!trimmed) {
    frozenQueuedTransportById.delete(id)

    return
  }

  frozenQueuedTransportById.set(id, trimmed)
}

export const clearFrozenQueuedTransport = (id: string): void => {
  frozenQueuedTransportById.delete(id)
}

export const resetFrozenQueuedTransportsForTests = (): void => {
  frozenQueuedTransportById.clear()
}

export const queuedEntryHasTerminalChips = (entry: Pick<QueuedPromptEntry, 'displayText' | 'text'>): boolean =>
  draftHasTerminalChips(entry.displayText ?? '') || draftHasTerminalChips(entry.text)

export const resolveQueuedPromptTransport = (entry: QueuedPromptEntry): ResolvedQueuedPromptTransport => {
  if (!queuedEntryHasTerminalChips(entry)) {
    return {
      ok: true,
      transportText: entry.text,
      ...(entry.displayText ? { displayText: entry.displayText } : {})
    }
  }

  const frozen = frozenQueuedTransportById.get(entry.id)?.trim()

  if (!frozen) {
    return { ok: false, reason: 'missing-terminal-payload' }
  }

  const chipText = entry.displayText ?? entry.text

  return { ok: true, transportText: frozen, displayText: chipText }
}

const dropFrozenTransportsRemovedFrom = (previous: QueuedPromptEntry[], next: QueuedPromptEntry[]) => {
  const nextIds = new Set(next.map(entry => entry.id))

  for (const entry of previous) {
    if (!nextIds.has(entry.id)) {
      frozenQueuedTransportById.delete(entry.id)
    }
  }
}

const toPersistedEntry = (entry: QueuedPromptEntry): QueuedPromptEntry => {
  const frozen = frozenQueuedTransportById.get(entry.id)?.trim()

  if (!frozen) {
    return entry
  }

  // Never write fenced selection CONTENTS into localStorage. Prefer the chip
  // form already on the entry; if `text` accidentally holds transport, swap it.
  const persisted: QueuedPromptEntry = { ...entry }

  if (persisted.text === frozen) {
    persisted.text = persisted.displayText ?? ''
  }

  if (persisted.displayText === frozen) {
    delete persisted.displayText
  }

  return persisted
}

/** Whether a queued entry can ride a mid-turn redirect: text-only, non-empty,
 *  not a slash command — the same gate `steerDraft` applies to the live draft
 *  (attachments can't ride a redirect; slash commands execute, not steer).
 *  A quote reply can't either: the steer wire has no reply target. */
export const isSteerableEntry = (
  entry: Pick<QueuedPromptEntry, 'attachments' | 'replyTo' | 'text' | 'serverStatus' | 'undelivered'>
): boolean => {
  const text = entry.text.trim()

  return (
    !entry.serverStatus &&
    !entry.undelivered &&
    Boolean(text) &&
    entry.attachments.length === 0 &&
    !entry.replyTo &&
    !SLASH_COMMAND_RE.test(text)
  )
}

/** One queue pop: the entries it sends as ONE message, head first. */
export interface QueuedDrainBatch {
  attachments: ComposerAttachment[]
  displayKind?: 'hidden'
  /** Opaque backend reference for a generated resume, resolved only when this turn drains. */
  goalResume?: string
  displayText?: string
  entries: QueuedPromptEntry[]
  submissionId: string
  transportText: string
}

// A command executes, a hidden note is a setup line and a quote reply carries one target:
// each is a turn of its own, never joined into a batch.
const drainsAlone = (entry: QueuedPromptEntry) =>
  Boolean(entry.interruptTurn || entry.displayKind || entry.goalResume || entry.replyTo) ||
  [entry.text, entry.displayText ?? ''].some(text => SLASH_COMMAND_RE.test(text.trimStart()))

// Rows that end a run: an owner's, one that may already have run, and one that drains alone.
const neverFollows = (entry: QueuedPromptEntry) =>
  Boolean(entry.serverStatus || entry.deliveryUnknown) || drainsAlone(entry)

// 53-bit string hash: names a batch by its members, so a retry of the same batch keeps its id.
const hashIds = (ids: string[]) => {
  let h1 = 0xdeadbeef
  let h2 = 0x41c6ce57

  for (const char of ids.join('\n')) {
    const code = char.codePointAt(0)!
    h1 = Math.imul(h1 ^ code, 2654435761)
    h2 = Math.imul(h2 ^ code, 1597334677)
  }

  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909)
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909)

  return (4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(36)
}

/**
 * Compile one pop of a local queue: the head and every local entry waiting behind it, FIFO, joined
 * into one message (`\n\n`, the gateway's batch shape) with all their attachments. The run ends at
 * an owner's row (it runs in its own FIFO slot), at a row that may already have run, at `stopAt` (the row being edited), at a command or
 * hidden note, and before a follower whose `@terminal` payload is gone (it fails on its own as a
 * head). A run of one is that entry's send, unchanged. A head whose earlier send of a batch may have
 * been admitted (`drainBatch`) resends exactly that batch while its members still lead the queue.
 * Null: the head is missing or cannot resolve its own payload.
 */
export function compileQueuedDrainBatch(
  queue: QueuedPromptEntry[],
  headId: string,
  stopAt?: null | string
): null | QueuedDrainBatch {
  const start = queue.findIndex(entry => entry.id === headId)
  const head = queue[start]
  const headResolved = head && !head.serverStatus ? resolveQueuedPromptTransport(head) : null

  if (!head || !headResolved?.ok) {
    return null
  }

  const members: { entry: QueuedPromptEntry; text: string; display?: string }[] = [
    { entry: head, text: headResolved.transportText, display: headResolved.displayText }
  ]

  const pinned = head.drainBatch
  const pinnedRun = pinned?.length && queue.slice(start, start + pinned.length).map(queuedSubmissionId)
  const followPin = Boolean(pinnedRun && pinnedRun.length === pinned!.length && pinnedRun.every((id, i) => id === pinned![i]))

  for (const entry of drainsAlone(head) ? [] : queue.slice(start + 1, followPin ? start + pinned!.length : undefined)) {
    if (neverFollows(entry) || entry.id === stopAt) {
      break
    }

    const resolved = resolveQueuedPromptTransport(entry)

    if (!resolved.ok) {
      break
    }

    members.push({ entry, text: resolved.transportText, display: resolved.displayText })
  }

  if (members.length === 1) {
    return {
      attachments: head.attachments,
      ...(head.displayKind ? { displayKind: head.displayKind } : {}),
      ...(head.goalResume ? { goalResume: head.goalResume } : {}),
      ...(headResolved.displayText ? { displayText: headResolved.displayText } : {}),
      entries: [head],
      submissionId: queuedSubmissionId(head),
      transportText: headResolved.transportText
    }
  }

  const ids = members.map(member => queuedSubmissionId(member.entry))
  const transportText = members.map(member => member.text).join('\n\n')
  const displayText = members.map(member => member.display ?? member.text).join('\n\n')

  return {
    attachments: members.flatMap(member => member.entry.attachments),
    ...(displayText !== transportText ? { displayText } : {}),
    entries: members.map(member => member.entry),
    // The head's id names its run: a different membership is a different message.
    submissionId: `${ids[0]}+${ids.length - 1}.${hashIds(ids)}`,
    transportText
  }
}

type QueueState = Record<string, QueuedPromptEntry[]>

const STORAGE_KEY = 'hermes.desktop.composerQueue.v1'

const load = (): QueueState => {
  if (typeof window === 'undefined') {
    return {}
  }

  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    const parsed = raw ? JSON.parse(raw) : null

    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as QueueState) : {}
  } catch {
    return {}
  }
}

// Sessions whose queue the last save could not store (quota, unavailable storage), each with the
// stored queue this window's atom was last built on. The atom's differences from it are the only
// copy of this window's changes; everything else is still read from storage (see `current`).
const unsavedSessions = new Map<string, QueuedPromptEntry[]>()

/** `stored` with this window's unsaved changes (`mine` against `base`) applied entry by entry: its
 *  additions, edits, deletions and order hold, and so do another window's additions and removals. */
const mergeUnsaved = (base: QueuedPromptEntry[], mine: QueuedPromptEntry[], stored: QueuedPromptEntry[]) => {
  const baseById = new Map(base.map(entry => [entry.id, JSON.stringify(entry)]))
  const storedById = new Map(stored.map(entry => [entry.id, entry]))
  const mineIds = new Set(mine.map(entry => entry.id))

  const kept = mine.flatMap(entry => {
    const changedHere = baseById.get(entry.id) !== JSON.stringify(toPersistedEntry(entry))

    return changedHere ? [entry] : (storedById.get(entry.id) ?? [])
  })

  return [...kept, ...stored.filter(entry => !baseById.has(entry.id) && !mineIds.has(entry.id))]
}

/** Publish a map built by `current`; what is stored now is the base of its unsaved sessions. */
const publish = (state: QueueState) => {
  if (unsavedSessions.size > 0) {
    const stored = load()

    for (const sid of unsavedSessions.keys()) {
      unsavedSessions.set(sid, stored[sid] ?? [])
    }
  }

  $queuedPromptsBySession.set(state)
}

const persistableState = (state: QueueState): QueueState => {
  const out: QueueState = {}

  for (const [sid, queue] of Object.entries(state)) {
    out[sid] = queue.map(toPersistedEntry)
  }

  return out
}

export const $queuedPromptsBySession = atom<QueueState>(load())

const UNSAVED_NOTICE_ID = 'composer-queue-unsaved'

/** A failed save leaves the queue working, but a message only this window holds is gone when it
 *  closes: say so for each new or edited one. The gateway keeps its own rows. */
const warnUnsaved = (state: QueueState, changed: string[]) => {
  const known = new Set(Object.values($queuedPromptsBySession.get()).flat().map(queuedSubmissionId))
  const written = changed.flatMap(sid => state[sid] ?? [])

  if (written.some(entry => !entry.serverStatus && !known.has(queuedSubmissionId(entry)))) {
    notify({
      id: UNSAVED_NOTICE_ID,
      kind: 'warning',
      title: translateNow('composer.queueUnsavedTitle'),
      message: translateNow('composer.queueUnsavedBody'),
      durationMs: 0
    })
  }
}

/** Store and publish the next queue map; `changed` names the sessions this write touched. */
const commit = (state: QueueState, ...changed: string[]) => {
  try {
    if (typeof window !== 'undefined') {
      if (Object.keys(state).length === 0) {
        window.localStorage.removeItem(STORAGE_KEY)
      } else {
        window.localStorage.setItem(STORAGE_KEY, JSON.stringify(persistableState(state)))
      }
    }

    if (unsavedSessions.size > 0) {
      unsavedSessions.clear()
      dismissNotification(UNSAVED_NOTICE_ID)
    }
  } catch {
    changed.forEach(sid => unsavedSessions.set(sid, []))
    warnUnsaved(state, changed)
  }

  publish(state)
}

/** A lost (`unknown`) owner card: the turn a restart lost, holding the owner FIFO until Discard. */
export const isLostQueueEntry = (entry: Pick<QueuedPromptEntry, 'serverStatus'>): boolean =>
  entry.serverStatus === 'unknown'

/** Whether the owner FIFO behind this composer queue key is paused on a lost turn. */
export function queuePausedOnLostTurn(queueKey: string): boolean {
  return ($queuedPromptsBySession.get()[queueKey] ?? []).some(isLostQueueEntry)
}

/** Drop runtime payloads and rehydrate the atom from localStorage (renderer restart). */
export const simulateComposerQueueReloadForTests = (): void => {
  frozenQueuedTransportById.clear()
  unsavedSessions.clear()
  $queuedPromptsBySession.set(load())
}

/**
 * Sessions whose queue the user explicitly halted (Stop button / Esc). A parked
 * queue is skipped by both auto-drain paths until the user acts on it again —
 * resume, send-now, a manual drain, queueing a fresh prompt, or emptying the
 * queue all unpark. Deliberately in-memory only: a fresh app process starts
 * unparked, so restored-entry semantics stay a separate concern.
 */
export const $parkedQueueSessions = atom<Record<string, true>>({})

const setParked = (sid: string, parked: boolean) => {
  const current = $parkedQueueSessions.get()

  if (Boolean(current[sid]) === parked) {
    return
  }

  const next = { ...current }

  if (parked) {
    next[sid] = true
  } else {
    delete next[sid]
  }

  $parkedQueueSessions.set(next)
}

/** The stored queues, with the changes this window could not store merged in. */
const current = (): QueueState => {
  const memory = $queuedPromptsBySession.get()

  if (typeof window === 'undefined') {
    return memory
  }

  const state = load()

  for (const [sid, base] of unsavedSessions) {
    const queue = mergeUnsaved(base, memory[sid] ?? [], state[sid] ?? [])

    if (queue.length > 0) {
      state[sid] = queue
    } else {
      delete state[sid]
    }
  }

  return state
}

// Apply `op` to the LIVE persisted queue, not to one derived from the in-memory
// atom: another window may have written since our last storage event, into any
// session including this one, and saving our stale snapshot would drop its
// entries (#46732). `op` returns the next queue, or null for no change.
const mutateSession = (sid: string, op: (queue: QueuedPromptEntry[]) => null | QueuedPromptEntry[]): boolean => {
  const live = current()
  const previous = live[sid] ?? []
  const queue = op(previous)

  if (!queue) {
    return false
  }

  dropFrozenTransportsRemovedFrom(previous, queue)

  const next: QueueState = { ...live }

  if (queue.length === 0) {
    delete next[sid]
  } else {
    next[sid] = queue
  }

  commit(next, sid)

  if (queue.length === 0) {
    // An empty queue has nothing to hold back — drop the park so it can't
    // linger as stale state and silently gate entries queued much later.
    setParked(sid, false)
  }

  return true
}

/** Replace one session's queue wholesale (canonical receipt reconciliation),
 *  through the same live-merge path as every other mutation. */
export const writeSessionQueue = (sid: string, queue: QueuedPromptEntry[]): boolean =>
  mutateSession(sid, () => queue)

if (typeof window !== 'undefined') {
  // Cross-window sync (#46732): every desktop window boots the queue atom from
  // the same localStorage key. The `storage` event fires in every window EXCEPT
  // the writer, so there is no self-echo to guard — adopting the fresh map here
  // keeps the other windows' entries from vanishing (their writes clobbered
  // ours) or resurrecting (our stale snapshot re-queued what they drained).
  // `event.key === null` is the full-clear signal (localStorage.clear()).
  window.addEventListener('storage', event => {
    if (event.key !== null && event.key !== STORAGE_KEY) {
      return
    }

    publish(current())
  })
}

const sidOf = (key: string | null | undefined): null | string => {
  const trimmed = key?.trim()

  return trimmed ? trimmed : null
}

const queueFor = (sid: string) => $queuedPromptsBySession.get()[sid] ?? []

const nextId = () => `queued-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`

const cloneAttachments = (attachments: ComposerAttachment[]) => attachments.map(a => ({ ...a }))

const attachmentKeys = (attachments: ComposerAttachment[]) => JSON.stringify(attachments.map(a => a.id))

// An edited local entry is a new message: it drains under a fresh submission id (see `submissionId`).
// The frozen `@terminal` transport is part of what is sent: a new selection behind the same chip text
// changes the payload, so under the old id it would read as the original's retry and be dropped.
const editedSubmission = (
  entry: QueuedPromptEntry,
  text: string,
  attachments: ComposerAttachment[],
  previousTransport: string | undefined
) =>
  !entry.serverStatus &&
  (entry.text !== text ||
    attachmentKeys(entry.attachments) !== attachmentKeys(attachments) ||
    (previousTransport?.trim() ?? '') !== (frozenQueuedTransportById.get(entry.id)?.trim() ?? ''))
    ? { submissionId: randomUuid() }
    : {}

export const getQueuedPrompts = (key: string | null | undefined): QueuedPromptEntry[] => {
  const sid = sidOf(key)

  return sid ? queueFor(sid) : []
}

/**
 * Run one drain of a session's queue while holding its cross-window claim, with
 * `task` given that queue read fresh INSIDE the claim. Every idle window
 * auto-drains the shared queue, so a renderer-local flag cannot stop two of
 * them submitting the same entry — and the gateway runs the second copy as its
 * own turn. Web Locks are arbitrated by the browser across windows and freed if
 * the holder closes; a waiting window then finds an entry the holder sent
 * already gone. Web Locks exist only in secure contexts: the Webapp served over
 * plain HTTP to a non-loopback address has none, nothing here excludes its other
 * tabs, and two of them can submit one entry. Both copies carry the entry id as
 * their submission id, and the Webapp always dials the canonical gateway, which
 * answers a repeated request id carrying the same payload with the first
 * admission, not a second turn.
 */
export const withQueueDrainClaim = <T>(sid: string, task: (queue: QueuedPromptEntry[]) => Promise<T>): Promise<T> => {
  const run = () => task(current()[sid] ?? [])
  const locks = typeof navigator === 'undefined' ? undefined : navigator.locks

  return locks ? locks.request(`${STORAGE_KEY}.drain.${sid}`, run) : run()
}

export const enqueueQueuedPrompt = (
  key: string | null | undefined,
  payload: EnqueueQueuedPromptPayload
): null | QueuedPromptEntry => {
  const sid = sidOf(key)

  if (!sid) {
    return null
  }

  const entry: QueuedPromptEntry = {
    id: payload.id ?? nextId(),
    ...(payload.interruptTurn && { interruptTurn: true }),
    text: payload.text,
    ...(payload.displayText ? { displayText: payload.displayText } : {}),
    ...(payload.displayKind ? { displayKind: payload.displayKind } : {}),
    ...(payload.goalResume ? { goalResume: payload.goalResume } : {}),
    ...(payload.replyTo ? { replyTo: payload.replyTo } : {}),
    attachments: cloneAttachments(payload.attachments),
    queuedAt: Date.now()
  }

  if (payload.frozenTransport?.trim()) {
    setFrozenQueuedTransport(entry.id, payload.frozenTransport)
  }

  // Queueing a fresh prompt is fresh intent to keep the conversation
  // moving — lift the persisted drain-failure budget off the entries
  // already waiting there, exactly like the park (#98015). The op runs
  // against the live persisted queue (mutateSession), so a same-session
  // write from another window that has not fired its storage event yet
  // is merged, not clobbered (#123249).
  mutateSession(sid, queue => [...queue.map(e => (e.drainFailures ? { ...e, drainFailures: undefined } : e)), entry])
  // Queueing a new prompt is fresh intent to keep the conversation moving —
  // a park from an earlier Stop must not hold this (or the entries ahead of
  // it) back.
  setParked(sid, false)

  return entry
}

export const dequeueQueuedPrompt = (key: string | null | undefined): null | QueuedPromptEntry => {
  const sid = sidOf(key)

  if (!sid) {
    return null
  }

  let head: null | QueuedPromptEntry = null

  // Caller takes ownership of head.attachments (including any blob: previews).
  mutateSession(sid, ([first, ...rest]) => {
    head = first ?? null

    return first ? rest : null
  })

  return head
}

export const removeQueuedPrompt = (
  key: string | null | undefined,
  id: string,
  options?: RemoveQueuedPromptOptions
): boolean => {
  const sid = sidOf(key)

  if (!sid) {
    return false
  }

  let removed: QueuedPromptEntry | undefined

  // Server-owned (admitted) rows retire through the gateway, never locally.

  mutateSession(sid, queue => {
    removed = queue.find(e => e.id === id && !e.serverStatus)

    return removed ? queue.filter(e => e.id !== id) : null
  })

  if (!removed) {
    return false
  }

  if (!options?.retainPreviewUrls) {
    revokeAttachmentPreviewUrls(removed.attachments)
  }

  return true
}

/**
 * The queues a send's own rows may be in when it settles. A new chat's queue (a fresh draft key) moves to the
 * chat's stored id the moment `session.create` assigns it (use-composer-draft's announced handoff), while the
 * send that creates the session is still in flight. Rows looked for only where they started would be sent again.
 */
const queuesAfterSend = (drainedFrom: string): string[] =>
  isFreshDraftScope(drainedFrom) ? Object.keys(current()) : [drainedFrom]

/** Remove an entry its send has delivered, from whichever queue holds it now. */
export const removeSentQueuedPrompt = (drainedFrom: string, sent: QueuedPromptEntry[]): void => {
  // Remove the accepted snapshot in one write. A concurrent edit retains its entry id but
  // gets a new submission id, so it must survive the acknowledgement of the previous text.
  const submissions = new Set(sent.map(queuedSubmissionId))

  for (const sid of queuesAfterSend(drainedFrom)) {
    mutateSession(sid, queue => {
      const next = queue.filter(entry => entry.serverStatus || !submissions.has(queuedSubmissionId(entry)))

      return next.length === queue.length ? null : next
    })
  }
}

/** Count one more rejected auto-drain attempt against a queued entry and
 *  persist it with the queue (#98015). The in-process retry ladder stays
 *  identical; only its budget survives restarts, so a session that is dead in
 *  this process is not retried four more times on every future launch. */
export const noteQueuedPromptDrainFailure = (key: string | null | undefined, id: string): void => {
  const sid = sidOf(key)

  if (!sid) {
    return
  }

  mutateSession(sid, queue => {
    if (!queue.some(e => e.id === id)) {
      return null
    }

    return queue.map(e => (e.id === id ? { ...e, drainFailures: (e.drainFailures ?? 0) + 1 } : e))
  })
}

/** Clear a queued entry's persisted drain-failure budget — the queue-panel
 *  sibling of the composer's in-process counter reset. Called on the user
 *  gestures that express fresh intent to send (manual send, redirect, and
 *  implicitly by removal on success). */
export const clearQueuedPromptDrainFailures = (key: string | null | undefined, id: string): void => {
  const sid = sidOf(key)

  if (!sid) {
    return
  }

  mutateSession(sid, queue => {
    if (!queue.some(e => e.id === id && (e.drainFailures || e.deliveryUnknown))) {
      return null
    }

    return queue.map(e => (e.id === id ? { ...e, deliveryUnknown: undefined, drainFailures: undefined } : e))
  })
}

/** Hold the entries of a send that may have arrived (`QueuedPromptEntry.deliveryUnknown`). */
export const holdUnconfirmedQueuedPrompts = (key: string | null | undefined, entries: QueuedPromptEntry[]): void => {
  const drainedFrom = sidOf(key)
  // By submission: words edited since were never sent.
  const sent = new Set(entries.map(queuedSubmissionId))

  for (const sid of drainedFrom ? queuesAfterSend(drainedFrom) : []) {
    mutateSession(sid, queue =>
      queue.some(e => sent.has(queuedSubmissionId(e)))
        ? queue.map(e => (sent.has(queuedSubmissionId(e)) ? { ...e, deliveryUnknown: true } : e))
        : null
    )
  }
}

/** Keep a spoken request that failed in the chat it was said in until the user sends or deletes it. Kept under the
 *  submission id it went out with, by which the gateway recognises a repeat. Never touches what else is queued. */
export const holdUndeliveredPrompt = (
  key: string | null | undefined,
  { id, text, unconfirmed }: { id: string; text: string; unconfirmed: boolean }
): void => {
  const said = sidOf(key) ?? freshDraftScope()
  // A new chat's words go to the chat it became, else to the new chat on screen now.
  const sid = isFreshDraftScope(said) ? (draftedSession(said) ?? freshDraftScope()) : said
  const undelivered = unconfirmed ? 'unconfirmed' : 'not_sent'

  mutateSession(sid, queue =>
    // The voice can hand the same words over twice: one card, unless either may have arrived.
    !unconfirmed && queue.some(entry => entry.undelivered === 'not_sent' && entry.text === text)
      ? null
      : [...queue, { attachments: [], deliveryUnknown: true, id, queuedAt: Date.now(), text, undelivered }]
  )
}

/** The user's own Send of a held request was lost too, so Hermes may have it now. */
export const noteUndeliveredUnconfirmed = (drainedFrom: string, id: string): void => {
  for (const sid of queuesAfterSend(drainedFrom)) {
    mutateSession(sid, queue =>
      queue.some(entry => entry.id === id && entry.undelivered === 'not_sent')
        ? queue.map(entry => (entry.id === id ? { ...entry, undelivered: 'unconfirmed' } : entry))
        : null
    )
  }
}

/** A new chat replaced the blank one on screen: words still held there have no chat to be found in, so they follow. */
export const carryUndeliveredPrompts = (fromDraft: string): void => {
  const held = queueFor(fromDraft).filter(entry => entry.undelivered)
  const sid = draftedSession(fromDraft) ?? freshDraftScope()

  if (!held.length || sid === fromDraft) {
    return
  }

  mutateSession(sid, queue => [...queue, ...held])
  mutateSession(fromDraft, queue => queue.filter(entry => !entry.undelivered))
}

/** Record a batch on its head before its first send (`QueuedPromptEntry.drainBatch`). */
export const pinQueuedDrainBatch = (key: string | null | undefined, batch: QueuedDrainBatch): void => {
  const sid = sidOf(key)
  const [head] = batch.entries

  if (!sid || !head || batch.entries.length < 2) {
    return
  }

  const drainBatch = batch.entries.map(queuedSubmissionId)

  mutateSession(sid, queue =>
    queue.some(entry => entry.id === head.id && entry.drainBatch?.join('\n') !== drainBatch.join('\n'))
      ? queue.map(entry => (entry.id === head.id ? { ...entry, drainBatch } : entry))
      : null
  )
}

export const promoteQueuedPrompt = (key: string | null | undefined, id: string): boolean => {
  const sid = sidOf(key)

  if (!sid) {
    return false
  }

  return mutateSession(sid, queue => {
    const index = queue.findIndex(e => e.id === id)

    return index <= 0 ? null : [queue[index]!, ...queue.slice(0, index), ...queue.slice(index + 1)]
  })
}

export const updateQueuedPrompt = (
  key: string | null | undefined,
  id: string,
  update: {
    text: string
    attachments?: ComposerAttachment[]
    displayText?: string | null
    /** Replace (`string`), clear (`null`/empty), or leave (`undefined`) runtime transport. */
    frozenTransport?: string | null
  }
): boolean => {
  const sid = sidOf(key)

  if (!sid) {
    return false
  }

  return mutateSession(sid, queue => {
    let changed = false

    const next = queue.map(entry => {
      if (entry.id !== id) {
        return entry
      }

      const attachments = update.attachments ? cloneAttachments(update.attachments) : entry.attachments

      const nextDisplay =
        update.displayText === undefined ? undefined : update.displayText === null ? undefined : update.displayText

      if (
        entry.text === update.text &&
        !update.attachments &&
        (update.displayText === undefined || nextDisplay === entry.displayText) &&
        update.frozenTransport === undefined
      ) {
        return entry
      }

      if (update.attachments) {
        revokeDiscardedAttachmentPreviews(entry.attachments, attachments)
      }

      changed = true
      const previousTransport = frozenQueuedTransportById.get(entry.id)

      if (update.frozenTransport !== undefined) {
        const nextFrozen = update.frozenTransport?.trim() ?? ''

        if (nextFrozen) {
          setFrozenQueuedTransport(entry.id, nextFrozen)
        } else {
          clearFrozenQueuedTransport(entry.id)
        }
      } else if (!queuedEntryHasTerminalChips({ text: update.text, displayText: nextDisplay })) {
        clearFrozenQueuedTransport(entry.id)
      }

      // The user rewrote the text, so any display projection it carried (a
      // `/skill` invocation standing in for the expanded body) no longer
      // describes it — unless the caller froze a new chip/display pair.
      const { displayText: _dropped, goalResume: _resume, ...rest } = entry

      return {
        ...rest,
        ...(entry.goalResume && entry.text === update.text && { goalResume: entry.goalResume }),
        ...editedSubmission(entry, update.text, attachments, previousTransport),
        text: update.text,
        attachments,
        ...(nextDisplay ? { displayText: nextDisplay } : {})
      }
    })

    return changed ? next : null
  })
}

export const updateQueuedPromptText = (key: string | null | undefined, id: string, text: string): boolean =>
  updateQueuedPrompt(key, id, { text })

export const clearQueuedPrompts = (key: string | null | undefined) => {
  const sid = sidOf(key)

  if (!sid) {
    return
  }

  mutateSession(sid, queue => {
    for (const entry of queue) {
      revokeAttachmentPreviewUrls(entry.attachments)
    }

    return []
  })
}

// Sessions whose owner reports `queue_held` in its pending snapshots: it holds its own FIFO on a
// Stop (`session.interrupt` `hold_queue`), so a server row can be shown paused. Sessions it holds now
// are also in `ownerHeld`, so the owner's release (another window's Resume, or submit-now) unparks here.
const ownerHoldsQueue = new Set<string>()
const ownerHeld = new Set<string>()
// Sessions whose current park this window made from the owner's hold. Only those are the owner's to
// lift: a park the user asked for (a Stop of local entries) outlives the owner's release (#181251).
const ownerParks = new Set<string>()
// The newest snapshot fence each queue's hold was read from: the hold has no per-row fence, so a
// delayed older snapshot must not lift (or set) the pause a newer one reported.
type QueueHoldFence = { epoch: string; sequence: number }
const holdFences = new Map<string, QueueHoldFence>()

/**
 * Move pending entries from a dead session key onto a live one, preserving FIFO
 * (existing target entries first, migrated entries appended). A backend bounce /
 * resume can mint a fresh runtime session id for the *same* conversation; the
 * entries enqueued under the old id would otherwise be stranded under a key
 * nothing reads anymore. No-op unless both keys resolve and differ.
 */
export const migrateQueuedPrompts = (fromKey: string | null | undefined, toKey: string | null | undefined): boolean => {
  const from = sidOf(fromKey)
  const to = sidOf(toKey)

  if (!from || !to || from === to) {
    return false
  }

  // Both queues come from the live persisted map (see mutateSession) so the
  // migration can't clobber entries another window queued meanwhile.
  const live = current()
  const pending = live[from] ?? []

  if (pending.length === 0) {
    return false
  }

  const next: QueueState = { ...live }
  const target = live[to] ?? []
  // An entry re-mirrored under the old key after an earlier migration keeps
  // its one row on the target: same id, same submission (#138934).
  const onTarget = new Set(target.map(entry => entry.id))
  delete next[from]
  next[to] = [...target, ...pending.filter(entry => !onTarget.has(entry.id))]

  commit(next, from, to)

  // The park is a property of the entries the user halted — it re-homes with them, and so does the
  // bookkeeping that lets the owner lift it. Without this, a backend bounce right after a Stop would
  // shed the park and auto-send the exact prompts the user just held back (#181251).
  rekeyOwnerHold(from, to)

  return true
}

/** Which of two keys' hold fences a merged queue keeps, and whether either side is the later word. */
interface FenceOrder {
  keep: QueueHoldFence | undefined
  sourceNewer: boolean
  targetNewer: boolean
}

/** The later sequence of one numbering wins; across numberings they cannot be compared, so the fence
 *  `to` already observed stands. */
function orderHoldFences(source: QueueHoldFence | undefined, target: QueueHoldFence | undefined): FenceOrder {
  if (!source) {
    return { keep: target, sourceNewer: false, targetNewer: false }
  }

  if (!target || source.epoch !== target.epoch) {
    return { keep: target ?? source, sourceNewer: false, targetNewer: false }
  }

  if (source.sequence > target.sequence) {
    return { keep: source, sourceNewer: true, targetNewer: false }
  }

  return { keep: target, sourceNewer: false, targetNewer: source.sequence < target.sequence }
}

/** Re-key a migrated queue's park, the owner hold that may lift it, and the fence ordering both. The
 *  two keys can hold snapshots of one numbering: the later one is what `to` keeps, and its hold, its
 *  owner-made park and its fence travel together. A park the user made on either key stays theirs. */
function rekeyOwnerHold(from: string, to: string): void {
  const fences = orderHoldFences(holdFences.get(from), holdFences.get(to))
  const parked = $parkedQueueSessions.get()
  const localStop = Boolean((parked[from] && !ownerParks.has(from)) || (parked[to] && !ownerParks.has(to)))
  // Only an owner-confirmed hold (`ownerHeld`) is superseded by the other key's later fence: a Stop
  // still waiting for its `session.interrupt` answer outranks news the queue has not confirmed yet.
  const ownerPark = Boolean(
    ((!fences.targetNewer || !ownerHeld.has(from)) && parked[from]) ||
    ((!fences.sourceNewer || !ownerHeld.has(to)) && parked[to])
  )

  if (ownerHoldsQueue.delete(from)) {
    ownerHoldsQueue.add(to)
  }

  const held = ownerHeld.delete(from)

  if (fences.sourceNewer) {
    ownerHeld.delete(to)
  }

  if (held && !fences.targetNewer) {
    ownerHeld.add(to)
  }

  holdFences.delete(from)

  if (fences.keep) {
    holdFences.set(to, fences.keep)
  }

  ownerParks.delete(from)
  ownerParks.delete(to)

  // The owner may only lift the park it made: a Stop the user took outlives its release.
  if (ownerPark && !localStop) {
    ownerParks.add(to)
  }

  setParked(from, false)
  setParked(to, localStop || ownerPark)
}

/** Whether the session's owner holds its queue on a Stop (it has said so in a pending snapshot). */
export const ownerHoldsQueueOf = (key: string | null | undefined): boolean => {
  const sid = sidOf(key)

  return Boolean(sid && ownerHoldsQueue.has(sid))
}

/**
 * Park a session's queue after an explicit user halt (Stop / Esc): entries stay
 * visible in the panel but neither auto-drain path sends them. No-op for a
 * session with nothing queued — parking exists to hold back queued turns, and
 * a park with no queue would only linger as a stale gate. Also a no-op when
 * every entry is an owner's queued row and that owner cannot hold its queue:
 * it runs the next one after the Stop, and the panel must not say "paused".
 */
export const parkQueuedPrompts = (key: string | null | undefined): boolean => {
  const sid = sidOf(key)
  const queue = sid ? queueFor(sid) : []

  if (
    !sid ||
    queue.every(entry => entry.undelivered) ||
    (!ownerHoldsQueue.has(sid) && queue.every(entry => entry.serverStatus))
  ) {
    return false
  }

  const alreadyParked = Boolean($parkedQueueSessions.get()[sid])

  setParked(sid, true)

  // A park already standing keeps its owner (an independent Stop stays local). A fresh one is the
  // owner's to lift when the queue it holds back carries the owner's own rows: only the owner can
  // run those, so its release is what lets this window flow again.
  if (!alreadyParked) {
    if (ownerHoldsQueue.has(sid) && queue.some(entry => entry.serverStatus === 'queued')) {
      ownerParks.add(sid)
    } else {
      ownerParks.delete(sid)
    }
  }

  return true
}

/** Mirror the owner's `queue_held` (pending snapshots): its hold parks the panel, its release
 *  lifts a park it made. A park this window made for local entries is left alone. `fence` orders
 *  snapshots so a delayed older one cannot lift (or set) the pause a newer one reported. */
export const reconcileOwnerQueueHold = (
  key: string | null | undefined,
  held: unknown,
  fence?: QueueHoldFence
): void => {
  const sid = sidOf(key)
  const reported = sid ? holdFences.get(sid) : undefined

  // Within one numbering only a later sequence is newer; across epochs they cannot be compared.
  if (!sid || typeof held !== 'boolean' ||
      (fence && reported && fence.epoch === reported.epoch && fence.sequence < reported.sequence)) {
    return
  }

  if (fence) {
    holdFences.set(sid, fence)
  }

  ownerHoldsQueue.add(sid)

  if (held) {
    ownerHeld.add(sid)

    // Only the park this hold creates is the owner's to lift later.
    if (!$parkedQueueSessions.get()[sid]) {
      ownerParks.add(sid)
    }

    setParked(sid, true)
  } else if (ownerHeld.delete(sid) && ownerParks.delete(sid)) {
    // A snapshot read before this queue's Stop never answered its hold: leave the park, and the
    // record of who owns it, untouched.
    setParked(sid, false)
  }
}

/** Lift a park (user resumed the queue). Safe to call for any session. */
export const unparkQueuedPrompts = (key: string | null | undefined): void => {
  const sid = sidOf(key)

  if (sid) {
    setParked(sid, false)
  }
}

export const isQueueParked = (key: string | null | undefined): boolean => {
  const sid = sidOf(key)

  return sid ? Boolean($parkedQueueSessions.get()[sid]) : false
}

/** Inputs to {@link shouldAutoDrain}. */
export interface AutoDrainInput {
  isBusy: boolean
  /** The user explicitly halted this session's queue (Stop / Esc). */
  parked?: boolean
  queueLength: number
}

/**
 * Decide whether the composer should auto-drain the next queued prompt.
 *
 * Edge-independent on purpose: the queue must advance whenever the session is
 * idle and has pending entries, NOT only on an observed busy true → false edge.
 * A backend bounce / websocket reconnect remounts the composer and resets the
 * busy ref to the current value, swallowing the settle edge — an edge-gated
 * drain would then strand the entry forever. The caller's drain lock
 * (`drainingQueueRef`) serializes sends so being edge-free can't double-submit.
 *
 * `parked` is the one deliberate exception: an explicit Stop/Esc is the user
 * saying HALT, and immediately firing the next queued prompt contradicts the
 * instruction they just gave. Parked entries stay in the panel until the user
 * resumes, sends, edits, or deletes them. Interrupts that exist to reach the
 * queue faster (send-now-while-busy) never park, so they keep draining through
 * this same gate.
 */
export const shouldAutoDrain = ({ isBusy, parked, queueLength }: AutoDrainInput): boolean =>
  !isBusy && !parked && queueLength > 0

/** Auto-drain attempts for one entry before we stop retrying and toast. The
 * entry stays queued for a manual send; a remount/reconnect resets the count. */
export const MAX_AUTO_DRAIN_ATTEMPTS = 4
