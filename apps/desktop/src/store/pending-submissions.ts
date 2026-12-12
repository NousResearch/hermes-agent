import type { SessionRuntimeInfo } from '@/types/hermes'

import { noteListedSubmissions } from './admitted-submissions'
import {
  getQueuedPrompts,
  type QueuedPromptEntry,
  queuedSubmissionId,
  reconcileOwnerQueueHold,
  writeSessionQueue
} from './composer-queue'
import { $sessions, resolveComposerSessionKey } from './session'

// One localStorage key per (session, admission). Every Desktop window of the origin shares this
// storage with last-writer-wins per KEY, so a single journal blob let one window's
// read-modify-write silently drop an entry another window had just tracked. Per-entry keys make
// each write touch only the record it owns.
const ENTRY_PREFIX = 'hermes.desktop.pendingSubmissions.v2:'
// Entries a full origin quota refused to journal: module memory holds them for the writing
// window only — reload recovery is exactly what the refused storage could not provide. The reads
// below merge them back so this window keeps its queue cards, fences and duplicate-send guard,
// and a later successful write or a removal drops the copy.
const unstored = new Map<string, PendingSubmission>()

// One journal write, best effort: a browser origin at its storage quota refuses the setItem, and
// the message the user typed is not the cache's to refuse (#156129). The refused entry lives in
// this window's memory instead; cross-window sharing and reload recovery degrade, sends do not.
// Whether the write landed is part of the contract: the v1 migration may only drain a slice once
// every copy it replaced actually persisted.
function journalEntry(key: string, entry: PendingSubmission): boolean {
  try {
    window.localStorage.setItem(key, JSON.stringify(entry))
    unstored.delete(key)

    return true
  } catch {
    unstored.set(key, entry)

    return false
  }
}

// The pre-v2 single blob, read for upgrade and drained per session as entries are rewritten.
const LEGACY_KEY = 'hermes.desktop.pendingSubmissions.v1'
interface PendingSubmission {
  id: string
  text: string
  displayText?: string
  status?: string
  /** Where in the session's event order the owner last listed this admission as pending. */
  seen?: PendingSnapshotFence
  /** The snapshot's queued-row controls; carried to the card only, never journaled. */
  controls?: string[]
}

/** A canonical pending snapshot's place in its session's event order: the replay epoch and the
 *  event sequence it reflects (a live `session.info` frame's own seq, or a resume snapshot's
 *  `last_sequence`, both read under the owner's event-stream lock). */
export interface PendingSnapshotFence {
  epoch: string
  sequence: number
}

const entryKey = (session: string, id: string) => `${ENTRY_PREFIX}${JSON.stringify([session, id])}`

const parse = <T>(raw: null | string, fallback: T): T => {
  try {
    return raw ? (JSON.parse(raw) as T) : fallback
  } catch {
    return fallback
  }
}

/** Every tracked/observed pending submission of one session, keyed by id. */
export function readPendingSubmissions(session: string): Record<string, PendingSubmission> {
  const entries: Record<string, PendingSubmission> = { ...parse(window.localStorage.getItem(LEGACY_KEY), {} as Record<string, Record<string, PendingSubmission>>)[session] }

  for (let index = 0; index < window.localStorage.length; index += 1) {
    const key = window.localStorage.key(index)

    if (!key?.startsWith(ENTRY_PREFIX)) { continue }
    const [owner, id] = parse(key.slice(ENTRY_PREFIX.length), [] as unknown[])
    const entry = parse<null | PendingSubmission>(window.localStorage.getItem(key), null)

    if (owner === session && typeof id === 'string' && entry) { entries[id] = entry }
  }

  // This window's refused writes are the freshest records it owns; they win over any older
  // storage copy (a later successful write deletes them from the map first).
  for (const [key, entry] of unstored) {
    const [owner, id] = parse(key.slice(ENTRY_PREFIX.length), [] as unknown[])

    if (owner === session && typeof id === 'string') { entries[id] = entry }
  }

  return entries
}

/** Sessions the journal still holds an unsettled admission for (queued, started or unknown when
 *  last observed): the ones whose owner may have moved on while no window was watching. */
export function journaledPendingSessions(): string[] {
  const sessions = new Set<string>()
  const unsettled = (entry: null | PendingSubmission | undefined) => Boolean(entry?.status && entry.status !== 'retired')

  for (const [session, entries] of Object.entries(parse(window.localStorage.getItem(LEGACY_KEY), {} as Record<string, Record<string, PendingSubmission>>))) {
    if (Object.values(entries ?? {}).some(unsettled)) { sessions.add(session) }
  }

  for (let index = 0; index < window.localStorage.length; index += 1) {
    const key = window.localStorage.key(index)

    if (!key?.startsWith(ENTRY_PREFIX)) { continue }
    const [owner] = parse(key.slice(ENTRY_PREFIX.length), [] as unknown[])

    if (typeof owner === 'string' && unsettled(parse<null | PendingSubmission>(window.localStorage.getItem(key), null))) { sessions.add(owner) }
  }

  for (const [key, entry] of unstored) {
    const [owner] = parse(key.slice(ENTRY_PREFIX.length), [] as unknown[])

    if (typeof owner === 'string' && unsettled(entry)) { sessions.add(owner) }
  }

  return [...sessions]
}

/** One admission's record without enumerating the journal: its v2 key, else the legacy blob. */
function readPendingSubmission(session: string, id: string): PendingSubmission | undefined {
  return unstored.get(entryKey(session, id)) ??
    parse<null | PendingSubmission>(window.localStorage.getItem(entryKey(session, id)), null) ??
    parse(window.localStorage.getItem(LEGACY_KEY), {} as Record<string, Record<string, PendingSubmission>>)[session]?.[id]
}

function writeEntries(session: string, before: Record<string, PendingSubmission>, after: Record<string, PendingSubmission>): void {
  for (const id of Object.keys(before)) {
    if (!(id in after)) {
      window.localStorage.removeItem(entryKey(session, id))
      unstored.delete(entryKey(session, id))
    }
  }

  for (const [id, entry] of Object.entries(after)) {
    if (JSON.stringify(before[id]) !== JSON.stringify(entry)) { journalEntry(entryKey(session, id), entry) }
  }

  // Upgrade: once this session's entries live in v2 keys, drop its slice of the legacy blob.
  const legacy = parse(window.localStorage.getItem(LEGACY_KEY), {} as Record<string, unknown>)

  if (session in legacy) {
    // Migration guarantee: EVERY surviving entry must be readable from its v2 key before the
    // slice dies — the loop above skips entries that are unchanged this snapshot (they may live
    // only in v1), so this copy, not the diff loop, is what v1-only records migrate through.
    // A quota-refused copy holds the slice closed: the receipt stays durable in the copy the
    // origin has already accepted (reads merge the slice and prefer any v2 key that did land),
    // and the next reconcile retries the drain. Deleting the slice before its v2 successor
    // landed demoted an already-persisted receipt to this window's memory — a reload lost the
    // card and its fence to the very quota the write refused.
    let migrated = true

    for (const [id, entry] of Object.entries(after)) {
      if (!journalEntry(entryKey(session, id), entry)) { migrated = false }
    }

    if (migrated) {
      delete legacy[session]

      // A quota-refused legacy rewrite only delays draining the stale slice, and reads prefer the
      // per-entry keys anyway.
      try {
        if (Object.keys(legacy).length) { window.localStorage.setItem(LEGACY_KEY, JSON.stringify(legacy)) }
        else { window.localStorage.removeItem(LEGACY_KEY) }
      } catch { /* the drained slice survives in the v2 keys */ }
    }
  }
}

// An admission only moves forward: queued -> started -> (unknown after an owner restart) ->
// retired (gone from the pending set: terminal). Snapshots can arrive out of order (a resume
// result racing the live fanout, a replayed session.info), so a receipt weaker than the strongest
// state already observed for its admission is stale and never repaints the queue.
const STATUS_RANK: Record<string, number> = { queued: 0, started: 1, unknown: 2, retired: 3 }

// The one journal identity for tracking and reconciliation: the key the queue panel reads. After
// compression that is the lineage root, not the tip a submit targets or the runtime reports.
const journalKey = (storedId: string) => resolveComposerSessionKey(storedId, $sessions.get()) ?? storedId

const rank = (entry: PendingSubmission) => STATUS_RANK[entry.status ?? ''] ?? -1

// Within one numbering the later sequence; across epochs they cannot be compared, keep the first.
const laterFence = (a?: PendingSnapshotFence, b?: PendingSnapshotFence) =>
  a && b && a.epoch === b.epoch && b.sequence > a.sequence ? b : (a ?? b)

/** Two records of one admission as one: the stronger status (the newer on a tie), the text and
 *  display text either knows, and the later fence. A retirement stays bare. */
function mergeReceipt(held: PendingSubmission | undefined, next: PendingSubmission): PendingSubmission {
  if (!held) {
    return next
  }

  const [strong, weak] = rank(next) >= rank(held) ? [next, held] : [held, next]

  if (strong.status === 'retired') {
    return strong
  }

  const seen = laterFence(strong.seen, weak.seen)

  return {
    ...weak,
    ...strong,
    text: strong.text || weak.text,
    displayText: strong.displayText ?? weak.displayText,
    ...(seen ? { seen } : {})
  }
}

/** Fold a journal kept under `from` into `to` once `from` resolves there (a tip journaled before
 *  its lineage row loaded), so its status, display text and fences keep guarding the card. */
function adoptJournal(from: string, to: string): void {
  const stray = from === to ? {} : readPendingSubmissions(from)

  if (!Object.keys(stray).length) {
    return
  }

  const before = readPendingSubmissions(to)
  const merged = { ...before }

  for (const [id, entry] of Object.entries(stray)) {
    merged[id] = mergeReceipt(merged[id], entry)
  }

  writeEntries(to, before, merged)
  writeEntries(from, stray, {})
}

// Tip->root lineages whose tip journal tracking already folded. Adoption enumerates the journal,
// so a send pays for it only when it first observes the lineage; reconciliation still adopts
// whatever another window journals under the tip afterwards.
const adoptedLineages = new Set<string>()

// Not an outbox: an uncertain accepted input must never be replayed automatically.
export function trackPendingSubmission(storedId: string, entry: PendingSubmission): void {
  const key = journalKey(storedId)
  const lineage = JSON.stringify([storedId, key])

  if (storedId !== key && !adoptedLineages.has(lineage)) {
    adoptJournal(storedId, key)
    adoptedLineages.add(lineage)
  }

  const held = readPendingSubmission(key, entry.id)
  journalEntry(entryKey(key, entry.id), mergeReceipt(held, entry))
}

// Array.isArray narrows `unknown` to `any[]`; the helpers keep that wire shape.
type RawReceipts = any[]

// Retired identities are remembered per session only as long as a late snapshot can matter.
const RETIRED_MEMORY = 200

const isStale = (raw: { admission_id: string; status: string }, known: Record<string, PendingSubmission>) =>
  (STATUS_RANK[raw.status] ?? 0) < (STATUS_RANK[known[raw.admission_id]?.status ?? ''] ?? -1)

function collectReceipts(value: RawReceipts, known: Record<string, PendingSubmission>) {
  const receipts = new Map<string, PendingSubmission>()
  const admissionByInput = new Map<string, string>()

  for (const raw of value) {
    if (!raw || typeof raw.admission_id !== 'string' || !['queued', 'started', 'unknown'].includes(raw.status)) {
      continue
    }

    const id = raw.admission_id
    const stale = isStale(raw, known)

    // A stale status is still a listing: the admission is pending at its stronger observed state
    // (a replayed `started` keeps an `unknown` card and its Discard). A retired one stays retired.
    if (stale && known[id]?.status === 'retired') {
      continue
    }

    if (typeof raw.input_id === 'string') {
      admissionByInput.set(raw.input_id, id)
    }

    receipts.set(id, {
      ...known[id],
      id,
      text: typeof raw.user === 'string' ? raw.user : (known[id]?.text ?? ''),
      status: stale ? known[id].status : raw.status,
      ...(Array.isArray(raw.controls) ? { controls: raw.controls.filter((c: unknown) => typeof c === 'string') } : {})
    })
  }

  return { receipts, admissionByInput }
}

// Only a snapshot at least as new as the one that last listed an admission proves it left the
// pending set. An OLDER snapshot of the same numbering (a delayed resume answer, a replayed frame)
// predates it; its absence there says nothing. A different epoch is a later numbering (owner
// restart, evicted ring): sequences cannot be compared, and the current owner is authoritative.
// An unfenced snapshot (legacy shape) keeps the previous absence rule.
const predates = (fence: PendingSnapshotFence | undefined, seen: PendingSnapshotFence | undefined) =>
  Boolean(fence && seen && fence.epoch === seen.epoch && fence.sequence < seen.sequence)

function projectQueue(
  current: QueuedPromptEntry[],
  receipts: Map<string, PendingSubmission>,
  admissionByInput: Map<string, string>,
  stillPending: Set<string>
): QueuedPromptEntry[] {
  // The owner lists its admissions in FIFO order: a card it lists is shown in that order, so an
  // admission back in its queue place (a steer that never reached the turn) is not shown last.
  const order = new Map([...receipts.keys()].map((id, index) => [id, index]))
  const next: QueuedPromptEntry[] = []

  for (const entry of current) {
    const submissionId = queuedSubmissionId(entry)
    const receipt = receipts.get(admissionByInput.get(submissionId) ?? submissionId)

    if (receipt) {
      if (receipt.status !== 'started') {
        next.push({ ...entry, id: receipt.id, serverStatus: receipt.status, serverControls: receipt.controls })
      }

      receipts.delete(receipt.id)
    } else if (!entry.serverStatus || stillPending.has(entry.id)) {
      next.push(entry)
    }
  }

  for (const receipt of receipts.values()) {
    if (receipt.status !== 'started') {
      next.push({
        id: receipt.id,
        text: receipt.text,
        displayText: receipt.displayText,
        attachments: [],
        queuedAt: Date.now(),
        serverStatus: receipt.status,
        serverControls: receipt.controls
      })
    }
  }

  return inOwnerOrder(next, order)
}

/** Listed cards take the owner's order among the slots they hold; every other card keeps its slot. */
function inOwnerOrder(entries: QueuedPromptEntry[], order: Map<string, number>): QueuedPromptEntry[] {
  const slots = entries.flatMap((entry, index) => (order.has(entry.id) ? [index] : []))
  const listed = slots.map(index => entries[index]).sort((a, b) => (order.get(a.id) ?? 0) - (order.get(b.id) ?? 0))
  const next = [...entries]

  slots.forEach((slot, index) => {
    next[slot] = listed[index]
  })

  return next
}

function updateKnownReceipts(known: Record<string, PendingSubmission>, value: RawReceipts, fence?: PendingSnapshotFence): void {
  // Only observed server records may be retired by their later absence. The retirement is kept
  // (text dropped) so a stale snapshot that still lists the admission cannot resurrect its card.
  for (const [id, entry] of Object.entries(known)) {
    if (entry.status && entry.status !== 'retired' && !value.some(raw => raw?.admission_id === id) &&
        !predates(fence, entry.seen)) {
      known[id] = { id, text: '', status: 'retired' }
    }
  }

  const retired = Object.keys(known).filter(id => known[id].status === 'retired')

  for (const id of retired.slice(0, Math.max(0, retired.length - RETIRED_MEMORY))) {
    delete known[id]
  }

  for (const raw of value) {
    if (typeof raw?.admission_id === 'string' && !isStale(raw, known)) {
      const previous = known[raw.admission_id]

      known[raw.admission_id] = {
        ...previous,
        id: raw.admission_id,
        text: raw.user ?? previous?.text ?? '',
        // A steer in transfer reads `started` but can still go back to its queue place: it never
        // raises the admission's rank, so the owner's later `queued` listing repaints its card.
        status: raw.steering === true ? (previous?.status ?? 'queued') : raw.status,
        ...(fence && !predates(fence, previous?.seen) ? { seen: fence } : {})
      }
    }
  }
}

/** Project one pending snapshot onto the session's queue. `fence` orders canonical snapshots so a
 *  delayed older one cannot retire an admission a newer one still listed. `held` is the snapshot's
 *  `queue_held` (absent from an owner that cannot hold its queue on a Stop). */
export function reconcilePendingSubmissions(
  storedId: string,
  value: unknown,
  fence?: PendingSnapshotFence,
  held?: unknown
): void {
  if (!Array.isArray(value)) {
    return
  }

  // Project onto the key the queue panel reads: only snapshots projected there can retire a card
  // shown there. Receipts journaled under the tip before the lineage was known move along.
  const key = journalKey(storedId)
  adoptJournal(storedId, key)
  noteListedSubmissions(key, value.flatMap(raw => (typeof raw?.input_id === 'string' ? [raw.input_id] : [])))

  const before = readPendingSubmissions(key)
  const known = { ...before }
  const { receipts, admissionByInput } = collectReceipts(value, known)

  const stillPending = new Set(Object.values(known).filter(entry =>
    entry.status && entry.status !== 'retired' && predates(fence, entry.seen) &&
    !value.some(raw => raw?.admission_id === entry.id)).map(entry => entry.id))

  const current = getQueuedPrompts(key)
  const next = projectQueue(current, receipts, admissionByInput, stillPending)

  updateKnownReceipts(known, value, fence)
  writeEntries(key, before, known)

  if (JSON.stringify(current) !== JSON.stringify(next)) {
    writeSessionQueue(key, next)
  }

  reconcileQueueHold(key, held, fence)
}

// The newest snapshot fence each queue's hold was read from: the hold has no per-row fence, so a
// delayed older snapshot must not lift (or set) the pause a newer one reported.
const holdFences = new Map<string, PendingSnapshotFence>()

function reconcileQueueHold(key: string, held: unknown, fence?: PendingSnapshotFence): void {
  if (typeof held !== 'boolean' || predates(fence, holdFences.get(key))) {
    return
  }

  if (fence) {
    holdFences.set(key, fence)
  }

  reconcileOwnerQueueHold(key, held)
}

/** Project a runtime info snapshot's pending set (and its queue hold) onto `storedId`'s queue. */
export function reconcileRuntimeInfoPending(storedId: string, info: SessionRuntimeInfo): void {
  reconcilePendingSubmissions(
    storedId,
    info.pending_submissions,
    pendingSnapshotFence(info.replay_epoch, info.last_sequence),
    info.queue_held
  )
}

/** The fence of a canonical frame or snapshot, when it carries a usable one. */
export function pendingSnapshotFence(epoch: unknown, sequence: unknown): PendingSnapshotFence | undefined {
  return typeof epoch === 'string' && epoch && typeof sequence === 'number' && Number.isFinite(sequence)
    ? { epoch, sequence }
    : undefined
}
