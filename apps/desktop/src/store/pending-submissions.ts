import type { CanonicalDetachedHold } from '@hermes/shared'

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
// The pre-v2 single blob, read for upgrade and drained per session as entries are rewritten.
const LEGACY_KEY = 'hermes.desktop.pendingSubmissions.v1'
interface PendingSubmission {
  id: string
  text: string
  displayText?: string
  status?: string
  detachedHold?: QueuedPromptEntry['detachedHold']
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

const QUOTA_FALLBACK_TEXT_MAX_CHARS = 4096

// Best-effort in-memory fallback when localStorage is full or unavailable so
// pending-submission tracking and queue reconciliation never abort a send.
const unstoredBySession = new Map<string, Map<string, PendingSubmission>>()
let warnedStorageFailure = false

function isQuotaExceededError(error: unknown): boolean {
  if (!error || typeof error !== 'object') {
    return false
  }
  const name = 'name' in error ? error.name : undefined
  const code = 'code' in error ? error.code : undefined
  return name === 'QuotaExceededError' || name === 'NS_ERROR_DOM_QUOTA_REACHED' || code === 22 || code === 1014
}

function warnStorageFailure(error: unknown): void {
  if (warnedStorageFailure) {
    return
  }
  warnedStorageFailure = true
  console.warn('[pending-submissions] Failed to persist journal entry; keeping in memory', error)
}

function setUnstoredEntry(session: string, id: string, entry: PendingSubmission): void {
  let entries = unstoredBySession.get(session)
  if (!entries) {
    entries = new Map()
    unstoredBySession.set(session, entries)
  }
  entries.set(id, entry)
}

function deleteUnstoredEntry(session: string, id: string): void {
  const entries = unstoredBySession.get(session)
  if (!entries) {
    return
  }
  entries.delete(id)
  if (entries.size === 0) {
    unstoredBySession.delete(session)
  }
}

function safeRemoveItem(key: string): void {
  try {
    window.localStorage.removeItem(key)
  } catch {
    // Ignore restricted/read-only storage failures during best-effort cleanup.
  }
}

function evictReclaimableEntries(currentSession: string, excludeKey: string, includeOtherIdle: boolean): boolean {
  const victims: string[] = []
  try {
    for (let index = 0; index < window.localStorage.length; index += 1) {
      const key = window.localStorage.key(index)
      if (!key?.startsWith(ENTRY_PREFIX) || key === excludeKey) {
        continue
      }
      const [owner] = parse(key.slice(ENTRY_PREFIX.length), [] as unknown[])
      const entry = parse<null | PendingSubmission>(window.localStorage.getItem(key), null)
      // With `includeOtherIdle`, another window's just-tracked entry (status still unset before
      // its first receipt) can also be evicted — acceptable for a best-effort journal.
      if (!entry || entry.status === 'retired' || (includeOtherIdle && owner !== currentSession && !entry.status)) {
        victims.push(key)
      }
    }
  } catch {
    return false
  }
  for (const key of victims) {
    safeRemoveItem(key)
  }
  return victims.length > 0
}

function trySetItem(key: string, value: string): boolean {
  try {
    window.localStorage.setItem(key, value)
    return true
  } catch (error) {
    if (!isQuotaExceededError(error)) {
      warnStorageFailure(error)
      return false
    }
    return false
  }
}

function persistEntry(session: string, id: string, entry: PendingSubmission): void {
  const key = entryKey(session, id)
  const serialized = JSON.stringify(entry)
  try {
    window.localStorage.setItem(key, serialized)
    deleteUnstoredEntry(session, id)
    return
  } catch (error) {
    if (isQuotaExceededError(error)) {
      if (evictReclaimableEntries(session, key, false) && trySetItem(key, serialized)) {
        deleteUnstoredEntry(session, id)
        return
      }
      if (evictReclaimableEntries(session, key, true) && trySetItem(key, serialized)) {
        deleteUnstoredEntry(session, id)
        return
      }
      if (entry.text.length > QUOTA_FALLBACK_TEXT_MAX_CHARS) {
        const compact = JSON.stringify({ ...entry, text: entry.text.slice(0, QUOTA_FALLBACK_TEXT_MAX_CHARS) })
        if (trySetItem(key, compact)) {
          deleteUnstoredEntry(session, id)
          return
        }
      }
    }
    warnStorageFailure(error)
    setUnstoredEntry(session, id, entry)
  }
}

function removeEntry(session: string, id: string): void {
  deleteUnstoredEntry(session, id)
  safeRemoveItem(entryKey(session, id))
}

const parse = <T>(raw: null | string, fallback: T): T => {
  try {
    return raw ? (JSON.parse(raw) as T) : fallback
  } catch {
    return fallback
  }
}

/** Every tracked/observed pending submission of one session, keyed by id. */
export function readPendingSubmissions(session: string): Record<string, PendingSubmission> {
  const entries: Record<string, PendingSubmission> = {
    ...parse(window.localStorage.getItem(LEGACY_KEY), {} as Record<string, Record<string, PendingSubmission>>)[session]
  }

  for (let index = 0; index < window.localStorage.length; index += 1) {
    const key = window.localStorage.key(index)

    if (!key?.startsWith(ENTRY_PREFIX)) {
      continue
    }
    const [owner, id] = parse(key.slice(ENTRY_PREFIX.length), [] as unknown[])
    const entry = parse<null | PendingSubmission>(window.localStorage.getItem(key), null)

    if (owner === session && typeof id === 'string' && entry) {
      entries[id] = entry
    }
  }

  const unstored = unstoredBySession.get(session)
  if (unstored) {
    for (const [id, entry] of unstored) {
      entries[id] = entry
    }
  }

  return entries
}

/** Sessions the journal still holds an unsettled admission for (queued, started or unknown when
 *  last observed): the ones whose owner may have moved on while no window was watching. */
export function journaledPendingSessions(): string[] {
  const sessions = new Set<string>()
  const unsettled = (entry: null | PendingSubmission | undefined) =>
    Boolean(entry?.status && entry.status !== 'retired')

  for (const [session, entries] of Object.entries(
    parse(window.localStorage.getItem(LEGACY_KEY), {} as Record<string, Record<string, PendingSubmission>>)
  )) {
    if (Object.values(entries ?? {}).some(unsettled)) {
      sessions.add(session)
    }
  }

  for (let index = 0; index < window.localStorage.length; index += 1) {
    const key = window.localStorage.key(index)

    if (!key?.startsWith(ENTRY_PREFIX)) {
      continue
    }
    const [owner] = parse(key.slice(ENTRY_PREFIX.length), [] as unknown[])

    if (
      typeof owner === 'string' &&
      unsettled(parse<null | PendingSubmission>(window.localStorage.getItem(key), null))
    ) {
      sessions.add(owner)
    }
  }

  for (const [session, entries] of unstoredBySession) {
    for (const entry of entries.values()) {
      if (unsettled(entry)) {
        sessions.add(session)
        break
      }
    }
  }

  return [...sessions]
}

/** One admission's record without enumerating the journal: in-memory fallback, v2 key, else the legacy blob. */
function readPendingSubmission(session: string, id: string): PendingSubmission | undefined {
  return (
    unstoredBySession.get(session)?.get(id) ??
    parse<null | PendingSubmission>(window.localStorage.getItem(entryKey(session, id)), null) ??
    parse(window.localStorage.getItem(LEGACY_KEY), {} as Record<string, Record<string, PendingSubmission>>)[session]?.[
      id
    ]
  )
}

function writeEntries(
  session: string,
  before: Record<string, PendingSubmission>,
  after: Record<string, PendingSubmission>
): void {
  for (const id of Object.keys(before)) {
    if (!(id in after)) {
      removeEntry(session, id)
    }
  }

  for (const [id, entry] of Object.entries(after)) {
    if (JSON.stringify(before[id]) !== JSON.stringify(entry)) {
      persistEntry(session, id, entry)
    }
  }

  // Upgrade: once this session's entries live in v2 keys, drop its slice of the legacy blob.
  const legacy = parse(window.localStorage.getItem(LEGACY_KEY), {} as Record<string, unknown>)

  if (session in legacy) {
    for (const [id, entry] of Object.entries(after)) {
      persistEntry(session, id, entry)
    }
    delete legacy[session]

    if (Object.keys(legacy).length) {
      if (!trySetItem(LEGACY_KEY, JSON.stringify(legacy))) {
        warnStorageFailure(new Error('Failed to update legacy pendingSubmissions key'))
      }
    } else {
      safeRemoveItem(LEGACY_KEY)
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
  persistEntry(key, entry.id, mergeReceipt(held, entry))
}

// Array.isArray narrows `unknown` to `any[]`; the helpers keep that wire shape.
type RawReceipts = any[]

// Retired identities are remembered per session only as long as a late snapshot can matter.
const RETIRED_MEMORY = 200

function isStale(raw: { admission_id: string; status: string; detached_hold?: CanonicalDetachedHold },
  known: Record<string, PendingSubmission>, fence?: PendingSnapshotFence) {
  const previous = known[raw.admission_id]

  // A verified worker is the one unknown -> started transition. A late snapshot must
  // neither lose a held card's protection nor resurrect it after reattachment.
  if (previous?.detachedHold || raw.detached_hold) {
    if (predates(fence, previous?.seen)) { return true }
    if (previous?.detachedHold && raw.status === 'started' && fence) { return false }
  }

  return (STATUS_RANK[raw.status] ?? 0) < (STATUS_RANK[previous?.status ?? ''] ?? -1)
}

function checkWindow(hold: CanonicalDetachedHold | null | undefined, previous?: PendingSubmission) {
  if (!hold) { return undefined }

  const prior = previous?.detachedHold
  const deadline = Date.now() + hold.remaining_s * 1000

  return {
    firstDetectedAt: hold.first_detected_at,
    duration: (hold.check_deadline_at - hold.first_detected_at) * 1000,
    deadline: prior?.firstDetectedAt === hold.first_detected_at ? Math.min(prior.deadline, deadline) : deadline
  }
}

function collectReceipts(value: RawReceipts, known: Record<string, PendingSubmission>, fence?: PendingSnapshotFence) {
  const receipts = new Map<string, PendingSubmission>()
  const admissionByInput = new Map<string, string>()

  for (const raw of value) {
    if (!raw || typeof raw.admission_id !== 'string' || !['queued', 'started', 'unknown'].includes(raw.status)) {
      continue
    }

    const id = raw.admission_id
    const stale = isStale(raw, known, fence)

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
      detachedHold: stale ? known[id].detachedHold : checkWindow(raw.detached_hold, known[id]),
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
        next.push({ ...entry, id: receipt.id, serverStatus: receipt.status, serverControls: receipt.controls, detachedHold: receipt.detachedHold })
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
        detachedHold: receipt.detachedHold,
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

function updateKnownReceipts(
  known: Record<string, PendingSubmission>,
  value: RawReceipts,
  fence?: PendingSnapshotFence
): void {
  // Only observed server records may be retired by their later absence. The retirement is kept
  // (text dropped) so a stale snapshot that still lists the admission cannot resurrect its card.
  for (const [id, entry] of Object.entries(known)) {
    if (
      entry.status &&
      entry.status !== 'retired' &&
      !value.some(raw => raw?.admission_id === id) &&
      !predates(fence, entry.seen)
    ) {
      known[id] = { id, text: '', status: 'retired' }
    }
  }

  const retired = Object.keys(known).filter(id => known[id].status === 'retired')

  for (const id of retired.slice(0, Math.max(0, retired.length - RETIRED_MEMORY))) {
    delete known[id]
  }

  for (const raw of value) {
    if (typeof raw?.admission_id === 'string' && !isStale(raw, known, fence)) {
      const previous = known[raw.admission_id]

      known[raw.admission_id] = {
        ...previous,
        id: raw.admission_id,
        text: raw.user ?? previous?.text ?? '',
        detachedHold: checkWindow(raw.detached_hold, previous),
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
  noteListedSubmissions(
    key,
    value.flatMap(raw => (typeof raw?.input_id === 'string' ? [raw.input_id] : []))
  )

  const before = readPendingSubmissions(key)
  const known = { ...before }
  const { receipts, admissionByInput } = collectReceipts(value, known, fence)

  const stillPending = new Set(
    Object.values(known)
      .filter(
        entry =>
          entry.status &&
          entry.status !== 'retired' &&
          predates(fence, entry.seen) &&
          !value.some(raw => raw?.admission_id === entry.id)
      )
      .map(entry => entry.id)
  )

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
