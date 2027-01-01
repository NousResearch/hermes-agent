import type { CanonicalDetachedHold } from '@hermes/shared'

import type { SessionRuntimeInfo } from '@/types/hermes'

import { noteListedSubmissions } from './admitted-submissions'
import type { ComposerAttachment } from './composer'
import {
  getQueuedPrompts,
  type QueuedPromptEntry,
  queuedSubmissionId,
  reconcileOwnerQueueHold,
  writeSessionQueue
} from './composer-queue'
import { $sessions, resolveComposerSessionKey } from './session'
import { submissionJournal } from './submission-journal'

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
  /** The socket closed before the submit reply. Read the owner once, without assuming admission. */
  unconfirmed?: boolean
  detachedHold?: QueuedPromptEntry['detachedHold']
  /** Where in the session's event order the owner last listed this admission as pending. */
  seen?: PendingSnapshotFence
  /** The snapshot's queued-row controls; carried to the card only, never journaled. */
  controls?: string[]
  /** The snapshot's `automation` flag; carried to the card only, never journaled. */
  automatic?: boolean
  /** When this record was last tracked or retired (ms); a record nothing waits on expires by it. */
  at?: number
  sentAttachments?: SentAttachment[]
}

/** A sent file as its queued card shows it. No picture data: the card reads the saved file, so a
 *  record stays small however many sends fail. */
export type SentAttachment = Pick<ComposerAttachment, 'id' | 'kind' | 'label' | 'path'>

/** The owner's listing carries only text, so its card keeps what this Desktop sent with it. For
 *  showing only: `attachments` is what an edit loads as chips and a local drain sends. */
interface OwnerQueueCard extends QueuedPromptEntry {
  sentAttachments?: SentAttachment[]
}

export const sentCardAttachments = (entry: QueuedPromptEntry): SentAttachment[] =>
  (entry as OwnerQueueCard).sentAttachments ?? []

export const toSentAttachments = (attachments: ComposerAttachment[]): SentAttachment[] | undefined =>
  attachments.length ? attachments.map(({ id, kind, label, path }) => ({ id, kind, label, path })) : undefined

/** A canonical pending snapshot's place in its session's event order: the replay epoch and the
 *  event sequence it reflects (a live `session.info` frame's own seq, or a resume snapshot's
 *  `last_sequence`, both read under the owner's event-stream lock). */
export interface PendingSnapshotFence {
  epoch: string
  sequence: number
}

const entryKey = (session: string, id: string) => `${ENTRY_PREFIX}${JSON.stringify([session, id])}`
// What every entryKey of one session starts with, so a read picks its keys without parsing the rest.
const sessionPrefix = (session: string) => `${ENTRY_PREFIX}${JSON.stringify([session]).slice(0, -1)},`

const parse = <T>(raw: null | string, fallback: T): T => {
  try {
    return raw ? (JSON.parse(raw) as T) : fallback
  } catch {
    return fallback
  }
}

/** Every tracked/observed pending submission of one session, keyed by id. */
export function readPendingSubmissions(session: string): Record<string, PendingSubmission> {
  const entries: Record<string, PendingSubmission> = { ...parse(submissionJournal.read(LEGACY_KEY), {} as Record<string, Record<string, PendingSubmission>>)[session] }

  const prefix = sessionPrefix(session)

  for (const key of submissionJournal.keys()) {
    if (!key.startsWith(prefix)) { continue }
    const [, id] = parse(key.slice(ENTRY_PREFIX.length), [] as unknown[])
    const entry = parse<null | PendingSubmission>(submissionJournal.read(key), null)

    if (typeof id === 'string' && entry) { entries[id] = entry }
  }

  return entries
}

// The owner still holds (or may still hold) this admission; only its snapshots settle it.
const isUnsettled = (entry: null | PendingSubmission | undefined) => Boolean(entry?.status && entry.status !== 'retired')

// A retired record only stops a late snapshot from repainting its card, and a never-listed one only
// lends its text to a first listing. Both matter for minutes; a day covers a sleeping laptop.
const SETTLED_MAX_AGE_MS = 24 * 60 * 60 * 1000
const SWEEP_INTERVAL_MS = 60 * 60 * 1000
// When a sweep first met settled records that carry no time. Only older builds wrote those, so one
// time serves them all, and the sweep never rewrites a record another window may be updating.
const UNTIMED_SINCE_KEY = 'hermes.desktop.pendingSubmissionsUntimedSince.v1'
let sweptAt = -Infinity

/** Drop records nothing waits on any more, in every chat: without this each send left one behind
 *  for good. At most hourly, so a window left open for weeks stays bounded too. */
function sweepSettledSubmissions(now = Date.now()): void {
  // A clock set back makes the last sweep look like the future: sweep again instead of waiting.
  if (now >= sweptAt && now - sweptAt < SWEEP_INTERVAL_MS) { return }
  sweptAt = now
  const stored = parse<null | number>(submissionJournal.read(UNTIMED_SINCE_KEY), null)
  const untimedSince = stored !== null && stored <= now ? stored : now
  let untimedLeft = false

  for (const key of submissionJournal.keys()) {
    // An unsaved value is this window's own; another window may have saved a newer one on disk.
    if (!key.startsWith(ENTRY_PREFIX) || submissionJournal.needsMirror(key)) { continue }
    const entry = parse<null | PendingSubmission>(submissionJournal.read(key), null)

    // `terminal`: the owner answered that this send was already admitted; no turn follows it.
    if (isUnsettled(entry) && entry?.status !== 'terminal') { continue }

    if (now - (entry?.at ?? untimedSince) > SETTLED_MAX_AGE_MS) { submissionJournal.write(key, null) }
    else if (entry?.at === undefined) { untimedLeft = true }
  }

  const since = untimedLeft ? untimedSince : null

  // Also retry a time a full store refused, or every launch would start the day again.
  if (since !== stored || submissionJournal.needsMirror(UNTIMED_SINCE_KEY)) {
    submissionJournal.write(UNTIMED_SINCE_KEY, since === null ? null : String(since))
  }
}

/** Forget every record of deleted chats: their text must not outlive the chat. */
export function dropPendingSubmissions(sessions: readonly (null | string | undefined)[]): void {
  const deleted = sessions.filter((id): id is string => Boolean(id))

  for (const session of deleted) {
    persistEntries(session, readPendingSubmissions(session), {})
  }
}

const needsResume = (entry: null | PendingSubmission) => entry?.unconfirmed || isUnsettled(entry)

/** Sessions with an unsettled admission or a lost submit receipt. */
export function journaledPendingSessions(): string[] {
  const sessions = new Set<string>()

  for (const [session, entries] of Object.entries(parse(submissionJournal.read(LEGACY_KEY), {} as Record<string, Record<string, PendingSubmission>>))) {
    if (Object.values(entries ?? {}).some(needsResume)) { sessions.add(session) }
  }

  for (const key of submissionJournal.keys()) {
    if (!key?.startsWith(ENTRY_PREFIX)) { continue }
    const [owner] = parse(key.slice(ENTRY_PREFIX.length), [] as unknown[])

    if (typeof owner === 'string' && needsResume(parse<null | PendingSubmission>(submissionJournal.read(key), null))) { sessions.add(owner) }
  }

  return [...sessions]
}

/** One admission's record without enumerating the journal: its v2 key, else the legacy blob. */
function readPendingSubmission(session: string, id: string): PendingSubmission | undefined {
  return parse<null | PendingSubmission>(submissionJournal.read(entryKey(session, id)), null) ??
    parse(submissionJournal.read(LEGACY_KEY), {} as Record<string, Record<string, PendingSubmission>>)[session]?.[id]
}

// Commit every entry even when a previous mirror write failed. A migration
// may drain the old durable copy only once the new one is complete.
function persistEntries(session: string, before: Record<string, PendingSubmission>, after: Record<string, PendingSubmission>): boolean {
  const legacy = parse(submissionJournal.read(LEGACY_KEY), {} as Record<string, unknown>)
  let saved = true
  for (const id of Object.keys(before)) {
    if (!(id in after)) { saved = submissionJournal.write(entryKey(session, id), null) && saved }
  }
  for (const [id, entry] of Object.entries(after)) {
    const key = entryKey(session, id)
    const value = JSON.stringify(entry)
    if (session in legacy || submissionJournal.needsMirror(key) || JSON.stringify(before[id]) !== value) {
      saved = submissionJournal.write(key, value) && saved
    }
  }
  if (saved && session in legacy) {
    delete legacy[session]
    return submissionJournal.write(LEGACY_KEY, Object.keys(legacy).length ? JSON.stringify(legacy) : null)
  }
  return saved
}

// An admission only moves forward: queued -> started -> (unknown after an owner restart) ->
// retired (gone from the pending set: terminal). Snapshots can arrive out of order (a resume
// result racing the live fanout, a replayed session.info), so a receipt weaker than the strongest
// state already observed for its admission is stale and never repaints the queue.
const STATUS_RANK: Record<string, number> = { queued: 0, started: 1, unknown: 2, retired: 3 }

// The one journal identity for tracking and reconciliation: the key the queue panel reads. After
// compression that is the lineage root, not the tip a submit targets or the runtime reports.
const journalKey = (storedId: string) => resolveComposerSessionKey(storedId, $sessions.get()) ?? storedId

// Within one numbering the later sequence; across epochs they cannot be compared, keep the first.
const laterFence = (a?: PendingSnapshotFence, b?: PendingSnapshotFence) =>
  a && b && a.epoch === b.epoch && b.sequence > a.sequence ? b : (a ?? b)

/** Two records of one admission as one: the stronger status (the newer on a tie), the text and
 *  display text either knows, and the later fence. A retirement stays bare. */
function mergeReceipt(held: PendingSubmission | undefined, next: PendingSubmission): PendingSubmission {
  if (!held) {
    return next
  }

  // An undrained tip and the root use the same ordering as incoming snapshots.
  const stale = staleStatus(held, next.status, Boolean(next.detachedHold), next.seen)
  const [strong, weak] = stale ? [held, next] : [next, held]

  if (strong.status === 'retired') {
    return strong
  }

  const seen = laterFence(strong.seen, weak.seen)

  return {
    ...weak,
    ...strong,
    detachedHold: strong.detachedHold,
    text: strong.text || weak.text,
    displayText: strong.displayText ?? weak.displayText,
    ...(seen ? { seen } : {})
  }
}

/** Fold a journal kept under `from` into `to` once `from` resolves there (a tip journaled before
 *  its lineage row loaded), so its status, display text and fences keep guarding the card. */
function adoptJournal(from: string, to: string): boolean {
  const stray = from === to ? {} : readPendingSubmissions(from)

  if (!Object.keys(stray).length) {
    return true
  }

  const before = readPendingSubmissions(to)
  const merged = { ...before }

  for (const [id, entry] of Object.entries(stray)) {
    merged[id] = mergeReceipt(merged[id], entry)
  }

  // A failed copy still guards the root in memory. Only drain the source after a durable copy.
  return persistEntries(to, before, merged) && persistEntries(from, stray, {})
}

// Tip->root lineages whose tip journal tracking already folded. Adoption enumerates the journal,
// so a send pays for it only when it first observes the lineage; reconciliation still adopts
// whatever another window journals under the tip afterwards.
const adoptedLineages = new Set<string>()

// Not an outbox: an uncertain accepted input must never be replayed automatically.
export function trackPendingSubmission(storedId: string, entry: PendingSubmission): void {
  const key = journalKey(storedId)
  const lineage = JSON.stringify([storedId, key])

  if (storedId !== key && !adoptedLineages.has(lineage) && adoptJournal(storedId, key)) {
    adoptedLineages.add(lineage)
  }

  const merged = mergeReceipt(readPendingSubmission(key, entry.id), { ...entry, at: Date.now() })
  submissionJournal.write(entryKey(key, entry.id), JSON.stringify(merged))
}

// Array.isArray narrows `unknown` to `any[]`; the helpers keep that wire shape.
type RawReceipts = any[]

// Retired identities are remembered per session only as long as a late snapshot can matter.
const RETIRED_MEMORY = 200

function isStale(raw: { admission_id: string; status: string; detached_hold?: CanonicalDetachedHold },
  known: Record<string, PendingSubmission>, fence?: PendingSnapshotFence) {
  return staleStatus(known[raw.admission_id], raw.status, Boolean(raw.detached_hold), fence)
}

function staleStatus(previous: PendingSubmission | undefined, status: string | undefined, held: boolean, fence?: PendingSnapshotFence) {
  // A verified worker is the one unknown -> started transition. A late snapshot must
  // neither lose a held card's protection nor resurrect it after reattachment.
  if (previous?.detachedHold || held) {
    if (predates(fence, previous?.seen)) { return true }
    if (previous?.detachedHold && status === 'started' && fence) { return false }
  }

  return (STATUS_RANK[status ?? ''] ?? -1) < (STATUS_RANK[previous?.status ?? ''] ?? -1)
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
      automatic: raw.automation,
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
): OwnerQueueCard[] {
  // The owner lists its admissions in FIFO order: a card it lists is shown in that order, so an
  // admission back in its queue place (a steer that never reached the turn) is not shown last.
  const order = new Map([...receipts.keys()].map((id, index) => [id, index]))
  const next: OwnerQueueCard[] = []

  for (const entry of current) {
    const submissionId = queuedSubmissionId(entry)
    const receipt = receipts.get(admissionByInput.get(submissionId) ?? submissionId)

    if (receipt) {
      if (receipt.status !== 'started') {
        next.push({ ...entry, id: receipt.id, serverStatus: receipt.status, serverControls: receipt.controls, automatic: receipt.automatic, detachedHold: receipt.detachedHold,
          ...(receipt.sentAttachments && { sentAttachments: receipt.sentAttachments }) })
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
        serverControls: receipt.controls,
        automatic: receipt.automatic,
        ...(receipt.sentAttachments && { sentAttachments: receipt.sentAttachments })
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

/** Give each listed admission the files journaled with its input, before that input's own record
 *  retires. Every listing tries again: another window can list it before that record reaches it. */
function adoptSentAttachments(known: Record<string, PendingSubmission>, value: RawReceipts): void {
  for (const raw of value) {
    const sentAttachments = known[raw?.input_id]?.sentAttachments
    const id = raw?.admission_id

    if (sentAttachments && typeof id === 'string' && known[id]?.status !== 'retired') {
      known[id] = { ...(known[id] ?? { id, text: '' }), sentAttachments }
    }
  }
}

function updateKnownReceipts(known: Record<string, PendingSubmission>, value: RawReceipts, fence?: PendingSnapshotFence): void {
  const retiredAt = Date.now()
  const retiredNow = new Set<string>()

  // Only observed server records may be retired by their later absence. The retirement is kept
  // (text dropped) so a stale snapshot that still lists the admission cannot resurrect its card.
  for (const [id, entry] of Object.entries(known)) {
    // An unconfirmed send missing from the first snapshot might never have arrived. Leave
    // its id available for a user retry instead of retiring it like an observed admission.
    if (entry.unconfirmed) {
      known[id] = { ...entry, unconfirmed: undefined }
    }
    if (entry.status && entry.status !== 'retired' && !value.some(raw => raw?.admission_id === id) &&
        !predates(fence, entry.seen)) {
      known[id] = { id, text: '', status: 'retired', at: retiredAt }
      retiredNow.add(id)
    }
  }

  // Journal keys come in storage order, not retirement order: the oldest retirement goes first, and
  // one from this pass outlives any other of the same millisecond. Older builds wrote no time.
  const retired = Object.keys(known)
    .filter(id => known[id].status === 'retired')
    .sort((a, b) =>
      (known[a].at ?? 0) - (known[b].at ?? 0) ||
      Number(retiredNow.has(a)) - Number(retiredNow.has(b)) ||
      (a < b ? -1 : a > b ? 1 : 0))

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
  sweepSettledSubmissions()
  adoptJournal(storedId, key)
  noteListedSubmissions(key, value.flatMap(raw => (typeof raw?.input_id === 'string' ? [raw.input_id] : [])))

  const before = readPendingSubmissions(key)
  const known = { ...before }
  adoptSentAttachments(known, value)
  const { receipts, admissionByInput } = collectReceipts(value, known, fence)

  const stillPending = new Set(Object.values(known).filter(entry =>
    entry.status && entry.status !== 'retired' && predates(fence, entry.seen) &&
    !value.some(raw => raw?.admission_id === entry.id)).map(entry => entry.id))

  const current = getQueuedPrompts(key)
  const next = projectQueue(current, receipts, admissionByInput, stillPending)

  updateKnownReceipts(known, value, fence)
  persistEntries(key, before, known)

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
