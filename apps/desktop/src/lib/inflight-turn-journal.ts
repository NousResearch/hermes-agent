import {
  type ChatMessage,
  type ChatMessagePart,
  chatMessageText,
  normalizeWs as normalizedText,
  queuedPromptAwaitsNextTurn,
  textFromUnknown
} from '@/lib/chat-messages'
import {
  matchSnapshotParts,
  mergeProgress,
  overlayProjectionRow,
  sameToolCall,
  withoutCoveredAssistantPrefix,
  withoutPageTruncatedCoveredPrefix
} from '@/lib/chat-messages/coverage'
import { isLiveTailReplyId } from '@/lib/spoken-reply'
import { scheduleStreamWork } from '@/lib/stream-work-clock'

/**
 * Crash-survivable in-flight turn journal.
 *
 * While a session is busy, the visible tail of the running turn (user prompt +
 * streamed assistant rows, tool calls included) is persisted to localStorage.
 * If the renderer or the whole app dies mid-turn, session resume folds the
 * journaled tail back onto the restored transcript, so streamed progress is
 * not silently lost. The backend's own `inflight` snapshot (merged by
 * `appendLiveSessionProjection`) covers reconnects while the backend is alive;
 * this journal covers the cases where the backend died too — and it is richer,
 * because the backend snapshot carries text only while the journal keeps the
 * full part structure.
 *
 * Best-effort by design: storage failures must never break chat streaming.
 */

const LEGACY_STORAGE_KEY = 'hermes.desktop.inflightTurnJournal.v1'
const STORAGE_PREFIX = 'hermes.desktop.inflightTurnJournal.v2:'
const LEGACY_MIGRATION_KEY = 'hermes.desktop.inflightTurnJournal.v2.migrated'
const DISCARDED_SNAPSHOT_RAW = '0'
const STORE_VERSION = 1
const MAX_SESSION_STORE_CHARS = 4 * 1024 * 1024
const MAX_AGE_MS = 7 * 24 * 60 * 60 * 1000
// Keep the worst-case v2 namespace below a conservative localStorage budget
// while retaining the 24 newest session slots for ordinary small snapshots.
const MAX_ENTRY_CHARS = 160 * 1024
const MAX_ENTRIES = Math.min(24, Math.floor(MAX_SESSION_STORE_CHARS / MAX_ENTRY_CHARS))
const MAX_LEGACY_STORE_CHARS = 2 * 1024 * 1024
const MAX_SESSION_KEY_CHARS = 512
const MAX_JOURNALED_MESSAGES = 24
const MAX_TEXT_PART_CHARS = 64 * 1024
const MAX_METADATA_CHARS = 2 * 1024
const MAX_USER_ATTACHMENT_REFS = 256
const MAX_USER_ATTACHMENT_REF_CHARS = 64 * 1024
/** Streaming commits arrive every ~40ms; localStorage writes are synchronous.
 *  Coalesce writes for 400ms (scaling up to 2000ms under multi-session
 *  concurrency and staggering bursts across a single shared timer), with
 *  incoming commits draining overdue checkpoints. A native fallback keeps quiet
 *  tails independent of hidden paint/timer throttling; blocked event loops and
 *  OS sleep still prevent a hard crash-loss bound. */
const PERSIST_THROTTLE_MS = 400
const MAX_PERSIST_THROTTLE_MS = 2_000
const MAX_PERSIST_WRITES_PER_TICK = 2
const PERSIST_STAGGER_MS = 100

// A renderer can accumulate one entry per session over its lifetime. Sweep the
// bounded v2 namespace once on first journal access; never scan it on the
// 400ms streaming write path.
let sessionStoreSwept = false

export interface InFlightTurnSnapshot {
  /** The owner admission whose execution streamed this tail (`turnAdmissionId`); absent from older entries and from
   *  owners that stamp no execution. */
  admissionId?: string
  messages: ChatMessage[]
  streamId: null | string
  turnStartedAt: null | number
  updatedAt: number
}

export interface JournalableSessionState {
  awaitingResponse: boolean
  busy: boolean
  messages: ChatMessage[]
  storedSessionId: null | string
  streamId: null | string
  turnAdmissionId?: null | string
  turnStartedAt: null | number
}

interface JournalStore {
  entries: Record<string, InFlightTurnSnapshot>
  version: typeof STORE_VERSION
}

export interface InFlightRecoveryResult {
  applied: boolean
  /** The journaled turn is finished (the base holds its completed reply, or the
   *  owner no longer lists it): the journal entry is stale and has been cleared. */
  caughtUp: boolean
  messages: ChatMessage[]
  streamId: null | string
  turnStartedAt: null | number
  /** The recovered turn's admission when it may still be pending on the owner: the session's live turn now runs it. */
  admissionId?: null | string
}

/** What a session's owner has not finished, from its reopen snapshot's pending
 *  list (`pending`): every admission still queued, running, or lost in a crash
 *  (`unknown`), by the owner's admission id and the client's submission id. */
export interface OwnerPendingTurns {
  admissionIds: ReadonlySet<string>
  submissionIds: ReadonlySet<string>
  /** The owner's currently executing non-steering admission (`status === 'started' && !steering`), if any. */
  runningAdmissionId?: null | string
  /** The input/submission id of the owner's currently executing non-steering admission, if any. */
  runningSubmissionId?: null | string
  /** The owner listed any admission at all. */
  listed: boolean
  /** The page beside this list could not be read after the owner answered, so it may lack a finished turn's reply:
   *  that turn's journal folds as settled output instead of being retired. */
  replyUnread?: boolean
}

/** The owner's pending list, or undefined when the snapshot carries none (an
 *  owner without an admission ledger): then only the transcript can judge. */
export function ownerPendingTurns(pendingSubmissions: unknown): OwnerPendingTurns | undefined {
  if (!Array.isArray(pendingSubmissions)) {
    return undefined
  }

  const ids = (field: 'admission_id' | 'input_id') =>
    new Set(pendingSubmissions.flatMap(raw => (typeof raw?.[field] === 'string' ? [raw[field] as string] : [])))

  const running = pendingSubmissions.find(raw => raw?.status === 'started' && raw?.steering !== true)

  return {
    admissionIds: ids('admission_id'),
    submissionIds: ids('input_id'),
    runningAdmissionId: typeof running?.admission_id === 'string' ? running.admission_id : null,
    runningSubmissionId: typeof running?.input_id === 'string' ? running.input_id : null,
    listed: pendingSubmissions.length > 0
  }
}

/** The admission the owner executes now: its pending list's `started` row (a queued row in transfer to that
 *  execution also reads `started`, flagged `steering`). Null when it lists none. */
export function runningAdmission(pendingSubmissions: unknown): null | string {
  const row = Array.isArray(pendingSubmissions)
    ? pendingSubmissions.find(raw => raw?.status === 'started' && raw?.steering !== true)
    : undefined

  return typeof row?.admission_id === 'string' ? row.admission_id : null
}

// An entry that names no execution (an older build's) falls back to its prompts: a send's optimistic prompt is
// `user-<submission id>` (use-prompt-actions/submit.ts). That is the id of the prompt's FIRST send only: a
// regenerate keeps the bubble and a queue drain adds none, which is why entries now carry `admissionId`.
const SUBMITTED_PROMPT_ID = /^user-([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$/i

/** A journaled turn the owner no longer lists has finished: its stored rows are
 *  the transcript, wherever the loaded page ends, so the journal is stale. A
 *  listed turn is still running (folded live) or was lost in a crash (`unknown`:
 *  recovered, which is what the journal is for). An entry that names neither its
 *  execution nor a sent prompt can only be judged finished when the owner lists nothing. */
function ownerFinishedJournaledTurn(snapshot: InFlightTurnSnapshot, owner: OwnerPendingTurns): boolean {
  if (typeof snapshot.admissionId === 'string') {
    return !owner.admissionIds.has(snapshot.admissionId)
  }

  const submissions = snapshot.messages.flatMap(message =>
    message.role === 'user' ? (SUBMITTED_PROMPT_ID.exec(message.id)?.slice(1, 2) ?? []) : []
  )

  return submissions.length > 0 ? !submissions.some(id => owner.submissionIds.has(id)) : !owner.listed
}

function snapshotMatchesRunningTurn(snapshot: InFlightTurnSnapshot, owner: OwnerPendingTurns | undefined): boolean {
  if (!owner) {
    return false
  }

  if (typeof snapshot.admissionId === 'string') {
    return owner.runningAdmissionId !== undefined
      ? owner.runningAdmissionId === snapshot.admissionId
      : owner.admissionIds.has(snapshot.admissionId)
  }

  const submissions = snapshot.messages.flatMap(message =>
    message.role === 'user' ? (SUBMITTED_PROMPT_ID.exec(message.id)?.slice(1, 2) ?? []) : []
  )

  if (submissions.length === 0) {
    return false
  }

  return owner.runningSubmissionId !== undefined
    ? Boolean(owner.runningSubmissionId && submissions.includes(owner.runningSubmissionId))
    : submissions.some(id => owner.submissionIds.has(id))
}

/** Whether the session's journal holds a turn its owner has finished (see `ownerFinishedJournaledTurn`). */
export function journaledTurnFinished(storedSessionId: null | string, owner: OwnerPendingTurns | undefined): boolean {
  const snapshot = owner ? readInFlightTurnJournal(storedSessionId) : null

  return Boolean(owner && snapshot && ownerFinishedJournaledTurn(snapshot, owner))
}

function storage(): Storage | null {
  try {
    return typeof window === 'undefined' ? null : window.localStorage
  } catch {
    return null
  }
}

function sessionStorageKey(storedSessionId: string): null | string {
  try {
    const encoded = encodeURIComponent(storedSessionId)

    return encoded.length > 0 && encoded.length <= MAX_SESSION_KEY_CHARS ? `${STORAGE_PREFIX}${encoded}` : null
  } catch {
    return null
  }
}

function readRaw(store: Storage, key: string): null | string {
  try {
    return store.getItem(key)
  } catch {
    return null
  }
}

function removeRaw(store: Storage, key: string): void {
  try {
    store.removeItem(key)
  } catch {
    // Best-effort recovery state must not interrupt chat streaming.
  }
}

function writeRaw(store: Storage, key: string, value: string): boolean {
  try {
    store.setItem(key, value)

    return true
  } catch {
    return false
  }
}

function isOptionalFiniteNumber(value: unknown): boolean {
  return value === undefined || (typeof value === 'number' && Number.isFinite(value))
}

function isValidSnapshotPart(part: unknown): boolean {
  if (!part || typeof part !== 'object') {
    return false
  }

  const candidate = part as Record<string, unknown>

  if (
    typeof candidate.type !== 'string' ||
    !isOptionalFiniteNumber(candidate.sourceRowId) ||
    !isOptionalFiniteNumber(candidate.timestamp) ||
    !isOptionalFiniteNumber(candidate.completedAt)
  ) {
    return false
  }

  if (candidate.type === 'text' || candidate.type === 'reasoning') {
    return (
      typeof candidate.text === 'string' && (candidate.parentId === undefined || typeof candidate.parentId === 'string')
    )
  }

  if (candidate.type === 'tool-call') {
    return (
      typeof candidate.toolName === 'string' &&
      (candidate.toolCallId === undefined || typeof candidate.toolCallId === 'string') &&
      (candidate.isError === undefined || typeof candidate.isError === 'boolean')
    )
  }

  return true
}

function validSubmission(message: ChatMessage): boolean {
  return (
    (message.pending === undefined || typeof message.pending === 'boolean') &&
    isOptionalFiniteNumber(message.timestamp) &&
    (message.submissionId === undefined || typeof message.submissionId === 'string') &&
    (message.queuedTurnStarted === undefined || typeof message.queuedTurnStarted === 'boolean')
  )
}

function isSnapshot(value: unknown): value is InFlightTurnSnapshot {
  if (!value || typeof value !== 'object') {
    return false
  }

  const snapshot = value as Partial<InFlightTurnSnapshot>

  return (
    Array.isArray(snapshot.messages) &&
    snapshot.messages.every(
      message =>
        Boolean(message) &&
        typeof message === 'object' &&
        typeof message.id === 'string' &&
        ['assistant', 'system', 'tool', 'user'].includes(message.role) &&
        Array.isArray(message.parts) &&
        message.parts.every(isValidSnapshotPart) &&
        validSubmission(message) &&
        (message.error === undefined || typeof message.error === 'string') &&
        (message.branchGroupId === undefined || typeof message.branchGroupId === 'string') &&
        (message.hidden === undefined || typeof message.hidden === 'boolean') &&
        (message.interim === undefined || typeof message.interim === 'boolean') &&
        (message.recovered === undefined || typeof message.recovered === 'boolean') &&
        (message.durableComplete === undefined || typeof message.durableComplete === 'boolean') &&
        (message.attachmentRefs === undefined ||
          (Array.isArray(message.attachmentRefs) && message.attachmentRefs.every(ref => typeof ref === 'string'))) &&
        isOptionalFiniteNumber(message.rowId)
    ) &&
    (snapshot.streamId === null || typeof snapshot.streamId === 'string') &&
    (snapshot.turnStartedAt === null || typeof snapshot.turnStartedAt === 'number') &&
    typeof snapshot.updatedAt === 'number' &&
    Number.isFinite(snapshot.updatedAt)
  )
}

function parseSnapshot(raw: string): InFlightTurnSnapshot | null {
  if (raw.length > MAX_ENTRY_CHARS) {
    return null
  }

  try {
    const parsed = JSON.parse(raw)

    return isSnapshot(parsed) ? parsed : null
  } catch {
    return null
  }
}

function serializeSnapshot(snapshot: InFlightTurnSnapshot): string | null {
  let messages = snapshot.messages

  while (messages.length > 0) {
    try {
      const raw = JSON.stringify({ ...snapshot, messages })

      if (raw.length <= MAX_ENTRY_CHARS) {
        return raw
      }
    } catch {
      return null
    }

    // Keep the join-key row and newest assistant progress while dropping the
    // oldest sealed rows. If those two rows alone do not fit, the caller must
    // avoid replacing an older recoverable snapshot with a tombstone.
    if (messages.length <= 2) {
      return null
    }

    messages = [messages[0], ...messages.slice(2)]
  }

  return null
}

function sweepSessionStore(store: Storage, reserveSlot = false): void {
  if (sessionStoreSwept) {
    return
  }

  sessionStoreSwept = true

  try {
    const sessionKeys: string[] = []

    for (let index = 0; index < store.length; index += 1) {
      const key = store.key(index)

      if (key?.startsWith(STORAGE_PREFIX)) {
        sessionKeys.push(key)
      }
    }

    const liveEntries: Array<{ key: string; snapshot: InFlightTurnSnapshot }> = []
    const migrated = readRaw(store, LEGACY_MIGRATION_KEY) !== null

    for (const key of sessionKeys) {
      const raw = readRaw(store, key)

      // A tombstone is intentional state. It suppresses the stale v1
      // predecessor until the one-shot migration removes the aggregate.
      if (raw === DISCARDED_SNAPSHOT_RAW) {
        if (migrated) {
          removeRaw(store, key)
        }

        continue
      }

      const snapshot = raw ? parseSnapshot(raw) : null

      if (!snapshot || isExpired(snapshot)) {
        removeRaw(store, key)

        continue
      }

      liveEntries.push({ key, snapshot })
    }

    liveEntries
      .sort((left, right) => right.snapshot.updatedAt - left.snapshot.updatedAt)
      .slice(reserveSlot ? MAX_ENTRIES - 1 : MAX_ENTRIES)
      .forEach(entry => removeRaw(store, entry.key))
  } catch {
    // The journal is best effort; a storage enumeration failure must not
    // interrupt renderer work or turn persistence.
  }
}

function boundedString(value: string, maxChars: number): string {
  return value.length <= maxChars ? value : value.slice(0, maxChars)
}

// `text` is made a string before it is bounded: a part holding anything else (a row put in the
// store without passing hydration) would otherwise throw here or be written as a snapshot the
// reader rejects.
function boundedPart(part: ChatMessagePart): ChatMessagePart | null {
  const timestamp =
    'timestamp' in part && typeof part.timestamp === 'number' && Number.isFinite(part.timestamp)
      ? { timestamp: part.timestamp }
      : {}

  if (part.type === 'text') {
    return {
      type: 'text',
      text: boundedString(textFromUnknown(part.text), MAX_TEXT_PART_CHARS),
      ...timestamp,
      ...(part.sourceRowId === undefined ? {} : { sourceRowId: part.sourceRowId }),
      ...(part.parentId === undefined ? {} : { parentId: boundedString(part.parentId, MAX_METADATA_CHARS) })
    }
  }

  if (part.type === 'reasoning') {
    return {
      type: 'reasoning',
      text: boundedString(textFromUnknown(part.text), MAX_TEXT_PART_CHARS),
      ...timestamp,
      ...(part.parentId === undefined ? {} : { parentId: boundedString(part.parentId, MAX_METADATA_CHARS) })
    }
  }

  if (part.type === 'tool-call') {
    const completedAt =
      typeof part.completedAt === 'number' && Number.isFinite(part.completedAt) ? { completedAt: part.completedAt } : {}

    // Tool payloads can contain multi-megabyte command output. Recovery only
    // needs invocation identity, timing, and failure state; args/results are
    // available from the backend transcript when it survives.
    return {
      type: 'tool-call',
      toolName: boundedString(part.toolName, MAX_METADATA_CHARS),
      args: {},
      ...timestamp,
      ...completedAt,
      ...(part.toolCallId === undefined ? {} : { toolCallId: boundedString(part.toolCallId, MAX_METADATA_CHARS) }),
      ...(part.result === undefined ? {} : { result: {} }),
      ...(part.isError === undefined ? {} : { isError: part.isError })
    }
  }

  // Rich file/image/data/source parts can embed large payloads. They are not
  // required for in-flight text/tool recovery and remain backend-owned.
  return null
}

const unusableJoinText = (part: ChatMessagePart) =>
  (part.type === 'text' || part.type === 'reasoning') &&
  (typeof part.text !== 'string' || part.text.length > MAX_TEXT_PART_CHARS)

function boundedMessages(messages: ChatMessage[]): ChatMessage[] | null {
  const bounded =
    messages.length <= MAX_JOURNALED_MESSAGES
      ? messages
      : [messages[0], ...messages.slice(-(MAX_JOURNALED_MESSAGES - 1))]

  // User text and attachment refs are the recovery join key. Truncating either
  // could attach a journal tail to the wrong transcript row, so pathological
  // prompts skip journaling instead of weakening the match. Text that is not a
  // string is no key at all: it is skipped the same way, not rewritten into one.
  if (
    bounded.some(message => {
      if (message.role !== 'user') {
        return false
      }

      if (message.parts.some(unusableJoinText)) {
        return true
      }

      const refs = message.attachmentRefs

      if (!refs) {
        return false
      }

      if (refs.length > MAX_USER_ATTACHMENT_REFS) {
        return true
      }

      let chars = 0

      for (const ref of refs) {
        chars += ref.length

        if (chars > MAX_USER_ATTACHMENT_REF_CHARS) {
          return true
        }
      }

      return false
    })
  ) {
    return null
  }

  return bounded.map(message => ({
    id: boundedString(message.id, MAX_METADATA_CHARS),
    role: message.role,
    parts: message.parts.map(boundedPart).filter((part): part is ChatMessagePart => part !== null),
    ...(message.submissionId ? { submissionId: boundedString(message.submissionId, MAX_METADATA_CHARS) } : {}),
    ...(message.queuedTurnStarted ? { queuedTurnStarted: true } : {}),
    ...(message.timestamp === undefined ? {} : { timestamp: message.timestamp }),
    ...(message.pending === undefined ? {} : { pending: message.pending }),
    ...(message.error === undefined ? {} : { error: boundedString(message.error, MAX_METADATA_CHARS) }),
    ...(message.branchGroupId === undefined
      ? {}
      : { branchGroupId: boundedString(message.branchGroupId, MAX_METADATA_CHARS) }),
    ...(message.hidden === undefined ? {} : { hidden: message.hidden }),
    ...(message.interim === undefined ? {} : { interim: message.interim }),
    ...(message.recovered === undefined ? {} : { recovered: message.recovered }),
    ...(message.durableComplete === undefined ? {} : { durableComplete: message.durableComplete }),
    ...(message.attachmentRefs === undefined
      ? {}
      : {
          attachmentRefs:
            message.role === 'user'
              ? [...message.attachmentRefs]
              : message.attachmentRefs
                  .slice(0, MAX_USER_ATTACHMENT_REFS)
                  .map(ref => boundedString(ref, MAX_METADATA_CHARS))
        }),
    ...(message.rowId === undefined ? {} : { rowId: message.rowId })
  }))
}

function migrateLegacyStore(store: Storage): void {
  if (readRaw(store, LEGACY_MIGRATION_KEY) !== null) {
    return
  }

  const raw = readRaw(store, LEGACY_STORAGE_KEY)

  if (raw === null) {
    return
  }

  // Claim the migration before touching the aggregate. If storage is failing,
  // skip legacy recovery rather than retrying an expensive parse on every read.
  if (!writeRaw(store, LEGACY_MIGRATION_KEY, '1')) {
    return
  }

  // Release the multi-megabyte aggregate before allocating per-session v2
  // entries. The captured string remains available for this one migration.
  removeRaw(store, LEGACY_STORAGE_KEY)

  if (!raw) {
    return
  }

  if (raw.length > MAX_LEGACY_STORE_CHARS) {
    return
  }

  try {
    const parsed = JSON.parse(raw) as Partial<JournalStore>

    if (
      parsed.version !== STORE_VERSION ||
      !parsed.entries ||
      typeof parsed.entries !== 'object' ||
      Array.isArray(parsed.entries)
    ) {
      return
    }

    const existingV2Keys = new Set<string>()

    for (let index = 0; index < store.length; index += 1) {
      const key = store.key(index)

      if (key?.startsWith(STORAGE_PREFIX)) {
        existingV2Keys.add(key)
      }
    }

    const entries = Object.entries(parsed.entries)
      .filter((entry): entry is [string, InFlightTurnSnapshot] => isSnapshot(entry[1]) && !isExpired(entry[1]))
      .sort((a, b) => b[1].updatedAt - a[1].updatedAt)
      .slice(0, Math.max(0, MAX_ENTRIES - existingV2Keys.size))

    for (const [storedSessionId, snapshot] of entries) {
      const key = sessionStorageKey(storedSessionId)
      const messages = boundedMessages(snapshot.messages)
      const value = messages ? serializeSnapshot({ ...snapshot, messages }) : null

      // A v2 snapshot may have been written before the one-shot migration ran.
      // Never replace newer per-session state with its stale v1 predecessor.
      if (key && value && readRaw(store, key) === null) {
        if (writeRaw(store, key, value)) {
          existingV2Keys.add(key)
        }
      }
    }
  } catch {
    // Malformed legacy data is discarded below.
  }
}

function discardSnapshot(store: Storage, key: string): void {
  // Migrate first so an existing v2 key suppresses its stale v1 predecessor,
  // then remove the current session. This keeps every discard path from
  // resurrecting legacy state on a later read.
  migrateLegacyStore(store)
  removeRaw(store, key)
}

function readSnapshot(storedSessionId: string): InFlightTurnSnapshot | null {
  const store = storage()
  const key = sessionStorageKey(storedSessionId)

  if (!store || !key) {
    return null
  }

  sweepSessionStore(store)

  let raw = readRaw(store, key)

  if (!raw) {
    migrateLegacyStore(store)
    raw = readRaw(store, key)
  }

  if (!raw) {
    return null
  }

  const snapshot = parseSnapshot(raw)

  if (!snapshot || isExpired(snapshot)) {
    discardSnapshot(store, key)

    return null
  }

  return snapshot
}

function removeSnapshot(storedSessionId: string): void {
  const store = storage()
  const key = sessionStorageKey(storedSessionId)

  if (store && key) {
    sweepSessionStore(store)

    // Settling a session before the one-shot migration must clear its legacy
    // entry too; otherwise a later read can migrate and resurrect stale state.
    // This aggregate parse is terminal-transition work, never a stream write.
    discardSnapshot(store, key)
  }
}

function isExpired(entry: InFlightTurnSnapshot, now = Date.now()): boolean {
  return now - entry.updatedAt > MAX_AGE_MS
}

function cloneMessages(messages: ChatMessage[]): ChatMessage[] {
  try {
    return JSON.parse(JSON.stringify(messages)) as ChatMessage[]
  } catch {
    return []
  }
}

function attachmentSignature(message: ChatMessage): string {
  return (message.attachmentRefs ?? []).join('\n')
}

function promptSubmissionId(message: ChatMessage): string | undefined {
  return message.submissionId || SUBMITTED_PROMPT_ID.exec(message.id)?.[1]
}

// A stored row the owner ran as a batch holds every batched send, the first one's id first.
function promptHoldsSubmission(message: ChatMessage, submissionId: string): boolean {
  return promptSubmissionId(message) === submissionId || Boolean(message.submissionIds?.includes(submissionId))
}

function findPromptIndex(messages: ChatMessage[], prompt: ChatMessage, runStart?: number): number {
  const afterIndex = runStart ?? -1
  const compatible = (message: ChatMessage) =>
    message.role === 'user' &&
    (prompt.rowId === undefined || message.rowId === undefined || message.rowId === prompt.rowId)
  const submissionId = promptSubmissionId(prompt)

  // Identity outranks content (e.g. blob URLs become retained paths).
  const exact = messages.findLastIndex((row, index) => index >= afterIndex && compatible(row) && (
    submissionId ? promptHoldsSubmission(row, submissionId) :
      prompt.rowId !== undefined ? row.rowId === prompt.rowId : row.id === prompt.id
  ))
  // With the opener outside this page a correction needs identity of its own.
  if (exact >= 0 || runStart === -1) {
    return exact
  }

  // Only the newest content match can stand in for a missing ID. Skipping a different
  // submission to reach a legacy copy would let its old answer retire this turn.
  // A correction can match by content only after the original prompt's stored row.
  const text = normalizedText(chatMessageText(prompt))
  const attachments = attachmentSignature(prompt)
  const fallback = messages.findLastIndex(
    (message, index) =>
      index > afterIndex &&
      (afterIndex < 0 || !promptSubmissionId(message)) &&
      compatible(message) &&
      normalizedText(chatMessageText(message)) === text &&
      attachmentSignature(message) === attachments
  )

  return fallback >= 0 && submissionId && promptSubmissionId(messages[fallback]) ? -1 : fallback
}

function partHasRecoverableContent(part: ChatMessagePart): boolean {
  if (part.type === 'text' || part.type === 'reasoning') {
    return typeof part.text === 'string' && part.text.trim().length > 0
  }

  return part.type === 'tool-call'
}

function assistantHasRecoverableContent(message: ChatMessage): boolean {
  return message.role === 'assistant' && (Boolean(message.error) || message.parts.some(partHasRecoverableContent))
}

/** A live-turn projection row (backend `inflight` via appendLiveSessionProjection,
 *  or a still-streaming local bubble) — as opposed to a completed transcript row. */
function isLiveProjectionRow(message: ChatMessage): boolean {
  return Boolean(message.pending) || isLiveTailReplyId(message.id)
}

/** A row the transcript actually holds: neither a live projection nor a
 *  journal recovery that is still waiting for its durable counterpart. */
function isCommittedRow(message: ChatMessage): boolean {
  return !isLiveProjectionRow(message) && !message.recovered
}

// A sealed live segment or persisted tool round can precede a steer.
// Only cross rows explicitly marked as unfinished, never a final answer.
function continuesPromptRun(row: ChatMessage): boolean {
  return row.role === 'user' || row.durableComplete === false || (row.interim === true && !row.durableComplete)
}

/** Visible tail of the running turn: the streaming assistant row (plus any
 *  interim rows sealed after it) back to the user prompt that started it. */
function recoverableTail(messages: ChatMessage[], streamId: null | string): ChatMessage[] {
  const visible = messages.filter(message => !message.hidden && !queuedPromptAwaitsNextTurn([message]))
  let assistantIndex = -1

  if (streamId) {
    assistantIndex = visible.findIndex(message => message.id === streamId && assistantHasRecoverableContent(message))
  }

  if (assistantIndex < 0) {
    for (let index = visible.length - 1; index >= 0; index -= 1) {
      const message = visible[index]

      if (message.role === 'user') {
        break
      }

      if (assistantHasRecoverableContent(message)) {
        assistantIndex = index

        break
      }
    }
  }

  if (assistantIndex < 0) {
    return []
  }

  // A steer can follow prose sealed mid-stream. Keep the opener as the
  // journal anchor, including the intervening segments in arrival order.
  let start = assistantIndex
  for (let index = assistantIndex - 1; index >= 0; index--) {
    const row = visible[index]
    if (row.role === 'user') {
      start = index
    } else if (start !== assistantIndex && !continuesPromptRun(row)) {
      break
    }
  }

  return visible.slice(start)
}

function normalizeRecoveredTail(tail: ChatMessage[], keepPending: boolean): ChatMessage[] {
  return cloneMessages(tail).map(message =>
    message.role === 'assistant'
      ? {
          ...message,
          pending: keepPending ? (message.pending ?? true) : false,
          ...(keepPending ? {} : { recovered: true })
        }
      : { ...message, pending: false }
  )
}

// Server rows retain their positions. Only unrepresented journal rows are
// inserted at the turn boundary; a matching row contributes its parts once.
function mergeRows(base: ChatMessage[], rows: ChatMessage[], at: number): ChatMessage[] {
  const result = [...base]
  const append: ChatMessage[] = []
  for (const row of rows) {
    const index = base.findIndex(m => m.role === row.role && (m.rowId !== undefined && row.rowId !== undefined
      ? m.rowId === row.rowId : m.id === row.id))
    if (index < 0) {
      append.push(row)
    } else if (row.role === 'assistant') {
      const current = result[index]
      const merged = mergeProgress(overlayProjectionRow(current, row, false), current)
      if (!sameReplySnapshot(current, row)) {
        const extra = current.parts.filter(p => p.type === 'text' && !row.parts.some(q => q.type === 'text' && normalizedText(q.text) === normalizedText(p.text)))
        merged.parts = [...mergeProgress(row, current).parts, ...extra]
      }
      result[index] = merged
    }
  }
  result.splice(at, 0, ...append)
  return result
}

// A projection can already contain folded progress. Use the same identities
// when restoring missing parts and when deciding that history covers them.
function missingProgress(row: ChatMessage, part: ChatMessagePart): boolean {
  if (part.type === 'tool-call') {
    return !part.toolCallId || !row.parts.some(p => sameToolCall(p, part))
  }
  if (part.type === 'reasoning') {
    return !row.parts.some(p => p.type === 'reasoning' && p.parentId === part.parentId && normalizedText(p.text) === normalizedText(part.text))
  }
  return false
}

/** Equal text in the last turn can retire a live row only if the prompts don't identify different sends. */
function journalTailAlreadyCommitted(
  tailAssistants: ChatMessage[],
  baseMessages: ChatMessage[],
  journalPrompt?: ChatMessage
): boolean {
  const recoverable = tailAssistants.filter(assistantHasRecoverableContent)

  if (recoverable.length === 0) {
    return false
  }

  // Hidden prompts (bots mode, slash commands) start turns too.
  const lastTurnStart = baseMessages.findLastIndex(message => message.role === 'user')
  const lastSubmission = lastTurnStart >= 0 ? promptSubmissionId(baseMessages[lastTurnStart]) : undefined
  const journalSubmission = journalPrompt && promptSubmissionId(journalPrompt)
  const canMatchByText =
    !lastSubmission || !journalSubmission || promptHoldsSubmission(baseMessages[lastTurnStart], journalSubmission)

  const identityCovers = (base: ChatMessage, index: number, journaled: ChatMessage) =>
    base.id === journaled.id ||
    (journaled.rowId === undefined ? canMatchByText && index > lastTurnStart : base.rowId === journaled.rowId)

  return recoverable.every(message =>
    baseMessages.some(
      (base, index) =>
        base.role === 'assistant' &&
        !base.hidden &&
        isCommittedRow(base) &&
        identityCovers(base, index, message) &&
        base.error === message.error &&
        normalizedText(chatMessageText(base)) === normalizedText(chatMessageText(message)) &&
        message.parts.every(part => !missingProgress(base, part))
    )
  )
}

function isCommittedPromptRow(message: ChatMessage): boolean {
  return (
    message.role === 'user' &&
    !message.recovered &&
    !message.id.startsWith('user-inflight-') &&
    !message.id.startsWith('user-queued-') &&
    !chatMessageText(message).trimStart().startsWith('[System:')
  )
}

function hasCommittedPromptRow(messages: ChatMessage[]): boolean {
  return messages.some(isCommittedPromptRow)
}

function hasCompletedCommittedReply(messages: ChatMessage[]): boolean {
  return messages.some(
    message =>
      assistantHasRecoverableContent(message) &&
      isCommittedRow(message) &&
      (message.durableComplete === true ||
        (message.durableComplete === undefined &&
          !message.interim &&
          !message.parts.some(part => part.type === 'tool-call')))
  )
}

// A redirect may replace an answer within the same admission. Overlay only
// snapshots of the same stream: either side can have received more deltas.
function sameReplySnapshot(projection: ChatMessage, journalRow: ChatMessage): boolean {
  const current = normalizedText(chatMessageText(projection))
  const saved = normalizedText(chatMessageText(journalRow))

  return saved.startsWith(current) || current.startsWith(saved)
}

interface TailSliceMergeInput {
  baseMessages: ChatMessage[]
  remainder: ChatMessage[]
  start: number
  end: number
  keepPending: boolean
  emptyResult: InFlightRecoveryResult
  correctionTurn?: 'active' | 'unconfirmed'
}

function mergeTailIntoSlice(input: TailSliceMergeInput): InFlightRecoveryResult {
  const { baseMessages, remainder, start, end, keepPending, emptyResult } = input
  const lastJournalRow = remainder.findLast(assistantHasRecoverableContent) ?? null

  const projectionIndex = baseMessages.findLastIndex(
    (message, index) =>
      index >= start && index < end && message.role === 'assistant' && !message.interim && isLiveProjectionRow(message)
  )

  if (projectionIndex < 0) {
    if (remainder.length === 0) {
      return emptyResult
    }

    return {
      applied: true,
      caughtUp: false,
      messages: mergeRows(baseMessages, remainder, end),
      // Only a running turn keeps a stream target; recovered metadata retains
      // the journal independently until durable completion is observed.
      streamId: keepPending ? (lastJournalRow?.id ?? null) : null,
      turnStartedAt: null
    }
  }

  // Backend projection row present: overlay the journal's
  // structure onto it instead of treating it as "caught up" — that is how
  // locally recorded tool progress used to get dropped.
  const projection = baseMessages[projectionIndex]
  const compatible = lastJournalRow && (!input.correctionTurn || sameReplySnapshot(projection, lastJournalRow))
  const sealedRows = remainder.filter(
    message =>
      message !== lastJournalRow &&
      (assistantHasRecoverableContent(message) || (input.correctionTurn === 'active' && message.role === 'user'))
  )
  let merged = projection
  if (lastJournalRow && (compatible || input.correctionTurn === 'active')) {
    merged = mergeProgress(overlayProjectionRow(projection, lastJournalRow, !compatible), projection)
  } else if (lastJournalRow && (lastJournalRow.rowId !== undefined && lastJournalRow.rowId === projection.rowId ||
    lastJournalRow.id === projection.id && !isLiveTailReplyId(projection.id))) {
    merged = mergeRows([projection], [lastJournalRow], 0)[0]
  } else if (lastJournalRow) {
    // A runtime stream address can be recycled across admissions. Without
    // confirmation, seal the distinct snapshot under a replay-stable key.
    const id = lastJournalRow.id === projection.id
      ? `recovered-${baseMessages[start - 1]?.id}-${lastJournalRow.id}`
      : lastJournalRow.id
    sealedRows.push({ ...lastJournalRow, id, pending: false, recovered: true })
  }

  return {
    applied: true,
    caughtUp: false,
    messages: mergeRows(baseMessages.with(projectionIndex, merged), sealedRows, projectionIndex),
    // Idle recovered output must not reopen a streaming bubble.
    streamId: keepPending ? merged.id : null,
    turnStartedAt: null
  }
}

interface UnmatchedTailOptions {
  keepPending: boolean
  promptPredatesPage?: boolean
  sameActiveTurn?: boolean
  turnStartedAt?: null | number
}

function isStalePageTruncatedPrefix(
  baseMessages: ChatMessage[],
  tail: ChatMessage[],
  options: UnmatchedTailOptions
): boolean {
  const committed = baseMessages.filter(isCommittedRow)

  if (committed.length === 0) {
    return false
  }

  if (options.promptPredatesPage) {
    return true
  }

  const tailUser = tail.findLast(message => message.role === 'user')
  const storedRowIds = committed.flatMap(message => (message.rowId !== undefined ? [message.rowId] : []))

  if (tailUser?.rowId !== undefined && storedRowIds.length > 0 && tailUser.rowId < Math.min(...storedRowIds)) {
    return true
  }

  if (options.sameActiveTurn && typeof options.turnStartedAt === 'number') {
    const turnStartedAt = options.turnStartedAt

    return committed.some(message => typeof message.timestamp === 'number' && message.timestamp >= turnStartedAt)
  }

  return false
}

function maxCommittedTimestamp(baseMessages: ChatMessage[]): number | undefined {
  let newest: number | undefined

  for (const message of baseMessages) {
    if (!isCommittedRow(message)) {
      continue
    }

    const candidates = [
      message.timestamp,
      message.completedAt,
      ...message.parts.flatMap(part => [part.timestamp, part.completedAt])
    ]

    for (const value of candidates) {
      if (typeof value === 'number' && Number.isFinite(value) && (newest === undefined || value > newest)) {
        newest = value
      }
    }
  }

  return newest
}

function partOwnTimestamp(part: ChatMessagePart): number | undefined {
  const partTimes: number[] = []

  if ('timestamp' in part && typeof part.timestamp === 'number' && Number.isFinite(part.timestamp)) {
    partTimes.push(part.timestamp)
  }

  if ('completedAt' in part && typeof part.completedAt === 'number' && Number.isFinite(part.completedAt)) {
    partTimes.push(part.completedAt)
  }

  return partTimes.length > 0 ? Math.max(...partTimes) : undefined
}

function earliestPartTimestamp(parts: ChatMessagePart[], fallback?: number): number | undefined {
  const partTimes = parts.flatMap(part => {
    const value =
      'timestamp' in part && typeof part.timestamp === 'number' && Number.isFinite(part.timestamp)
        ? part.timestamp
        : 'completedAt' in part && typeof part.completedAt === 'number' && Number.isFinite(part.completedAt)
          ? part.completedAt
          : undefined

    return value === undefined ? [] : [value]
  })

  return partTimes.length > 0 ? Math.min(...partTimes) : fallback
}

function isNewerUncoveredTool(
  part: Extract<ChatMessagePart, { type: 'tool-call' }>,
  newestCommittedTimestamp: number | undefined,
  committedToolCallIds: ReadonlySet<string>,
  messageTime?: number
): boolean {
  const ownTime = partOwnTimestamp(part) ?? messageTime
  const alreadyCommitted = Boolean(part.toolCallId && committedToolCallIds.has(part.toolCallId))

  return (
    !alreadyCommitted &&
    newestCommittedTimestamp !== undefined &&
    ownTime !== undefined &&
    ownTime >= newestCommittedTimestamp
  )
}

function isPartStale(
  part: ChatMessagePart,
  newestCommittedTimestamp: number | undefined,
  committedToolCallIds: ReadonlySet<string>,
  messageTime?: number
): boolean {
  if (part.type === 'tool-call') {
    return !isNewerUncoveredTool(part, newestCommittedTimestamp, committedToolCallIds, messageTime)
  }

  const ownTime = partOwnTimestamp(part)

  return newestCommittedTimestamp !== undefined && ownTime !== undefined && ownTime < newestCommittedTimestamp
}

function uncoveredPartsOnStalePrompt(
  message: ChatMessage,
  newestCommittedTimestamp: number | undefined,
  committedToolCallIds: ReadonlySet<string>,
  allowUntimedContent: boolean
): ChatMessagePart[] {
  const messageTime =
    typeof message.timestamp === 'number' && Number.isFinite(message.timestamp) ? message.timestamp : undefined
  const firstToolIndex = message.parts.findIndex(part => part.type === 'tool-call')
  const lastStalePartIndex = message.parts.findLastIndex(part =>
    isPartStale(part, newestCommittedTimestamp, committedToolCallIds, messageTime)
  )

  return message.parts.filter((part, index) => {
    if (part.type === 'tool-call') {
      return isNewerUncoveredTool(part, newestCommittedTimestamp, committedToolCallIds, messageTime)
    }

    const ownTime = partOwnTimestamp(part)

    if (ownTime !== undefined) {
      return newestCommittedTimestamp === undefined || ownTime >= newestCommittedTimestamp
    }

    if (index <= lastStalePartIndex) {
      return false
    }

    // Reserve the post-tool exception for untimed text that actually follows a
    // tool call; untimed text before the first tool uses the bubble's timestamp.
    if (firstToolIndex >= 0 && index > firstToolIndex) {
      return allowUntimedContent
    }

    return (
      newestCommittedTimestamp === undefined ||
      (messageTime !== undefined ? messageTime >= newestCommittedTimestamp : allowUntimedContent)
    )
  })
}

function messageMarksStaleBoundary(
  message: ChatMessage,
  newestCommittedTimestamp: number | undefined,
  committedToolCallIds: ReadonlySet<string>
): boolean {
  if (newestCommittedTimestamp === undefined) {
    return false
  }

  const messageTime =
    typeof message.timestamp === 'number' && Number.isFinite(message.timestamp) ? message.timestamp : undefined

  if (messageTime !== undefined && messageTime < newestCommittedTimestamp) {
    return true
  }

  return message.parts.some(part => isPartStale(part, newestCommittedTimestamp, committedToolCallIds, messageTime))
}

function uncoveredSuffixOnStalePrompt(baseMessages: ChatMessage[], tailAssistants: ChatMessage[]): ChatMessage[] {
  const newestCommittedTimestamp = maxCommittedTimestamp(baseMessages)
  const committedToolCallIds = new Set(
    baseMessages.flatMap(message =>
      message.role === 'assistant' && isCommittedRow(message)
        ? message.parts.flatMap(part => (part.type === 'tool-call' && part.toolCallId ? [part.toolCallId] : []))
        : []
    )
  )

  // The journaled prompt predates the loaded page and had no overlapping tool
  // anchor on REST. Retain any uncovered suffix: tool calls whose timing (own
  // part timing, or bubble timestamp for legacy untimed parts) places them
  // at/after the page's latest row (even when parallel tools finish out of part
  // order), newer or post-tool text/reasoning, and newer error-only assistant
  // rows, while carrying stale boundaries across rows for untimed content and
  // dropping older pre-page or untimed-bubble tool calls.
  const trailing: ChatMessage[] = []
  let seenStaleBoundary = false

  for (let index = tailAssistants.length - 1; index >= 0; index -= 1) {
    const message = tailAssistants[index]

    if (!assistantHasRecoverableContent(message)) {
      continue
    }

    const allowUntimedContent = !seenStaleBoundary
    const messageTime =
      typeof message.timestamp === 'number' && Number.isFinite(message.timestamp) ? message.timestamp : undefined
    const errorPassesAge =
      newestCommittedTimestamp === undefined ||
      (messageTime !== undefined ? messageTime >= newestCommittedTimestamp : allowUntimedContent)

    if (message.parts.length === 0) {
      if (errorPassesAge && !journalTailAlreadyCommitted([message], baseMessages)) {
        trailing.unshift(message)
      }
    } else {
      const keptParts = uncoveredPartsOnStalePrompt(
        message,
        newestCommittedTimestamp,
        committedToolCallIds,
        allowUntimedContent
      )

      if (keptParts.length > 0) {
        const candidate: ChatMessage =
          keptParts.length === message.parts.length
            ? message
            : { ...message, parts: keptParts, timestamp: earliestPartTimestamp(keptParts) }

        if (assistantHasRecoverableContent(candidate) && !journalTailAlreadyCommitted([candidate], baseMessages)) {
          trailing.unshift(candidate)
        }
      } else if (Boolean(message.error?.trim()) && errorPassesAge) {
        const candidate: ChatMessage = { ...message, parts: [] }

        if (!journalTailAlreadyCommitted([candidate], baseMessages)) {
          trailing.unshift(candidate)
        }
      }
    }

    if (messageMarksStaleBoundary(message, newestCommittedTimestamp, committedToolCallIds)) {
      seenStaleBoundary = true
    }
  }

  return trailing
}

function mergePageTruncatedTurn(
  baseMessages: ChatMessage[],
  tail: ChatMessage[],
  tailAssistants: ChatMessage[],
  options: UnmatchedTailOptions,
  noop: InFlightRecoveryResult
): InFlightRecoveryResult | null {
  const committedAssistants = baseMessages.filter(message => message.role === 'assistant' && isCommittedRow(message))

  if (!hasCommittedPromptRow(baseMessages)) {
    const remainder = withoutPageTruncatedCoveredPrefix(committedAssistants, tailAssistants)

    if (remainder !== null) {
      if (hasCompletedCommittedReply(committedAssistants)) {
        return { ...noop, caughtUp: true }
      }

      return mergeTailIntoSlice({
        baseMessages,
        remainder,
        start: 0,
        end: baseMessages.length,
        keepPending: options.keepPending,
        emptyResult: options.keepPending ? noop : { ...noop, caughtUp: true }
      })
    }
  }

  if (!isStalePageTruncatedPrefix(baseMessages, tail, options)) {
    return null
  }

  const lastPromptIndex = baseMessages.findLastIndex(isCommittedPromptRow)
  const turnAssistants =
    lastPromptIndex < 0
      ? committedAssistants
      : baseMessages
          .slice(lastPromptIndex + 1)
          .filter(message => message.role === 'assistant' && isCommittedRow(message))

  if (hasCompletedCommittedReply(turnAssistants)) {
    return { ...noop, caughtUp: true }
  }

  const uncoveredSuffix = uncoveredSuffixOnStalePrompt(baseMessages, tailAssistants)

  if (uncoveredSuffix.length === 0) {
    return options.keepPending ? noop : { ...noop, caughtUp: true }
  }

  return mergeTailIntoSlice({
    baseMessages,
    remainder: uncoveredSuffix,
    start: lastPromptIndex + 1,
    end: baseMessages.length,
    keepPending: options.keepPending,
    emptyResult: options.keepPending ? noop : { ...noop, caughtUp: true }
  })
}

function mergeUnmatchedTail(
  baseMessages: ChatMessage[],
  tail: ChatMessage[],
  tailAssistants: ChatMessage[],
  lastJournalRow: ChatMessage | null,
  options: UnmatchedTailOptions,
  noop: InFlightRecoveryResult
): InFlightRecoveryResult {
  const truncated = mergePageTruncatedTurn(baseMessages, tail, tailAssistants, options, noop)

  if (truncated) {
    return truncated
  }

  const prompt = tail.find(message => message.role === 'user')

  if (journalTailAlreadyCommitted(tailAssistants, baseMessages, prompt)) {
    return { ...noop, caughtUp: true }
  }

  const streamId = lastJournalRow?.id ?? null

  return {
    applied: true,
    caughtUp: false,
    messages: mergeRows(baseMessages, tail, baseMessages.length),
    // Recovered output stays journaled without pretending the backend is busy.
    streamId: options.keepPending ? streamId : null,
    turnStartedAt: null
  }
}

// Align the bounded journal run with the stored rows before the reply
// anchor. A greedy text match on A/B/A/C vs A/B/C would skip the stored B.
function restoreEarlierCorrections(base: ChatMessage[], start: number, anchor: number, corrections: ChatMessage[]) {
  const stored = base.slice(start + 1, anchor)
  const pending = corrections.filter(row => {
    const id = promptSubmissionId(row)
    return row.role === 'user' && !(id && promptHoldsSubmission(base[start], id))
  })
  // Longest common subsequence: consume each occurrence once. The journal
  // has at most MAX_JOURNALED_MESSAGES rows; no whole-history matrix.
  const scores = Array.from({ length: stored.length + 1 }, () => new Uint8Array(pending.length + 1))
  const matches = (i: number, j: number) => findPromptIndex([stored[i]], pending[j]) === 0
  for (let i = 0; i < stored.length; i++) {
    for (let j = 0; j < pending.length; j++) {
      scores[i + 1][j + 1] = matches(i, j)
        ? scores[i][j] + 1
        : Math.max(scores[i][j + 1], scores[i + 1][j])
    }
  }
  const run: ChatMessage[] = []
  let i = stored.length
  let j = pending.length
  while (i || j) {
    if (i && j && matches(i - 1, j - 1)) {
      run.push(stored[--i])
      j--
    } else if (i && (!j || scores[i - 1][j] > scores[i][j - 1])) {
      run.push(stored[--i])
    } else {
      const missing = pending[--j]
      if (!base.some(row => row.id === missing.id)) {
        run.push(missing)
      }
    }
  }
  return [...base.slice(0, start + 1), ...run.reverse(), ...base.slice(anchor)]
}

// A legacy gateway can omit correction offsets. For two text-only projections
// of the same submission, compare the underlying wire string, not its slices.
function projectedSnapshotTarget(base: ChatMessage[], tail: ChatMessage[]) {
  const id = promptSubmissionId(tail[0])
  if (!id || !promptHoldsSubmission(base[0], id)) { return }
  const corrections = (rows: ChatMessage[]) => rows.slice(1).filter(row => row.role === 'user')
  const current = corrections(base)
  const saved = corrections(tail)
  if (!saved.length || !current.every(row => row.id.startsWith('user-inflight-correction-'))) { return }
  if (!saved.every((row, i) => current[i]?.id === row.id && chatMessageText(current[i]) === chatMessageText(row))) { return }

  const live = base.filter(row => row.role === 'assistant')
  const journal = tail.filter(row => row.role === 'assistant')
  const target = live.at(-1)
  if (!target?.pending || target.id !== journal.at(-1)?.id) { return }
  if (![...live, ...journal].every(row => isLiveTailReplyId(row.id) && !row.error &&
    row.parts.every(part => part.type === 'text'))) { return }
  const flat = (rows: ChatMessage[]): ChatMessage => ({
    ...target, parts: [{ type: 'text', text: rows.map(chatMessageText).join('') }]
  })
  return matchSnapshotParts([flat(live)], [flat(journal)]).complete ? target.id : undefined
}

function overlayInterval(rows: ChatMessage[], saved: ChatMessage[]) {
  const segment = rows.at(-1)!
  if (!rows.slice(0, -1).every(message => message.durableComplete === false)) { return null }
  const { stored, complete, remainder } = matchSnapshotParts(rows, saved)
  const projected = segment.pending || (segment.interim && segment.id.startsWith('inflight-assistant-segment-'))
  const durable = segment.durableComplete === false && (
    saved.some(message => message.rowId !== undefined && message.rowId === segment.rowId) ||
    segment.parts.some(part => remainder.some(other => sameToolCall(part, other)))
  )
  if (!projected && !durable) { return null }
  if (complete) { return stored }

  // Only overlay progress not already placed on an earlier stored row.
  const row = { ...saved[0], parts: remainder }
  if (!sameReplySnapshot(segment, row)) { return null }
  // An open, unstructured backend dump may include thinking chatter (#76444).
  // A correction seals the answer; until then require evidence of stored parts.
  const flatDump = segment.pending && segment.rowId === undefined &&
    segment.parts.every(part => part.type === 'text' && part.sourceRowId === undefined)
  const overlay = overlayProjectionRow(segment, row, !flatDump && !chatMessageText(row).trim())
  const merged = mergeProgress(overlay, segment)
  return stored.with(-1, durable && chatMessageText(segment) === chatMessageText(merged)
    ? mergeProgress({ ...merged, parts: segment.parts }, merged)
    : merged)
}

// A correction can seal the journal's last reply while the renderer is away.
// Pair intervals from the opener, never by prose alone across a user boundary.
function overlaySnapshotSegments(base: ChatMessage[], start: number, tail: ChatMessage[]) {
  let messages = base
  let saved = 1
  for (let i = start + 1; i < base.length && saved < tail.length; i++) {
    if (base[i].role === 'user') {
      if (tail[saved].role !== 'user' || findPromptIndex([base[i]], tail[saved]) !== 0) { break }
      saved++
      continue
    }
    const first = i
    while (base[i + 1]?.role === 'assistant') { i++ }
    if (base[i + 1]?.role !== 'user' && !base[i].pending) { break }

    const from = saved
    while (saved < tail.length && tail[saved].role === 'assistant') { saved++ }
    if (from === saved) { break }
    if (base[i].pending && saved < tail.length) { break }
    const interval = overlayInterval(base.slice(first, i + 1), tail.slice(from, saved))
    if (!interval) { break }
    if (messages === base) { messages = [...base] }
    interval.forEach((row, index) => { messages[first + index] = row })

    // The owner has advanced beyond this snapshot. Only its open reply, not
    // the matched interim row, may receive the next delta or completion.
    if (saved === tail.length) {
      const rest = base.slice(i).filter(row => !queuedPromptAwaitsNextTurn([row]))
      const reply = rest.at(-1)
      const open = reply?.role === 'assistant' && reply.pending && rest.slice(0, -1).every(continuesPromptRun)
      return { messages, streamId: open ? reply.id : null }
    }
  }
  return { messages, streamId: undefined }
}

function locatePromptRun(baseMessages: ChatMessage[], tail: ChatMessage[]) {
  // Anchor on the latest tail user the base already holds. A steer typed
  // before the first token rides in the tail behind its prompt; when only the
  // prompt persisted, the prompt is the anchor and the steer is recovered
  // output, not a reason to append the prompt a second time.
  let tailUserIndex = tail.findLastIndex(message => message.role === 'user')
  let matchingUserIndex = -1
  const firstUserIndex = tail.findIndex(message => message.role === 'user')
  const turnStart = firstUserIndex < tailUserIndex ? findPromptIndex(baseMessages, tail[firstUserIndex]) : -1

  const boundary = turnStart < 0 ? -1 : baseMessages.findIndex((row, i) => i > turnStart && !continuesPromptRun(row))
  const candidates = boundary < 0 ? baseMessages : baseMessages.slice(0, boundary)

  for (let index = tailUserIndex; index >= 0; index -= 1) {
    const tailUser = tail[index]

    if (tailUser.role !== 'user') {
      continue
    }

    const match = findPromptIndex(candidates, tailUser, index > firstUserIndex ? turnStart : undefined)
    if (match > matchingUserIndex) {
      matchingUserIndex = match
      tailUserIndex = index
      // For an identified run the last STORED correction anchors the live
      // reply. A later journal A in A/B/A can match the earlier stored A;
      // keep looking for B, then recover the unmatched suffix after it.
      if (turnStart < 0) {
        break
      }
    }
  }

  return { firstUserIndex, matchingUserIndex, tailUserIndex, turnStart }
}

export function mergeInFlightMessages(
  baseMessages: ChatMessage[],
  tailMessages: ChatMessage[],
  options: {
    keepPending?: boolean
    promptPredatesPage?: boolean
    sameActiveTurn?: boolean
    turnStartedAt?: null | number
  } = {}
): InFlightRecoveryResult {
  const noop: InFlightRecoveryResult = {
    applied: false,
    caughtUp: false,
    messages: baseMessages,
    streamId: null,
    turnStartedAt: null
  }

  const tail = normalizeRecoveredTail(tailMessages.filter(m => !queuedPromptAwaitsNextTurn([m])), Boolean(options.keepPending))

  if (!tail.some(assistantHasRecoverableContent)) {
    return noop
  }

  const { firstUserIndex, matchingUserIndex, tailUserIndex, turnStart } = locatePromptRun(baseMessages, tail)
  const tailAssistants = tail.slice(tailUserIndex + 1)
  const lastJournalRow = tailAssistants.findLast(assistantHasRecoverableContent) ?? null

  if (matchingUserIndex < 0) {
    return mergeUnmatchedTail(
      baseMessages,
      tail,
      tailAssistants,
      lastJournalRow,
      {
        keepPending: Boolean(options.keepPending),
        promptPredatesPage: options.promptPredatesPage,
        sameActiveTurn: options.sameActiveTurn,
        turnStartedAt: options.turnStartedAt
      },
      noop
    )
  }

  if (options.keepPending && turnStart >= 0) {
    const streamId = projectedSnapshotTarget(baseMessages.slice(turnStart), tail.slice(firstUserIndex))
    if (streamId) { return { ...noop, applied: true, streamId } }
  }

  if (options.sameActiveTurn && options.keepPending && firstUserIndex >= 0) {
    const start = turnStart < 0 ? matchingUserIndex : turnStart
    const snapshot = overlaySnapshotSegments(baseMessages, start, tail.slice(turnStart < 0 ? tailUserIndex : firstUserIndex))
    if (snapshot.streamId !== undefined) {
      return { ...noop, ...snapshot, applied: true }
    }
    baseMessages = snapshot.messages
  }

  const nextUserIndex = baseMessages.findIndex((message, index) => index > matchingUserIndex && message.role === 'user')
  const end = nextUserIndex < 0 ? baseMessages.length : nextUserIndex
  const afterUser = baseMessages.slice(matchingUserIndex + 1, end)

  if (hasCompletedCommittedReply(afterUser)) {
    // A final reply, not merely a persisted tool round, supersedes this tail.
    return { ...noop, caughtUp: true }
  }

  const remainder = withoutCoveredAssistantPrefix(afterUser.filter(isCommittedRow), tailAssistants)
  const restored = turnStart >= 0 && matchingUserIndex > turnStart
    ? restoreEarlierCorrections(baseMessages, turnStart, matchingUserIndex, tail.slice(firstUserIndex + 1, tailUserIndex))
    : baseMessages
  const inserted = restored.length - baseMessages.length
  const hasCorrection = turnStart >= 0 && tail.slice(firstUserIndex + 1).some(row => {
    const id = promptSubmissionId(row)
    return row.role === 'user' && !(id && promptHoldsSubmission(baseMessages[turnStart], id))
  })

  return mergeTailIntoSlice({
    baseMessages: restored,
    remainder,
    correctionTurn: !hasCorrection ? undefined : options.sameActiveTurn ? 'active' : 'unconfirmed',
    start: matchingUserIndex + 1 + inserted,
    end: end + inserted,
    keepPending: Boolean(options.keepPending),
    emptyResult: noop
  })
}

const persistDueAt = new Map<string, number>()
const persistLatest = new Map<string, JournalableSessionState>()
const recentJournalActivity = new Map<string, number>()
let persistSchedule: { cancel: () => void; dueAt: number } | null = null

function effectivePersistThrottleMs(now: number): number {
  for (const [id, lastSeen] of recentJournalActivity) {
    if (now - lastSeen > MAX_PERSIST_THROTTLE_MS && !persistDueAt.has(id)) {
      recentJournalActivity.delete(id)
    }
  }

  const active = Math.max(persistDueAt.size, recentJournalActivity.size)

  // Keep 1–2 concurrent sessions at the 400ms baseline; scale linearly up to
  // 2000ms under heavier multi-session concurrency so parallel turns do not
  // saturate the main thread with synchronous localStorage writes.
  return Math.min(MAX_PERSIST_THROTTLE_MS, PERSIST_THROTTLE_MS * Math.max(1, active - 1))
}

function syncPersistSchedule(now: number): void {
  if (persistDueAt.size === 0) {
    persistSchedule?.cancel()
    persistSchedule = null

    return
  }

  let earliestDueAt = Infinity

  for (const dueAt of persistDueAt.values()) {
    earliestDueAt = Math.min(earliestDueAt, dueAt)
  }

  if (persistSchedule && persistSchedule.dueAt === earliestDueAt) {
    return
  }

  persistSchedule?.cancel()
  const scheduledDueAt = earliestDueAt
  const delayMs = Math.max(0, scheduledDueAt - now)

  persistSchedule = {
    dueAt: scheduledDueAt,
    cancel: scheduleStreamWork(() => {
      persistSchedule = null
      const tickNow = Math.max(performance.now(), scheduledDueAt)
      const dueEntries = [...persistDueAt.entries()]
        .filter(([, dueAt]) => dueAt <= tickNow)
        .sort((left, right) => left[1] - right[1])

      const batch = dueEntries.slice(0, MAX_PERSIST_WRITES_PER_TICK)

      for (const [sessionId] of batch) {
        persistDueAt.delete(sessionId)
        const latest = persistLatest.get(sessionId)

        persistLatest.delete(sessionId)

        if (latest) {
          writeSnapshot(sessionId, latest)
        }
      }

      if (dueEntries.length > MAX_PERSIST_WRITES_PER_TICK) {
        for (const [sessionId] of dueEntries.slice(MAX_PERSIST_WRITES_PER_TICK)) {
          if (persistDueAt.has(sessionId)) {
            persistDueAt.set(sessionId, tickNow + PERSIST_STAGGER_MS)
          }
        }
      }

      syncPersistSchedule(tickNow)
    }, delayMs)
  }
}

/** @internal Test-only reset for module-scoped throttles and sweep state. */
export function resetInFlightTurnJournalStateForTests(): void {
  persistSchedule?.cancel()
  persistSchedule = null
  persistDueAt.clear()
  persistLatest.clear()
  recentJournalActivity.clear()
  sessionStoreSwept = false
}

// An overdue write runs inside the session-state commit, before the new state is published, and
// the timer write has no caller to catch for it. A row the journal cannot read must fail neither:
// the write is dropped and the last good snapshot stays.
function writeSnapshot(storedSessionId: string, state: JournalableSessionState): void {
  const store = storage()
  const key = sessionStorageKey(storedSessionId)

  if (!store || !key) {
    return
  }

  try {
    journalTail(store, key, state)
  } catch {
    tombstoneUnlessRecoverable(store, key)
  }
}

function journalTail(store: Storage, key: string, state: JournalableSessionState): void {
  const tail = recoverableTail(state.messages, state.streamId)

  if (tail.length === 0) {
    return
  }

  sweepSessionStore(store, true)

  const messages = boundedMessages(tail)

  if (!messages) {
    // Keep the timer write path free of aggregate migration. This tiny invalid
    // v2 value suppresses the stale v1 predecessor until read/settle performs
    // the one-shot migration and removes it.
    tombstoneUnlessRecoverable(store, key)

    return
  }

  const raw = serializeSnapshot({
    ...(state.turnAdmissionId ? { admissionId: state.turnAdmissionId } : {}),
    messages,
    streamId: state.streamId,
    turnStartedAt: state.turnStartedAt,
    updatedAt: Date.now()
  })

  if (!raw) {
    // Preserve an older bounded snapshot if the newest assistant row alone is
    // too large. A tombstone is only needed when there is no recoverable v2
    // value, so stale v1 state cannot be resurrected on a later read.
    tombstoneUnlessRecoverable(store, key)

    return
  }

  if (!writeRaw(store, key, raw)) {
    // A quota failure must not leave an older, misleading snapshot behind, or
    // let the stale v1 predecessor be resurrected on a later read.
    tombstoneUnlessRecoverable(store, key)
  }
}

function tombstoneUnlessRecoverable(store: Storage, key: string): void {
  const previous = readRaw(store, key)

  if (previous) {
    const snapshot = parseSnapshot(previous)

    if (snapshot && !isExpired(snapshot)) {
      return
    }
  }

  if (!writeRaw(store, key, DISCARDED_SNAPSHOT_RAW)) {
    removeRaw(store, key)
  }
}

/** Persist the running turn's visible tail (throttled), or clear the entry the
 *  moment the turn settles. Call on every session-state commit. */
export function persistInFlightTurnState(state: JournalableSessionState): void {
  const storedSessionId = state.storedSessionId

  if (!storedSessionId) {
    return
  }

  // `some(recovered)` is a cheap pre-check: this runs on every idle commit of
  // every cached session, and recovered rows are rare.
  if (
    !state.busy &&
    !state.awaitingResponse &&
    !state.streamId &&
    !(
      state.messages.some(message => message.recovered) &&
      recoverableTail(state.messages, null).some(message => message.recovered)
    )
  ) {
    clearInFlightTurnJournal(storedSessionId)

    return
  }

  const now = performance.now()
  recentJournalActivity.set(storedSessionId, now)
  persistLatest.set(storedSessionId, state)

  const dueAt = persistDueAt.get(storedSessionId)

  if (dueAt !== undefined) {
    if (now >= dueAt) {
      persistDueAt.delete(storedSessionId)
      persistLatest.delete(storedSessionId)
      syncPersistSchedule(now)
      writeSnapshot(storedSessionId, state)
    }

    return
  }

  persistDueAt.set(storedSessionId, now + effectivePersistThrottleMs(now))
  syncPersistSchedule(now)
}

export function readInFlightTurnJournal(storedSessionId: null | string): InFlightTurnSnapshot | null {
  if (!storedSessionId) {
    return null
  }

  return readSnapshot(storedSessionId)
}

export interface JournalFallbackAnchors {
  submissionIds: ReadonlySet<string>
  /** Populated only when no submissionId is available; maps toolCallId -> toolName. */
  toolCalls: ReadonlyMap<string, string>
}

/** Submission (or tool-call fallback) identifiers from an unmatched journal
 *  snapshot that need older-page verification during a resume-failed REST
 *  fallback. Empty when no journal exists or the newest page already resolves
 *  the prompt directly. */
export function journalFallbackAnchors(
  storedSessionId: null | string,
  baseMessages: ChatMessage[]
): JournalFallbackAnchors {
  const empty: JournalFallbackAnchors = { submissionIds: new Set<string>(), toolCalls: new Map<string, string>() }
  const snapshot = readInFlightTurnJournal(storedSessionId)

  if (!snapshot) {
    return empty
  }

  const tail = normalizeRecoveredTail(snapshot.messages, false)

  if (!tail.some(assistantHasRecoverableContent)) {
    return empty
  }

  const tailUsers = tail.filter(message => message.role === 'user')

  if (tailUsers.some(tailUser => findPromptIndex(baseMessages, tailUser) >= 0)) {
    return empty
  }

  if (isStalePageTruncatedPrefix(baseMessages, tail, { keepPending: false })) {
    return empty
  }

  const tailUserIndex = tail.findLastIndex(message => message.role === 'user')
  const tailAssistants = tail.slice(tailUserIndex + 1)
  const committedAssistants = baseMessages.filter(message => message.role === 'assistant' && isCommittedRow(message))

  if (
    !hasCommittedPromptRow(baseMessages) &&
    withoutPageTruncatedCoveredPrefix(committedAssistants, tailAssistants) !== null
  ) {
    return empty
  }

  const submissionIds = new Set(tailUsers.map(promptSubmissionId).filter(id => id !== undefined))

  const toolCalls = new Map<string, string>()

  if (submissionIds.size === 0) {
    for (const message of tailAssistants) {
      for (const part of message.parts) {
        if (part.type === 'tool-call' && part.toolCallId) {
          toolCalls.set(part.toolCallId, part.toolName ?? '')
        }
      }
    }
  }

  return { submissionIds, toolCalls }
}

/** Fold a journaled in-flight tail back onto a restored transcript. A no-op
 *  returns `baseMessages` by reference so callers keep their fast-path ref. */
export function recoverInFlightTurnJournal(
  storedSessionId: null | string,
  baseMessages: ChatMessage[],
  options: {
    keepPending?: boolean
    owner?: OwnerPendingTurns
    promptPredatesPage?: boolean
    turnStartedAt?: null | number
  } = {}
): InFlightRecoveryResult {
  const snapshot = readInFlightTurnJournal(storedSessionId)

  if (!snapshot) {
    return {
      applied: false,
      caughtUp: false,
      messages: baseMessages,
      streamId: null,
      turnStartedAt: null,
      admissionId: null
    }
  }

  // The owner's ledger answers directly whether the journaled turn finished,
  // wherever the loaded page ends; the transcript match below can only infer it.
  const finished = Boolean(options.owner && ownerFinishedJournaledTurn(snapshot, options.owner))

  if (finished && !options.owner?.replyUnread) {
    clearInFlightTurnJournal(storedSessionId)

    return {
      applied: false,
      caughtUp: true,
      messages: baseMessages,
      streamId: null,
      turnStartedAt: null,
      admissionId: null
    }
  }

  // A finished turn is never the one running now, so it folds without a stream target or turn clock.
  const keepPending = Boolean(options.keepPending) && !finished
  const sameActiveTurn = keepPending && snapshotMatchesRunningTurn(snapshot, options.owner)

  const recovered = mergeInFlightMessages(baseMessages, snapshot.messages, {
    keepPending,
    promptPredatesPage: options.promptPredatesPage,
    sameActiveTurn,
    turnStartedAt: options.turnStartedAt
  })

  if (recovered.caughtUp) {
    clearInFlightTurnJournal(storedSessionId)
  }

  return {
    ...recovered,
    // Never resurrect a stale stream target on an idle resume: with
    // keepPending=false the session is not running, so the recovered rows are
    // settled history and the journal must clear on the next state update —
    // otherwise the same stale tail is folded again on every open.
    streamId: recovered.applied ? (recovered.streamId ?? (keepPending ? snapshot.streamId : null)) : null,
    turnStartedAt: recovered.applied && !finished ? snapshot.turnStartedAt : null,
    // A turn the owner finished is not the one the session runs now.
    admissionId:
      recovered.applied && !finished && typeof snapshot.admissionId === 'string' ? snapshot.admissionId : null
  }
}

export function clearInFlightTurnJournal(storedSessionId: null | string): void {
  if (!storedSessionId) {
    return
  }

  persistDueAt.delete(storedSessionId)
  persistLatest.delete(storedSessionId)
  recentJournalActivity.delete(storedSessionId)
  syncPersistSchedule(performance.now())

  removeSnapshot(storedSessionId)
}

/** Purge journaled in-flight tails for a deleted session.
 *
 *  Deleting a session removes its authoritative history, but the journal
 *  kept the deleted turn's user prompt and tool calls in localStorage until
 *  the entry aged out — the delete gesture did not reach the local copy (the
 *  sibling `composer-queue` store was already cleared on delete; this one
 *  was missed, which is the #77486 journal requirement).
 *
 *  A session has more than one id, so callers pass every id they hold: the
 *  stored tip, the durable lineage root, and (the sidebar delete) the closing
 *  runtime id. The store keys on the stored id, so each id drains its own key
 *  in a single pass; entries under a stored id NO live path can still name
 *  are NOT reachable this way — those age out under `MAX_AGE_MS`, which is
 *  the retention floor this file already documents. Rotation closes that gap:
 *  `migrateInFlightTurnJournal` re-keys an entry the moment its stored id
 *  rotates, so a mid-lineage tip cannot strand its journal key. */
function migrateSnapshot(store: Storage, oldKey: string, newKey: string, raw: string): void {
  // Copy first, delete second. A crash between the two writes leaves BOTH
  // keys holding the same recoverable tail — resume folds either one — and
  // the old key is still reachable by the id the deleter holds (tip, lineage
  // root, runtime id), so nothing escapes the delete gesture. Deleting first
  // would instead trade recovery for a crash window.
  if (readRaw(store, newKey) === null && !writeRaw(store, newKey, raw)) {
    return
  }

  removeRaw(store, oldKey)
}

/** Re-key a journaled in-flight tail when its session's stored id rotates
 *  (e.g. auto-compression forks a continuation: tip A -> tip B).
 *
 *  The old stored id leaves every live index (`runtimeIdByStoredSessionId`,
 *  tiles, lineage resolution to the tip), so the key under it would otherwise
 *  be unreachable by a later permanent delete and simply age out after
 *  MAX_AGE_MS — a sensitive prompt tail surviving its session's delete.
 *  Move the entry to the new id so recovery keeps working and deletion by
 *  the new id reaches it. A null/cleared new id is a detach, not a rotation —
 *  the old id remains the session's live tip, so its key stays reachable and
 *  is left alone. */
export function migrateInFlightTurnJournal(oldStoredSessionId: string, newStoredSessionId: null | string): void {
  if (!oldStoredSessionId || !newStoredSessionId || oldStoredSessionId === newStoredSessionId) {
    return
  }

  const store = storage()
  const oldKey = sessionStorageKey(oldStoredSessionId)
  const newKey = sessionStorageKey(newStoredSessionId)

  if (!store || !oldKey || !newKey) {
    return
  }

  const raw = readRaw(store, oldKey)

  if (raw === null) {
    return
  }

  // A tombstone or expired entry carries nothing recoverable — retire it.
  const snapshot = raw === DISCARDED_SNAPSHOT_RAW ? null : parseSnapshot(raw)

  if (!snapshot || isExpired(snapshot)) {
    removeRaw(store, oldKey)

    return
  }

  migrateSnapshot(store, oldKey, newKey, raw)
}

export function purgeInFlightTurnJournals(sessionIds: readonly (null | string | undefined)[]): void {
  const store = storage()

  if (!store) {
    return
  }

  for (const storedSessionId of sessionIds) {
    if (storedSessionId) {
      clearInFlightTurnJournal(storedSessionId)
    }
  }
}