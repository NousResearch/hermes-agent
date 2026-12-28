import { randomUuid } from '@hermes/shared'

import type { ComposerAttachment } from '@/store/composer'
import { landedSends } from '@/store/composer-outbox-landed'
import type { SessionOwnerScope } from '@/store/session-request-router'
import { submissionJournal } from '@/store/submission-journal'

import type { SubmissionDestination } from './submission-destination'
import type { SubmitTextOptions } from './utils'

const STORAGE_KEY = 'hermes.desktop.preparedSubmissions.v1'
// One localStorage key per browser journal entry. Every tab of the origin shares this storage with
// last-writer-wins per KEY, so while the journal was one blob under STORAGE_KEY, two tabs rewriting
// it at once could drop an entry the other had just written or restore one it had just retired.
// Writing or retiring an entry now touches only keys of its own.
export const ENTRY_PREFIX = 'hermes.desktop.preparedSubmissions.v2:'
// The blob may still hold an earlier build's uncertain sends. They stay adoptable from it, behind
// any entry under its own key, and the blob is never rewritten: retiring a key also retires the
// blob's entry there only when that entry carries the retired id, recorded as that id under a
// marker key of its own. So no tab can undo another's retirement, and a different send that a
// still-open tab of the earlier build writes under the same key stays visible.
const LEGACY_RETIRED_PREFIX = 'hermes.desktop.preparedSubmissions.v1.retired:'

export interface PreparedSubmission {
  id: string
  owner: SessionOwnerScope
  attachments: ComposerAttachment[]
  text: string
  displayText?: string
  params: Record<string, unknown>
  legacyAttempted?: boolean
  /** When it was first prepared (epoch ms); entries of earlier builds have none. */
  at?: number
}

// Admitted entries whose durable removal failed (ENOSPC/EIO): journal key -> spent submission id.
// Their identity is spent: no window adopts, lists or slots them again, so a later send is never
// deduplicated into an earlier admission. The tombstone is written BEFORE the journal removal to a
// separate store and read on every journal access, so a reload (fresh module memory) still honors
// it; module memory only covers a tombstone write that itself failed. A tombstone hides only the
// entry carrying that exact id, never a newer send that reused the journal key.
// One localStorage key per tombstone: every window of the origin shares this storage with
// last-writer-wins per KEY, so a single blob let one window's read-modify-write drop the tombstone
// another window had just written for a different entry (and a reload then re-adopted that
// admitted input). Each retirement now writes only the record it owns.
const SPENT_PREFIX = 'hermes.desktop.preparedSubmissions.spent.v2:'
// The pre-v2 single blob: still honored, drained entry by entry as each tombstone clears.
const LEGACY_SPENT_KEY = 'hermes.desktop.preparedSubmissions.spent.v1'
function readLegacySpent(): Record<string, string> {
  const raw = submissionJournal.read(LEGACY_SPENT_KEY)
  const parsed: unknown = raw ? JSON.parse(raw) : {}

  return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, string>) : {}
}

const PREFIXES = [SPENT_PREFIX, ENTRY_PREFIX] as const
type Listed = Record<(typeof PREFIXES)[number], string[]>

// The rest of every key starting with one of the prefixes, by prefix, in one pass over the key
// list. No value is read here: each store is read afterwards, in the order readJournal needs.
function listPrefixed(): Listed {
  const listed = Object.fromEntries(PREFIXES.map(prefix => [prefix, []])) as unknown as Listed

  for (const key of submissionJournal.keys()) {
    const prefix = PREFIXES.find(candidate => key?.startsWith(candidate))

    if (key && prefix) {
      listed[prefix].push(key.slice(prefix.length))
    }
  }

  return listed
}

// The value stored under `prefix` + each of `keys`, by key, where there is one.
function readPrefixed(prefix: string, keys: Iterable<string>): Record<string, string> {
  const values: Record<string, string> = {}

  for (const key of keys) {
    const value = submissionJournal.read(prefix + key)

    if (value) {
      values[key] = value
    }
  }

  return values
}

// Besides the listed tombstones, the one under every key the journal read holds: the key list is
// no snapshot, so a tombstone another tab wrote after it was taken, or that a removal shifted out
// of it, still hides its entry.
function readSpent(listed: string[], journal: Record<string, PreparedSubmission>): Record<string, string> {
  const keys = new Set([...listed, ...Object.keys(journal)])

  return { ...readLegacySpent(), ...readPrefixed(SPENT_PREFIX, keys) }
}

function writeSpent(key: string, id: string | undefined): void {
  if (id !== undefined) {
    submissionJournal.write(SPENT_PREFIX + key, id)

    return
  }

  submissionJournal.write(SPENT_PREFIX + key, null)
  const legacy = readLegacySpent()

  if (!(key in legacy)) {
    return
  }
  delete legacy[key]

  if (Object.keys(legacy).length) {
    submissionJournal.write(LEGACY_SPENT_KEY, JSON.stringify(legacy))
  } else {
    submissionJournal.write(LEGACY_SPENT_KEY, null)
  }
}

// A journal, not an automatic outbox. Only an explicit retry may reuse an
// uncertain admission. Read storage each time so a remount cannot lose it.
async function readJournal(): Promise<Record<string, PreparedSubmission>> {
  const native = window.hermesDesktop?.preparedSubmissions

  const parsed: unknown = JSON.parse(native ? await native.read() : submissionJournal.read(STORAGE_KEY) || '{}')

  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Invalid prepared submission journal')
  }

  const stored = parsed as Record<string, PreparedSubmission>
  const listed = listPrefixed()
  const journal = native ? stored : readBrowserJournal(stored, listed[ENTRY_PREFIX])

  // Tombstones are read only after the entries: a retirement tombstones its entry before removing
  // it, so a tombstone written before an entry was read here is seen and hides that entry.
  for (const [key, id] of Object.entries(readSpent(listed[SPENT_PREFIX], journal))) {
    if (journal[key]?.id === id) {
      delete journal[key]
      // Storage may have recovered since: finish the retirement so the stale entry stops lingering.
      await retireJournalEntry(key, id).then(
        () => clearSpent(key),
        error => console.warn('[prepared-submission-retire]', error)
      )
    } else {
      // No entry read under this key carries the spent id: it is gone, or what reads there now is a
      // different send (under its own key, or the earlier build's blob). Nothing is left to hide.
      clearSpent(key)
    }
  }

  return journal
}

// The entries under their own keys, over the legacy blob's entries not yet retired.
function readBrowserJournal(
  legacy: Record<string, PreparedSubmission>,
  listed: string[]
): Record<string, PreparedSubmission> {
  // Only a key the blob holds can carry a marker that matters, so each is read by name, not listed.
  for (const [key, id] of Object.entries(readPrefixed(LEGACY_RETIRED_PREFIX, Object.keys(legacy)))) {
    if (legacy[key]?.id === id) {
      delete legacy[key]
    }
  }

  const entries = Object.entries(readPrefixed(ENTRY_PREFIX, listed)).map(([key, entry]) => [key, JSON.parse(entry)])

  return { ...legacy, ...Object.fromEntries(entries) }
}

function clearSpent(key: string): void {
  // A failed deletion still needs its durable tombstone on reload.
  if (
    !submissionJournal.needsMirror(ENTRY_PREFIX + key) &&
    !submissionJournal.needsMirror(LEGACY_RETIRED_PREFIX + key)
  ) {
    writeSpent(key, undefined)
  }
}

async function retireJournalEntry(key: string, id: string): Promise<void> {
  const native = window.hermesDesktop?.preparedSubmissions

  if (native) {
    await native.update(key, null)

    return
  }

  // Remove first: under a full quota, the space this frees can let the marker write succeed.
  submissionJournal.write(ENTRY_PREFIX + key, null)
  const legacy: Record<string, PreparedSubmission> = JSON.parse(submissionJournal.read(STORAGE_KEY) || '{}')

  // Only the entry carrying this id: the blob may hold a different send an earlier-build tab wrote.
  if (legacy[key]?.id === id) {
    submissionJournal.write(LEGACY_RETIRED_PREFIX + key, id)
  }
}

export function preparedSubmissionKey(
  target: string | null | undefined,
  destination: SubmissionDestination,
  rawText: string,
  attachments: ComposerAttachment[],
  options?: SubmitTextOptions
): string {
  return JSON.stringify([
    destination.scopeKey,
    target,
    options?.retryText ?? rawText,
    attachments.map(a => a.occurrenceId ?? a.id),
    options?.displayKind,
    Boolean(options?.fromQueue),
    // Slash expands once, then retries the prepared wire payload, not a new
    // generated ID/expansion. Explicit queue IDs remain distinct intents.
    options?.retryText && !options.fromQueue ? null : options?.submission_id
  ])
}

async function listPreparedDrafts(target: string, scopeKey: string) {
  return Object.entries(await readJournal()).flatMap(([key, entry]) => {
    const [scope, session, text, , displayKind, fromQueue, submissionId] = JSON.parse(key)

    // An ordinary draft restores with its own identity, so sending it again is the
    // explicit retry of that entry. Queue and slash submissions own their recovery
    // (historical slash keys omit submissionId; the retained invocation is excluded).
    return scope === scopeKey &&
      session === target &&
      !displayKind &&
      !fromQueue &&
      (!submissionId || submissionId === entry.id) &&
      !String(text).trimStart().startsWith('/') &&
      !entry.legacyAttempted
      ? [{ key, id: entry.id, text: String(text), attachments: entry.attachments, at: entry.at }]
      : []
  })
}

/** The chat's image sends that never reached it. A send whose window closed (or whose connection
 *  dropped) before the gateway's answer came back keeps its entry even when it was delivered, so the
 *  chat itself is asked first, by submission id: every delivered entry is retired, the text-only
 *  ones no card shows included. */
export async function listPreparedImageDrafts(target: string, scopeKey: string) {
  const drafts = await listPreparedDrafts(target, scopeKey)
  const sentAt = drafts.every(draft => draft.at) ? Math.min(...drafts.map(draft => draft.at!)) : undefined
  const landed = await landedSends(
    target,
    drafts.map(draft => draft.id),
    sentAt
  )

  for (const { key, id } of drafts.filter(draft => landed.has(draft.id))) {
    // Retirement tombstones the id first: a failed removal is finished by a later read.
    await removePreparedSubmission(key, id).catch(error => console.warn('[prepared-submission-retire]', error))
  }

  return drafts.filter(
    draft => !landed.has(draft.id) && draft.attachments.some(attachment => attachment.kind === 'image')
  )
}

export async function readPreparedSubmission(key: string): Promise<PreparedSubmission | undefined> {
  return (await readJournal())[key]
}

// Uncertain sends this window journaled or adopted: journal key -> release of its Web Lock.
// The journal is shared by every window of the origin; a held lock marks an entry whose
// window is alive, and only that window may retry it. A closed window's lock is freed, so its
// entry stays adoptable after a reload.
// Web Locks exist only in secure contexts, so the Webapp served over plain HTTP to a
// non-loopback address has none, while its tabs still share this journal. The browser gives
// such a page no other atomic cross-tab primitive, so nothing is excluded there. Two tabs' sends
// are kept apart instead: a new send gets a key no other send uses (preparedSubmissionSlot), and
// adoption matches an exact submission id, so two tabs that adopt one entry both send its
// retained request id and payload, which the gateway admits once.
const owned = new Map<string, () => void>()

const webLocks = () => (typeof navigator === 'undefined' ? undefined : navigator.locks)

async function requestSubmissionLock(
  locks: LockManager,
  key: string,
  callback: LockGrantedCallback<Promise<void> | null>
) {
  const name = `${STORAGE_KEY}.${key}`

  // Keep the same lock as older tabs wherever possible. A busy lock returns null,
  // not a rejection: only retry WebKit's oversized-name refusal (#151619).
  try {
    return await locks.request(name, { ifAvailable: true }, callback)
  } catch (error) {
    if (name.length <= 1024 || !(error instanceof DOMException) || error.name !== 'NotSupportedError') {
      throw error
    }
  }

  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(key))
  const hex = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('')

  return locks.request(`${STORAGE_KEY}.sha256:${hex}`, { ifAvailable: true }, callback)
}

function holdPreparedSubmission(key: string): Promise<boolean> {
  const locks = webLocks()

  if (owned.has(key)) {
    return Promise.resolve(true)
  }

  if (!locks) {
    owned.set(key, () => undefined)

    return Promise.resolve(true)
  }

  return new Promise<boolean>((acquired, reject) => {
    void requestSubmissionLock(locks, key, lock => {
      if (!lock) {
        acquired(false)

        return null
      }

      return new Promise<void>(release => {
        owned.set(key, release)
        acquired(true)
      })
    }).catch(reject)
  })
}

const sameDestination = (intent: string, key: string) => {
  const [scope, session] = JSON.parse(intent)
  const [savedScope, savedSession] = JSON.parse(key)

  return scope === savedScope && session === savedSession
}

/** The retained entry an explicit retry may reuse: the one carrying exactly `submissionId` on the
 *  same destination (scope + session) as `intent`, held by this window or left by a closed one.
 *  Equal text never selects an entry: a new message is a new intent even when it repeats an
 *  uncertain one. With Web Locks, a live other window's uncertain send is never adopted. */
export async function adoptPreparedSubmission(
  intent: string,
  submissionId: string
): Promise<{ key: string; entry: PreparedSubmission } | undefined> {
  const journal = await readJournal()

  const keys = Object.keys(journal)
    .filter(key => journal[key].id === submissionId && sameDestination(intent, key))
    .sort()

  for (const key of keys) {
    if (await holdPreparedSubmission(key)) {
      return { key, entry: journal[key] }
    }
  }

  return undefined
}

// `crypto.randomUUID` exists only in secure contexts; `getRandomValues` exists in every context.
const sendNonce = () =>
  Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, '0')).join('')

/** A journal key for a NEW send of `intent`, held by this window. Never another live window's
 *  entry, so a separate send from another window cannot overwrite or share its identity. Without
 *  Web Locks no window can tell which keys a live one holds, so every send gets a fresh key: a
 *  slash command's intent carries no submission id, and two tabs would otherwise share it. */
export async function preparedSubmissionSlot(intent: string): Promise<string> {
  if (!webLocks()) {
    return JSON.stringify([...JSON.parse(intent), sendNonce()])
  }

  if (!(await readJournal())[intent] && (await holdPreparedSubmission(intent))) {
    return intent
  }
  const key = JSON.stringify([...JSON.parse(intent), randomUuid()])
  await holdPreparedSubmission(key)

  return key
}

export async function writePreparedSubmission(key: string, entry: PreparedSubmission): Promise<void> {
  const native = window.hermesDesktop?.preparedSubmissions

  if (native) {
    await native.update(key, JSON.stringify(entry))
    clearSpent(key)

    return
  }

  // Browser-only clients retain reload recovery, not a process-crash guarantee.
  // Native write failures never fall back here: a write the native journal refused is not retained.
  submissionJournal.write(ENTRY_PREFIX + key, JSON.stringify(entry), entry.legacyAttempted)
  clearSpent(key)
}

/** Journal a send under its key (the retained one, else a new slot for `intent`) WITHOUT holding
 *  the socket send behind it. Waiting for the IPC ACK first let the optimistic render run ahead of
 *  `prompt.submit` on every Enter. The submit awaits this before sending only a payload nothing else
 *  can rebuild (submit.ts sendSurvivesUnjournaled: a plain typed send is held whole by the composer
 *  outbox until its outcome, a retried one is already on disk). Otherwise it awaits it only where
 *  the entry must exist: before re-writing it (legacy downgrade), before retiring it (a retirement
 *  racing ahead of its write would leave a stale entry), and before reporting a failed send (an
 *  explicit retry adopts the entry by id). A write that fails after an accepted send never turns
 *  that send into a failure: re-sending an admitted turn is the one outcome worse than a lost entry. */
export function journalPreparedSubmission(
  retainedKey: string | undefined,
  intent: () => string,
  entry: PreparedSubmission
): Promise<string> {
  // A retried entry of an earlier build stays undated: it may have landed long before this retry.
  if (!retainedKey) {
    entry.at ??= Date.now()
  }

  const journaled = (async () => {
    const key = retainedKey ?? (await preparedSubmissionSlot(intent()))
    await writePreparedSubmission(key, entry)

    return key
  })()

  // Observed by the caller at its first dependent step; never an unhandled rejection meanwhile.
  journaled.catch(() => undefined)

  return journaled
}

/** Retire an admitted entry. Its identity is spent — durably, in a separate store — before the
 *  journal removal is attempted, so a failed removal can only leave a stale file entry that every
 *  later read (this window, a reload, another window) hides and retries, never a reusable one. */
export async function removePreparedSubmission(key: string, id: string): Promise<void> {
  writeSpent(key, id)
  await retireJournalEntry(key, id)
  clearSpent(key)
  owned.get(key)?.()
  owned.delete(key)
}
