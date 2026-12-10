import {
  closeSync,
  existsSync,
  fsyncSync,
  openSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync
} from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join } from 'node:path'

import type { SubmissionDestination } from '../app/submissionDestination.js'
import type { QueueItem } from '../hooks/useQueue.js'
import { t } from '../i18n/runtime.js'

import { mkdirUnderHome } from './profileHome.js'

const directory = (home?: string) =>
  join(home ?? process.env.HERMES_HOME ?? join(homedir(), '.hermes'), 'tui-pending-inputs')

const recordName = /^[0-9a-f-]{36}\.json$/
const successors = new Map<string, SubmissionDestination>()
export let pendingInputRevision = 0
// Ids (unique submissionIds) of queued items not yet on disk: memory holds their only copy, so a
// rebuild from disk keeps them. A save's rename or a remove hands the id back to the disk.
const unsaved = new Set<string>()
// Errors a save threw after its rename (see pendingInputPublished).
const published = new WeakSet<object>()

export function markPendingInputUnsaved(submissionId?: string): void {
  if (submissionId) {
    unsaved.add(submissionId)
  }
}

export function isPendingInputUnsaved(submissionId?: string): boolean {
  return Boolean(submissionId && unsaved.has(submissionId))
}

export const pendingDestinationKey = (destination: SubmissionDestination) =>
  JSON.stringify([destination.profileHome, destination.profile, destination.sid])

export function pendingInputOwner(destination: SubmissionDestination): SubmissionDestination {
  let current = destination
  const seen = new Set<string>()

  while (!seen.has(pendingDestinationKey(current))) {
    const key = pendingDestinationKey(current)
    seen.add(key)
    const next = successors.get(key)

    if (!next) {
      break
    }

    current = next
  }

  return current
}

// Resume authorizes the source → successor mapping; navigation alone does not.
export function migratePendingInputs(previous: SubmissionDestination, successorSid: string, successorStoredSid?: string): void {
  if (!previous.sid || !successorSid || (previous.sid === successorSid && previous.storedSid === successorStoredSid)) {
    return
  }

  const successor = Object.freeze({ ...previous, sid: successorSid, storedSid: successorStoredSid ?? null })

  for (const item of loadPendingInputs(previous, true)) {
    // Cold resume knows the stored ID, not the prior process's runtime handle.
    successors.set(pendingDestinationKey(item.ownerDestination ?? item.destination!), successor)
    item.ownerDestination = successor

    if (!item.failed) {
      item.destination = successor
    }

    savePendingInput(item)
  }

  successors.set(pendingDestinationKey(previous), successor)
  pendingInputRevision++
}

function syncDirectory(dir: string) {
  if (process.platform === 'win32') {
    return
  }

  const fd = openSync(dir, 'r')

  try {
    fsyncSync(fd)
  } finally {
    closeSync(fd)
  }
}

/** The record savePendingInput writes for `item`, serialized; undefined when it saves nothing. */
export function pendingInputRecord(item: QueueItem): string | undefined {
  if (!item.submissionId || !item.destination?.sid) {
    return undefined
  }

  const ownerDestination = pendingInputOwner(item.ownerDestination ?? item.destination)
  const { submissionId, display, text, preparedText, attachments, controlMethod, executionGeneration, inFlight, failed, createdAt, queued, legacyAttempted } = item
  const destination = inFlight || failed ? item.destination : ownerDestination

  return JSON.stringify({
    submissionId,
    destination,
    ownerDestination,
    display,
    text,
    preparedText,
    attachments,
    controlMethod,
    executionGeneration,
    legacyAttempted,
    createdAt,
    queued,
    attempted: inFlight || failed
  })
}

// Separate files avoid read/modify/write loss between two native clients. False when there is
// nothing to save (no submission id or no live session).
export function savePendingInput(item: QueueItem): boolean {
  const record = pendingInputRecord(item)

  if (!record) {
    return false
  }

  const dir = directory(item.destination?.profileHome)
  mkdirUnderHome(dir, dirname(dir), 0o700)
  const path = join(dir, `${item.submissionId}.json`)
  const temporary = `${path}.${process.pid}.tmp`
  writeFileSync(temporary, record, { mode: 0o600, flush: true })
  renameSync(temporary, path)
  // The rename published the record; a directory sync error below still escapes to the caller.
  unsaved.delete(item.submissionId!)

  try {
    syncDirectory(dir)
  } catch (error) {
    if (error instanceof Object) {
      published.add(error)
    }

    throw error
  }

  return true
}

/** Whether `error`, thrown by savePendingInput, came after its rename had already published the record. */
export const pendingInputPublished = (error: unknown): boolean => error instanceof Object && published.has(error)

export function removePendingInput(item: QueueItem, retainInMemory = false): void {
  if (!item.submissionId) {
    return
  }

  const dir = directory(item.destination?.profileHome)
  const present = existsSync(dir)
  if (present) {
    rmSync(join(dir, `${item.submissionId}.json`), { force: true })
  }
  if (retainInMemory) {
    unsaved.add(item.submissionId)
  } else {
    unsaved.delete(item.submissionId)
  }
  if (present) {
    syncDirectory(dir)
  }
}

type StoredRecord = Omit<QueueItem, 'failed' | 'inFlight' | 'settle'> & { attempted?: boolean }

// One record file, validated. Undefined when it is gone: a concurrent client's acknowledgement,
// not corruption. A record that is not a pending input throws.
function readRecord(dir: string, name: string): StoredRecord | undefined {
  let raw: string

  try {
    raw = readFileSync(join(dir, name), 'utf8')
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
      return undefined
    }

    throw error
  }

  const record = JSON.parse(raw)

  if (record.submissionId + '.json' !== name || typeof record.text !== 'string' || typeof record.display !== 'string') {
    throw new Error(t('canonical.queue.invalidRecord', name))
  }

  return record
}

const fromRecord = (record: StoredRecord): QueueItem => ({ ...record, inFlight: false, failed: Boolean(record.attempted) })

const storedRecord = (item: QueueItem) =>
  item.submissionId ? readRecord(directory(item.destination?.profileHome), `${item.submissionId}.json`) : undefined

/** The record saved for `item`, whoever owns it; undefined when none is on disk. */
export function savedPendingInput(item: QueueItem): QueueItem | undefined {
  const record = storedRecord(item)

  return record && fromRecord(record)
}

/** Whether disk holds exactly `record` (from pendingInputRecord) for `item`, every stored field equal. */
export function pendingInputMatches(item: QueueItem, record: string): boolean {
  const stored = storedRecord(item)

  return stored !== undefined && JSON.stringify(stored) === record
}

export function loadPendingInputs(destination: SubmissionDestination, durableResume = false): QueueItem[] {
  const dir = directory(destination.profileHome)

  if (!existsSync(dir)) {
    return []
  }

  return readdirSync(dir)
    .filter(name => recordName.test(name))
    .flatMap(name => {
      const record = readRecord(dir, name)

      if (!record) {
        return []
      }

      const owner = record.ownerDestination ?? record.destination

      if (
        (durableResume
          ? (owner?.storedSid || owner?.sid) !== (destination.storedSid || destination.sid)
          : owner?.sid !== destination.sid) ||
        owner?.profileHome !== destination.profileHome || owner?.profile !== destination.profile
      ) {
        return []
      }

      return [fromRecord(record)]
    })
    .sort((a, b) => (a.createdAt ?? 0) - (b.createdAt ?? 0))
}
