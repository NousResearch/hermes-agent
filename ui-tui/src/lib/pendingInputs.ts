import { randomUUID } from 'node:crypto'
import {
  closeSync,
  existsSync,
  fsyncSync,
  linkSync,
  openSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
  unlinkSync,
  writeFileSync,
  writeSync
} from 'node:fs'
import { homedir, hostname } from 'node:os'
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

// One lock per profile journal, shared by every TUI client on this machine: each save and removal,
// and each read a write depends on (a move's rollback check), runs under it, so no other client's
// write lands in between. Reads alone take no lock: a record is published whole by rename, so a
// reader sees the old file, the new one, or none. The lock is a file holding its owner's host, pid,
// start time and a unique token, published whole (see createLock). A waiter takes it over once that
// pid is gone (same host) or it is older than `stale` ms, and gives up after `wait` ms: the write
// then throws like any failed save. Reentrant within a process. Exported for tests only.
export const journalLockTiming = { poll: 5, stale: 10_000, wait: 5_000 }
const heldLocks = new Set<string>()
const sleepSync = (ms: number) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms)

function readText(path: string): string | undefined {
  try {
    return readFileSync(path, 'utf8')
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
      return undefined
    }

    throw error
  }
}

const isAlive = (pid: number) => {
  try {
    process.kill(pid, 0)

    return true
  } catch (error) {
    return (error as NodeJS.ErrnoException).code !== 'ESRCH'
  }
}

// The lock's content when it is stale (its owner gone, or older than `stale` ms), else undefined.
function staleLock(lock: string): string | undefined {
  const content = readText(lock)

  if (content === undefined) {
    return undefined
  }

  let owner: { at?: unknown; host?: unknown; pid?: unknown } = {}

  try {
    owner = JSON.parse(content)
  } catch {
    // Empty: only the no-hard-link fallback in createLock leaves one, between creating and writing
    // it (or a crash there). Judged by the file's age alone.
  }

  const at = typeof owner.at === 'number' ? owner.at : statSync(lock, { throwIfNoEntry: false })?.mtimeMs

  if (at === undefined) {
    return undefined
  }

  const dead = owner.host === hostname() && typeof owner.pid === 'number' && !isAlive(owner.pid)

  return dead || Date.now() - at > journalLockTiming.stale ? content : undefined
}

// Removes `lock` if it still holds `content`. Breakers take turns under a guard so that one cannot
// remove the lock another has just taken over. False if another breaker holds the guard.
function breakLock(lock: string, content: string): boolean {
  const guard = `${lock}.break`
  let fd: number

  try {
    fd = openSync(guard, 'wx', 0o600)
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'EEXIST') {
      throw error
    }

    // A breaker holds it for a read and an unlink; one left behind by a killed breaker ages out.
    const guardTime = statSync(guard, { throwIfNoEntry: false })?.mtimeMs

    if (guardTime !== undefined && Date.now() - guardTime > journalLockTiming.stale) {
      rmSync(guard, { force: true })
    }

    return false
  }

  try {
    // Still the lock judged stale, and still stale: a lock that replaced it meanwhile (another
    // breaker's, or a fresh empty one from the fallback) has another token or a fresh age.
    if (staleLock(lock) === content) {
      rmSync(lock, { force: true })
    }
  } finally {
    closeSync(fd)
    rmSync(guard, { force: true })
  }

  return true
}

// Errors from a filesystem without hard links (FAT, exFAT, some network shares).
const noHardLinks = new Set(['ENOSYS', 'ENOTSUP', 'EOPNOTSUPP', 'EPERM', 'EXDEV'])

// Creates `lock` holding `owner`; false if it exists. The content is written to a private file
// first and hard-linked into place, so a lock is never seen empty or half written. Without hard
// links it falls back to an exclusive create and a write, empty until the write lands.
function createLock(lock: string, owner: string, token: string): boolean {
  const temporary = `${lock}.${token}.tmp`

  try {
    writeFileSync(temporary, owner, { flag: 'wx', mode: 0o600 })
    linkSync(temporary, lock)

    return true
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code

    if (code === 'EEXIST') {
      return false
    }

    if (!code || !noHardLinks.has(code)) {
      throw error
    }
  } finally {
    // Best effort: a leftover is inert (loads skip it), and failing here must neither leak the lock
    // just linked nor hide the error that stopped the link.
    try {
      unlinkSync(temporary)
    } catch {
      // Never created, or not removable.
    }
  }

  let fd: number

  try {
    fd = openSync(lock, 'wx', 0o600)
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'EEXIST') {
      return false
    }

    throw error
  }

  try {
    writeSync(fd, owner)
  } catch (error) {
    closeSync(fd)
    rmSync(lock, { force: true })

    throw error
  }

  closeSync(fd)

  return true
}

/** Run `run` holding the journal lock of the profile at `home`. */
export function withPendingInputLock<T>(home: string | undefined, run: () => T): T {
  const dir = directory(home)
  const lock = join(dir, '.lock')

  if (heldLocks.has(lock)) {
    return run()
  }

  mkdirUnderHome(dir, dirname(dir), 0o700)
  const deadline = performance.now() + journalLockTiming.wait
  let owner: string

  for (;;) {
    const token = randomUUID()
    owner = JSON.stringify({ at: Date.now(), host: hostname(), pid: process.pid, token })

    if (createLock(lock, owner, token)) {
      break
    }

    const stale = staleLock(lock)

    if (stale !== undefined && breakLock(lock, stale)) {
      continue
    }

    if (performance.now() > deadline) {
      throw new Error(`another TUI client is still writing the pending inputs (${lock})`)
    }

    sleepSync(journalLockTiming.poll)
  }

  heldLocks.add(lock)

  // Only our own lock: one taken over from us (we ran past the stale bound) is another's now.
  const release = () => {
    heldLocks.delete(lock)

    if (readText(lock) === owner) {
      rmSync(lock, { force: true })
    }
  }

  let result: T

  try {
    result = run()
  } catch (error) {
    try {
      release()
    } catch {
      // The write's own error is the one to report, not a failed release after it.
    }

    throw error
  }

  release()

  return result
}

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

  const migrate = () => {
    for (const item of loadPendingInputs(previous, true)) {
      // Cold resume knows the stored ID, not the prior process's runtime handle.
      successors.set(pendingDestinationKey(item.ownerDestination ?? item.destination!), successor)
      item.ownerDestination = successor

      if (!item.failed) {
        item.destination = successor
      }

      savePendingInput(item)
    }
  }

  // Locked from the load on, so a record another client removes meanwhile is not saved back.
  if (existsSync(directory(previous.profileHome))) {
    withPendingInputLock(previous.profileHome, migrate)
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

  const home = item.destination?.profileHome
  const dir = directory(home)

  return withPendingInputLock(home, () => {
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
  })
}

/** Whether `error`, thrown by savePendingInput, came after its rename had already published the record. */
export const pendingInputPublished = (error: unknown): boolean => error instanceof Object && published.has(error)

export function removePendingInput(item: QueueItem, retainInMemory = false): void {
  if (!item.submissionId) {
    return
  }

  const home = item.destination?.profileHome
  const dir = directory(home)
  const submissionId = item.submissionId

  const mark = () => {
    if (retainInMemory) {
      unsaved.add(submissionId)
    } else {
      unsaved.delete(submissionId)
    }
  }

  if (!existsSync(dir)) {
    mark()

    return
  }

  withPendingInputLock(home, () => {
    rmSync(join(dir, `${submissionId}.json`), { force: true })
    mark()
    syncDirectory(dir)
  })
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
