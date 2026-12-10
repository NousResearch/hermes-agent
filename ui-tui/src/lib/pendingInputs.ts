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
import { threadId } from 'node:worker_threads'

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
// start time and a unique token, published whole (see createLock). A waiter takes it over once
// its owner is gone: on this host, a pid that no longer runs (or now runs a process started after
// the lock, on Linux), or this very process when it does not hold it (a lock its release could
// not remove). A live owner on this host keeps it however long it takes. Only a lock whose owner
// cannot be checked (another host, or no readable owner) is taken over by age, once older than
// `stale` ms. A waiter gives up after `wait` ms: the write then throws like any failed save.
// Every journal write first checks the lock still holds its owner (see fenceJournal), so an owner
// it was taken from writes nothing more. Reentrant within a process. Exported for tests only.
export const journalLockTiming = { poll: 5, stale: 10_000, wait: 5_000 }
// Each lock this process (thread) holds, with the content it wrote there.
const heldLocks = new Map<string, string>()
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

// Linux only: whether the process now running `pid` started after `at` (ms since the epoch), so
// it reused the pid of a lock owner that has gone. False when that cannot be read.
function startedAfter(pid: number, at: number): boolean {
  if (process.platform !== 'linux') {
    return false
  }

  try {
    // Field 22 of /proc/<pid>/stat, in clock ticks (USER_HZ, 100 on Linux) since boot; fields
    // count from after the command name's closing parenthesis, the line's last ')', since the
    // name itself may hold spaces and parentheses.
    const stat = readFileSync(`/proc/${pid}/stat`, 'utf8')
    const fields = stat.slice(stat.lastIndexOf(')') + 2).split(' ')
    const ticks = Number(fields[19])
    const boot = Number(/^btime (\d+)$/m.exec(readFileSync('/proc/stat', 'utf8'))?.[1])

    // Whole seconds of boot time, and some slack for clock adjustments.
    return Number.isFinite(ticks) && Number.isFinite(boot) && (boot + ticks / 100) * 1000 > at + 2_000
  } catch {
    return false
  }
}

// The lock's content when it is stale, else undefined: its owner is gone (see journalLockTiming),
// or it cannot be checked and the lock is older than `stale` ms.
function staleLock(lock: string): string | undefined {
  const content = readText(lock)

  if (content === undefined) {
    return undefined
  }

  let owner: { at?: unknown; host?: unknown; pid?: unknown; thread?: unknown } = {}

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

  if (owner.host === hostname() && typeof owner.pid === 'number') {
    const mine = owner.pid === process.pid && owner.thread === threadId
    const gone = mine ? !heldLocks.has(lock) : !isAlive(owner.pid) || startedAfter(owner.pid, at)

    return gone ? content : undefined
  }

  return Date.now() - at > journalLockTiming.stale ? content : undefined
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
    owner = JSON.stringify({ at: Date.now(), host: hostname(), pid: process.pid, thread: threadId, token })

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

  heldLocks.set(lock, owner)

  // Only our own lock: one taken over from us is another's now. A release that fails leaves ours
  // behind, and it does not change what `run` did: a write that landed is reported as landed. The
  // lock left is taken over once this process exits, or at once by its own next write.
  const release = () => {
    heldLocks.delete(lock)

    try {
      if (readText(lock) === owner) {
        rmSync(lock, { force: true })
      }
    } catch {
      // Left for that takeover.
    }
  }

  try {
    return run()
  } finally {
    release()
  }
}

/**
 * Throws unless this process still holds the journal lock of the profile at `home`: called just
 * before each write commits, so an owner whose lock was taken over writes nothing more.
 */
function fenceJournal(home: string | undefined): void {
  const lock = join(directory(home), '.lock')
  const owner = heldLocks.get(lock)

  if (owner === undefined || readText(lock) !== owner) {
    throw new Error(`another TUI client took over the pending-input lock (${lock})`)
  }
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

  // One row at a time, each re-read under the lock it is saved under: a record another client
  // removed since the load is not saved back, and one it edited is migrated as edited.
  for (const loaded of loadPendingInputs(previous, true)) {
    withPendingInputLock(previous.profileHome, () => {
      const record = readRecord(directory(previous.profileHome), `${loaded.submissionId}.json`)

      if (!record || !ownedBy(record, previous, true)) {
        return
      }

      const item = fromRecord(record)
      // Cold resume knows the stored ID, not the prior process's runtime handle.
      successors.set(pendingDestinationKey(item.ownerDestination ?? item.destination!), successor)
      item.ownerDestination = successor

      if (!item.failed) {
        item.destination = successor
      }

      savePendingInput(item)
    })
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

    try {
      fenceJournal(home)
    } catch (error) {
      rmSync(temporary, { force: true })

      throw error
    }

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
    fenceJournal(home)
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

// Whether `record` belongs to `destination`'s queue; a durable resume matches the stored session ID.
function ownedBy(record: StoredRecord, destination: SubmissionDestination, durableResume: boolean): boolean {
  const owner = record.ownerDestination ?? record.destination

  return (
    (durableResume
      ? (owner?.storedSid || owner?.sid) === (destination.storedSid || destination.sid)
      : owner?.sid === destination.sid) &&
    owner?.profileHome === destination.profileHome &&
    owner?.profile === destination.profile
  )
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

      return ownedBy(record, destination, durableResume) ? [fromRecord(record)] : []
    })
    .sort((a, b) => (a.createdAt ?? 0) - (b.createdAt ?? 0))
}
