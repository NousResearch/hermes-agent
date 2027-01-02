import { spawnSync } from 'node:child_process'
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

export const directory = (home?: string) =>
  join(home ?? process.env.HERMES_HOME ?? join(homedir(), '.hermes'), 'tui-pending-inputs')

// A randomUUID: a record's name, and the token in a lock's temporary file (see createLock).
const uuid = '[0-9a-f-]{36}'
const recordName = new RegExp(`^${uuid}\\.json$`)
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
// its owner is gone: on this host, a pid that no longer runs, a pid now running a process started
// after the lock (checked once the lock is older than `stale` ms, see reusedPid), or this very
// process when it does not hold it (a lock its release could not remove). A live owner on this
// host keeps it however long it takes. Only a lock whose owner
// cannot be checked (another host, or no readable owner) is taken over by age, once older than
// `stale` ms. A waiter gives up after `wait` ms: the write then throws like any failed save.
// Every journal write first checks the lock still holds its owner (see fenceJournal), so an owner
// it was taken from writes nothing more. Reentrant within a process. Exported for tests only.
export const journalLockTiming = { poll: 5, stale: 10_000, wait: 5_000 }
// How old a lock's temporary file must be before sweepLockTemporaries removes it, in ms: long
// past the moment a live client keeps it between writing and linking it.
const lockTemporaryAge = 60_000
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

// When the process now running `pid` started, in ms since the epoch; undefined when that cannot be
// read. Linux reads /proc; macOS asks ps, Windows PowerShell (CIM), within `budget` ms at most;
// other platforms are never checked. Exported for tests only.
export function processStartedAt(pid: number, budget = Infinity): number | undefined {
  const timeout = (ms: number) => Math.max(1, Math.floor(Math.min(ms, budget)))

  try {
    if (process.platform === 'linux') {
      // Field 22 of /proc/<pid>/stat, in clock ticks (USER_HZ, 100 on Linux) since boot; fields
      // count from after the command name's closing parenthesis, the line's last ')', since the
      // name itself may hold spaces and parentheses.
      const stat = readFileSync(`/proc/${pid}/stat`, 'utf8')
      const fields = stat.slice(stat.lastIndexOf(')') + 2).split(' ')
      const ticks = Number(fields[19])
      const boot = Number(/^btime (\d+)$/m.exec(readFileSync('/proc/stat', 'utf8'))?.[1])
      const started = (boot + ticks / 100) * 1000

      return Number.isFinite(started) ? started : undefined
    }

    let text: string | undefined

    if (process.platform === 'darwin') {
      // "Thu Dec 10 23:37:14 2026": whole seconds, in UTC and English under this environment.
      const ps = spawnSync('ps', ['-o', 'lstart=', '-p', String(pid)], {
        encoding: 'utf8',
        env: { ...process.env, LC_ALL: 'C', TZ: 'UTC' },
        timeout: timeout(1_000)
      })

      text = ps.status === 0 && ps.stdout?.trim() ? `${ps.stdout.trim()} GMT` : undefined
    } else if (process.platform === 'win32') {
      // Win32_Process's CreationDate, unlike Get-Process's StartTime, reads without elevation for
      // other users' and service processes too. The timeout allows for WMI's cold start. Empty
      // when no process has the pid.
      const powershell = spawnSync(
        'powershell.exe',
        [
          '-NoProfile',
          '-NonInteractive',
          '-Command',
          `(Get-CimInstance Win32_Process -Filter 'ProcessId=${pid}').CreationDate.ToUniversalTime().ToString('o')`
        ],
        { encoding: 'utf8', timeout: timeout(5_000), windowsHide: true }
      )

      text = powershell.status === 0 && powershell.stdout?.trim() ? powershell.stdout.trim() : undefined
    }

    const started = text === undefined ? NaN : Date.parse(text)

    return Number.isFinite(started) ? started : undefined
  } catch {
    return undefined
  }
}

// The start time last read for each lock's owner, with the lock content it was read for: a waiter
// polls every few ms, and on macOS and Windows each read starts a process. Read again for another
// content, or once `stale` ms old, in case the owner has gone and its pid been reused meanwhile; a
// read that failed (a timeout, say) is tried again `startRetry` ms after it returned. Exported for
// tests only.
export const startRetry = { ms: 1_000 }
// A query is not started with less of the waiter's time left than this: it could not finish.
const startQueryFloor = 50
const ownerStarts = new Map<string, { content: string; read: number; started: number | undefined }>()

// Whether the live process running the owner's `pid` started after the lock was taken at `at`, so
// it reused the pid of an owner that has gone. Asked only of a lock older than `stale` ms: a live
// owner rarely holds it that long, and the answer may cost a process. False when the start time
// cannot be read: the owner is then taken as live. The query gets at most what is left of the
// waiter's time (until `deadline`, a performance.now() time), so it never stretches the wait.
function reusedPid(lock: string, content: string, pid: number, at: number, deadline: number): boolean {
  const now = Date.now()

  if (now - at <= journalLockTiming.stale) {
    return false
  }

  let known = ownerStarts.get(lock)

  if (
    known?.content !== content ||
    now - known.read > (known.started === undefined ? startRetry.ms : journalLockTiming.stale)
  ) {
    const remaining = deadline - performance.now()

    // Off Linux the query starts a process; Linux reads /proc.
    if (process.platform !== 'linux' && remaining < startQueryFloor) {
      return false // asked by the next waiter
    }

    const started = processStartedAt(pid, remaining)
    // Stamped when the answer is in: a query that ran into its timeout is not started again at once.
    known = { content, read: Date.now(), started }
    ownerStarts.set(lock, known)
  }

  // Slack for start times in whole seconds (boot time on Linux, ps on macOS) and clock adjustments.
  return known.started !== undefined && known.started > at + 2_000
}

// The lock's content when it is stale, else undefined: its owner is gone (see journalLockTiming),
// or it cannot be checked and the lock is older than `stale` ms. `deadline` bounds a start-time
// query (see reusedPid).
function staleLock(lock: string, deadline: number): string | undefined {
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
    const gone = mine ? !heldLocks.has(lock) : !isAlive(owner.pid) || reusedPid(lock, content, owner.pid, at, deadline)

    return gone ? content : undefined
  }

  return Date.now() - at > journalLockTiming.stale ? content : undefined
}

// Removes `lock` if it still holds `content`. Breakers take turns under a guard so that one cannot
// remove the lock another has just taken over. False if another breaker holds the guard.
function breakLock(lock: string, content: string, deadline: number): boolean {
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
    if (staleLock(lock, deadline) === content) {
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
// links it falls back to an exclusive create and a write, empty until the write lands. It falls
// back too when the private file is gone before the link (see sweepLockTemporaries).
function createLock(lock: string, owner: string, token: string): boolean {
  const temporary = `${lock}.${token}.tmp`

  try {
    writeFileSync(temporary, owner, { flag: 'wx', mode: 0o600 })
    linkSync(temporary, lock)

    return true
  } catch (error) {
    const { code, syscall } = error as NodeJS.ErrnoException

    if (code === 'EEXIST') {
      return false
    }

    // A peer's sweep removed our private file while this client was suspended between writing and
    // linking it. The exclusive create still takes the lock safely, or finds the one a peer holds.
    const swept = code === 'ENOENT' && syscall === 'link'

    if (!swept && (!code || !noHardLinks.has(code))) {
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

// A client that crashed between writing its lock's private file and removing it (see createLock)
// leaves `.lock.<token>.tmp` behind. Inert, but never removed otherwise: the first time this
// process takes a journal's lock, it removes those older than lockTemporaryAge. That is cleanup
// after a crash, not work for every write, so once per process and journal. Best effort: a file it
// cannot remove (EBUSY, EPERM, ...) is left, and the rest are still removed.
const lockTemporary = new RegExp(`^\\.lock\\.${uuid}\\.tmp$`)
// The journals this process has swept.
const sweptJournals = new Set<string>()

function sweepLockTemporaries(dir: string): void {
  if (sweptJournals.has(dir)) {
    return
  }

  sweptJournals.add(dir)
  let names: string[]

  try {
    names = readdirSync(dir)
  } catch {
    return
  }

  for (const name of names) {
    if (!lockTemporary.test(name)) {
      continue
    }

    const path = join(dir, name)

    try {
      const at = statSync(path, { throwIfNoEntry: false })?.mtimeMs

      if (at !== undefined && Date.now() - at > lockTemporaryAge) {
        rmSync(path, { force: true })
      }
    } catch {
      // Left behind.
    }
  }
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

    // Checked right after a failed try: a start-time query below can use up the rest of the wait,
    // and the owner may release the lock meanwhile.
    if (performance.now() > deadline) {
      throw new Error(`another TUI client is still writing the pending inputs (${lock})`)
    }

    const stale = staleLock(lock, deadline)

    if (stale !== undefined && breakLock(lock, stale, deadline)) {
      continue
    }

    sleepSync(journalLockTiming.poll)
  }

  heldLocks.set(lock, owner)

  // Only our own lock: one taken over from us is another's now. A release that fails leaves ours
  // behind, and it does not change what `run` did: a write that landed is reported as landed. The
  // lock left is taken over once this process exits, or at once by its own next write; until then
  // this process keeps removing it in the background (retryRelease).
  const release = () => {
    heldLocks.delete(lock)

    try {
      removeOwnLock(lock, owner)
    } catch {
      retryRelease(lock, owner)
    }
  }

  try {
    sweepLockTemporaries(dir)

    return run()
  } finally {
    release()
  }
}

/**
 * Run `run` holding the journal locks of every profile in `homes`: one per journal directory (the
 * path that names the lock, after path.join normalises it), taken in that directory's order for
 * every client, so two clients taking their locks cannot each wait on the other, and released in
 * reverse. Reentrant: a lock this process already holds is not taken again. A symlinked or
 * case-variant spelling of one home would still take two locks, which can only fail the write,
 * never lose a row.
 */
export function withPendingInputLocks<T>(homes: (string | undefined)[], run: () => T): T {
  const byDirectory = new Map<string, string | undefined>()

  for (const home of homes) {
    const dir = directory(home)

    if (!byDirectory.has(dir)) {
      byDirectory.set(dir, home)
    }
  }

  const ordered = [...byDirectory.keys()].sort().map(dir => byDirectory.get(dir))
  const hold = (index: number): T =>
    index < ordered.length ? withPendingInputLock(ordered[index], () => hold(index + 1)) : run()

  return hold(0)
}

// Removes `lock` if it still holds `owner`: a lock taken over from it is another client's now.
function removeOwnLock(lock: string, owner: string): void {
  if (readText(lock) === owner) {
    rmSync(lock, { force: true })
  }
}

// A lock left by a failed release keeps every other client on this host out while this process
// lives, even when it writes nothing more: remove it off the write path, backing off, until it is
// gone or no longer this `owner`'s. A lock that stays unreadable is retried every 30 s for as long
// as this process lives; the timer never keeps it alive.
function retryRelease(lock: string, owner: string, delay = 100): void {
  setTimeout(() => {
    try {
      removeOwnLock(lock, owner)
    } catch {
      retryRelease(lock, owner, Math.min(delay * 2, 30_000))
    }
  }, delay).unref()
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
export function migratePendingInputs(
  previous: SubmissionDestination,
  successorSid: string,
  successorStoredSid?: string
): void {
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
  const {
    submissionId,
    display,
    text,
    preparedText,
    attachments,
    controlMethod,
    executionGeneration,
    inFlight,
    failed,
    createdAt,
    queued,
    legacyAttempted
  } = item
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
  const raw = readText(join(dir, name))

  if (raw === undefined) {
    return undefined
  }

  const record = JSON.parse(raw)

  if (record.submissionId + '.json' !== name || typeof record.text !== 'string' || typeof record.display !== 'string') {
    throw new Error(t('canonical.queue.invalidRecord', name))
  }

  return record
}

const fromRecord = (record: StoredRecord): QueueItem => ({
  ...record,
  inFlight: false,
  failed: Boolean(record.attempted)
})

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
