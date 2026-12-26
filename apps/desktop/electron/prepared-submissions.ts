import { createHash } from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

import { app, ipcMain } from 'electron'

import { type SecretFileAsyncOptions, writeSecretFileAtomic, writeSecretFileAtomicAsync } from './hardening'

interface JournalChange {
  applied: boolean
  current: unknown | null
}

// One operation at a time per journal file, for the platform whose writes yield: the read-check-write
// steps of windows sharing an origin's journal are ordered here instead of by a blocked event loop.
const journalTails = new Map<string, Promise<unknown>>()

function inJournalOrder<T>(file: string, operation: () => Promise<T> | T): Promise<T> {
  const result = (journalTails.get(file) ?? Promise.resolve()).then(operation)

  // A failed operation is its caller's to report; the next one still runs.
  const tail = result
    .catch(() => undefined)
    .then(() => {
      if (journalTails.get(file) === tail) {journalTails.delete(file)}
    })

  journalTails.set(file, tail)

  return result
}

// Match localStorage's origin isolation; destination keys additionally carry
// connection/profile/session authority. No renderer-provided filesystem paths.
export function preparedJournal(userData: string, origin: string, options: SecretFileAsyncOptions = {}) {
  const file = path.join(userData, `prepared-submissions-${createHash('sha256').update(origin).digest('hex')}.json`)

  const read = (): Record<string, unknown> => {
    let raw: string

    try {
      raw = fs.readFileSync(file, 'utf8')
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') {return {}}
      throw error
    }

    try {
      const parsed: unknown = JSON.parse(raw)

      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {return parsed as Record<string, unknown>}
    } catch { /* quarantined below */ }

    // A torn/garbled journal (crash mid-write on a filesystem without atomic rename, disk
    // corruption) is unrecoverable as JSON. Throwing here blocked every later send of the origin,
    // since each send must journal first. Move it aside with its bytes intact for diagnosis; its
    // uncertain entries are lost to automatic retry, which only ever was an explicit user action.
    fs.renameSync(file, `${file}.corrupt-${Date.now()}`)
    console.warn(`[prepared-submissions] quarantined unreadable journal ${path.basename(file)}`)

    return {}
  }

  /** The journal text with `key` replaced, or null when `expected` is given and is not what it holds. */
  const change = (key: string, entry: unknown | null, expected?: { value: unknown | null }): JournalChange & { text: null | string } => {
    const journal = read()
    const current = Object.hasOwn(journal, key) ? journal[key] : null

    if (expected && JSON.stringify(current) !== JSON.stringify(expected.value)) {return { applied: false, current, text: null }}

    if (entry === null) {delete journal[key]}
    else {Object.defineProperty(journal, key, { value: entry, enumerable: true, configurable: true })}

    fs.mkdirSync(userData, { recursive: true })

    return { applied: true, current: entry, text: JSON.stringify(journal) }
  }

  // Same private atomic replacement used for native connection settings.
  // Return only after write+rename: process termination cannot lose an ACKed
  // entry to Chromium's deferred localStorage commit. Not a power-loss promise.
  const changeSync = (...args: Parameters<typeof change>): JournalChange => {
    const { applied, current, text } = change(...args)

    if (text !== null) {writeSecretFileAtomic(file, text, { encoding: 'utf8' })}

    return { applied, current }
  }

  return {
    read,
    update(key: string, entry: unknown | null) {
      changeSync(key, entry)
    },
    /** Replace `key` only while it still holds exactly `expected` (null = absent): create-if-absent
     *  and compare-and-delete in one main-process step, so windows sharing the origin's journal
     *  cannot interleave between the check and the write. Returns the record now stored. */
    compareAndSet: (key: string, expected: unknown | null, entry: unknown | null): JournalChange =>
      changeSync(key, entry, { value: expected }),
    /** The operations the IPC handlers serve, resolved once they are on disk. Every send writes here
     *  at least twice, and on Windows each write starts `icacls`: run in line, that process start
     *  (seconds under antivirus) froze every window. Elsewhere owner-only is a chmod, done in line. */
    served:
      (options.platform || process.platform) === 'win32'
        ? {
            read: () => inJournalOrder(file, read),
            change: (...args: Parameters<typeof change>): Promise<JournalChange> =>
              inJournalOrder(file, async () => {
                const { applied, current, text } = change(...args)

                if (text !== null) {await writeSecretFileAtomicAsync(file, text, { ...options, encoding: 'utf8' })}

                return { applied, current }
              })
          }
        : { read: async () => read(), change: async (...args: Parameters<typeof change>) => changeSync(...args) }
  }
}

export function registerPreparedSubmissions() {
  const store = (event: Electron.IpcMainInvokeEvent) =>
    preparedJournal(app.getPath('userData'), new URL(event.senderFrame!.url).origin).served

  ipcMain.handle('hermes:prepared-submissions:read', async event => JSON.stringify(await store(event).read()))
  ipcMain.handle('hermes:prepared-submissions:update', async (event, key: string, entry: string | null) => {
    if (typeof key !== 'string' || (entry !== null && typeof entry !== 'string')) {
      throw new Error('Invalid prepared submission')
    }

    await store(event).change(key, entry === null ? null : JSON.parse(entry))
  })
  ipcMain.handle('hermes:prepared-submissions:compare-and-set', async (event, key: string, expected: string | null, entry: string | null) => {
    if (typeof key !== 'string' || [expected, entry].some(value => value !== null && typeof value !== 'string')) {
      throw new Error('Invalid prepared submission comparison')
    }

    const parse = (value: string | null) => value === null ? null : JSON.parse(value)
    const { applied, current } = await store(event).change(key, parse(entry), { value: parse(expected) })

    return { applied, current: current === null ? null : JSON.stringify(current) }
  })
}
