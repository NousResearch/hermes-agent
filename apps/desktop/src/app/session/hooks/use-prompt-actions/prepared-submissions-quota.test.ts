// @vitest-environment jsdom
import { afterEach, expect, test, vi } from 'vitest'

import { ENTRY_PREFIX, type PreparedSubmission, writePreparedSubmission } from './prepared-submissions'
import { storedJournal } from './prepared-submissions-test-utils'

const realStorage = window.localStorage
const installStorage = (storage: Storage) => Object.defineProperty(window, 'localStorage', { configurable: true, value: storage })

afterEach(() => { installStorage(realStorage); vi.unstubAllGlobals(); vi.restoreAllMocks(); localStorage.clear() })

const owner = { connectionId: 'local', profile: 'default' }
const entry = (id: string, text = id): PreparedSubmission => ({ id, text, attachments: [], params: { submission_id: id }, owner })
const TAIL_PREFIX = 'hermes.transcript-tail.v2:'
const TAIL_INDEX = 'hermes.transcript-tail.v2-index'
const TAIL_KEY = `${TAIL_PREFIX}["local","default","stored-1"]`

// Chromium's localStorage is one store per origin with a hard cap: a write whose new total would
// pass the cap throws the QuotaExceededError the browser reports, and removing keys underneath is
// the only way to make room.
function cappedStorage(limit: number): Storage {
  const local = new Map<string, string>()
  const used = () => [...local].reduce((total, [key, value]) => total + key.length + value.length, 0)

  const storage = {
    get length() { return local.size },
    key: (index: number) => [...local.keys()][index] ?? null,
    getItem: (key: string) => local.get(key) ?? null,
    setItem: (key: string, value: string) => {
      const held = local.get(key)
      const growth = key.length + value.length - (held === undefined ? 0 : key.length + held.length)

      if (used() + growth > limit) {
        throw new DOMException(`Setting the value of '${key}' exceeded the quota.`, 'QuotaExceededError')
      }

      local.set(key, value)
    },
    removeItem: (key: string) => { local.delete(key) },
    clear: () => { local.clear() }
  }

  return storage as unknown as Storage
}

test('a full origin clears the transcript-tail cache so the prepared entry still lands', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  const storage = cappedStorage(3_200)
  installStorage(storage)
  // The tail is re-fetchable; with its index it leaves under 100 chars free, less than the entry needs.
  storage.setItem(TAIL_KEY, 'x'.repeat(3_000))
  storage.setItem(TAIL_INDEX, JSON.stringify(['["local","default","stored-1"]']))
  const journaled = entry('k', 'send it')

  await writePreparedSubmission('k', journaled)

  expect(storedJournal()).toEqual({ k: journaled })
  expect(storage.getItem(TAIL_KEY)).toBeNull()
  expect(storage.getItem(TAIL_INDEX)).toBeNull()
})

test('with no cache left to drop, the journal evicts another entry rather than refusing the send', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  const storage = cappedStorage(600)
  installStorage(storage)

  for (const id of ['a', 'b', 'c']) {
    storage.setItem(ENTRY_PREFIX + id, JSON.stringify(entry(id, `prior ${id}`)))
  }

  const fresh = entry('fresh', 'send it')
  await writePreparedSubmission('fresh', fresh)

  // Room came from an older recovery record; the new entry is the one that had to persist.
  expect(storedJournal()['fresh']).toEqual(fresh)
  expect(Object.keys(storedJournal())).toHaveLength(3)
})

test('an entry that fits nowhere resolves instead of refusing the send', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  installStorage(cappedStorage(100))
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => {})

  await expect(writePreparedSubmission('k', entry('k'))).resolves.toBeUndefined()

  expect(storedJournal()).toEqual({})
  expect(warn).toHaveBeenCalledWith('[prepared-submission-quota]', expect.stringContaining('localStorage'))
})

test('a storage failure that is not the quota still rejects', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  const denied = {
    get length() { return 0 },
    key: () => null,
    getItem: () => null,
    setItem: () => { throw new DOMException('storage is denied', 'SecurityError') },
    removeItem: () => undefined,
    clear: () => undefined
  } as unknown as Storage
  installStorage(denied)

  await expect(writePreparedSubmission('k', entry('k'))).rejects.toThrow('storage is denied')
})
