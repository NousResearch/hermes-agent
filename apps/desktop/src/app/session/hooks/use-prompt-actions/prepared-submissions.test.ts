import { afterEach, expect, test, vi } from 'vitest'

import { listPreparedImageDrafts, type PreparedSubmission, preparedSubmissionKey, readPreparedSubmission, removePreparedSubmission, writePreparedSubmission } from './prepared-submissions'
import { storedJournal } from './prepared-submissions-test-utils'
import type { SubmissionDestination } from './submission-destination'

afterEach(() => { vi.unstubAllGlobals(); localStorage.clear() })

test('image recovery never offers expanded slash intent as an ordinary draft and leaves its exact journal intact', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  const destination = { scopeKey: 'local::default' } as SubmissionDestination
  const attachments: PreparedSubmission['attachments'] = [{ id: '/cache/a.png', occurrenceId: 'image-occurrence', kind: 'image', label: 'a.png' }]
  const ordinary = preparedSubmissionKey('stored', destination, 'caption', attachments)
  const slash = preparedSubmissionKey('stored', destination, 'expanded skill instructions', attachments, { retryText: '/skill task', submission_id: 'skill-id' })

  for (const [key, text] of [[ordinary, 'caption'], [slash, 'expanded skill instructions']]) {
    await writePreparedSubmission(key, { id: key, text, attachments, params: { submission_id: key }, owner: { connectionId: 'local', profile: 'default' } })
  }

  const before = storedJournal()
  expect((await listPreparedImageDrafts('stored', destination.scopeKey)).map(entry => entry.key)).toEqual([ordinary])
  expect(await listPreparedImageDrafts('another', destination.scopeKey)).toEqual([])
  expect(storedJournal()).toEqual(before)
  expect((await readPreparedSubmission(slash))?.text).toBe('expanded skill instructions')
})

test('a browser journal read lists the storage keys once, however many stores it reads', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  const owner = { connectionId: 'local', profile: 'default' }

  for (const id of ['a', 'b', 'c']) {
    await writePreparedSubmission(id, { id, text: id, attachments: [], params: {}, owner })
  }

  await removePreparedSubmission('c', 'c')
  const key = vi.spyOn(Storage.prototype, 'key')
  expect((await readPreparedSubmission('a'))?.text).toBe('a')
  expect(await readPreparedSubmission('c')).toBeUndefined()
  expect(key).toHaveBeenCalledTimes(2 * window.localStorage.length)
})

test('native preparation waits for acknowledgement and never downgrades a write failure to browser storage', async () => {
  let ack!: () => void
  const gate = new Promise<void>(resolve => { ack = resolve })
  const entry = { id: 'a', text: 'Ω\n  exact', attachments: [], params: { session_id: 'live' } } as unknown as PreparedSubmission
  const native = { read: vi.fn(async () => JSON.stringify({ key: entry })), update: vi.fn(() => gate) }
  vi.stubGlobal('hermesDesktop', { preparedSubmissions: native })
  let finished = false
  const writing = writePreparedSubmission('key', entry).then(() => { finished = true })
  await Promise.resolve()
  expect(finished).toBe(false)
  expect(native.update).toHaveBeenCalledWith('key', JSON.stringify(entry))
  ack(); await writing
  expect(await readPreparedSubmission('key')).toEqual(entry)
  native.update.mockRejectedValueOnce(new Error('disk full'))
  await expect(writePreparedSubmission('key', entry)).rejects.toThrow('disk full')
  expect(localStorage.length).toBe(0)
  await removePreparedSubmission('key', 'a')
  expect(native.update).toHaveBeenLastCalledWith('key', null)
  vi.stubGlobal('hermesDesktop', undefined)
  await writePreparedSubmission('key', entry)
  expect(await readPreparedSubmission('key')).toEqual(entry)
  await removePreparedSubmission('key', 'a')
  expect(await readPreparedSubmission('key')).toBeUndefined()
})

// One browser tab: its own module instance over the origin's shared localStorage.
async function openTab() {
  vi.resetModules()

  return import('./prepared-submissions')
}

test('tabs without Web Locks never share one slash command retry record', async () => {
  // A plain-HTTP origin other than loopback: no Web Locks and no crypto.randomUUID.
  Object.defineProperty(navigator, 'locks', { configurable: true, value: undefined })
  vi.stubGlobal('crypto', { getRandomValues: crypto.getRandomValues.bind(crypto) })
  vi.stubGlobal('hermesDesktop', undefined)
  const destination = { scopeKey: 'webapp::default' } as SubmissionDestination
  // A slash command's intent carries no submission id, so every tab builds the same one.
  const intent = preparedSubmissionKey('stored', destination, '/skill task', [], { retryText: '/skill task' })
  const owner = { connectionId: 'local', profile: 'default' }
  const entry = (id: string): PreparedSubmission => ({ id, text: `expansion ${id}`, attachments: [], params: { submission_id: id }, owner })

  try {
    const [tabA, tabB, tabC] = [await openTab(), await openTab(), await openTab()]
    // A and B reserve before either writes; C reserves once A's entry is in the journal.
    const [slotA, slotB] = await Promise.all([tabA.preparedSubmissionSlot(intent), tabB.preparedSubmissionSlot(intent)])
    await tabA.writePreparedSubmission(slotA, entry('a'))
    await tabB.writePreparedSubmission(slotB, entry('b'))
    const slotC = await tabC.preparedSubmissionSlot(intent)
    await tabC.writePreparedSubmission(slotC, entry('c'))

    // B and C were acknowledged. A's acknowledgement was lost: its retry still finds its own expansion.
    await tabB.removePreparedSubmission(slotB, 'b')
    await tabC.removePreparedSubmission(slotC, 'c')
    expect((await tabA.adoptPreparedSubmission(intent, 'a'))?.entry.text).toBe('expansion a')
  } finally {
    Reflect.deleteProperty(navigator, 'locks')
  }
})

test('handles QuotaExceededError by pruning spent/old entries, retrying once, and degrading gracefully', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {})

  // Add spent entries and valid entries
  await writePreparedSubmission('key1', { id: 'id1', text: 'entry1', attachments: [], params: {}, owner: { connectionId: 'local', profile: 'default' } })
  await removePreparedSubmission('key1', 'id1') // creates spent entry key

  await writePreparedSubmission('key2', { id: 'id2', text: 'entry2', attachments: [], params: {}, owner: { connectionId: 'local', profile: 'default' } })

  const origSetItem = Storage.prototype.setItem
  const setItemSpy = vi.spyOn(Storage.prototype, 'setItem')

  // Case 1: QuotaExceededError thrown on first setItem, succeeds on retry after pruning
  let count = 0
  setItemSpy.mockImplementation(function (this: Storage, key: string, val: string) {
    count++
    if (count === 1) {
      const err = new DOMException('QuotaExceededError', 'QuotaExceededError')
      throw err
    }
    return origSetItem.call(this, key, val)
  })

  await writePreparedSubmission('key3', { id: 'id3', text: 'entry3', attachments: [], params: {}, owner: { connectionId: 'local', profile: 'default' } })
  expect(await readPreparedSubmission('key3')).toBeDefined()

  // Case 2: QuotaExceededError thrown twice -> degrades gracefully without throwing
  setItemSpy.mockImplementation(() => {
    throw new DOMException('QuotaExceededError', 'QuotaExceededError')
  })

  await expect(writePreparedSubmission('key4', { id: 'id4', text: 'entry4', attachments: [], params: {}, owner: { connectionId: 'local', profile: 'default' } })).resolves.not.toThrow()
  expect(warnSpy).toHaveBeenCalledWith('[prepared-submissions] LocalStorage quota exceeded', expect.any(Object))

  setItemSpy.mockRestore()
  warnSpy.mockRestore()
})
