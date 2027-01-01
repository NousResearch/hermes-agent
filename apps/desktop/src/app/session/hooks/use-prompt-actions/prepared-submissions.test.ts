// @vitest-environment jsdom
import { afterEach, expect, test, vi } from 'vitest'

import { getSessionMessages } from '@/api/sessions'
import { noteListedSubmissions } from '@/store/admitted-submissions'

import {
  listPreparedImageDrafts,
  type PreparedSubmission,
  preparedSubmissionKey,
  readPreparedSubmission,
  removePreparedSubmission,
  writePreparedSubmission
} from './prepared-submissions'
import { storedJournal } from './prepared-submissions-test-utils'
import type { SubmissionDestination } from './submission-destination'

vi.mock('@/api/sessions', async original => ({
  ...(await original<object>()),
  getSessionMessages: vi.fn(async () => ({ messages: [] }))
}))

afterEach(() => {
  vi.unstubAllGlobals()
  localStorage.clear()
})

test('image recovery never offers expanded slash intent as an ordinary draft and leaves its exact journal intact', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  const destination = { scopeKey: 'local::default' } as SubmissionDestination
  const attachments: PreparedSubmission['attachments'] = [
    { id: '/cache/a.png', occurrenceId: 'image-occurrence', kind: 'image', label: 'a.png' }
  ]
  const ordinary = preparedSubmissionKey('stored', destination, 'caption', attachments)
  const slash = preparedSubmissionKey('stored', destination, 'expanded skill instructions', attachments, {
    retryText: '/skill task',
    submission_id: 'skill-id'
  })

  for (const [key, text] of [
    [ordinary, 'caption'],
    [slash, 'expanded skill instructions']
  ]) {
    await writePreparedSubmission(key, {
      id: key,
      text,
      attachments,
      params: { submission_id: key },
      owner: { connectionId: 'local', profile: 'default' }
    })
  }

  noteListedSubmissions('stored', [])
  const before = storedJournal()
  expect((await listPreparedImageDrafts('stored', destination.scopeKey)).map(entry => entry.key)).toEqual([ordinary])
  expect(await listPreparedImageDrafts('another', destination.scopeKey)).toEqual([])
  expect(storedJournal()).toEqual(before)
  expect((await readPreparedSubmission(slash))?.text).toBe('expanded skill instructions')
})

test('a send the chat already holds is retired instead of offered as an image draft', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  const destination = { scopeKey: 'local::default' } as SubmissionDestination
  const image: PreparedSubmission['attachments'] = [{ id: '/cache/a.png', kind: 'image', label: 'a.png' }]

  // Their windows closed before the gateway's answer: only the chat knows which of them arrived.
  for (const [id, attachments] of [
    ['ran', image],
    ['waiting', image],
    ['text-only', []],
    ['never-arrived', image]
  ] as const) {
    await writePreparedSubmission(preparedSubmissionKey('chat', destination, id, [...attachments]), {
      id,
      text: id,
      attachments: [...attachments],
      params: { submission_id: id },
      owner: { connectionId: 'local', profile: 'default' }
    })
  }

  const row = (submission_id: string) => ({ content: submission_id, display_metadata: { submission_id }, role: 'user' })
  vi.mocked(getSessionMessages).mockResolvedValue({ messages: [row('ran'), row('text-only')] } as never)
  noteListedSubmissions('chat', ['waiting'])

  expect((await listPreparedImageDrafts('chat', destination.scopeKey)).map(draft => draft.id)).toEqual([
    'never-arrived'
  ])
  expect(Object.values(storedJournal()).map(entry => entry.id)).toEqual(['never-arrived'])
})

test('a browser journal read lists the storage keys once, however many stores it reads', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  const owner = { connectionId: 'local', profile: 'default' }

  for (const id of ['a', 'b', 'c']) {
    await writePreparedSubmission(id, { id, text: id, attachments: [], params: {}, owner })
  }

  await removePreparedSubmission('c', 'c')
  const key = vi.spyOn(window.localStorage, 'key')
  expect((await readPreparedSubmission('a'))?.text).toBe('a')
  expect(await readPreparedSubmission('c')).toBeUndefined()
  expect(key).toHaveBeenCalledTimes(2 * window.localStorage.length)
})

test('native preparation waits for acknowledgement and never downgrades a write failure to browser storage', async () => {
  let ack!: () => void
  const gate = new Promise<void>(resolve => {
    ack = resolve
  })
  const entry = {
    id: 'a',
    text: 'Ω\n  exact',
    attachments: [],
    params: { session_id: 'live' }
  } as unknown as PreparedSubmission
  const native = { read: vi.fn(async () => JSON.stringify({ key: entry })), update: vi.fn(() => gate) }
  vi.stubGlobal('hermesDesktop', { preparedSubmissions: native })
  let finished = false
  const writing = writePreparedSubmission('key', entry).then(() => {
    finished = true
  })
  await Promise.resolve()
  expect(finished).toBe(false)
  expect(native.update).toHaveBeenCalledWith('key', JSON.stringify(entry))
  ack()
  await writing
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
  const entry = (id: string): PreparedSubmission => ({
    id,
    text: `expansion ${id}`,
    attachments: [],
    params: { submission_id: id },
    owner
  })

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
