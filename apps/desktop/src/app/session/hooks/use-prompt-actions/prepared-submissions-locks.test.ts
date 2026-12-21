// @vitest-environment jsdom
import { webcrypto } from 'node:crypto'

import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import type { SubmissionDestination } from './submission-destination'

const originalLocks = Object.getOwnPropertyDescriptor(navigator, 'locks')

beforeEach(() => {
  vi.resetModules()
  localStorage.clear()
  vi.stubGlobal('crypto', webcrypto)
  vi.stubGlobal('hermesDesktop', undefined)
})

afterEach(() => {
  vi.unstubAllGlobals()
  localStorage.clear()

  if (originalLocks) {
    Object.defineProperty(navigator, 'locks', originalLocks)
  } else {
    Reflect.deleteProperty(navigator, 'locks')
  }
})

// WebKit rejects names longer than 1024 UTF-16 code units (issue #151619).
function boundedLocks(limit = 1024, held = new Set<string>()) {
  const request = vi.fn((name: string, _options: LockOptions, callback: LockGrantedCallback<unknown>) => {
    if (name.length > limit) {
      return Promise.reject(new DOMException('Lock name too long', 'NotSupportedError'))
    }

    if (held.has(name)) {
      return Promise.resolve(callback(null))
    }

    held.add(name)

    return Promise.resolve(callback({ name, mode: 'exclusive' } as Lock)).finally(() => held.delete(name))
  })

  Object.defineProperty(navigator, 'locks', { configurable: true, value: { request } })

  return request
}

test('large prepared sends keep distinct, bounded locks and cannot be adopted from another live tab', async () => {
  const request = boundedLocks()
  const first = await import('./prepared-submissions')
  vi.resetModules()
  const second = await import('./prepared-submissions')
  const destination = { scopeKey: 'webapp::default' } as SubmissionDestination
  const text = 'a long pasted paragraph '.repeat(200)
  const intent = first.preparedSubmissionKey('stored', destination, text, [], { submission_id: 'first' })
  const slot = await first.preparedSubmissionSlot(intent)
  await first.writePreparedSubmission(slot, { id: 'first', owner: undefined, text, attachments: [], params: {} })

  expect(await second.adoptPreparedSubmission(intent, 'first')).toBeUndefined()
  const different = second.preparedSubmissionKey('stored', destination, text + 'different suffix', [], {
    submission_id: 'first'
  })
  const otherSlot = await second.preparedSubmissionSlot(different)
  const bounded = request.mock.calls.map(([name]) => name).filter(name => name.length <= 1024)
  expect(bounded).toHaveLength(3)
  expect(bounded[0]).toBe(bounded[1])
  expect(bounded[0]).not.toBe(bounded[2])

  await first.removePreparedSubmission(slot, 'first')
  await second.removePreparedSubmission(otherSlot, 'second')
})

test.each([1024, 1025])('WebKit lock negotiation at %i UTF-16 units', async size => {
  const request = boundedLocks()
  const prepared = await import('./prepared-submissions')
  const prefix = 'hermes.desktop.preparedSubmissions.v1.'
  const parts = ['webapp::default', 'stored', '🚀']
  const padding = size - prefix.length - JSON.stringify(parts).length
  parts[2] += 'x'.repeat(padding)
  const key = JSON.stringify(parts)
  expect((prefix + key).length).toBe(size)
  const slot = await prepared.preparedSubmissionSlot(key)
  expect(request.mock.calls.map(([name]) => name)).toEqual(
    size === 1024
      ? [prefix + key]
      : [prefix + key, expect.stringMatching(/^hermes\.desktop\.preparedSubmissions\.v1\.sha256:[a-f0-9]{64}$/)]
  )
  await prepared.removePreparedSubmission(slot, 'boundary')
})

test('a legacy tab holding an oversized raw name keeps ownership on browsers that accept it', async () => {
  const prepared = await import('./prepared-submissions')
  const text = 'x'.repeat(1500)
  const intent = prepared.preparedSubmissionKey(
    'stored',
    { scopeKey: 'webapp::default' } as SubmissionDestination,
    text,
    [],
    { submission_id: 'old' }
  )
  const held = new Set([`hermes.desktop.preparedSubmissions.v1.${intent}`])
  boundedLocks(Infinity, held)
  await prepared.writePreparedSubmission(intent, { id: 'old', owner: undefined, text, attachments: [], params: {} })
  expect(await prepared.adoptPreparedSubmission(intent, 'old')).toBeUndefined()
  held.clear()
  expect(await prepared.adoptPreparedSubmission(intent, 'old')).toBeDefined()
  await prepared.removePreparedSubmission(intent, 'old')
})

test('a refused Web Lock rejects preparation instead of leaving the submit pending', async () => {
  const failure = new DOMException('Lock access refused', 'SecurityError')
  Object.defineProperty(navigator, 'locks', { configurable: true, value: { request: () => Promise.reject(failure) } })
  const prepared = await import('./prepared-submissions')
  await expect(prepared.preparedSubmissionSlot('["webapp::default","stored","short"]')).rejects.toBe(failure)
})
