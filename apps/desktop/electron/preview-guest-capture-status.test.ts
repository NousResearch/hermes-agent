import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { type CaptureState, installCaptureStatus } from './preview-guest-capture-status'

class Status extends EventTarget {
  onchange: (() => void) | null = null
  get state() {
    return 'denied'
  }
}

class FakePermissions {
  async query(descriptor: { name: string }) {
    if (!descriptor?.name) {
      throw new TypeError('no name')
    }

    return new Status()
  }
}

let state: CaptureState
let changed: () => void
let subscribed = 0
const ask = vi.fn(async () => state)
const original = FakePermissions.prototype.query

beforeEach(() => {
  state = 'prompt'
  ask.mockClear()
  vi.stubGlobal('Permissions', FakePermissions)
  installCaptureStatus(
    { executeInMainWorld: ({ args = [], func }) => (func as (...values: unknown[]) => unknown)(...args) },
    { ask, onChanged: listener => ((changed = listener), subscribed++) }
  )
})

afterEach(() => {
  FakePermissions.prototype.query = original
  vi.unstubAllGlobals()
})

it('answers with the real status object, which follows the state and reports each change once', async () => {
  const status = await new FakePermissions().query({ name: 'camera' })
  const heard = vi.fn(() => status.state)
  status.addEventListener('change', heard)
  expect(status).toBeInstanceOf(Status)
  expect(status.state).toBe('prompt')

  state = 'granted'
  changed()
  changed()
  await vi.waitFor(() => expect(heard).toHaveBeenCalled())
  await new Promise(resolve => setImmediate(resolve))
  expect(heard).toHaveBeenCalledOnce()
  expect(heard).toHaveReturnedWith('granted')
})

it('leaves every other name and every error to the browser, and asks main nothing', async () => {
  const permissions = new FakePermissions()

  expect((await permissions.query({ name: 'geolocation' })).state).toBe('denied')
  await expect(permissions.query(undefined as never)).rejects.toThrow('no name')
  await expect(
    permissions.query(
      Object.defineProperty({}, 'name', {
        get() {
          throw new RangeError('mine')
        }
      }) as never
    )
  ).rejects.toThrow('mine')
  expect(ask).not.toHaveBeenCalled()
  expect(permissions.query.name).toBe('query')
})

it("keeps the browser's answer where main does not know the page", async () => {
  ask.mockRejectedValueOnce(new Error('No handler registered'))

  expect((await new FakePermissions().query({ name: 'camera' })).state).toBe('denied')
})

it('listens for changes once, also after every status it knew is gone', async () => {
  subscribed = 0
  ask.mockRejectedValue(new Error('gone'))

  try {
    await new FakePermissions().query({ name: 'camera' })
    await new FakePermissions().query({ name: 'camera' })
    expect(subscribed).toBe(1)
  } finally {
    ask.mockImplementation(async () => state)
  }
})
