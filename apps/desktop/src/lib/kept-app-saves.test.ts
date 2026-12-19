import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createKeptAppSaveQueue, type KeptAppEntries } from './kept-app-saves'

function deferred() {
  let resolve!: () => void
  let reject!: (reason: unknown) => void
  const promise = new Promise<void>((ok, fail) => ((resolve = ok), (reject = fail)))

  return { promise, reject, resolve }
}

beforeEach(() => vi.useFakeTimers())
afterEach(() => vi.useRealTimers())

describe('kept app save queue', () => {
  it('settled() writes the debounced change at once and waits for writes already in flight', async () => {
    const writes: { entries: KeptAppEntries; done: ReturnType<typeof deferred> }[] = []

    const queue = createKeptAppSaveQueue(
      entries => {
        const done = deferred()
        writes.push({ done, entries })

        return done.promise
      },
      () => {},
      400
    )

    queue.queue({ bugs: 'one' })
    vi.advanceTimersByTime(400) // first write is now in flight, not yet on disk
    queue.queue({ bugs: 'one,two' }) // still inside the 400 ms debounce

    let settled = false
    const barrier = queue.settled().then(() => (settled = true))
    await Promise.resolve()

    expect(writes.map(w => w.entries)).toEqual([{ bugs: 'one' }, { bugs: 'one,two' }])
    writes[1]!.done.resolve()
    await Promise.resolve()
    await Promise.resolve()
    expect(settled).toBe(false) // the older write is still in flight
    writes[0]!.done.resolve()
    await barrier
    expect(settled).toBe(true)
  })

  it('a failed latest write is retried once, then rejects settled() without a second toast', async () => {
    const onError = vi.fn()
    const write = vi.fn(async (_entries: KeptAppEntries): Promise<void> => Promise.reject(new Error('disk full')))
    const queue = createKeptAppSaveQueue(write, onError, 400)

    queue.queue({ bugs: 'one' })
    vi.advanceTimersByTime(400)
    await vi.waitFor(() => expect(onError).toHaveBeenCalledTimes(1))

    await expect(queue.settled()).rejects.toThrow('disk full')
    expect(write).toHaveBeenCalledTimes(2)
    expect(write.mock.calls[1]![0]).toEqual({ bugs: 'one' })
    expect(onError).toHaveBeenCalledTimes(1)

    write.mockImplementation(async () => {})
    await expect(queue.settled()).resolves.toBeUndefined()

    // A change the barrier itself writes is reported by the caller alone.
    write.mockImplementation(async () => Promise.reject(new Error('over 1 MB')))
    queue.queue({ huge: 'x' })
    await expect(queue.settled()).rejects.toThrow('over 1 MB')
    expect(onError).toHaveBeenCalledTimes(1)
  })
})
