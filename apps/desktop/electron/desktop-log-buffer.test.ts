import { afterEach, describe, expect, it, vi } from 'vitest'

import { createDesktopLogBuffer, type DesktopLogBufferDeps } from './desktop-log-buffer'

function bufferDeps(overrides: Partial<DesktopLogBufferDeps> = {}) {
  const appends: string[] = []

  const deps: DesktopLogBufferDeps = {
    appendFile: async (_path, chunk) => {
      appends.push(chunk)
    },
    appendFileSync: (_path, chunk) => {
      appends.push(chunk)
    },
    directory: '/logs',
    flushMs: 200,
    maxChars: 1024,
    mkdir: async () => undefined,
    mkdirSync: () => undefined,
    path: '/logs/desktop.log',
    rotate: async () => undefined,
    rotateSync: () => undefined,
    ...overrides
  }

  return { deps, writes: appends }
}

describe('createDesktopLogBuffer', () => {
  afterEach(() => {
    vi.useRealTimers()
  })

  it('coalesces pushes into one async append per flush window', async () => {
    vi.useFakeTimers()
    const { deps, writes } = bufferDeps()
    const log = createDesktopLogBuffer(deps)

    log.push('first line\n')
    log.push('second line\n')
    log.push('third line\n')

    expect(writes).toEqual([])

    await vi.advanceTimersByTimeAsync(deps.flushMs)

    expect(writes).toEqual(['first line\nsecond line\nthird line\n'])
  })

  it('flushes without waiting once the buffer is full', async () => {
    vi.useFakeTimers()
    const { deps, writes } = bufferDeps({ maxChars: 10 })
    const log = createDesktopLogBuffer(deps)

    log.push('0123456789')

    await vi.advanceTimersByTimeAsync(0)

    expect(writes).toEqual(['0123456789'])
    expect(vi.getTimerCount()).toBe(0)
  })

  it.each(['', 'abc'])('writes an oversized entry immediately with idle buffer "%s"', async prefix => {
    vi.useFakeTimers()
    const { deps, writes } = bufferDeps({ maxChars: 4 })
    const log = createDesktopLogBuffer(deps)
    if (prefix) {
      log.push(prefix)
    }
    log.push('oversized\n')
    await vi.advanceTimersByTimeAsync(0)
    expect(writes.join('')).toBe(prefix + 'oversized\n')
    expect(vi.getTimerCount()).toBe(0)
  })

  it('writes in order and drops the pending timer on cancel', async () => {
    vi.useFakeTimers()
    const { deps, writes } = bufferDeps()
    const log = createDesktopLogBuffer(deps)

    log.push('one\n')
    log.cancel()
    await vi.advanceTimersByTimeAsync(deps.flushMs * 5)

    // Cancelling drops the timer, never the buffered lines.
    expect(writes).toEqual([])
    expect(vi.getTimerCount()).toBe(0)

    log.push('two\n')
    await vi.advanceTimersByTimeAsync(deps.flushMs)

    expect(writes).toEqual(['one\ntwo\n'])
  })

  it('resolves and keeps writing after a full disk rejects the append', async () => {
    vi.useFakeTimers()
    const enospc = Object.assign(new Error('ENOSPC: no space left on device, write'), { code: 'ENOSPC' })
    let failNext = true

    const { deps, writes } = bufferDeps({
      appendFile: async (_path, chunk) => {
        if (failNext) {
          failNext = false

          throw enospc
        }

        writes.push(chunk)
      }
    })
    const log = createDesktopLogBuffer(deps)

    log.push('lost line\n')

    // No rejection escapes: logging must never crash the shell or surface as
    // an unhandled rejection.
    await expect(log.flushAsync()).resolves.toBeUndefined()

    log.push('next line\n')

    await expect(log.flushAsync()).resolves.toBeUndefined()
    expect(writes).toEqual(['next line\n'])
  })

  it('does not reject a scheduled flush when a full disk rejects the append', async () => {
    vi.useFakeTimers()
    const { deps } = bufferDeps({
      appendFile: async () => {
        throw Object.assign(new Error('ENOSPC: no space left on device, write'), { code: 'ENOSPC' })
      }
    })
    const log = createDesktopLogBuffer(deps)

    log.push('line\n')
    await vi.advanceTimersByTimeAsync(deps.flushMs)

    expect(vi.getTimerCount()).toBe(0)
  })

  it('bounds the backlog behind a stalled append and reports lost lines in the next write', async () => {
    let resume!: () => void
    const stalled = new Promise<void>(resolve => {
      resume = resolve
    })
    const { deps, writes } = bufferDeps({ maxChars: 64, mkdir: () => stalled })
    const log = createDesktopLogBuffer(deps)
    log.push('a'.repeat(64))
    for (let index = 0; index < 100; index++) {
      log.push('b'.repeat(64))
    }

    resume()
    await log.flushAsync()
    expect(writes).toHaveLength(2)
    expect(writes[1]).toContain('b'.repeat(64))
    expect(writes[1]).toMatch(/dropped 99/)
  })

  it('lets shutdown take the queued batch exactly once while another write is in flight', async () => {
    const { deps, writes } = bufferDeps({ maxChars: 4 })
    const log = createDesktopLogBuffer(deps)
    log.push('one\n')
    log.push('two\n')
    log.flushSync()
    expect(writes).toEqual(['two\n'])
    await log.flushAsync()
    expect(writes).toEqual(['two\n', 'one\n'])
  })

  it('flushes synchronously (exit/crash only) and swallows a write failure', () => {
    const { deps, writes } = bufferDeps()
    const log = createDesktopLogBuffer(deps)

    log.push('synchronous line\n')
    log.flushSync()

    expect(writes).toEqual(['synchronous line\n'])

    const failing = createDesktopLogBuffer(
      bufferDeps({
        appendFileSync: () => {
          throw Object.assign(new Error('ENOSPC: no space left on device, write'), { code: 'ENOSPC' })
        }
      }).deps
    )

    failing.push('lost\n')
    expect(() => failing.flushSync()).not.toThrow()
  })
})
