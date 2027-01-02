import { EventEmitter } from 'node:events'

import { describe, expect, it, vi } from 'vitest'

import {
  describeCrashReason,
  installCrashForensics,
  isExpectedTransition,
  markExpectedTransition
} from './crash-forensics'
import { createDesktopLogBuffer } from './desktop-log-buffer'

const harness = () => {
  const listeners = new Map<string, (value: unknown) => void>()
  const flush = vi.fn()
  const log = vi.fn()

  installCrashForensics({
    flush,
    log,
    target: { on: (event, listener) => listeners.set(event, listener) }
  })

  return { flush, listeners, log }
}

describe('describeCrashReason', () => {
  it('prefers a stack, then a message, for thrown errors', () => {
    const withStack = new Error('boom')
    withStack.stack = 'Error: boom\n    at somewhere'

    expect(describeCrashReason(withStack)).toBe('Error: boom\n    at somewhere')

    const withoutStack = new Error('boom')
    withoutStack.stack = ''

    expect(describeCrashReason(withoutStack)).toBe('boom')
  })

  it('renders non-error rejections without throwing', () => {
    expect(describeCrashReason('plain string')).toBe('plain string')
    expect(describeCrashReason({ code: 'ECONNRESET' })).toBe('{"code":"ECONNRESET"}')
    expect(describeCrashReason(undefined)).toBe('undefined')

    const circular: Record<string, unknown> = {}
    circular.self = circular

    expect(describeCrashReason(circular)).toBe('[object Object]')
  })
})

describe('installCrashForensics', () => {
  it('records and synchronously flushes an uncaught exception', () => {
    const { flush, listeners, log } = harness()
    const error = new Error('renderer gone')
    error.stack = 'Error: renderer gone\n    at main'

    listeners.get('uncaughtException')?.(error)

    expect(log).toHaveBeenCalledWith(expect.stringContaining('Error: renderer gone\n    at main'))
    expect(flush).toHaveBeenCalledTimes(1)
  })

  it('records and synchronously flushes an unhandled rejection', () => {
    const { flush, listeners, log } = harness()

    listeners.get('unhandledRejection')?.('gateway ticket mint failed')

    expect(log).toHaveBeenCalledWith(expect.stringContaining('gateway ticket mint failed'))
    expect(flush).toHaveBeenCalledTimes(1)
  })

  it('records a marked quit sentinel as a one-line expected transition, not a crash stack', () => {
    const { flush, listeners, log } = harness()

    // The exact shape an intentional quit leaves behind: the AbortController
    // reason from local-backend-lifecycle rejecting an in-flight start.
    const sentinel = markExpectedTransition(new Error('Hermes Desktop is quitting.'))
    sentinel.stack =
      'Error: Hermes Desktop is quitting.\n    at Object.run [as shutdown] (file:///app.asar/dist/electron-main.mjs:1374:40)'

    listeners.get('unhandledRejection')?.(sentinel)

    expect(log).toHaveBeenCalledTimes(1)
    const message = log.mock.calls[0]?.[0] as string
    expect(message).toContain('expected shutdown transition')
    expect(message).toContain('Hermes Desktop is quitting.')
    // No stack frames: the line must not read as a crash in desktop.log.
    expect(message).not.toContain('electron-main.mjs')
    expect(flush).toHaveBeenCalledTimes(1)
  })

  it('marks only stamped errors — a same-message unmarked error still renders its stack', () => {
    const { listeners, log } = harness()

    const lookalike = new Error('Hermes Desktop is quitting.')
    lookalike.stack = 'Error: Hermes Desktop is quitting.\n    at main'

    listeners.get('unhandledRejection')?.(lookalike)

    expect(isExpectedTransition(lookalike)).toBe(false)
    expect(log).toHaveBeenCalledWith(expect.stringContaining('at main'))
  })

  it('puts a lost helper process on disk before the event returns, and leaves an orderly exit out', () => {
    const app = new EventEmitter()
    const disk: string[] = []
    const buffer: string[] = []

    installCrashForensics({
      app,
      flush: () => disk.push(...buffer.splice(0)),
      log: line => buffer.push(line),
      target: { on: () => undefined }
    })

    app.emit('child-process-gone', {}, { exitCode: 0, reason: 'clean-exit', type: 'Utility' })
    expect([...disk, ...buffer]).toEqual([])

    app.emit('child-process-gone', {}, { exitCode: -1073741819, reason: 'crashed', type: 'GPU' })
    app.emit('child-process-gone', {}, { exitCode: 15, name: 'Network Service', reason: 'killed', type: 'Utility' })

    expect(disk).toEqual([
      '[main] helper process gone: type=GPU reason=crashed exitCode=-1073741819',
      '[main] helper process gone: type=Utility reason=killed exitCode=15 name=Network Service'
    ])
  })

  it('puts the line on disk at once when the log buffer is nearly full', () => {
    const app = new EventEmitter()
    const disk: string[] = []

    const buffer = createDesktopLogBuffer({
      appendFile: () => new Promise(() => undefined),
      appendFileSync: (_path, chunk) => disk.push(chunk),
      directory: '',
      flushMs: 60_000,
      maxChars: 100,
      mkdir: async () => undefined,
      mkdirSync: () => undefined,
      path: '',
      rotate: async () => undefined,
      rotateSync: () => undefined
    })

    installCrashForensics({ app, flush: buffer.flushSync, log: buffer.push, target: { on: () => undefined } })
    buffer.push('x'.repeat(60))
    app.emit('child-process-gone', {}, { exitCode: 9, reason: 'killed', type: 'GPU' })
    buffer.cancel()

    expect(disk.join('')).toContain('helper process gone: type=GPU')
  })
})
