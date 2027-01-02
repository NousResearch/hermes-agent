import { EventEmitter } from 'node:events'

import { afterEach, expect, it, vi } from 'vitest'

import { createNotificationRegistry } from './notification-registry'

afterEach(() => vi.useRealTimers())

it('retains a dismissed banner until its later click or action is consumed', () => {
  vi.useFakeTimers()
  const registry = createNotificationRegistry()

  for (const event of ['click', 'action']) {
    const notification = Object.assign(new EventEmitter(), { close: vi.fn() })
    const handler = vi.fn()
    notification.on(event, handler)
    registry.retain(notification)
    notification.emit('close')
    expect(registry.has(notification)).toBe(true)
    notification.emit(event)
    expect(handler).toHaveBeenCalledOnce()
    expect(registry.has(notification)).toBe(false)
  }

  expect(vi.getTimerCount()).toBe(0)
})

it('releases terminal closes immediately when opted in without expiring unrelated notifications early', () => {
  vi.useFakeTimers()
  const registry = createNotificationRegistry({ ttlMs: 1000, releaseOnClose: true })
  const closed = Object.assign(new EventEmitter(), { close: vi.fn() })
  const active = Object.assign(new EventEmitter(), { close: vi.fn() })
  registry.retain(closed)
  registry.retain(active)
  const timersBeforeClose = vi.getTimerCount()

  closed.emit('close')
  expect(registry.has(closed)).toBe(false)
  expect(registry.has(active)).toBe(true)
  expect(vi.getTimerCount()).toBe(timersBeforeClose - 1)
  expect(closed.eventNames()).toEqual([])

  closed.emit('close')
  vi.advanceTimersByTime(1000)
  expect(closed.close).not.toHaveBeenCalled()
  expect(active.close).toHaveBeenCalledOnce()
  expect(registry.has(active)).toBe(false)
  expect(active.eventNames()).toEqual([])
  expect(vi.getTimerCount()).toBe(0)
})

it('dismisses an expired notification before releasing it and releases failed delivery immediately', () => {
  vi.useFakeTimers()
  const registry = createNotificationRegistry({ ttlMs: 1000 })

  const notification = Object.assign(new EventEmitter(), {
    close: vi.fn(() => expect(registry.has(notification)).toBe(true))
  })

  registry.retain(notification)
  vi.advanceTimersByTime(1000)
  expect(notification.close).toHaveBeenCalledOnce()
  expect(registry.has(notification)).toBe(false)

  const failed = Object.assign(new EventEmitter(), { close: vi.fn() })
  registry.retain(failed)
  failed.emit('failed')
  expect(registry.has(failed)).toBe(false)
  expect(failed.close).not.toHaveBeenCalled()
  expect(vi.getTimerCount()).toBe(0)
})

it('closes the notifications of the chat on screen and no others', () => {
  const registry = createNotificationRegistry()
  const shown = (sessionId?: string) => {
    const notification = Object.assign(new EventEmitter(), { close: vi.fn() })
    registry.retain(notification, sessionId)

    return notification
  }
  const seen = [shown('chat-1'), shown('chat-1')]
  const kept = [shown('chat-2'), shown()]

  registry.closeFor('chat-1')

  expect(seen.map(one => [one.close.mock.calls.length, registry.has(one)])).toEqual([
    [1, false],
    [1, false]
  ])
  expect(kept.map(one => [one.close.mock.calls.length, registry.has(one)])).toEqual([
    [0, true],
    [0, true]
  ])
})
