// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { scrollTimelineTarget } from './timeline-scroll'

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

function viewport() {
  const view = document.createElement('div')
  const group = document.createElement('div')
  group.dataset.slot = 'aui_message-group'
  group.style.contentVisibility = 'auto'
  const node = document.createElement('div')
  node.dataset.messageId = 'history-row-1'
  group.append(node)
  view.append(group)
  Object.defineProperties(view, {
    scrollHeight: { get: () => 1000 },
    clientHeight: { get: () => 300 }
  })
  let y = 400
  vi.spyOn(view, 'getBoundingClientRect').mockReturnValue({ top: 0 } as DOMRect)
  vi.spyOn(group, 'getBoundingClientRect').mockImplementation(() => ({ top: y - view.scrollTop } as DOMRect))
  return { view, group, move: (next: number) => { y = next } }
}

function frames() {
  let index = 0
  let pending = new Map<number, FrameRequestCallback>()
  vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => { pending.set(++index, fn); return index })
  vi.stubGlobal('cancelAnimationFrame', (id: number) => pending.delete(id))
  vi.stubGlobal('matchMedia', () => ({ matches: true }))
  return () => {
    const callbacks = pending; pending = new Map()
    callbacks.forEach(fn => fn(performance.now()))
  }
}

it('remeasures an expanding history target, clamps and restores visibility', async () => {
  const { view, group, move } = viewport()
  const step = frames()
  const jump = scrollTimelineTarget(view, 'history-row-1', new AbortController().signal)
  step()
  expect(group.style.contentVisibility).toBe('visible')
  expect(view.scrollTop).toBe(392)
  move(650)
  step(); step(); step()
  expect(await jump).toBe(true)
  expect(view.scrollTop).toBe(642)
  expect(group.style.contentVisibility).toBe('auto')
})

it('restores target visibility when a newer navigation aborts the jump', async () => {
  const { view, group } = viewport()
  const step = frames()
  const controller = new AbortController()
  const jump = scrollTimelineTarget(view, 'history-row-1', controller.signal)
  step()
  expect(group.style.contentVisibility).toBe('visible')
  controller.abort()
  expect(await jump).toBe(false)
  expect(group.style.contentVisibility).toBe('auto')
})
