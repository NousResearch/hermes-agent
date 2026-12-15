import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, render } from '@testing-library/react'
import { useState } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneLifecycleContext, PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import * as renderWeight from '@/lib/render-weight'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { TranscriptWindowProvider, type TranscriptWindowValue } from './transcript-window'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

const CLIENT_H = 600
// A prepend grows the content: the backfill anchor is consumed only by a
// taller tree, so the fixture's scrollHeight must track what is mounted.
const GROUP_H = 400
const scrollHeightNow = () => CLIENT_H + document.querySelectorAll('[data-slot="aui_message-group"]').length * GROUP_H

Object.defineProperty(HTMLElement.prototype, 'scrollHeight', {
  configurable: true,
  get: scrollHeightNow
})
Object.defineProperty(HTMLElement.prototype, 'clientHeight', {
  configurable: true,
  get: () => CLIENT_H
})

beforeEach(() => window.localStorage.clear())

async function settle(ticks = 20) {
  await act(async () => {
    for (let tick = 0; tick < ticks; tick += 1) {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    }
  })
}

// Heavy enough that the transcript outgrows RENDER_BUDGET (600 units) and the
// list hides older turns behind "Show earlier" — the shape of a branched
// session that inherits a long parent history.
const heavyText = 'x'.repeat(5000)
const createdAt = new Date('2026-08-01T00:00:00.000Z')

function heavyTranscript(turns: number): ThreadMessage[] {
  return Array.from({ length: turns }, (_, index) => [
    {
      id: `u-${index}`,
      role: 'user',
      content: [{ type: 'text', text: heavyText }],
      attachments: [],
      createdAt,
      metadata: { custom: {} }
    } as ThreadMessage,
    {
      id: `a-${index}`,
      role: 'assistant',
      content: [{ type: 'text', text: heavyText }],
      status: { type: 'complete', reason: 'stop' },
      createdAt,
      metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
    } as ThreadMessage
  ]).flat()
}

function Harness({ messages, running = false }: { messages: ThreadMessage[]; running?: boolean }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ isRunning: running, messages, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread sessionKey="long" />
    </AssistantRuntimeProvider>
  )
}

const mountedGroups = (container: HTMLElement) => container.querySelectorAll('[data-slot="aui_message-group"]').length

const prompts = (container: HTMLElement) =>
  [...container.querySelectorAll('[data-slot="aui_user-message-root"]')].map(node =>
    node.getAttribute('data-message-id')
  )

const turnOf = (promptId: string | null | undefined) => Number(promptId?.slice('u-'.length))

/**
 * A historical window holding 40 heavy turns whose next newer page is 80 more:
 * far more paint weight than the one pane budget a page used to add.
 */
function heavyNewerPage(sessionKey: string) {
  const held = heavyTranscript(40)
  const newer = heavyTranscript(120).slice(held.length)
  let publish!: (messages: ThreadMessage[]) => void

  const expandNewerWindow = vi.fn(async () => {
    publish([...held, ...newer])

    return true
  })

  function HistoricalHarness() {
    const [messages, setMessages] = useState(held)
    publish = setMessages

    const runtime = useExternalStoreRuntime<ThreadMessage>({ isRunning: false, messages, onNew: async () => {} })

    const value: TranscriptWindowValue = {
      olderAvailable: true,
      newerAvailable: true,
      isHistorical: true,
      expandWindow: vi.fn(async () => false),
      expandNewerWindow,
      returnToLatest: vi.fn()
    }

    return (
      <AssistantRuntimeProvider runtime={runtime}>
        <TranscriptWindowProvider value={value}>
          <Thread sessionKey={sessionKey} />
        </TranscriptWindowProvider>
      </AssistantRuntimeProvider>
    )
  }

  return { expandNewerWindow, HistoricalHarness }
}

async function settledGroupCount(container: HTMLElement): Promise<number> {
  let count = mountedGroups(container)

  for (let round = 0; round < 20; round += 1) {
    await settle(10)
    const next = mountedGroups(container)

    if (next === count) {
      return count
    }

    count = next
  }

  return count
}

describe('top-edge auto Show earlier', () => {
  it('pages older turns in when the reader wheels up at the clamped top, not mid-transcript', async () => {
    const turns = 60
    const { container } = render(<Harness messages={heavyTranscript(turns)} />)
    const viewport = container.querySelector('[data-slot="aui_thread-viewport"]') as HTMLElement

    // Let the stepped first-paint → full-page backfill finish; from here only
    // Show earlier grows the DOM.
    const windowed = await settledGroupCount(container)

    expect(windowed).toBeGreaterThan(0)
    expect(windowed).toBeLessThan(turns)

    // Leave the bottom lock the way a reader does: a scroll-up event.
    viewport.scrollTop = scrollHeightNow() - CLIENT_H
    act(() => viewport.dispatchEvent(new Event('scroll')))
    viewport.scrollTop = 2000
    act(() => viewport.dispatchEvent(new Event('scroll')))
    await settle(5)

    act(() => viewport.dispatchEvent(new WheelEvent('wheel', { deltaY: -120 })))
    await settle(5)

    expect(mountedGroups(container)).toBe(windowed)

    // At the clamped top the browser emits no further scroll events — only
    // the wheel says "I want to read earlier".
    viewport.scrollTop = 0
    act(() => viewport.dispatchEvent(new Event('scroll')))
    await settle(5)
    act(() => viewport.dispatchEvent(new WheelEvent('wheel', { deltaY: -120 })))
    await settle()

    expect(mountedGroups(container)).toBeGreaterThan(windowed)
  })

  it('suppresses auto Show earlier while a timeline jump lands at the top edge', async () => {
    const expandWindow = vi.fn(async () => true)
    const runtimeMessages = heavyTranscript(4)

    function HistoricalHarness() {
      const runtime = useExternalStoreRuntime<ThreadMessage>({
        isRunning: false,
        messages: runtimeMessages,
        onNew: async () => {}
      })

      const value: TranscriptWindowValue = {
        olderAvailable: true,
        newerAvailable: true,
        isHistorical: true,
        expandWindow
      }

      return (
        <AssistantRuntimeProvider runtime={runtime}>
          <TranscriptWindowProvider value={value}>
            <Thread sessionKey="hist-jump" />
          </TranscriptWindowProvider>
        </AssistantRuntimeProvider>
      )
    }

    const { container } = render(<HistoricalHarness />)
    const viewport = container.querySelector('[data-slot="aui_thread-viewport"]') as HTMLElement
    await settledGroupCount(container)

    viewport.dataset.timelineJumping = 'true'
    viewport.scrollTop = 0
    act(() => viewport.dispatchEvent(new Event('scroll')))
    await settle(5)

    expect(expandWindow).not.toHaveBeenCalled()
  })

  it('pages newer messages when wheeling down at the bottom of a historical window, then returns to latest at EOF', async () => {
    const expandNewerWindow = vi.fn(async () => true)
    const returnToLatest = vi.fn()
    const runtimeMessages = heavyTranscript(4)

    function HistoricalHarness({ newerAvailable }: { newerAvailable: boolean }) {
      const runtime = useExternalStoreRuntime<ThreadMessage>({
        isRunning: false,
        messages: runtimeMessages,
        onNew: async () => {}
      })

      const value: TranscriptWindowValue = {
        olderAvailable: true,
        newerAvailable,
        isHistorical: true,
        expandWindow: vi.fn(async () => false),
        expandNewerWindow,
        returnToLatest
      }

      return (
        <AssistantRuntimeProvider runtime={runtime}>
          <TranscriptWindowProvider value={value}>
            <Thread sessionKey="hist-newer" />
          </TranscriptWindowProvider>
        </AssistantRuntimeProvider>
      )
    }

    const { container, rerender } = render(<HistoricalHarness newerAvailable />)
    const viewport = container.querySelector('[data-slot="aui_thread-viewport"]') as HTMLElement
    await settledGroupCount(container)

    // Scroll to the bottom of the historical page and wheel down: triggers expandNewerWindow.
    viewport.scrollTop = scrollHeightNow() - CLIENT_H
    act(() => viewport.dispatchEvent(new Event('scroll')))
    await settle(5)
    act(() => viewport.dispatchEvent(new WheelEvent('wheel', { deltaY: 120 })))
    await settle(5)

    expect(expandNewerWindow).toHaveBeenCalledOnce()
    expect(returnToLatest).not.toHaveBeenCalled()

    // Once newerAvailable is retired at EOF, wheeling down at the clamped bottom
    // seamlessly returns to the live tail.
    rerender(<HistoricalHarness newerAvailable={false} />)
    await settle(5)
    viewport.scrollTop = scrollHeightNow() - CLIENT_H
    act(() => viewport.dispatchEvent(new WheelEvent('wheel', { deltaY: 120 })))
    await settle(5)

    expect(returnToLatest).toHaveBeenCalledOnce()
  })

  it('marks only the 1-node leaf wheel shield during wheel scrolling, never aui_thread-content', async () => {
    const { container } = render(<Harness messages={heavyTranscript(4)} />)
    const viewport = container.querySelector('[data-slot="aui_thread-viewport"]') as HTMLElement
    const content = container.querySelector('[data-slot="aui_thread-content"]') as HTMLElement
    const shield = container.querySelector('[data-slot="aui_wheel-scroll-shield"]') as HTMLElement

    await settledGroupCount(container)
    expect(shield).toBeTruthy()
    expect(shield.childElementCount).toBe(0)

    act(() => {
      viewport.dispatchEvent(new WheelEvent('wheel', { deltaY: -120 }))
      viewport.dispatchEvent(new Event('scroll'))
    })

    expect(shield.hasAttribute('data-wheel-scrolling')).toBe(true)
    expect(content.hasAttribute('data-wheel-scrolling')).toBe(false)
  })

  it('keeps every row the reader had mounted when a newer page heavier than one pane lands', async () => {
    const { expandNewerWindow, HistoricalHarness } = heavyNewerPage('hist-heavy-newer')
    const { container, getByText } = render(<HistoricalHarness />)
    await settledGroupCount(container)
    const mounted = prompts(container)

    expect(mounted).toContain('u-39')
    expect(mounted).not.toContain('u-0')

    act(() => getByText('Show newer messages').click())
    await settledGroupCount(container)

    expect(expandNewerWindow).toHaveBeenCalledOnce()
    expect(prompts(container)).toEqual(expect.arrayContaining([...mounted, 'u-40', 'u-119']))
  })

  it('reveals earlier rows on Show earlier while a newer page holds the mounted rows', async () => {
    const { HistoricalHarness } = heavyNewerPage('hist-pin-show-earlier')
    const { container, getByText } = render(<HistoricalHarness />)
    await settledGroupCount(container)
    act(() => getByText('Show newer messages').click())
    await settledGroupCount(container)
    const [first] = prompts(container)

    act(() => getByText('Show earlier messages').click())
    await settledGroupCount(container)

    expect(turnOf(prompts(container)[0])).toBeLessThan(turnOf(first))
  })

  it('lets a hidden pane drop the rows a newer page held', async () => {
    const { HistoricalHarness } = heavyNewerPage('hist-pin-hidden')

    const pane = (visible: boolean) => (
      <PaneVisibleContext.Provider value={visible}>
        <PaneLifecycleContext.Provider value={visible ? 'visible' : 'hot-hidden'}>
          <HistoricalHarness />
        </PaneLifecycleContext.Provider>
      </PaneVisibleContext.Provider>
    )

    const { container, getByText, rerender } = render(pane(true))
    await settledGroupCount(container)
    act(() => getByText('Show newer messages').click())
    const held = await settledGroupCount(container)

    // A kept-alive pane in the background keeps only its live-tail budget.
    rerender(pane(false))

    expect(await settledGroupCount(container)).toBeLessThan(held)
  })

  it('restores a reading position beyond the fixed page cap without holding hidden rows', async () => {
    const weight = vi.spyOn(renderWeight, 'messagePaintWeight').mockReturnValue(400)
    const { HistoricalHarness } = heavyNewerPage('hist-pin-deep-reveal')

    const pane = (visible: boolean) => (
      <PaneVisibleContext.Provider value={visible}>
        <PaneLifecycleContext.Provider value={visible ? 'visible' : 'hot-hidden'}>
          <HistoricalHarness />
        </PaneLifecycleContext.Provider>
      </PaneVisibleContext.Provider>
    )

    try {
      const { container, getByText, rerender } = render(pane(true))
      const viewport = container.querySelector('[data-slot="aui_thread-viewport"]') as HTMLElement
      await settledGroupCount(container)
      act(() => getByText('Show newer messages').click())
      const held = await settledGroupCount(container)
      const readingTurn = () => turnOf(prompts(container)[Math.floor(viewport.scrollTop / GROUP_H)])
      act(() => {
        viewport.scrollTop = GROUP_H / 2
        viewport.dispatchEvent(new Event('scroll'))
      })
      await settle()
      const before = readingTurn()
      expect(before).toBeLessThan(40)

      rerender(pane(false))
      expect(await settledGroupCount(container)).toBeLessThan(held)

      rerender(pane(true))

      for (let frame = 0; frame < 25 && readingTurn() !== before; frame += 1) {
        await settle(10)
      }

      expect(readingTurn()).toBe(before)
    } finally {
      weight.mockRestore()
    }
  })

  it('returns to latest when a touch reader swipes up from the bottom of the last historical page', async () => {
    const returnToLatest = vi.fn()
    const runtimeMessages = heavyTranscript(4)

    function HistoricalHarness() {
      const runtime = useExternalStoreRuntime<ThreadMessage>({
        isRunning: false,
        messages: runtimeMessages,
        onNew: async () => {}
      })

      const value: TranscriptWindowValue = {
        olderAvailable: true,
        newerAvailable: false,
        isHistorical: true,
        expandWindow: vi.fn(async () => false),
        returnToLatest
      }

      return (
        <AssistantRuntimeProvider runtime={runtime}>
          <TranscriptWindowProvider value={value}>
            <Thread sessionKey="hist-touch" />
          </TranscriptWindowProvider>
        </AssistantRuntimeProvider>
      )
    }

    const { container } = render(<HistoricalHarness />)
    const viewport = container.querySelector('[data-slot="aui_thread-viewport"]') as HTMLElement
    await settledGroupCount(container)

    const touch = (type: string, ...clientY: number[]) =>
      act(() => {
        viewport.dispatchEvent(Object.assign(new Event(type), { touches: clientY.map(y => ({ clientY: y })) }))
      })

    const swipe = (...clientY: number[]) => {
      touch('touchstart', clientY[0])
      clientY.slice(1).forEach(y => touch('touchmove', y))
    }

    // A swipe that only carries the reader down to the bottom is not a request to leave.
    viewport.scrollTop = 1000
    touch('touchstart', 400)
    viewport.scrollTop = scrollHeightNow() - CLIENT_H
    touch('touchmove', 300)
    await settle(5)
    expect(returnToLatest).not.toHaveBeenCalled()

    // From the clamped bottom, swiping up to read on is the request.
    swipe(400, 390, 340)
    await settle(5)
    expect(returnToLatest).toHaveBeenCalledOnce()
  })

  it('leaves a wheel a nested scroller owns, and a pinch-zoom, on the last historical page', async () => {
    const returnToLatest = vi.fn()
    const runtimeMessages = heavyTranscript(4)

    function HistoricalHarness() {
      const runtime = useExternalStoreRuntime<ThreadMessage>({
        isRunning: false,
        messages: runtimeMessages,
        onNew: async () => {}
      })

      const value: TranscriptWindowValue = {
        olderAvailable: true,
        newerAvailable: false,
        isHistorical: true,
        expandWindow: vi.fn(async () => false),
        returnToLatest
      }

      return (
        <AssistantRuntimeProvider runtime={runtime}>
          <TranscriptWindowProvider value={value}>
            <Thread sessionKey="hist-nested-wheel" />
          </TranscriptWindowProvider>
        </AssistantRuntimeProvider>
      )
    }

    const { container } = render(<HistoricalHarness />)
    const viewport = container.querySelector('[data-slot="aui_thread-viewport"]') as HTMLElement
    await settledGroupCount(container)
    viewport.scrollTop = scrollHeightNow() - CLIENT_H

    // An expanded tool result that still has output below its fold.
    const output = window.document.createElement('pre')
    output.style.overflowY = 'auto'
    container.querySelector('[data-slot="aui_message-group"]')!.append(output)

    // A file list scrolled to its end that contains its overscroll (FadeScroll):
    // the browser never chains that wheel to the transcript.
    const files = window.document.createElement('div')
    files.style.overflowY = 'auto'
    files.style.overscrollBehaviorY = 'contain'
    Object.defineProperty(files, 'scrollTop', { configurable: true, value: scrollHeightNow() - CLIENT_H })
    container.querySelector('[data-slot="aui_message-group"]')!.append(files)

    act(() => output.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: 120 })))
    act(() => files.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: 120 })))
    act(() => viewport.dispatchEvent(new WheelEvent('wheel', { ctrlKey: true, deltaY: 120 })))
    await settle(5)
    expect(returnToLatest).not.toHaveBeenCalled()

    act(() => viewport.dispatchEvent(new WheelEvent('wheel', { deltaY: 120 })))
    await settle(5)
    expect(returnToLatest).toHaveBeenCalledOnce()
  })
})

describe('opening a long chat', () => {
  it.each([
    ['an idle chat', false],
    ['a chat still streaming its reply', true]
  ])('keeps a reader who scrolls up in %s while an older-history step lands', (_, running) => {
    const frames = new Map<number, FrameRequestCallback>()
    const observers = new Map<ResizeObserver, { callback: ResizeObserverCallback; targets: Element[] }>()
    let nextFrame = 1

    vi.spyOn(window, 'requestAnimationFrame').mockImplementation(callback => {
      frames.set(nextFrame, callback)

      return nextFrame++
    })
    vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(id => void frames.delete(id))
    // A real observer: the resize pin runs on it before paint, right after the
    // prepend commit and before the scroll event that commit's write queues.
    const inertObserver = globalThis.ResizeObserver

    globalThis.ResizeObserver = class {
      constructor(private callback: ResizeObserverCallback) {}

      disconnect() {
        observers.delete(this as unknown as ResizeObserver)
      }

      observe(target: Element) {
        const self = this as unknown as ResizeObserver
        const entry = observers.get(self) ?? { callback: this.callback, targets: [] }
        entry.targets.push(target)
        observers.set(self, entry)
      }
      unobserve() {}
    } as unknown as typeof ResizeObserver

    const flushFrame = () => {
      const due = [...frames.values()]
      frames.clear()
      due.forEach(callback => callback(performance.now()))
    }

    const { container } = render(<Harness messages={heavyTranscript(60)} running={running} />)
    const viewport = container.querySelector('[data-slot="aui_thread-viewport"]') as HTMLElement
    const groupsBefore = mountedGroups(container)

    // One act = one React flush: the frames land the open at the bottom and
    // start an older-history step, and the reader scrolls up 200px (inside the
    // pre-prepend tree) before that step's commit is applied.
    act(() => {
      for (let frame = 0; frame < 6; frame += 1) {
        flushFrame()
      }

      expect(scrollHeightNow() - CLIENT_H).toBeGreaterThanOrEqual(200)
      viewport.scrollTop = scrollHeightNow() - CLIENT_H - 200
      viewport.dispatchEvent(new WheelEvent('wheel', { deltaY: -200 }))
      viewport.dispatchEvent(new Event('scroll'))
    })

    const contentRect = { height: scrollHeightNow(), width: 800 } as DOMRectReadOnly

    act(() =>
      observers.forEach(({ callback, targets }, observer) =>
        callback(
          targets.map(target => ({ contentRect, target }) as unknown as ResizeObserverEntry),
          observer
        )
      )
    )

    expect(mountedGroups(container)).toBeGreaterThan(groupsBefore)
    expect(scrollHeightNow() - CLIENT_H - viewport.scrollTop).toBe(200)

    globalThis.ResizeObserver = inertObserver
    vi.restoreAllMocks()
  })
})
