import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, render, waitFor } from '@testing-library/react'
import { useLayoutEffect, useState } from 'react'
import type * as StickToBottom from 'use-stick-to-bottom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneLifecycleContext, PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { rescopeConnectionScopedStores } from '@/lib/connection-scoped'
import { setActiveProfile } from '@/store/profile'
import {
  getThreadScrollPosition,
  requestScrollToBottom,
  requestThreadPageScroll,
  saveThreadScrollPosition,
  threadScrollStorageKey
} from '@/store/thread-scroll'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { THREAD_JUMP_SMOOTH_SCROLL } from './jump-scroll'
import { SESSION_SWITCHING_ATTRIBUTE } from './session-switching'
import { TranscriptWindowProvider, type TranscriptWindowValue } from './transcript-window'

import { Thread } from '.'

const { scrollToBottomCalls } = vi.hoisted(() => ({
  scrollToBottomCalls: [] as unknown[]
}))

// Record the animation the transcript asks its scroll owner for, while still
// running the real library — the point is which animation the app requests,
// not a reimplementation of the spring.
vi.mock('use-stick-to-bottom', async importOriginal => {
  const actual = await importOriginal<typeof StickToBottom>()
  const wrappers = new WeakMap<StickToBottom.ScrollToBottom, StickToBottom.ScrollToBottom>()

  return {
    ...actual,
    useStickToBottom: (options?: StickToBottom.StickToBottomOptions) => {
      const instance = actual.useStickToBottom(options)
      const original = instance.scrollToBottom
      let wrapped = wrappers.get(original)

      if (!wrapped) {
        wrapped = (...args) => {
          scrollToBottomCalls.push(args[0])

          return original(...args)
        }
        wrappers.set(original, wrapped)
      }

      return { ...instance, scrollToBottom: wrapped }
    }
  }
})

stubThreadEnvironment()
stubThreadViewportSize()

const SCROLL_H = 5000
const CLIENT_H = 600
let scrollHeightValue = SCROLL_H

Object.defineProperty(HTMLElement.prototype, 'scrollHeight', {
  configurable: true,
  get() {
    return scrollHeightValue
  }
})
Object.defineProperty(HTMLElement.prototype, 'clientHeight', {
  configurable: true,
  get() {
    return CLIENT_H
  }
})

beforeEach(() => {
  scrollHeightValue = SCROLL_H
  window.localStorage.clear()
  setActiveProfile('default')
  rescopeConnectionScopedStores(null)
  scrollToBottomCalls.length = 0
})

const VIEWPORT_SLOT = 'aui_thread-viewport'

function viewportEl(container: HTMLElement): HTMLElement {
  const el = container.querySelector(`[data-slot="${VIEWPORT_SLOT}"]`) as HTMLElement | null
  expect(el).toBeTruthy()

  return el!
}

async function settleScroll(ticks = 3) {
  await act(async () => {
    for (let tick = 0; tick < ticks; tick += 1) {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    }
  })
}

/** The animation a recorded `scrollToBottom(...)` call asked for. */
function requestedAnimation(call: unknown): unknown {
  if (typeof call === 'string') {
    return call
  }

  if (call && typeof call === 'object' && 'animation' in call) {
    return call.animation
  }

  return undefined
}

/** jsdom has no TouchEvent constructor; the edge-paging listener reads `touches`. */
function dispatchTouchStart(target: HTMLElement) {
  const event = new Event('touchstart', { bubbles: true })
  Object.defineProperty(event, 'touches', { value: [] })
  target.dispatchEvent(event)
}

/**
 * Drive use-stick-to-bottom's per-frame spring deterministically: fake the
 * clock at 60fps and run queued animation frames to completion. Without this a
 * real-time rAF stub advances the spring by a millisecond per tick, which is
 * too slow to assert landing in a unit test.
 */
function installAnimationClock() {
  const originalRaf = globalThis.requestAnimationFrame
  const originalCancel = globalThis.cancelAnimationFrame
  const frames: FrameRequestCallback[] = []
  let now = performance.now()
  const nowSpy = vi.spyOn(performance, 'now').mockImplementation(() => now)

  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    frames.push(callback)

    return frames.length
  })
  vi.stubGlobal('cancelAnimationFrame', () => {})

  return {
    restore() {
      nowSpy.mockRestore()
      vi.stubGlobal('requestAnimationFrame', originalRaf)
      vi.stubGlobal('cancelAnimationFrame', originalCancel)
    },
    async step(count: number) {
      await act(async () => {
        for (let index = 0; index < count; index += 1) {
          now += 1000 / 60
          const batch = frames.splice(0)

          for (const callback of batch) {
            callback(now)
          }

          // The library chains each frame through a promise; let it queue the
          // next one before the next step.
          const tick = Promise.withResolvers<void>()
          window.setTimeout(tick.resolve, 0)
          await tick.promise
        }
      })
    }
  }
}

const createdAt = new Date('2026-08-01T00:00:00.000Z')

interface RecordedResizeObserver {
  callback: ResizeObserverCallback
  disconnected: number
  targets: Set<Element>
}

/** ResizeObserver stub that can deliver content growth and count disconnects. */
function installRecordingResizeObserver() {
  const previous = globalThis.ResizeObserver
  const observers = new Set<RecordedResizeObserver>()

  vi.stubGlobal(
    'ResizeObserver',
    class {
      callback: ResizeObserverCallback
      disconnected = 0
      targets = new Set<Element>()

      constructor(callback: ResizeObserverCallback) {
        this.callback = callback
        observers.add(this)
      }

      disconnect() {
        this.disconnected += 1
        this.targets.clear()
      }

      observe(target: Element) {
        this.targets.add(target)
      }

      unobserve(target: Element) {
        this.targets.delete(target)
      }
    }
  )

  return {
    deliverContentResize() {
      for (const observer of observers) {
        const targets = [...observer.targets].filter(el => el.getAttribute('data-slot') === 'aui_thread-content')

        if (targets.length === 0) {
          continue
        }

        observer.callback(
          targets.map(target => ({ target, contentRect: { height: scrollHeightValue } })) as ResizeObserverEntry[],
          observer as unknown as ResizeObserver
        )
      }
    },
    disconnects() {
      let total = 0

      for (const observer of observers) {
        total += observer.disconnected
      }

      return total
    },
    restore() {
      vi.stubGlobal('ResizeObserver', previous)
    }
  }
}

function sessionMessages(key: string, turns = 1): ThreadMessage[] {
  return Array.from({ length: turns }, (_, index) => [
    {
      id: `u-${key}-${index}`,
      role: 'user',
      content: [{ type: 'text', text: `message ${index} in ${key}` }],
      attachments: [],
      createdAt,
      metadata: { custom: {} }
    } as ThreadMessage,
    {
      id: `a-${key}-${index}`,
      role: 'assistant',
      content: [{ type: 'text', text: `response ${index} in ${key}` }],
      status: { type: 'complete', reason: 'stop' },
      createdAt,
      metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
    } as ThreadMessage
  ]).flat()
}

interface ScrollHarnessProps {
  isRunning?: boolean
  messages: ThreadMessage[]
  sessionKey: string | null
  scrollProfile?: string
  sessionId?: string | null
  clampToComposer?: boolean
  window?: TranscriptWindowValue
}

function ScrollHarness({
  isRunning = false,
  messages,
  sessionKey,
  scrollProfile,
  sessionId,
  window,
  clampToComposer
}: ScrollHarnessProps) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    isRunning,
    messages,
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <TranscriptWindowProvider value={window ?? { olderAvailable: false, expandWindow: () => {} }}>
        <Thread
          clampToComposer={clampToComposer}
          scrollProfile={scrollProfile}
          sessionId={sessionId}
          sessionKey={sessionKey}
        />
      </TranscriptWindowProvider>
    </AssistantRuntimeProvider>
  )
}

function HistoricalJumpHarness({ onReturnToLatest }: { onReturnToLatest: () => void }) {
  const [historical, setHistorical] = useState(true)
  const messages = useState(() => sessionMessages('historical-jump'))[0]

  return (
    <>
      <button data-testid="history-live" onClick={() => setHistorical(false)} type="button">
        live
      </button>
      <ScrollHarness
        messages={messages}
        sessionKey="historical-jump"
        window={{
          expandWindow: () => {},
          isHistorical: historical,
          olderAvailable: false,
          returnToLatest: () => {
            onReturnToLatest()
          }
        }}
      />
    </>
  )
}

describe('list session-scroll restore', () => {
  it('marks the chat surface data-session-switching while a switched transcript settles, then clears it', async () => {
    // The documented theme hook for chat-switch transitions: present from the
    // commit the new transcript lands until its scroll restore settles.
    const surface = (key: string) => (
      <div data-chat-surface="">
        <ScrollHarness messages={sessionMessages(key, 3)} sessionKey={key} />
      </div>
    )

    const { container, rerender } = render(surface('a'))
    const root = container.querySelector<HTMLElement>('[data-chat-surface]')!

    await settleScroll(10)
    expect(root.getAttribute(SESSION_SWITCHING_ATTRIBUTE)).toBeNull()

    rerender(surface('b'))
    const switchedViewport = viewportEl(container)
    // The restore layout effect runs in the switch's own commit: the transcript
    // is already parked at the bottom before the frame can paint, under the
    // masking marker. No intermediate top-of-thread frame exists to see.
    expect(switchedViewport.scrollTop).toBe(SCROLL_H - CLIENT_H)
    expect(root.getAttribute(SESSION_SWITCHING_ATTRIBUTE)).toBe('true')

    await settleScroll(10)
    expect(root.getAttribute(SESSION_SWITCHING_ATTRIBUTE)).toBeNull()
    expect(switchedViewport.scrollTop).toBe(SCROLL_H - CLIENT_H)
  })

  it('clears the switch mask promptly when the incoming chat is already streaming', async () => {
    // A running bottom target never reports a stable height: streamed tokens
    // grow scrollHeight every frame, so the restore's 16-frame cap used to hold
    // the paint mask for ~270–500 ms over a visibly streaming chat (HADESK-620).
    const surface = (key: string) => (
      <div data-chat-surface="">
        <ScrollHarness isRunning messages={sessionMessages(key, 3)} sessionKey={key} />
      </div>
    )

    const { container, rerender } = render(surface('a'))
    const root = container.querySelector<HTMLElement>('[data-chat-surface]')!

    await settleScroll(10)
    rerender(surface('b'))

    for (let frame = 0; frame < 2; frame += 1) {
      scrollHeightValue += 120
      await settleScroll(1)
    }

    expect(root.getAttribute(SESSION_SWITCHING_ATTRIBUTE)).toBeNull()
  })

  it('keeps a bottom-pinned reader pinned while a running turn grows the content (#118482)', async () => {
    // use-stick-to-bottom follows a content resize on the next animation frame,
    // so streamed growth paints at the stale scrollTop and the viewport drifts
    // up before the re-pin. The transcript ResizeObserver closes that frame.
    const previousObserver = globalThis.ResizeObserver

    const observers = new Set<{
      callback: ResizeObserverCallback
      targets: Set<Element>
    }>()

    vi.stubGlobal(
      'ResizeObserver',
      class {
        targets = new Set<Element>()
        constructor(public callback: ResizeObserverCallback) {
          observers.add(this)
        }
        observe(target: Element) {
          this.targets.add(target)
        }
        unobserve(target: Element) {
          this.targets.delete(target)
        }
        disconnect() {
          this.targets.clear()
        }
      }
    )

    const messages = sessionMessages('stream')

    const { container, unmount } = render(<ScrollHarness isRunning messages={messages} sessionKey="stream" />)
    const vp = viewportEl(container)

    try {
      const deliverContentResize = () => {
        for (const observer of observers) {
          const targets = [...observer.targets].filter(el => el.getAttribute('data-slot') === 'aui_thread-content')

          if (targets.length) {
            observer.callback(
              targets.map(target => ({ target, contentRect: { height: scrollHeightValue } })) as ResizeObserverEntry[],
              observer as unknown as ResizeObserver
            )
          }
        }
      }

      await settleScroll(10)
      expect(vp.scrollTop).toBeGreaterThanOrEqual(scrollHeightValue - CLIENT_H - 1)

      // Hold the library's follow frame so the resize leg is the only writer.
      const raf = vi.spyOn(globalThis, 'requestAnimationFrame').mockImplementation(() => 0)

      try {
        // Several streamed chunks land; the reader never leaves the bottom.
        for (const delta of [120, 240, 168, 300]) {
          scrollHeightValue += delta
          act(deliverContentResize)

          expect(vp.scrollTop).toBe(scrollHeightValue - CLIENT_H)
        }

        // An open inline edit holds the viewport: its growth is not followed.
        const editingTop = vp.scrollTop
        vp.setAttribute('data-editing', 'true')

        act(() => {
          scrollHeightValue += 200
          deliverContentResize()
        })

        expect(vp.scrollTop).toBe(editingTop)
        vp.removeAttribute('data-editing')

        // A reader who scrolled up is not yanked back by the same growth.
        const readingTop = scrollHeightValue - CLIENT_H - 900

        act(() => {
          vp.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: -160 }))
          vp.scrollTop = readingTop
          vp.dispatchEvent(new Event('scroll'))
        })

        act(() => {
          scrollHeightValue += 400
          deliverContentResize()
        })

        expect(vp.scrollTop).toBe(readingTop)
      } finally {
        raf.mockRestore()
      }
    } finally {
      unmount()
      vi.stubGlobal('ResizeObserver', previousObserver)
    }
  })

  it.each([5, 900])('keeps a reader %i px up in place as a running transcript grows', async distance => {
    // #116273: a pending clarify keeps the turn running while the transcript
    // can still resize. If that resize lands in the same frame as scroll-up,
    // the reader's intent must win over bottom-follow.
    const previousObserver = globalThis.ResizeObserver
    const observers = new Set<{ callback: ResizeObserverCallback; targets: Set<Element> }>()

    vi.stubGlobal(
      'ResizeObserver',
      class {
        targets = new Set<Element>()
        constructor(public callback: ResizeObserverCallback) {
          observers.add(this)
        }
        observe(target: Element) {
          this.targets.add(target)
        }
        unobserve(target: Element) {
          this.targets.delete(target)
        }
        disconnect() {
          this.targets.clear()
        }
      }
    )

    const messages = sessionMessages('pending')
    const { container, unmount } = render(<ScrollHarness isRunning messages={messages} sessionKey="pending" />)

    try {
      const vp = viewportEl(container)
      await settleScroll(10)

      const deliverContentResize = (height: number) => {
        for (const observer of observers) {
          const targets = [...observer.targets].filter(el => el.getAttribute('data-slot') === 'aui_thread-content')

          if (targets.length) {
            observer.callback(
              targets.map(target => ({ target, contentRect: { height } })) as ResizeObserverEntry[],
              observer as unknown as ResizeObserver
            )
          }
        }
      }

      act(() => deliverContentResize(scrollHeightValue))
      await settleScroll(3)
      expect(vp.scrollTop).toBeGreaterThanOrEqual(scrollHeightValue - CLIENT_H - 1)

      const readingTop = scrollHeightValue - CLIENT_H - distance

      act(() => {
        vp.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: -distance }))
        vp.scrollTop = readingTop
        vp.dispatchEvent(new Event('scroll'))
        scrollHeightValue += 120
        deliverContentResize(scrollHeightValue)
      })

      await settleScroll(10)

      expect(Math.abs(vp.scrollTop - readingTop)).toBeLessThanOrEqual(1)

      // A tool collapses above the tail, clamping the reader to the end.
      act(() => {
        scrollHeightValue = readingTop + CLIENT_H - 50
        vp.scrollTop = scrollHeightValue - CLIENT_H
        deliverContentResize(scrollHeightValue)
        vp.dispatchEvent(new Event('scroll'))
      })
      await settleScroll(4)
      act(() => {
        if (distance === 5) {
          requestThreadPageScroll(1, 'pending')
        } else {
          vp.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: 50 }))
        }
      })
      await settleScroll(6)
      act(() => {
        scrollHeightValue += 120
        deliverContentResize(scrollHeightValue)
      })
      await settleScroll(8)
      expect(vp.scrollTop).toBeGreaterThanOrEqual(scrollHeightValue - CLIENT_H - 1)
    } finally {
      unmount()
      vi.stubGlobal('ResizeObserver', previousObserver)
    }
  })

  it('keeps following when a growth frame rounds the pinned scrollTop down by a pixel', async () => {
    // A long chat's settled turn grows the rows while the browser quantizes the
    // pinned scrollTop one pixel lower in the same scroll event. That is layout,
    // not a reader leaving the end: follow must survive it and keep pinning.
    const previousObserver = globalThis.ResizeObserver
    const observers = new Set<{ callback: ResizeObserverCallback; targets: Set<Element> }>()

    vi.stubGlobal(
      'ResizeObserver',
      class {
        targets = new Set<Element>()
        constructor(public callback: ResizeObserverCallback) {
          observers.add(this)
        }
        observe(target: Element) {
          this.targets.add(target)
        }
        unobserve(target: Element) {
          this.targets.delete(target)
        }
        disconnect() {
          this.targets.clear()
        }
      }
    )

    const { container, unmount } = render(
      <ScrollHarness isRunning messages={sessionMessages('round')} sessionKey="round" />
    )

    try {
      const vp = viewportEl(container)
      await settleScroll(10)

      const deliverContentResize = (height: number) => {
        for (const observer of observers) {
          const targets = [...observer.targets].filter(el => el.getAttribute('data-slot') === 'aui_thread-content')

          if (targets.length) {
            observer.callback(
              targets.map(target => ({ target, contentRect: { height } })) as ResizeObserverEntry[],
              observer as unknown as ResizeObserver
            )
          }
        }
      }

      act(() => deliverContentResize(scrollHeightValue))
      await settleScroll(3)
      const pinnedTop = vp.scrollTop
      expect(pinnedTop).toBeGreaterThanOrEqual(scrollHeightValue - CLIENT_H - 1)

      act(() => {
        scrollHeightValue += 42
        vp.scrollTop = pinnedTop - 1
        vp.dispatchEvent(new Event('scroll'))
        deliverContentResize(scrollHeightValue)
      })
      await settleScroll(6)

      act(() => {
        scrollHeightValue += 400
        deliverContentResize(scrollHeightValue)
      })
      await settleScroll(8)

      expect(vp.scrollTop).toBeGreaterThanOrEqual(scrollHeightValue - CLIENT_H - 1)
    } finally {
      unmount()
      vi.stubGlobal('ResizeObserver', previousObserver)
    }
  })

  it('pages the requested conversation by exactly one viewport in either direction', async () => {
    const { container } = render(<ScrollHarness messages={sessionMessages('a')} sessionKey="a" />)
    const vp = viewportEl(container)

    await settleScroll()
    expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H)

    act(() => requestThreadPageScroll(1, 'a'))
    expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H)
    expect(vp.dataset.following).toBe('true')

    act(() => requestThreadPageScroll(-1, 'other'))
    expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H)

    act(() => requestThreadPageScroll(-1, 'a'))
    expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H * 2)
    act(() => vp.dispatchEvent(new Event('scroll')))
    await settleScroll()
    expect(vp.dataset.following).toBe('false')

    act(() => requestThreadPageScroll(1, 'a'))
    expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H)
    act(() => vp.dispatchEvent(new Event('scroll')))
    await settleScroll()
    expect(vp.dataset.following).toBe('true')
  })

  it('a local follow-up resumes a small scroll-up, not a reader in history', async () => {
    const messages = sessionMessages('follow-up')
    const pane = (running: boolean) => (
      <ScrollHarness isRunning={running} messages={messages} sessionId="live" sessionKey="follow-up" />
    )
    const { container, rerender } = render(pane(true))
    await settleScroll(10)
    const vp = viewportEl(container)
    const scrollUp = (distance: number) => {
      act(() => {
        vp.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: -distance }))
        vp.scrollTop -= distance
        vp.dispatchEvent(new Event('scroll'))
      })
    }

    scrollUp(18)
    scrollHeightValue += 100
    scrollUp(18)
    const held = vp.scrollTop
    scrollHeightValue += 420
    rerender(pane(false))
    await settleScroll()
    expect(vp.scrollTop).toBe(held)
    act(() => requestScrollToBottom('live', 'submit'))
    await settleScroll()
    expect(vp.scrollTop).toBe(held)

    // Returning within a line of the current tail makes the next send follow.
    scrollUp(-(scrollHeightValue - CLIENT_H - held - 36))
    act(() => requestScrollToBottom('live', 'submit'))
    await settleScroll()
    expect(vp.scrollTop).toBe(scrollHeightValue - CLIENT_H)
    void act(() => vp.dispatchEvent(new Event('scroll')))

    act(() => {
      vp.dispatchEvent(new Event('pointerdown'))
      vp.scrollTop -= 36
      vp.dispatchEvent(new Event('scroll'))
      vp.ownerDocument.dispatchEvent(new Event('pointerup'))
      requestScrollToBottom('live', 'submit')
    })
    await settleScroll()
    expect(vp.scrollTop).toBe(scrollHeightValue - CLIENT_H)
    void act(() => vp.dispatchEvent(new Event('scroll')))

    scrollUp(64)
    scrollUp(436)
    scrollHeightValue += 2000
    scrollUp(-480)
    const reading = vp.scrollTop
    expect(scrollHeightValue - CLIENT_H - reading).toBe(2020)
    act(() => requestScrollToBottom('live', 'submit'))
    await settleScroll()
    expect(vp.scrollTop).toBe(reading)
  })

  it('holds the view when the reader opens a "Worked for" line at the end, and follows again on their next send', async () => {
    const [prompt, reply] = sessionMessages('fold')
    const call = (id: string) => ({
      type: 'tool-call',
      toolCallId: id,
      toolName: 'terminal',
      args: { command: id },
      argsText: '{}',
      result: { exit_code: 0 }
    })
    const worked = {
      ...reply!,
      content: [call('a'), call('b'), { type: 'text', text: 'Build is green.' }]
    } as unknown as ThreadMessage
    const { container } = render(<ScrollHarness messages={[prompt!, worked]} sessionId="live" sessionKey="fold" />)
    await settleScroll(10)
    const vp = viewportEl(container)
    const pressed = vp.scrollTop

    act(() => container.querySelector<HTMLElement>('[data-slot="aui_turn-work-summary"] button')!.click())
    scrollHeightValue += 900
    await settleScroll(10)
    expect(vp.dataset.following).toBe('false')
    expect(vp.scrollTop).toBe(pressed)

    act(() => requestScrollToBottom('live', 'submit'))
    await settleScroll()
    expect(vp.scrollTop).toBe(scrollHeightValue - CLIENT_H)
  })

  it('preserves a five-pixel scroll up across a session switch', async () => {
    const chat = (key: string) => <ScrollHarness messages={sessionMessages(key)} sessionKey={key} />
    const { container, rerender } = render(chat('a'))
    await settleScroll()
    const vp = viewportEl(container)
    act(() => {
      vp.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: -40 })) // the reader's own scroll (#171390)
      vp.scrollTop = SCROLL_H - CLIENT_H - 5
      vp.dispatchEvent(new Event('scroll'))
    })
    await settleScroll()
    rerender(chat('b'))
    await settleScroll()
    rerender(chat('a'))
    await settleScroll()
    expect(viewportEl(container).scrollTop).toBe(SCROLL_H - CLIENT_H - 5)
  })

  it.each([false, true])(
    'updates the departing anchor after reflow without a scroll (replacement: %s)',
    async replacement => {
      const observer = installRecordingResizeObserver()
      const messages = sessionMessages('a', 2)
      Object.assign(messages[1]!.metadata.custom, { rowId: 41 })
      Object.assign(messages[3]!.metadata.custom, { rowId: 42 })
      const chat = () => <ScrollHarness messages={messages} sessionKey="a" />
      const { container, rerender } = render(chat())
      const vp = viewportEl(container)
      let growth = 0
      const rect = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (
        this: HTMLElement
      ) {
        if (this.dataset.replyRowId) {
          const top = this.dataset.replyRowId === '42' ? 3700 : replacement ? 3000 : 2200

          return new DOMRect(0, top + growth - vp.scrollTop, 500, 400)
        }

        return new DOMRect(0, 0, 500, CLIENT_H)
      })
      try {
        await settleScroll(10)
        act(() => {
          vp.dispatchEvent(new WheelEvent('wheel', { deltaY: -800 }))
          vp.scrollTop = 3600
          vp.dispatchEvent(new Event('scroll'))
        })
        growth = 700
        scrollHeightValue += growth
        act(() => observer.deliverContentResize())
        expect(vp.scrollTop).toBe(3600)
        rerender(<ScrollHarness messages={sessionMessages('b')} sessionKey="b" />)
        await settleScroll()
        expect(getThreadScrollPosition('a')).toEqual({
          anchor: replacement ? { rowId: 41, y: 100 } : undefined,
          fromBottom: 1500,
          kind: 'offset'
        })
        rerender(chat())
        await settleScroll(10)
        expect(vp.scrollTop).toBe(3600)
      } finally {
        rect.mockRestore()
        observer.restore()
      }
    }
  )

  it('keeps the saved reply across a programmatic scroll before settle', async () => {
    const saved = { anchor: { rowId: 42, y: 100 }, fromBottom: 800, kind: 'offset' } as const
    saveThreadScrollPosition('a', saved)
    const messages = sessionMessages('a')
    Object.assign(messages[1]!.metadata.custom, { rowId: 42 })
    const chat = () => <ScrollHarness messages={messages} sessionKey="a" />
    const { container, rerender } = render(chat())
    const vp = viewportEl(container)
    const rect = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (
      this: HTMLElement
    ) {
      return this.dataset.replyRowId === '42'
        ? new DOMRect(0, 3700 - vp.scrollTop, 500, 400)
        : new DOMRect(0, 0, 500, CLIENT_H)
    })
    try {
      // jsdom doesn't dispatch the browser scroll caused by applyTarget.
      act(() => {
        vp.dispatchEvent(new Event('scroll'))
      })
      await settleScroll(15)
      rerender(<ScrollHarness messages={sessionMessages('b')} sessionKey="b" />)
      await settleScroll()
      expect(getThreadScrollPosition('a')).toEqual(saved)
      scrollHeightValue += 300
      rerender(chat())
      await settleScroll()
      expect(vp.scrollTop).toBe(3600)
    } finally {
      rect.mockRestore()
    }
  })

  it.each([0, 4400])('keeps restoring when a saved reply target clamps at %i', async edge => {
    const observer = installRecordingResizeObserver()
    const messages = sessionMessages('a')
    Object.assign(messages[1]!.metadata.custom, { rowId: 42 })
    let rowTop = edge === 0 ? 0 : 4700
    const rect = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (
      this: HTMLElement
    ) {
      return this.dataset.replyRowId === '42'
        ? new DOMRect(
            0,
            rowTop - (this.closest<HTMLElement>('[data-slot="aui_thread-viewport"]')?.scrollTop ?? 0),
            500,
            400
          )
        : new DOMRect(0, 0, 500, CLIENT_H)
    })
    try {
      saveThreadScrollPosition('a', { anchor: { rowId: 42, y: 100 }, fromBottom: 800, kind: 'offset' })
      const { container } = render(<ScrollHarness messages={messages} sessionKey="a" />)
      const vp = viewportEl(container)
      await settleScroll(15)
      expect(vp.scrollTop).toBe(edge)
      act(() => {
        vp.dispatchEvent(new Event('scroll'))
      })
      rowTop = edge === 0 ? 300 : 4700
      scrollHeightValue += 500
      act(() => observer.deliverContentResize())
      expect(vp.scrollTop).toBe(rowTop - 100)
    } finally {
      rect.mockRestore()
      observer.restore()
    }
  })

  it('drops the abandoned reply on a clamped wheel takeover without a scroll event', async () => {
    saveThreadScrollPosition('a', { anchor: { rowId: 42, y: 100 }, fromBottom: 1500, kind: 'offset' })
    scrollHeightValue = 1000
    const pending = { olderAvailable: true, expandWindow: () => new Promise<boolean>(() => {}) }
    const { container, rerender } = render(
      <ScrollHarness messages={sessionMessages('a')} sessionKey="a" window={pending} />
    )
    const vp = viewportEl(container)
    await settleScroll(15)
    expect(vp.scrollTop).toBe(0)
    act(() => {
      vp.dispatchEvent(new WheelEvent('wheel', { deltaY: -120 }))
    })
    rerender(<ScrollHarness messages={sessionMessages('b')} sessionKey="b" />)
    await settleScroll()
    expect(getThreadScrollPosition('a')).toEqual({ fromBottom: 400, kind: 'offset' })
  })

  it('returns to the same stored reply when tools added height below it while away', async () => {
    const messages = sessionMessages('a', 2)
    Object.assign(messages[1]!.metadata.custom, { rowId: 42 })
    const chat = () => <ScrollHarness messages={messages} sessionKey="a" />
    const { container, rerender } = render(chat())
    const vp = viewportEl(container)
    await settleScroll()
    const rect = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (
      this: HTMLElement
    ) {
      return this.dataset.replyRowId === '42'
        ? new DOMRect(0, 3700 - vp.scrollTop, 500, 400)
        : new DOMRect(0, 0, 500, CLIENT_H)
    })
    try {
      act(() => {
        vp.dispatchEvent(new WheelEvent('wheel', { deltaY: -800 }))
        vp.scrollTop = 3600
        vp.dispatchEvent(new Event('scroll'))
      })
      await settleScroll()
      const replyY = () => container.querySelector('[data-reply-row-id="42"]')!.getBoundingClientRect().top
      expect(replyY()).toBe(100)
      rerender(<ScrollHarness messages={sessionMessages('b')} sessionKey="b" />)
      await settleScroll()
      scrollHeightValue += 300
      rerender(chat())
      await settleScroll()
      expect(replyY()).toBe(100)
    } finally {
      rect.mockRestore()
    }
  })

  it('restores a reading offset on return after switching away', async () => {
    saveThreadScrollPosition('a', { fromBottom: 800, kind: 'offset' })

    const { container, rerender } = render(<ScrollHarness messages={sessionMessages('a')} sessionKey="a" />)
    const vp = viewportEl(container)

    await settleScroll()

    expect(vp.scrollTop).toBe(SCROLL_H - 800 - CLIENT_H)

    rerender(<ScrollHarness messages={sessionMessages('b')} sessionKey="b" />)
    const vpB = viewportEl(container)

    await settleScroll()

    expect(vpB.scrollTop).toBe(SCROLL_H - CLIENT_H)

    rerender(<ScrollHarness messages={sessionMessages('a')} sessionKey="a" />)
    const vpA = viewportEl(container)

    await settleScroll()

    expect(vpA.scrollTop).toBe(SCROLL_H - 800 - CLIENT_H)

    // Globals switch before React commits the outgoing cleanup.
    for (const remote of [null, 'https://other.invalid']) {
      setActiveProfile('other')
      rescopeConnectionScopedStores(remote ? { mode: 'remote', baseUrl: remote, profile: 'other' } : null)
      rerender(<ScrollHarness key={remote ?? 'profile'} messages={sessionMessages('a')} sessionKey="a" />)
      await settleScroll()
      expect(viewportEl(container).scrollTop).toBe(SCROLL_H - CLIENT_H)
    }
  })

  it.each([0, 800])('restores a kept-alive pane after hidden layout drift (offset %i)', async offset => {
    if (offset) {
      saveThreadScrollPosition('a', { fromBottom: offset, kind: 'offset' })
    }

    const messages = sessionMessages('a')

    const pane = (visible: boolean) => (
      <PaneVisibleContext.Provider value={visible}>
        <PaneLifecycleContext.Provider value={visible ? 'visible' : 'hot-hidden'}>
          <ScrollHarness messages={messages} sessionKey="a" />
        </PaneLifecycleContext.Provider>
      </PaneVisibleContext.Provider>
    )

    const { container, rerender } = render(pane(true))
    await settleScroll()
    const vp = viewportEl(container)
    expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H - offset)
    rerender(pane(false))
    // A hidden pane's smaller render budget / background refresh changes its
    // layout. These browser scroll events are not a new reading position.
    act(() => {
      vp.scrollTop = 300
      vp.dispatchEvent(new Event('scroll'))
    })
    await settleScroll()
    rerender(pane(true))
    await settleScroll()
    expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H - offset)
  })

  it.each([0, 800])('preserves position through repeated reveals with late resize (offset %i)', async offset => {
    const previousObserver = globalThis.ResizeObserver
    const observers = new Set<{ callback: ResizeObserverCallback; targets: Set<Element> }>()
    vi.stubGlobal(
      'ResizeObserver',
      class {
        targets = new Set<Element>()
        constructor(public callback: ResizeObserverCallback) {
          observers.add(this)
        }
        observe(target: Element) {
          this.targets.add(target)
        }
        unobserve(target: Element) {
          this.targets.delete(target)
        }
        disconnect() {
          this.targets.clear()
        }
      }
    )

    if (offset) {
      saveThreadScrollPosition('a', { fromBottom: offset, kind: 'offset' })
    }

    const messages = sessionMessages('a')
    let runtimeId: string | null = null

    const pane = (visible: boolean) => (
      <PaneVisibleContext.Provider value={visible}>
        <PaneLifecycleContext.Provider value={visible ? 'visible' : 'hot-hidden'}>
          <ScrollHarness messages={messages} sessionId={runtimeId} sessionKey="a" />
        </PaneLifecycleContext.Provider>
      </PaneVisibleContext.Provider>
    )

    const { container, rerender, unmount } = render(pane(true))

    try {
      const vp = viewportEl(container)
      await settleScroll(10)

      for (let round = 0; round < 4; round++) {
        if (round === 2) {
          runtimeId = 'runtime-a'
          rerender(pane(true))
          await settleScroll(3)
        }

        // Deferred markdown finishes after the initial restore handed off.
        // Switch away in the same frame, before the library's queued follow.
        act(() => {
          scrollHeightValue += 1000

          for (const observer of observers) {
            const targets = [...observer.targets].filter(el => el.getAttribute('data-slot') === 'aui_thread-content')

            if (targets.length) {
              observer.callback(
                targets.map(target => ({
                  target,
                  contentRect: { height: scrollHeightValue }
                })) as ResizeObserverEntry[],
                observer as unknown as ResizeObserver
              )
            }
          }
        })
        rerender(pane(false))
        await settleScroll(10)
        rerender(pane(true))
        await settleScroll(10)
        expect(vp.scrollTop).toBeGreaterThanOrEqual(scrollHeightValue - CLIENT_H - offset - 1)
        expect(vp.scrollTop).toBeLessThanOrEqual(scrollHeightValue - CLIENT_H - offset)
      }

      // User input ends resize protection; a real reading position still wins.
      act(() => {
        vp.dispatchEvent(new Event('pointerdown'))
        vp.scrollTop -= 800
        vp.dispatchEvent(new Event('scroll'))
      })
      await settleScroll(10)
      const readingTop = vp.scrollTop
      rerender(pane(false))
      await settleScroll(10)
      rerender(pane(true))
      await settleScroll(10)
      expect(vp.scrollTop).toBe(readingTop)
      // Returning to the latest message must replace the old reading target,
      // including late resizes after the jump cancelled offset restoration.
      // This test is about the restore target, not the jump animation, so pin
      // the reduced-motion fallback to keep the assertion frame-exact.
      try {
        window.document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
        act(() => requestScrollToBottom(runtimeId))
        await settleScroll(10)
        expect(vp.scrollTop).toBeGreaterThanOrEqual(scrollHeightValue - CLIENT_H - 1)
      } finally {
        window.document.documentElement.removeAttribute('data-renderer-animations-paused')
      }
      act(() => vp.dispatchEvent(new Event('scroll')))

      for (let round = 0; round < 3; round++) {
        act(() => {
          scrollHeightValue += 1000

          for (const observer of observers) {
            const targets = [...observer.targets].filter(el => el.getAttribute('data-slot') === 'aui_thread-content')

            if (targets.length) {
              observer.callback(
                targets.map(target => ({
                  target,
                  contentRect: { height: scrollHeightValue }
                })) as ResizeObserverEntry[],
                observer as unknown as ResizeObserver
              )
            }
          }
        })
        rerender(pane(false))
        await settleScroll(10)
        rerender(pane(true))
        await settleScroll(10)
        expect(vp.scrollTop).toBeGreaterThanOrEqual(scrollHeightValue - CLIENT_H - 1)
      }
    } finally {
      unmount()
      vi.stubGlobal('ResizeObserver', previousObserver)
    }
  })

  it.each([true, false])('keeps scroll ownership when profile switches before visibility: %s', async profileFirst => {
    saveThreadScrollPosition('a', { fromBottom: 800, kind: 'offset' })
    const ownerKey = threadScrollStorageKey()
    const messages = sessionMessages('a')

    const pane = (visible: boolean) => (
      <PaneVisibleContext.Provider value={visible}>
        <PaneLifecycleContext.Provider value={visible ? 'visible' : 'hot-hidden'}>
          <ScrollHarness messages={messages} sessionKey="a" />
        </PaneLifecycleContext.Provider>
      </PaneVisibleContext.Provider>
    )

    const { container, rerender } = render(pane(true))
    await settleScroll(10)
    const vp = viewportEl(container)

    if (profileFirst) {
      setActiveProfile('pr-bot')
    }

    rerender(pane(false))

    if (!profileFirst) {
      setActiveProfile('pr-bot')
    }

    const otherKey = threadScrollStorageKey()
    await settleScroll(10)
    // The selected global profile can still belong to the other Bot when the
    // default Bot's kept-alive pane reveals. Its transcript owner did not change.
    rerender(pane(true))
    await settleScroll(10)
    expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H - 800)
    act(() => requestScrollToBottom())
    await settleScroll(10)
    rerender(pane(false))
    await settleScroll(10)
    expect(getThreadScrollPosition('a', ownerKey)).toEqual({ kind: 'bottom' })
    expect(getThreadScrollPosition('a', otherKey)).toBeUndefined()
    act(() => window.dispatchEvent(new Event('beforeunload')))
    expect(getThreadScrollPosition('a', otherKey)).toBeUndefined()
    setActiveProfile('default')
    rerender(pane(true))
    await settleScroll(10)
    expect(vp.scrollTop).toBeGreaterThanOrEqual(SCROLL_H - CLIENT_H - 1)
  })

  it('restores remounted Bots from their explicit owners while a different profile is active', async () => {
    const defaultKey = threadScrollStorageKey('default')
    const otherKey = threadScrollStorageKey('pr-bot')
    saveThreadScrollPosition('default-chat', { fromBottom: 800, kind: 'offset' }, defaultKey)
    setActiveProfile('pr-bot')

    const pane = (bot: string, epoch = 0) => (
      <ScrollHarness
        key={`${bot}:${epoch}`}
        messages={sessionMessages(bot)}
        scrollProfile={bot}
        sessionKey={`${bot}-chat`}
      />
    )

    const { container, rerender } = render(pane('default'))
    await settleScroll(10)
    expect(viewportEl(container).scrollTop).toBe(SCROLL_H - CLIENT_H - 800)
    act(() => requestScrollToBottom())
    await settleScroll(10)
    act(() => window.dispatchEvent(new Event('beforeunload')))
    expect(getThreadScrollPosition('default-chat', defaultKey)).toEqual({ kind: 'bottom' })
    expect(getThreadScrollPosition('default-chat', otherKey)).toBeUndefined()

    for (let round = 0; round < 3; round++) {
      rerender(pane('pr-bot', round))
      await settleScroll(10)
      rerender(pane('default', round + 1))
      await settleScroll(10)
      expect(viewportEl(container).scrollTop).toBeGreaterThanOrEqual(SCROLL_H - CLIENT_H - 1)
    }

    expect(getThreadScrollPosition('default-chat', otherKey)).toBeUndefined()
  })

  it('re-arms restoration when a mounted transcript resolves a different owner profile', async () => {
    saveThreadScrollPosition('a', { fromBottom: 800, kind: 'offset' }, threadScrollStorageKey('default'))
    setActiveProfile('pr-bot')
    const messages = sessionMessages('a')
    const { container, rerender } = render(<ScrollHarness messages={messages} sessionKey="a" />)
    await settleScroll(10)
    rerender(<ScrollHarness messages={messages} scrollProfile="default" sessionKey="a" />)
    await settleScroll(10)
    expect(viewportEl(container).scrollTop).toBe(SCROLL_H - CLIENT_H - 800)
  })

  it('keeps bottom intent when content grows before a prepend and runtime binding', async () => {
    const messages = sessionMessages('a', 60).map(message => ({
      ...message,
      content: [{ type: 'text', text: 'x'.repeat(5000) }] as const
    }))

    const { container, rerender, getByText } = render(<ScrollHarness messages={messages} sessionKey="a" />)
    await settleScroll(20)
    const vp = viewportEl(container)
    expect(vp.scrollTop).toBeGreaterThanOrEqual(SCROLL_H - CLIENT_H - 1)
    // Layout grew before the library's next-frame bottom follow, matching a
    // delayed budget commit. A prepend must anchor the intended bottom.
    scrollHeightValue += 3700
    act(() => getByText('Show earlier messages').click())
    rerender(<ScrollHarness messages={messages} sessionId="runtime-a" sessionKey="a" />)
    await settleScroll(10)
    expect(vp.scrollTop).toBeGreaterThanOrEqual(scrollHeightValue - CLIENT_H - 1)
  })

  it.each([false, true])(
    'restores a running chat through delayed backfill unless the reader takes over (%s)',
    async takeover => {
      const observer = installRecordingResizeObserver()
      let rowTop = 400
      const messages = sessionMessages('busy', 12)
      Object.assign(messages[1]!.metadata.custom, { rowId: 42 })
      const pending = { olderAvailable: true, expandWindow: () => new Promise<boolean>(() => {}) }
      saveThreadScrollPosition('busy', { anchor: { rowId: 42, y: 100 }, fromBottom: 1500, kind: 'offset' })
      scrollHeightValue = 1000
      const chat = (rows: ThreadMessage[]) => (
        <ScrollHarness isRunning messages={rows} sessionKey="busy" window={pending} />
      )
      const { container, rerender } = render(chat(messages.slice(-16)))
      const vp = viewportEl(container)
      const rect = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (
        this: HTMLElement
      ) {
        return this.dataset.replyRowId === '42'
          ? new DOMRect(0, rowTop - vp.scrollTop, 500, 400)
          : new DOMRect(0, 0, 500, CLIENT_H)
      })
      try {
        await settleScroll(20)
        expect(container.querySelector('[data-reply-row-id="42"]')).toBeNull()
        if (takeover) {
          act(() => {
            vp.dispatchEvent(new WheelEvent('wheel', { deltaY: 120 }))
            vp.scrollTop = 120
            vp.dispatchEvent(new Event('scroll'))
          })
        }
        // Deliver the first landing's scroll before another commit can reapply the target.
        let top = vp.scrollTop
        Object.defineProperty(vp, 'scrollTop', {
          configurable: true,
          get: () => top,
          set(value: number) {
            top = value
            queueMicrotask(() => vp.dispatchEvent(new Event('scroll')))
          }
        })
        scrollHeightValue = 2600
        rerender(chat(messages))
        await waitFor(() => expect(container.querySelector('[data-reply-row-id="42"]')).not.toBeNull())
        await settleScroll(10)
        // An intervening wheel gesture instead keeps its position on the old
        // page, moved down by the 1600px of prepended content.
        expect(vp.scrollTop).toBe(takeover ? 1720 : 300)
        // Deferred growth above the reply should still be covered by restore
        // unless the reader took over.
        rowTop += 200
        scrollHeightValue += 200
        act(() => observer.deliverContentResize())
        expect(vp.scrollTop).toBe(takeover ? 1720 : 500)
      } finally {
        observer.restore()
        rect.mockRestore()
      }
    }
  )

  it('keeps a clamped cold offset parked until the transcript is tall enough', async () => {
    const pendingHistory = { olderAvailable: true, expandWindow: () => new Promise<boolean>(() => {}) }
    saveThreadScrollPosition('b', { fromBottom: 800, kind: 'offset' })
    scrollHeightValue = CLIENT_H

    const { container, rerender } = render(<ScrollHarness messages={[]} sessionKey="b" window={pendingHistory} />)
    const vp = viewportEl(container)

    await settleScroll()

    scrollHeightValue = 1000
    rerender(<ScrollHarness messages={sessionMessages('b')} sessionKey="b" window={pendingHistory} />)
    await settleScroll(20)

    expect(vp.scrollTop).toBe(0)

    rerender(<ScrollHarness messages={sessionMessages('b', 2)} sessionKey="b" window={pendingHistory} />)
    await settleScroll()

    expect(vp.scrollTop).toBe(0)

    scrollHeightValue = 2000
    rerender(<ScrollHarness messages={sessionMessages('b', 3)} sessionKey="b" window={pendingHistory} />)
    await settleScroll()

    expect(vp.scrollTop).toBe(2000 - CLIENT_H - 800)

    saveThreadScrollPosition('c', { fromBottom: 800, kind: 'offset' })
    scrollHeightValue = 1000
    rerender(<ScrollHarness messages={sessionMessages('c')} sessionKey="c" window={pendingHistory} />)
    await settleScroll(20)
    act(() => vp.dispatchEvent(new WheelEvent('wheel', { deltaY: -200, bubbles: true })))
    scrollHeightValue = 2000
    rerender(<ScrollHarness messages={sessionMessages('c', 3)} sessionKey="c" window={pendingHistory} />)
    await settleScroll()
    // jsdom has no native scroll anchoring; the browser probe checks the
    // resulting reader position. Here the abandoned target must not return.
    expect(vp.scrollTop).not.toBe(2000 - CLIENT_H - 800)
  })

  it('applies the load target in the commit that prepends rows, before another animation frame', async () => {
    const raf = vi.spyOn(globalThis, 'requestAnimationFrame').mockImplementation(() => 0)

    try {
      const { container, rerender } = render(<ScrollHarness messages={sessionMessages('commit')} sessionKey="commit" />)
      const vp = viewportEl(container)
      expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H)
      scrollHeightValue += 2000
      rerender(<ScrollHarness messages={sessionMessages('commit', 2)} sessionKey="commit" />)
      // Runtime publication is timer-batched; animation frames remain frozen.
      await waitFor(() => expect(container.querySelectorAll('[data-slot="aui_message-group"]').length).toBe(2))
      expect(vp.scrollTop).toBe(scrollHeightValue - CLIENT_H)
    } finally {
      raf.mockRestore()
    }
  })

  it.each(['exhausted', 'failed'] as const)('releases an unreachable restore when history is %s', async outcome => {
    saveThreadScrollPosition('lost', { fromBottom: 9000, kind: 'offset' })
    const expandWindow = vi.fn(async () => false)
    const history = { olderAvailable: outcome === 'failed', expandWindow }

    const { container, getByText } = render(
      <ScrollHarness messages={sessionMessages('lost')} sessionKey="lost" window={history} />
    )

    // Separate acts let the stepped budget and parked-target effects commit.
    for (let step = 0; step < 5; step++) {
      await settleScroll(20)
    }

    act(() => window.dispatchEvent(new Event('beforeunload')))
    expect(getThreadScrollPosition('lost')).toEqual({ kind: 'offset', fromBottom: SCROLL_H - CLIENT_H })
    expect(viewportEl(container).scrollTop).toBe(0)

    if (outcome === 'failed') {
      expect(expandWindow).toHaveBeenCalledTimes(1)
      act(() => getByText('Show earlier messages').click())
      await settleScroll(10)
      expect(expandWindow).toHaveBeenCalledTimes(2)
    }
  })

  it('lets downward wheel intent cancel a clamped restore before delayed history arrives', async () => {
    saveThreadScrollPosition('cancel', { fromBottom: 9000, kind: 'offset' })
    const history = { olderAvailable: true, expandWindow: () => new Promise<boolean>(() => {}) }

    const { container, rerender } = render(
      <ScrollHarness messages={sessionMessages('cancel')} sessionKey="cancel" window={history} />
    )

    await settleScroll(20)
    const vp = viewportEl(container)
    act(() => vp.dispatchEvent(new WheelEvent('wheel', { deltaY: 200, bubbles: true })))
    scrollHeightValue = 12000
    rerender(<ScrollHarness messages={sessionMessages('cancel', 2)} sessionKey="cancel" window={history} />)
    await settleScroll(10)
    expect(vp.scrollTop).not.toBe(12000 - CLIENT_H - 9000)
  })

  it('captures the current reader at async page arrival and ignores an outgoing page after switching', async () => {
    let finish!: (applied: boolean) => void
    let capture: (() => void) | undefined

    const expandWindow = vi.fn((before?: () => void) => {
      capture = before

      return new Promise<boolean>(resolve => {
        finish = resolve
      })
    })

    const history = { olderAvailable: true, expandWindow }

    const { container, rerender, getByText } = render(
      <ScrollHarness messages={sessionMessages('arrival')} sessionKey="arrival" window={history} />
    )

    await settleScroll(10)
    const vp = viewportEl(container)
    act(() => {
      vp.dispatchEvent(new Event('pointerdown'))
      vp.scrollTop = 300
      vp.dispatchEvent(new Event('scroll'))
      vp.ownerDocument.dispatchEvent(new Event('pointerup'))
      getByText('Show earlier messages').click()
    })
    await settleScroll(10)
    act(() => {
      vp.scrollTop = 800
      vp.dispatchEvent(new Event('scroll'))
      capture?.()
      scrollHeightValue += 2000
      rerender(<ScrollHarness messages={sessionMessages('arrival', 2)} sessionKey="arrival" window={history} />)
      finish(true)
    })
    await settleScroll(10)
    expect(vp.scrollTop).toBe(2800)
    act(() => getByText('Show earlier messages').click())
    rerender(<ScrollHarness messages={sessionMessages('next')} sessionKey="next" />)
    await settleScroll(10)
    const nextTop = vp.scrollTop
    act(() => {
      capture?.()
      finish(true)
    })
    await settleScroll(10)
    expect(vp.scrollTop).toBe(nextTop)
  })

  it('waits for a history page before requesting another or spending the restore budget', async () => {
    saveThreadScrollPosition('async', { fromBottom: 9000, kind: 'offset' })
    let finish!: (applied: boolean) => void
    let beforePrepend: (() => void) | undefined

    const expandWindow = vi.fn((capture?: () => void) => {
      beforePrepend = capture

      return new Promise<boolean>(resolve => {
        finish = resolve
      })
    })

    const window = { olderAvailable: true, expandWindow }

    const { container, rerender } = render(
      <ScrollHarness messages={sessionMessages('async')} sessionKey="async" window={window} />
    )

    await waitFor(() => expect(expandWindow).toHaveBeenCalled())
    expect(expandWindow).toHaveBeenCalledTimes(1)
    await settleScroll(120)
    expect(expandWindow).toHaveBeenCalledTimes(1)
    expect(viewportEl(container).scrollTop).toBe(0)
    act(() => {
      beforePrepend?.()
      finish(true)
    })
    // RPC completion can precede the runtime's batched publication.
    await settleScroll(20)
    expect(expandWindow).toHaveBeenCalledTimes(1)
    act(() => {
      scrollHeightValue = 12000
      rerender(<ScrollHarness messages={sessionMessages('async', 3)} sessionKey="async" window={window} />)
      finish(true)
    })
    await settleScroll(20)
    expect(viewportEl(container).scrollTop).toBe(12000 - CLIENT_H - 9000)
    expect(expandWindow).toHaveBeenCalledTimes(1)
  })

  it('spends pages to regrow toward a saved offset the mounted window cannot cover', async () => {
    // Heavy turns so the transcript is windowed by the render budget; a saved
    // offset far below the mounted window must auto-spend pages (the same
    // Show-earlier path) instead of stranding at the clamped top.
    const heavy = 'x'.repeat(5000)

    const messages = Array.from({ length: 60 }, (_, i) => [
      {
        id: `u-${i}`,
        role: 'user',
        content: [{ type: 'text', text: heavy }],
        attachments: [],
        createdAt,
        metadata: { custom: {} }
      } as ThreadMessage,
      {
        id: `a-${i}`,
        role: 'assistant',
        content: [{ type: 'text', text: heavy }],
        status: { type: 'complete', reason: 'stop' },
        createdAt,
        metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
      } as ThreadMessage
    ]).flat()

    // Control: no saved offset — the default window stays capped.
    const ctl = render(<ScrollHarness messages={messages} sessionKey="ctl" />)

    const stableGroups = async (container: HTMLElement) => {
      let count = container.querySelectorAll('[data-slot="aui_message-group"]').length

      for (let round = 0; round < 25; round += 1) {
        await settleScroll(10)
        const next = container.querySelectorAll('[data-slot="aui_message-group"]').length

        if (next === count) {
          return count
        }

        count = next
      }

      return count
    }

    const ctlGroups = await stableGroups(ctl.container)
    ctl.unmount()

    // Deep saved offset — the regrow effect spends pages toward it.
    saveThreadScrollPosition('regrow', { fromBottom: 999999, kind: 'offset' })
    const deep = render(<ScrollHarness messages={messages} sessionKey="regrow" />)
    const deepGroups = await stableGroups(deep.container)

    expect(ctlGroups).toBeGreaterThan(0)
    expect(deepGroups).toBeGreaterThan(ctlGroups)
  })

  describe('jump to latest animation', () => {
    it('smooth-scrolls an armed restore to the newest message and lands in under a second', async () => {
      saveThreadScrollPosition('smooth-armed', { fromBottom: 900, kind: 'offset' })
      const { container } = render(
        <ScrollHarness messages={sessionMessages('smooth-armed')} sessionKey="smooth-armed" />
      )
      await settleScroll(10)

      const vp = viewportEl(container)
      const readingTop = SCROLL_H - CLIENT_H - 900
      expect(vp.scrollTop).toBe(readingTop)
      scrollToBottomCalls.length = 0

      const clock = installAnimationClock()

      try {
        act(() => requestScrollToBottom())

        expect(requestedAnimation(scrollToBottomCalls.at(-1))).toBe(THREAD_JUMP_SMOOTH_SCROLL)
        // The armed path must not pre-write the target into scrollTop.
        expect(vp.scrollTop).toBe(readingTop)

        // 60 frames at 60fps = one second.
        await clock.step(60)

        expect(vp.scrollTop).toBeGreaterThanOrEqual(SCROLL_H - CLIENT_H - 2)
      } finally {
        clock.restore()
      }
    })

    it('smooth-scrolls the plain click path with the same spring', async () => {
      saveThreadScrollPosition('smooth-plain', { fromBottom: 900, kind: 'offset' })
      const messages = sessionMessages('smooth-plain')
      const pane = (visible: boolean) => (
        <PaneVisibleContext.Provider value={visible}>
          <PaneLifecycleContext.Provider value={visible ? 'visible' : 'hot-hidden'}>
            <ScrollHarness messages={messages} sessionKey="smooth-plain" />
          </PaneLifecycleContext.Provider>
        </PaneVisibleContext.Provider>
      )

      const { container, rerender } = render(pane(true))
      await settleScroll(10)

      const vp = viewportEl(container)

      // Re-run the restore effect with no pending restore so the click falls
      // through to the plain path instead of the armed jump.
      rerender(pane(false))
      await settleScroll(3)

      const readingTop = vp.scrollTop
      scrollToBottomCalls.length = 0

      const clock = installAnimationClock()

      try {
        act(() => requestScrollToBottom())

        expect(requestedAnimation(scrollToBottomCalls.at(-1))).toBe(THREAD_JUMP_SMOOTH_SCROLL)
        expect(vp.scrollTop).toBe(readingTop)

        await clock.step(60)

        expect(vp.scrollTop).toBeGreaterThanOrEqual(SCROLL_H - CLIENT_H - 2)
      } finally {
        clock.restore()
      }
    })

    it('keeps the instant jump while renderer animations are paused', async () => {
      saveThreadScrollPosition('paused-jump', { fromBottom: 900, kind: 'offset' })
      const { container } = render(<ScrollHarness messages={sessionMessages('paused-jump')} sessionKey="paused-jump" />)
      await settleScroll(10)

      const vp = viewportEl(container)
      window.document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
      scrollToBottomCalls.length = 0

      try {
        act(() => requestScrollToBottom())

        expect(requestedAnimation(scrollToBottomCalls.at(-1))).toBe('instant')
        expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H)
      } finally {
        window.document.documentElement.removeAttribute('data-renderer-animations-paused')
      }
    })

    it('does not start a jump while transcript text is selected', async () => {
      saveThreadScrollPosition('selected-jump', { fromBottom: 900, kind: 'offset' })
      const { container } = render(
        <ScrollHarness messages={sessionMessages('selected-jump')} sessionKey="selected-jump" />
      )
      await settleScroll(10)

      const vp = viewportEl(container)
      const selection = window.getSelection()!
      const range = window.document.createRange()
      range.selectNodeContents(vp)
      selection.removeAllRanges()
      selection.addRange(range)

      const readingTop = vp.scrollTop
      scrollToBottomCalls.length = 0

      try {
        act(() => requestScrollToBottom())

        expect(scrollToBottomCalls).toHaveLength(0)
        expect(vp.scrollTop).toBe(readingTop)
      } finally {
        selection.removeAllRanges()
      }
    })

    it('keeps initial-load, session-switch, and foreground-wake snaps instant', async () => {
      const { container, rerender } = render(<ScrollHarness messages={sessionMessages('auto-a')} sessionKey="auto-a" />)
      const vp = viewportEl(container)

      // Initial load pins in the commit, not through an animation.
      expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H)
      await settleScroll(10)
      expect(scrollToBottomCalls.length).toBeGreaterThan(0)
      expect(scrollToBottomCalls.map(requestedAnimation)).toEqual(scrollToBottomCalls.map(() => 'instant'))

      scrollToBottomCalls.length = 0
      rerender(<ScrollHarness messages={sessionMessages('auto-b')} sessionKey="auto-b" />)
      expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H)
      await settleScroll(10)
      expect(scrollToBottomCalls.map(requestedAnimation)).toEqual(scrollToBottomCalls.map(() => 'instant'))

      // Foreground wake after content grew while hidden: one frame, no spring.
      scrollToBottomCalls.length = 0
      scrollHeightValue += 300
      void act(() => window.dispatchEvent(new Event('focus')))
      await settleScroll(3)

      expect(requestedAnimation(scrollToBottomCalls.at(-1))).toBe('instant')
      expect(vp.scrollTop).toBe(SCROLL_H + 300 - CLIENT_H)
    })

    it('keeps the run-start snap instant when already near the bottom', async () => {
      const messages = sessionMessages('run-start')
      const pane = (isRunning: boolean) => (
        <ScrollHarness isRunning={isRunning} messages={messages} sessionKey="run-start" />
      )

      const { container, rerender } = render(pane(false))
      const vp = viewportEl(container)
      await settleScroll(10)
      expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H)

      scrollToBottomCalls.length = 0
      rerender(pane(true))
      await settleScroll(3)

      expect(requestedAnimation(scrollToBottomCalls.at(-1))).toBe('instant')
    })

    it('does not snap when a resize observer reports growth during a smooth jump', async () => {
      const resize = installRecordingResizeObserver()

      try {
        saveThreadScrollPosition('resize-during-jump', { fromBottom: 900, kind: 'offset' })
        const { container } = render(
          <ScrollHarness messages={sessionMessages('resize-during-jump')} sessionKey="resize-during-jump" />
        )
        await settleScroll(10)
        const vp = viewportEl(container)
        const readingTop = vp.scrollTop

        scrollToBottomCalls.length = 0
        act(() => requestScrollToBottom())
        // Real-time frames keep the spring in flight for this assertion.
        await settleScroll(6)

        const midJump = vp.scrollTop
        expect(midJump).toBeGreaterThan(readingTop)
        expect(midJump).toBeLessThan(SCROLL_H - CLIENT_H - 100)

        scrollHeightValue += 1000
        act(() => resize.deliverContentResize())

        // The restore observer must not pin past the spring.
        expect(vp.scrollTop).toBe(midJump)
      } finally {
        resize.restore()
      }
    })

    it('defers a historical jump until the live tail has committed', async () => {
      const onReturnToLatest = vi.fn()
      const clock = installAnimationClock()

      try {
        const { container } = render(<HistoricalJumpHarness onReturnToLatest={onReturnToLatest} />)
        await settleScroll(10)
        const vp = viewportEl(container)

        act(() => {
          vp.scrollTop = SCROLL_H - CLIENT_H - 1200
          vp.dispatchEvent(new Event('scroll'))
        })
        const readingTop = vp.scrollTop
        scrollToBottomCalls.length = 0

        act(() => requestScrollToBottom())

        expect(onReturnToLatest).toHaveBeenCalledTimes(1)
        // The history page is still mounted in this tick; starting the spring
        // here would measure scrollTop itself and abort as an instant jump.
        expect(scrollToBottomCalls).toHaveLength(0)
        expect(vp.scrollTop).toBe(readingTop)

        act(() => {
          container.querySelector<HTMLButtonElement>('[data-testid="history-live"]')?.click()
        })
        await settleScroll(3)

        expect(requestedAnimation(scrollToBottomCalls.at(-1))).toBe(THREAD_JUMP_SMOOTH_SCROLL)

        await clock.step(60)
        expect(vp.scrollTop).toBeGreaterThanOrEqual(SCROLL_H - CLIENT_H - 2)
      } finally {
        clock.restore()
      }
    })

    it('does not cancel restore on the spring’s own scroll frames', async () => {
      const resize = installRecordingResizeObserver()

      try {
        saveThreadScrollPosition('scroll-frames', { fromBottom: 900, kind: 'offset' })
        const { container } = render(
          <ScrollHarness messages={sessionMessages('scroll-frames')} sessionKey="scroll-frames" />
        )
        await settleScroll(10)
        const vp = viewportEl(container)
        const readingTop = vp.scrollTop

        scrollToBottomCalls.length = 0
        act(() => requestScrollToBottom())

        // The jump itself disconnects and re-observes once; further disconnects
        // during the spring would mean a frame was mistaken for user input.
        const baselineDisconnects = resize.disconnects()

        for (let frame = 0; frame < 8; frame += 1) {
          await settleScroll(2)
          await act(async () => {
            vp.dispatchEvent(new Event('scroll'))
          })
        }

        expect(vp.scrollTop).toBeGreaterThan(readingTop)
        expect(resize.disconnects()).toBe(baselineDisconnects)
      } finally {
        resize.restore()
      }
    })

    it.each([
      { dispatch: (vp: HTMLElement) => vp.dispatchEvent(new Event('pointerdown')), name: 'pointerdown' },
      { dispatch: (vp: HTMLElement) => dispatchTouchStart(vp), name: 'touchstart' },
      {
        dispatch: (vp: HTMLElement) =>
          vp.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'ArrowUp' })),
        name: 'ArrowUp'
      }
    ])('stops an active smooth jump on $name', async ({ dispatch, name }) => {
      const sessionKey = `takeover-${name}`
      saveThreadScrollPosition(sessionKey, { fromBottom: 900, kind: 'offset' })

      const { container } = render(<ScrollHarness messages={sessionMessages(sessionKey)} sessionKey={sessionKey} />)
      await settleScroll(10)
      const vp = viewportEl(container)
      const readingTop = vp.scrollTop

      scrollToBottomCalls.length = 0
      act(() => requestScrollToBottom())
      await settleScroll(6)

      const midJump = vp.scrollTop
      expect(midJump).toBeGreaterThan(readingTop)

      act(() => dispatch(vp))
      await settleScroll(10)

      expect(vp.scrollTop).toBe(midJump)
    })

    it('keeps sticky follow when the same inputs land with no jump running', async () => {
      const resize = installRecordingResizeObserver()

      try {
        const { container } = render(
          <ScrollHarness messages={sessionMessages('parked-follow')} sessionKey="parked-follow" />
        )
        const vp = viewportEl(container)
        await settleScroll(10)
        expect(vp.scrollTop).toBeGreaterThanOrEqual(SCROLL_H - CLIENT_H - 1)

        act(() => {
          vp.dispatchEvent(new Event('pointerdown'))
          dispatchTouchStart(vp)
          vp.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'ArrowUp' }))
        })

        scrollHeightValue += 1000
        act(() => resize.deliverContentResize())
        await settleScroll(6)

        expect(vp.scrollTop).toBeGreaterThanOrEqual(SCROLL_H + 1000 - CLIENT_H - 1)
      } finally {
        resize.restore()
      }
    })

    it('smoothly animates a historical EOF jump instead of instantly following the live tail', async () => {
      const resize = installRecordingResizeObserver()

      try {
        const { container } = render(<HistoricalJumpHarness onReturnToLatest={vi.fn()} />)
        await settleScroll(10)
        const vp = viewportEl(container)
        // Downward-scrolled historical page: the library still considers itself
        // bottom-locked until the jump clears that lock.
        expect(vp.scrollTop).toBeGreaterThanOrEqual(SCROLL_H - CLIENT_H - 1)

        scrollToBottomCalls.length = 0
        act(() => requestScrollToBottom())
        expect(scrollToBottomCalls).toHaveLength(0)

        scrollHeightValue += 1000
        act(() => {
          container.querySelector<HTMLButtonElement>('[data-testid="history-live"]')?.click()
        })

        // The live tail's ResizeObserver fires in the commit window.
        act(() => resize.deliverContentResize())
        await settleScroll(3)

        expect(requestedAnimation(scrollToBottomCalls.at(-1))).toBe(THREAD_JUMP_SMOOTH_SCROLL)
        // An instant resize follow would already be pinned at the new bottom.
        expect(vp.scrollTop).toBeLessThan(SCROLL_H + 1000 - CLIENT_H - 100)
      } finally {
        resize.restore()
      }
    })

    it('does not start a second spring when a mid-jump commit changes the transcript', async () => {
      const sessionKey = 'duplicate-spring'
      saveThreadScrollPosition(sessionKey, { fromBottom: 900, kind: 'offset' })
      const { container, rerender } = render(
        <ScrollHarness messages={sessionMessages(sessionKey)} sessionKey={sessionKey} />
      )
      await settleScroll(10)
      const vp = viewportEl(container)

      scrollToBottomCalls.length = 0
      act(() => requestScrollToBottom())
      await settleScroll(6)

      expect(vp.scrollTop).toBeGreaterThan(SCROLL_H - CLIENT_H - 900)
      expect(vp.scrollTop).toBeLessThan(SCROLL_H - CLIENT_H - 100)
      expect(scrollToBottomCalls).toHaveLength(1)
      expect(requestedAnimation(scrollToBottomCalls[0])).toBe(THREAD_JUMP_SMOOTH_SCROLL)

      // Growing the transcript changes structuralSignature/renderBudget while
      // the first spring is still in flight; the commit must not spawn another.
      rerender(<ScrollHarness messages={sessionMessages(sessionKey, 2)} sessionKey={sessionKey} />)
      await settleScroll(3)

      expect(scrollToBottomCalls).toHaveLength(1)
    })

    it('does not read viewport geometry after holding data-session-switching or getSelection after releasing it', async () => {
      let maskHeldInCommit = false
      let selectionReadAfterRelease = false
      let sawRelease = false
      function Surface({ sessionKey }: { sessionKey: string }) {
        useLayoutEffect(() => {
          maskHeldInCommit = false
        }, [sessionKey])
        return (
          <div data-chat-surface="">
            <ScrollHarness messages={sessionMessages(sessionKey, 3)} sessionKey={sessionKey} />
          </div>
        )
      }
      const surface = (key: string) => <Surface sessionKey={key} />

      const { container, rerender } = render(surface('geom-a'))
      const root = container.querySelector<HTMLElement>('[data-chat-surface]')!
      const vp = viewportEl(container)

      await settleScroll(10)
      expect(root.getAttribute(SESSION_SWITCHING_ATTRIBUTE)).toBeNull()

      const readsAfterMask: string[] = []
      const origSetAttr = root.setAttribute.bind(root)
      const origRemoveAttr = root.removeAttribute.bind(root)
      const setAttrSpy = vi.spyOn(root, 'setAttribute').mockImplementation((name, value) => {
        origSetAttr(name, value)
        if (name === SESSION_SWITCHING_ATTRIBUTE) {
          maskHeldInCommit = true
        }
      })
      const removeAttrSpy = vi.spyOn(root, 'removeAttribute').mockImplementation(name => {
        origRemoveAttr(name)
        if (name === SESSION_SWITCHING_ATTRIBUTE) {
          sawRelease = true
        }
      })
      const origSel = window.getSelection.bind(window)
      const selSpy = vi.spyOn(window, 'getSelection').mockImplementation(() => {
        if (sawRelease) {
          selectionReadAfterRelease = true
        }
        return origSel()
      })

      const wrapGetter = (prop: 'clientHeight' | 'scrollHeight' | 'scrollTop') => {
        const desc =
          Object.getOwnPropertyDescriptor(vp, prop) ??
          Object.getOwnPropertyDescriptor(HTMLElement.prototype, prop) ??
          Object.getOwnPropertyDescriptor(Element.prototype, prop)!
        Object.defineProperty(vp, prop, {
          configurable: true,
          get() {
            if (maskHeldInCommit) {
              readsAfterMask.push(prop)
            }
            return desc.get?.call(this)
          },
          set: desc.set
        })
      }
      wrapGetter('clientHeight')
      wrapGetter('scrollHeight')
      wrapGetter('scrollTop')

      rerender(surface('geom-b'))
      maskHeldInCommit = false

      expect(readsAfterMask).toEqual([])

      await settleScroll(10)
      expect(sawRelease).toBe(true)
      expect(selectionReadAfterRelease).toBe(false)

      setAttrSpy.mockRestore()
      removeAttrSpy.mockRestore()
      selSpy.mockRestore()
    })
  })
})
