import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, fireEvent, render, screen } from '@testing-library/react'
import { StrictMode } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { rescopeConnectionScopedStores } from '@/lib/connection-scoped'
import { setActiveProfile } from '@/store/profile'
import { notifyThreadEditOpen, saveThreadScrollPosition, threadScrollTargetTop } from '@/store/thread-scroll'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { Thread } from '.'

const observers = new Set<TestResizeObserver>()

class TestResizeObserver {
  private readonly callback: ResizeObserverCallback
  readonly targets = new Set<Element>()

  constructor(callback: ResizeObserverCallback) {
    this.callback = callback
    observers.add(this)
  }

  disconnect() {
    observers.delete(this)
  }

  fire(target = [...this.targets][0], height = 1) {
    this.callback(
      [
        {
          borderBoxSize: [],
          contentBoxSize: [],
          contentRect: {
            bottom: height,
            height,
            left: 0,
            right: 1,
            toJSON: () => ({}),
            top: 0,
            width: 1,
            x: 0,
            y: 0
          } as DOMRect,
          devicePixelContentBoxSize: [],
          target
        } as ResizeObserverEntry
      ],
      this as unknown as ResizeObserver
    )
  }

  observe(target: Element) {
    this.targets.add(target)
  }

  unobserve(target: Element) {
    this.targets.delete(target)
  }
}

stubThreadEnvironment()
vi.stubGlobal('ResizeObserver', TestResizeObserver)
stubThreadViewportSize()

const SCROLL_H = 5000
const CLIENT_H = 600
const FROM_BOTTOM = 800
const VIEWPORT_SLOT = 'aui_thread-viewport'
const CLEARANCE_SLOT = 'aui_composer-clearance'

let viewportScrollHeight = SCROLL_H
let viewportClientHeight = CLIENT_H
let clearanceHeight = 120

Object.defineProperty(HTMLElement.prototype, 'scrollHeight', {
  configurable: true,
  get() {
    return viewportScrollHeight
  }
})
Object.defineProperty(HTMLElement.prototype, 'clientHeight', {
  configurable: true,
  get() {
    if (this.getAttribute?.('data-slot') === CLEARANCE_SLOT) {
      return clearanceHeight
    }

    return viewportClientHeight
  }
})

beforeEach(() => {
  viewportScrollHeight = SCROLL_H
  viewportClientHeight = CLIENT_H
  clearanceHeight = 120
  observers.clear()
  window.localStorage.clear()
  setActiveProfile('default')
  rescopeConnectionScopedStores(null)
})

function viewportEl(container: HTMLElement): HTMLElement {
  const el = container.querySelector(`[data-slot="${VIEWPORT_SLOT}"]`) as HTMLElement | null
  expect(el).toBeTruthy()

  return el!
}

function contentEl(container: HTMLElement): HTMLElement {
  const el = container.querySelector('[data-slot="aui_thread-content"]') as HTMLElement | null
  expect(el).toBeTruthy()

  return el!
}

function fireContentResizes() {
  act(() => {
    for (const observer of [...observers]) {
      observer.fire()
    }
  })
}

/** Deliver a resize of `target` only to observers that actually observe it. */
function fireResizeOf(target: Element, height = 1) {
  act(() => {
    for (const observer of [...observers]) {
      if (observer.targets.has(target)) {
        observer.fire(target, height)
      }
    }
  })
}

async function settleScroll(ticks = 3, delayMs = 0) {
  await act(async () => {
    for (let tick = 0; tick < ticks; tick += 1) {
      await new Promise<void>(resolve => window.setTimeout(resolve, delayMs))
    }
  })
}

const createdAt = new Date('2026-08-01T00:00:00.000Z')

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

function ScrollHarness({
  isRunning = false,
  messages,
  sessionKey
}: {
  isRunning?: boolean
  messages: ThreadMessage[]
  sessionKey: string | null
}) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    isRunning,
    messages,
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread clampToComposer sessionKey={sessionKey} />
    </AssistantRuntimeProvider>
  )
}

describe('list post-settle restore vs composer-only resize', () => {
  it('follows pre-settle async layout before the next animation frame can paint', () => {
    const raf = vi.spyOn(globalThis, 'requestAnimationFrame').mockImplementation(() => 0)

    try {
      const { container, unmount } = render(<ScrollHarness messages={sessionMessages('cold')} sessionKey="cold" />)
      const vp = viewportEl(container)
      viewportScrollHeight += 146
      fireContentResizes()
      expect(vp.scrollTop).toBe(viewportScrollHeight - CLIENT_H)
      unmount()
    } finally {
      raf.mockRestore()
    }
  })

  it('does not rewrite scrollTop when only composer clearance grows; content growth still restores', async () => {
    saveThreadScrollPosition('a', { fromBottom: FROM_BOTTOM, kind: 'offset' })

    const { container } = render(<ScrollHarness messages={sessionMessages('a')} sessionKey="a" />)
    const vp = viewportEl(container)

    await settleScroll()

    const restoredTop = SCROLL_H - CLIENT_H - FROM_BOTTOM
    expect(vp.scrollTop).toBe(restoredTop)

    const userRoot = container.querySelector('[data-slot="aui_user-message-root"]')
    expect(userRoot).toBeTruthy()
    expect(container.querySelector(`[data-slot="${CLEARANCE_SLOT}"]`)).toBeTruthy()

    // Composer-only: clearance + viewport box move together; transcript rows do not.
    viewportScrollHeight = SCROLL_H + 80
    viewportClientHeight = CLIENT_H - 80
    clearanceHeight = 200
    fireContentResizes()

    expect(vp.scrollTop).toBe(restoredTop)
    expect(container.querySelector('[data-slot="aui_user-message-root"]')).toBe(userRoot)

    // CONTROL: real transcript growth must still re-pin the frozen fromBottom.
    viewportScrollHeight = SCROLL_H + 80 + 600
    fireContentResizes()

    expect(vp.scrollTop).toBe(
      threadScrollTargetTop(
        { fromBottom: FROM_BOTTOM, kind: 'offset' },
        { clientHeight: viewportClientHeight, scrollHeight: viewportScrollHeight }
      )
    )
  })

  it('a genuine scroll cancels a settled bottom restore, so a later resize tick cannot yank the view back', async () => {
    const { container } = render(<ScrollHarness messages={sessionMessages('b')} sessionKey="b" />)
    const vp = viewportEl(container)

    await settleScroll()
    expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H)

    // Not a wheel/pointer/key gesture: a rail jump or find-in-page reveal only fires `scroll`.
    act(() => {
      vp.scrollTop = 1000
      vp.dispatchEvent(new Event('scroll'))
    })

    viewportScrollHeight = SCROLL_H + 600
    fireContentResizes()

    expect(vp.scrollTop).toBe(1000)
  })

  it('a settled bottom target ignores a composer-only resize but still follows transcript growth', async () => {
    const { container } = render(<ScrollHarness messages={sessionMessages('c')} sessionKey="c" />)
    const vp = viewportEl(container)

    await settleScroll()
    expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H)

    // The reader scrolled off the bottom (#171390: only reader input holds the view).
    act(() => {
      vp.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: -40 })) // the reader's own scroll (#171390)
      vp.scrollTop = 1000
      vp.dispatchEvent(new Event('scroll'))
    })

    viewportScrollHeight = SCROLL_H + 80
    viewportClientHeight = CLIENT_H - 80
    clearanceHeight = 200
    fireContentResizes()

    expect(vp.scrollTop).toBe(1000)

    // A reply arriving during the draft must not undo the hold.
    viewportScrollHeight += 100
    fireContentResizes()
    expect(vp.scrollTop).toBe(1000)

    // CONTROL: real transcript growth follows again after catching up.
    act(() => {
      vp.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: 40 })) // the reader's own scroll (#171390)
      vp.scrollTop = viewportScrollHeight - viewportClientHeight
      vp.dispatchEvent(new Event('scroll'))
    })
    viewportScrollHeight = SCROLL_H + 80 + 600
    fireContentResizes()
    await settleScroll(3, 20) // a following view re-pins on the next frame (#171390)

    expect(vp.scrollTop).toBe(viewportScrollHeight - viewportClientHeight)
  })

  it('follows the bottom when the viewport box shrinks under a still transcript, never yanking a reader', async () => {
    const { container } = render(<ScrollHarness messages={sessionMessages('d')} sessionKey="d" />)
    const vp = viewportEl(container)

    await settleScroll()
    expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H)

    // Portal status rows appear above the card: the viewport loses 84px, the
    // transcript (scrollHeight) is untouched, and only the viewport resizes.
    expect([...observers].some(observer => observer.targets.has(vp))).toBe(true)
    viewportClientHeight = CLIENT_H - 84
    fireResizeOf(vp)

    expect(vp.scrollTop).toBe(SCROLL_H - viewportClientHeight)

    // CONTROL: a reader who scrolled up keeps their place when the rows expand.
    act(() => {
      vp.scrollTop = 1000
      vp.dispatchEvent(new Event('scroll'))
    })

    viewportClientHeight = CLIENT_H - 240
    fireResizeOf(vp)

    expect(vp.scrollTop).toBe(1000)
  })

  it('stays locked to bottom when a Portal status row disappears and grows the viewport back (RO before scroll)', async () => {
    const { container } = render(
      <ScrollHarness messages={sessionMessages('grow-ro-first')} sessionKey="grow-ro-first" />
    )
    const vp = viewportEl(container)
    const content = contentEl(container)

    await settleScroll(3, 5)
    fireResizeOf(content, viewportScrollHeight)
    expect(SCROLL_H - CLIENT_H - vp.scrollTop).toBeLessThanOrEqual(1)

    // Status row appears (e.g. "1 Queued" or Subagents): viewport shrinks 32px
    // and list.tsx re-pins scrollTop upward; the browser fires scroll at the new bottom.
    viewportClientHeight = CLIENT_H - 32
    fireResizeOf(vp, viewportClientHeight)
    act(() => {
      vp.dispatchEvent(new Event('scroll'))
    })
    await settleScroll(3, 5)
    expect(vp.scrollTop).toBe(SCROLL_H - viewportClientHeight)

    // Status row disappears: viewport grows back 32px, so the browser clamps
    // scrollTop downward to the new bottom without resizing content.
    // Order A: ResizeObserver fires before the browser's clamped scroll event.
    viewportClientHeight = CLIENT_H
    vp.scrollTop = SCROLL_H - CLIENT_H
    fireResizeOf(vp, viewportClientHeight)
    act(() => {
      vp.dispatchEvent(new Event('scroll'))
    })
    await settleScroll(3, 5)

    // Subsequent transcript growth past STICK_TO_BOTTOM_OFFSET_PX (70px) must
    // still be followed by use-stick-to-bottom (lock was NOT broken by the clamp).
    viewportScrollHeight = SCROLL_H + 200
    fireResizeOf(content, viewportScrollHeight)
    await settleScroll(4, 10)

    expect(vp.getAttribute('data-following')).toBe('true')
    expect(viewportScrollHeight - CLIENT_H - vp.scrollTop).toBeLessThanOrEqual(1)

    // CONTROL: a genuine manual scroll-up still escapes the lock.
    act(() => {
      vp.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: -40 })) // the reader's own scroll (#171390)
      vp.scrollTop = 1000
      vp.dispatchEvent(new Event('scroll'))
    })
    await settleScroll(3, 5)

    viewportScrollHeight += 200
    fireResizeOf(content, viewportScrollHeight)
    await settleScroll(4, 10)

    expect(vp.scrollTop).toBe(1000)
    expect(vp.getAttribute('data-following')).toBe('false')
  })

  it('stays locked when viewport grows back with scroll firing before ResizeObserver, and never re-locks a scrolled-up reader', async () => {
    const { container } = render(
      <ScrollHarness messages={sessionMessages('grow-scroll-first')} sessionKey="grow-scroll-first" />
    )
    const vp = viewportEl(container)
    const content = contentEl(container)

    await settleScroll(3, 5)
    fireResizeOf(content, viewportScrollHeight)

    // Shrink by 32px, re-pin, settle.
    viewportClientHeight = CLIENT_H - 32
    fireResizeOf(vp, viewportClientHeight)
    act(() => {
      vp.dispatchEvent(new Event('scroll'))
    })
    await settleScroll(3, 5)

    // Order B: browser dispatches the clamped scroll event BEFORE ResizeObserver.
    viewportClientHeight = CLIENT_H
    vp.scrollTop = SCROLL_H - CLIENT_H
    act(() => {
      vp.dispatchEvent(new Event('scroll'))
    })
    await settleScroll(3, 5)
    fireResizeOf(vp, viewportClientHeight)

    viewportScrollHeight = SCROLL_H + 200
    fireResizeOf(content, viewportScrollHeight)
    await settleScroll(4, 10)

    expect(vp.getAttribute('data-following')).toBe('true')
    expect(viewportScrollHeight - CLIENT_H - vp.scrollTop).toBeLessThanOrEqual(1)

    // CONTROL: a reader who already scrolled up by 16px before the viewport grows
    // (so the browser clamps their offset down to the new bottom) must NOT be re-locked.
    viewportClientHeight = CLIENT_H - 32
    fireResizeOf(vp, viewportClientHeight)
    act(() => {
      vp.dispatchEvent(new Event('scroll'))
    })
    await settleScroll(3, 5)

    const scrolledUpTop = viewportScrollHeight - viewportClientHeight - 16
    act(() => {
      vp.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: -40 })) // the reader's own scroll (#171390)
      vp.scrollTop = scrolledUpTop
      vp.dispatchEvent(new Event('scroll'))
    })
    await settleScroll(3, 5)

    viewportClientHeight = CLIENT_H
    vp.scrollTop = viewportScrollHeight - viewportClientHeight
    act(() => {
      vp.dispatchEvent(new Event('scroll'))
    })
    await settleScroll(3, 5)
    fireResizeOf(vp, viewportClientHeight)

    const clampedTop = vp.scrollTop
    viewportScrollHeight += 200
    fireResizeOf(content, viewportScrollHeight)
    await settleScroll(4, 10)

    expect(vp.scrollTop).toBe(clampedTop)
    expect(vp.getAttribute('data-following')).toBe('false')
  })

  it('keeps pinning synchronously when a queued pin scroll event fires after content grew before ResizeObserver', async () => {
    const { container } = render(
      <ScrollHarness isRunning messages={sessionMessages('stream-scroll-race')} sessionKey="stream-scroll-race" />
    )
    const vp = viewportEl(container)
    const content = contentEl(container)

    await settleScroll(3, 5)
    expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H)

    // Frame 1: streaming grows content +20px; onResize pins scrollTop synchronously,
    // which queues an async browser scroll event at the written scrollTop.
    viewportScrollHeight = SCROLL_H + 20
    fireResizeOf(content, viewportScrollHeight)
    const pinnedTop = viewportScrollHeight - CLIENT_H
    expect(vp.scrollTop).toBe(pinnedTop)

    // Before that queued scroll event fires, a tool card mounts (+42px).
    // Browser runs scroll events before ResizeObserver in the frame.
    viewportScrollHeight += 42
    act(() => {
      vp.dispatchEvent(new Event('scroll'))
    })

    // Next in the same frame, ResizeObserver delivers the new content size (+48px total).
    // The stale queued scroll event at `pinnedTop` must NOT make onResize think the user
    // scrolled 42px off bottom.
    viewportScrollHeight += 6
    fireResizeOf(content, viewportScrollHeight)

    expect(vp.scrollTop).toBe(viewportScrollHeight - CLIENT_H)

    // CONTROL: a real user scroll to a different scrollTop still cancels synchronous pinning.
    act(() => {
      // A real scroll arrives with its gesture (#171390: a bare drop mid-run is layout).
      vp.dispatchEvent(new Event('pointerdown'))
      vp.scrollTop = 1000
      vp.dispatchEvent(new Event('scroll'))
    })
    viewportScrollHeight += 100
    fireResizeOf(content, viewportScrollHeight)

    expect(vp.scrollTop).toBe(1000)
  })

  it('reads the viewport box once per post-settle restore resize, even when it re-pins', async () => {
    const { container } = render(
      <ScrollHarness messages={sessionMessages('restore-read-count')} sessionKey="restore-read-count" />
    )
    const vp = viewportEl(container)
    const content = contentEl(container)

    await settleScroll(3, 5)

    // The restore observer is the last one created for the transcript alone; the stick library
    // registers its own content observer before this component's layout effect runs.
    const restoreObserver = [...observers]
      .filter(observer => observer.targets.has(content) && !observer.targets.has(vp))
      .at(-1)
    expect(restoreObserver).toBeTruthy()

    // As in Electron's Chromium, where the sticky-prompt clip reads its UI scale without a box.
    Object.defineProperty(vp, 'currentCSSZoom', { configurable: true, value: 1 })
    let clientHeightReads = 0
    let scrollHeightReads = 0

    Object.defineProperty(vp, 'clientHeight', {
      configurable: true,
      get: () => {
        clientHeightReads += 1

        return viewportClientHeight
      }
    })
    Object.defineProperty(vp, 'scrollHeight', {
      configurable: true,
      get: () => {
        scrollHeightReads += 1

        return viewportScrollHeight
      }
    })

    viewportScrollHeight = SCROLL_H + 600

    act(() => restoreObserver!.fire(content, viewportScrollHeight))

    expect(vp.scrollTop).toBe(SCROLL_H + 600 - viewportClientHeight)
    // One read for the new metrics; applyTarget takes them instead of re-reading, and the live
    // state is classified from the same numbers rather than a third layout.
    expect(clientHeightReads).toBe(1)
    expect(scrollHeightReads).toBe(1)
  })

  it.each([
    { writer: 'the bottom-follow of a running turn', isRunning: true, switchTo: null },
    // A switch re-creates the restore observer after the clip's, so the
    // restore moves scrollTop after the clip has measured.
    { writer: 'the load restore after a session switch', isRunning: false, switchTo: 'next' }
  ])('moves the sticky-prompt clip with $writer in the same resize delivery', async ({ isRunning, switchTo }) => {
    // jsdom has no layout: mirror Tailwind's `sticky` and the styles.css prompt inset.
    const css = window.document.createElement('style')
    css.textContent = '.sticky { position: sticky } [data-slot="aui_user-message-root"] { top: 5px }'
    window.document.head.append(css)
    const box = (top: number, height: number) => ({ top, bottom: top + height, height }) as DOMRect

    const boxes: Record<string, (scrollTop: number) => DOMRect> = {
      [VIEWPORT_SLOT]: () => box(0, CLIENT_H),
      'aui_message-group': scrollTop => box(-scrollTop, viewportScrollHeight),
      'aui_user-message-root': () => box(5, 60),
      'aui_response-group': scrollTop => box(100 - scrollTop, viewportScrollHeight - 100)
    }

    const geometry = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (
      this: HTMLElement
    ) {
      const scrollTop = this.closest<HTMLElement>(`[data-slot="${VIEWPORT_SLOT}"]`)?.scrollTop ?? 0

      return boxes[this.dataset.slot ?? '']?.(scrollTop) ?? box(0, 0)
    })

    const { container, rerender, unmount } = render(
      <ScrollHarness isRunning={isRunning} messages={sessionMessages('clip')} sessionKey="clip" />
    )

    try {
      await settleScroll(10)

      if (switchTo) {
        rerender(<ScrollHarness isRunning={isRunning} messages={sessionMessages(switchTo)} sessionKey={switchTo} />)
        await settleScroll(10)
      }

      const reply = container.querySelector<HTMLElement>('[data-slot="aui_response-group"]')!
      viewportScrollHeight += 240
      fireResizeOf(contentEl(container), viewportScrollHeight)

      expect(reply.style.getPropertyValue('--sticky-prompt-clip')).toBe('4605')
    } finally {
      unmount()
      geometry.mockRestore()
      css.remove()
    }
  })
})

describe('only reader input changes follow (#171390)', () => {
  // One property over generated interleavings instead of one case per shape: layout (composer
  // growth/shrink, new rows, viewport resizes, anchoring drift, a scroll event delivered after its
  // resize) and stray input (a click on text, Enter outside the timeline) never stop the follow;
  // only reader input that moved the view up does (a no-op wheel down or a stationary scrollbar
  // click then a clamp is not), and a scrollbar drag back to the end, however slow, follows again.
  type Op =
    | 'grow'
    | 'shrink'
    | 'row'
    | 'resize'
    | 'late-scroll'
    | 'drift'
    | 'stray'
    | 'wheel-down-clamp'
    | 'thumb-click-clamp'
    | 'slow-drag'
    | 'tick-jump'
    | 'reader'
  const OPS: Op[] = [
    'grow',
    'shrink',
    'row',
    'resize',
    'late-scroll',
    'drift',
    'stray',
    'wheel-down-clamp',
    'thumb-click-clamp',
    'slow-drag',
    'tick-jump',
    'reader'
  ]

  function rng(seed: number) {
    let state = seed >>> 0

    return () => {
      state = (state * 1664525 + 1013904223) >>> 0

      return state / 2 ** 32
    }
  }

  it('follow is lost iff a reader gesture moved the view up; otherwise the end stays in view', async () => {
    const failures: string[] = []
    // A paused drag outlives any intent window: advance the clock without waiting.
    let skew = 0
    const realNow = performance.now.bind(performance)
    const clock = vi.spyOn(performance, 'now').mockImplementation(() => realNow() + skew)

    for (let seed = 1; seed <= 24; seed += 1) {
      const next = rng(seed * 7919)
      next()
      next()
      const plan = Array.from({ length: 8 }, () => OPS[Math.floor(next() * (OPS.length - (seed % 3 ? 1 : 0)))])
      viewportScrollHeight = SCROLL_H
      viewportClientHeight = CLIENT_H
      clearanceHeight = 120
      const key = `prop-${seed}`
      const { container, unmount } = render(
        <ScrollHarness isRunning messages={sessionMessages(key)} sessionKey={key} />
      )
      const vp = viewportEl(container)
      const content = contentEl(container)
      await settleScroll(3, 5)
      let readerMoved = false
      const clamp = () => {
        vp.scrollTop = Math.min(vp.scrollTop, viewportScrollHeight - viewportClientHeight)
      }
      const scroll = () => act(() => void vp.dispatchEvent(new Event('scroll')))

      const step: Record<Op, () => Promise<void> | void> = {
        grow: () => {
          clearanceHeight += 24
          viewportScrollHeight += 24
          fireResizeOf(content, viewportScrollHeight)
        },
        shrink: () => {
          if (clearanceHeight <= 120) {
            return
          }

          clearanceHeight -= 24
          viewportScrollHeight -= 24
          clamp()
          fireResizeOf(content, viewportScrollHeight)
          scroll()
        },
        row: () => {
          viewportScrollHeight += 50
          fireResizeOf(content, viewportScrollHeight)
        },
        resize: () => {
          viewportClientHeight = viewportClientHeight === CLIENT_H ? CLIENT_H - 32 : CLIENT_H
          clamp()
          fireResizeOf(vp, viewportClientHeight)
        },
        'late-scroll': async () => {
          viewportScrollHeight += 50
          fireResizeOf(content, viewportScrollHeight)
          await settleScroll(1, 2)
          scroll()
        },
        drift: () => {
          act(() => {
            vp.scrollTop = Math.max(0, vp.scrollTop - 40)
            vp.dispatchEvent(new Event('scroll'))
          })
        },
        stray: () => {
          const button = vp.ownerDocument.createElement('button')
          container.appendChild(button)
          act(() => {
            content.dispatchEvent(new Event('pointerdown', { bubbles: true }))
            button.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Enter' }))
          })
          button.remove()
        },
        'wheel-down-clamp': () => {
          // clamp.py: a no-op wheel down at the end, then the viewport grows and shrinks back in one
          // frame and the browser clamps scrollTop up. A downward gesture never authorizes that.
          act(() => {
            vp.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: 120 }))
          })
          viewportClientHeight += 115
          clamp()
          fireResizeOf(vp, viewportClientHeight)
          viewportClientHeight -= 115
          fireResizeOf(vp, viewportClientHeight)
          scroll()
        },
        'thumb-click-clamp': () => {
          // thumb.py: a stationary press and release on the scrollbar at the end, then a same-frame
          // viewport grow/shrink clamp. The press ended without moving anything, so nothing stays armed.
          act(() => {
            vp.dispatchEvent(new Event('pointerdown', { bubbles: true }))
            vp.dispatchEvent(new Event('pointerup', { bubbles: true }))
          })
          viewportClientHeight += 115
          clamp()
          fireResizeOf(vp, viewportClientHeight)
          viewportClientHeight -= 115
          fireResizeOf(vp, viewportClientHeight)
          scroll()
        },
        'slow-drag': () => {
          // longdrag.py: drag the scrollbar up, pause longer than any intent window, drag back to the
          // exact end and release. The press is active throughout, and the release at the end follows.
          act(() => void vp.dispatchEvent(new Event('pointerdown', { bubbles: true })))
          act(() => {
            vp.scrollTop = Math.max(0, vp.scrollTop - 172)
            vp.dispatchEvent(new Event('scroll'))
          })
          skew += 1400
          act(() => {
            vp.scrollTop = viewportScrollHeight - viewportClientHeight
            vp.dispatchEvent(new Event('scroll'))
          })
          act(() => void vp.dispatchEvent(new Event('pointerup', { bubbles: true })))
          readerMoved = false
        },
        'tick-jump': async () => {
          // rail.py / rail2.py: click an earlier timeline tick. The press ends before the reveal
          // starts; the reveal then animates up over several frames (timeline.tsx marks the viewport
          // data-timeline-jumping through one frame after its last write) while the reply streams.
          const tick = vp.ownerDocument.createElement('div')
          tick.setAttribute('data-slot', 'thread-timeline-ticks')
          container.appendChild(tick)
          act(() => {
            tick.dispatchEvent(new Event('pointerdown', { bubbles: true }))
            tick.dispatchEvent(new Event('pointerup', { bubbles: true }))
          })
          tick.remove()
          vp.setAttribute('data-timeline-jumping', 'true')
          const start = vp.scrollTop

          for (const progress of [0.4, 0.8, 1]) {
            viewportScrollHeight += 25
            fireResizeOf(content, viewportScrollHeight)
            act(() => {
              vp.scrollTop = Math.round(start * (1 - progress))
              vp.dispatchEvent(new Event('scroll'))
            })
            await settleScroll(1, 2)
          }

          vp.removeAttribute('data-timeline-jumping')
          readerMoved = readerMoved || start > 1
        },
        reader: () => {
          act(() => {
            vp.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: -300 }))
            vp.scrollTop = Math.max(0, vp.scrollTop - 300)
            vp.dispatchEvent(new Event('scroll'))
          })
          readerMoved = true
        }
      }

      for (const op of plan) {
        await step[op]()
        await settleScroll(1, 2)
      }

      await settleScroll(3, 20)
      const gap = viewportScrollHeight - viewportClientHeight - vp.scrollTop
      const following = vp.getAttribute('data-following') === 'true'

      if (following === readerMoved || (!readerMoved && gap > 1)) {
        failures.push(`seed ${seed} [${plan.join(' ')}]: following=${following} gap=${gap}`)
      }

      unmount()
    }

    clock.mockRestore()
    expect(failures).toEqual([])
  })

  it('restores another session after an edit gesture that never mounted an editor', () => {
    const { container, rerender } = render(<ScrollHarness messages={sessionMessages('from')} sessionKey="from" />)
    const vp = viewportEl(container)
    // Pointerdown broadcasts this intent even if a selection prevents the click.
    act(() => notifyThreadEditOpen())
    expect(vp.hasAttribute('data-editing')).toBe(true)

    saveThreadScrollPosition('to', { fromBottom: FROM_BOTTOM, kind: 'offset' })
    rerender(<ScrollHarness messages={sessionMessages('to')} sessionKey="to" />)
    expect(viewportEl(container).scrollTop).toBe(SCROLL_H - CLIENT_H - FROM_BOTTOM)
  })

  it('never re-pins an open inline editor, in StrictMode (the real UserEditComposer)', async ({ onTestFinished }) => {
    function EditHarness() {
      const runtime = useExternalStoreRuntime<ThreadMessage>({
        isRunning: true,
        messages: sessionMessages('edit'),
        onEdit: async () => {},
        onNew: async () => {}
      })

      return (
        <AssistantRuntimeProvider runtime={runtime}>
          <Thread clampToComposer sessionKey="edit" />
        </AssistantRuntimeProvider>
      )
    }

    // Hold the first frame until the editor opens. Timer ticks alone don't tell us
    // whether the session restore is still settling when the viewport shrinks.
    onTestFinished(() => {
      vi.useRealTimers()
    })
    vi.useFakeTimers({ toFake: ['requestAnimationFrame', 'cancelAnimationFrame'] })

    const { container } = render(
      <StrictMode>
        <EditHarness />
      </StrictMode>
    )

    const vp = viewportEl(container)
    fireEvent.click(screen.getAllByRole('button', { name: 'Edit message' }).at(-1)!)
    await screen.findByRole('textbox', { name: 'Edit message' })
    const top = vp.scrollTop

    // The window shrinks while the editor is open (inline.py): layout, but the editor stays put.
    viewportClientHeight = CLIENT_H - 84
    fireResizeOf(vp, viewportClientHeight)
    act(() => void vp.dispatchEvent(new Event('scroll')))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(64)
    })

    expect(container.querySelector('[data-slot="aui_edit-composer-root"]')).toBeTruthy()
    expect(vp.scrollTop).toBe(top)

    // The regular resize path must respect the editor after restore settles too.
    viewportClientHeight -= 84
    fireResizeOf(vp, viewportClientHeight)
    act(() => void vp.dispatchEvent(new Event('scroll')))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(64)
    })
    expect(vp.scrollTop).toBe(top)
  })
})
