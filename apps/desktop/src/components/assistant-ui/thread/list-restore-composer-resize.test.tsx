import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, render } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { rescopeConnectionScopedStores } from '@/lib/connection-scoped'
import { setActiveProfile } from '@/store/profile'
import { saveThreadScrollPosition, threadScrollTargetTop } from '@/store/thread-scroll'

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

    // The view sits off the bottom without any cancel gesture having fired.
    vp.scrollTop = 1000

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
      vp.scrollTop = viewportScrollHeight - viewportClientHeight
      vp.dispatchEvent(new Event('scroll'))
    })
    viewportScrollHeight = SCROLL_H + 80 + 600
    fireContentResizes()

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
    const { container } = render(<ScrollHarness messages={sessionMessages('restore-read-count')} sessionKey="restore-read-count" />)
    const vp = viewportEl(container)
    const content = contentEl(container)

    await settleScroll(3, 5)

    // The restore observer is the last one created for the transcript alone; the stick library
    // registers its own content observer before this component's layout effect runs.
    const restoreObserver = [...observers]
      .filter(observer => observer.targets.has(content) && !observer.targets.has(vp))
      .at(-1)
    expect(restoreObserver).toBeTruthy()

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
})

describe('reader hold only follows the reader (#171390)', () => {
  it('a layout drop mid-run keeps following; a keyboard or pointer scroll-up still holds', async () => {
    const { container } = render(<ScrollHarness isRunning messages={sessionMessages('drift')} sessionKey="drift" />)
    const vp = viewportEl(container)
    const content = contentEl(container)

    await settleScroll(3, 5)
    expect(vp.scrollTop).toBe(SCROLL_H - CLIENT_H)

    // Rows above settle and the browser anchors scrollTop 40px up: no gesture, only a click on
    // transcript text and a bare modifier, which scroll nothing.
    act(() => {
      content.dispatchEvent(new Event('pointerdown', { bubbles: true }))
      vp.ownerDocument.body.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Shift' }))
      vp.scrollTop = SCROLL_H - CLIENT_H - 40
      vp.dispatchEvent(new Event('scroll'))
    })
    await settleScroll(3, 2)
    viewportScrollHeight += 300
    fireResizeOf(content, viewportScrollHeight)
    await settleScroll(3, 2)
    expect(vp.scrollTop).toBe(viewportScrollHeight - CLIENT_H)
    // The browser's scroll event for that pin write (jsdom fires none).
    act(() => {
      vp.dispatchEvent(new Event('scroll'))
    })
    await settleScroll(3, 2)

    // Enter runs first, so no earlier gesture's intent window covers it.
    for (const [index, gesture] of [
      // Enter on a focused timeline tick: a keyboard jump, not layout.
      () => {
        const tick = vp.ownerDocument.createElement('button')
        container.appendChild(tick)
        tick.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Enter' }))
        tick.remove()
      },
      () => vp.ownerDocument.body.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'PageUp' })),
      () => vp.dispatchEvent(new Event('pointerdown'))
    ].entries()) {
      const readingTop = viewportScrollHeight - CLIENT_H - 300
      act(() => {
        gesture()
        vp.scrollTop = readingTop
        vp.dispatchEvent(new Event('scroll'))
      })
      viewportScrollHeight += 120
      fireResizeOf(content, viewportScrollHeight)
      await settleScroll(3, 2)
      expect([index, vp.scrollTop]).toEqual([index, readingTop])

      // Back to the end releases the hold for the next gesture.
      act(() => {
        vp.scrollTop = viewportScrollHeight - CLIENT_H
        vp.dispatchEvent(new Event('scroll'))
      })
      await settleScroll(3, 2)
    }
  })

  it('a draft that grew while parked at the end resumes following when new rows arrive or it collapses', async () => {
    const { container, rerender } = render(
      <ScrollHarness isRunning messages={sessionMessages('draft')} sessionKey="draft" />
    )
    const vp = viewportEl(container)
    const content = contentEl(container)

    await settleScroll(3, 5)
    const parked = SCROLL_H - CLIENT_H
    expect(vp.scrollTop).toBe(parked)

    // Typing three lines grows the clearance a line at a time: the reading line stays put.
    for (let line = 0; line < 3; line += 1) {
      viewportScrollHeight += 24
      clearanceHeight += 24
      fireResizeOf(content, viewportScrollHeight)
      await settleScroll(1, 2)
    }
    expect(vp.scrollTop).toBe(parked)

    // The streaming reply grows: the view follows it again.
    viewportScrollHeight += 200
    fireResizeOf(content, viewportScrollHeight)
    await settleScroll(3, 2)
    // Within the 1px the hold already treats as the end (the library's own instant snap).
    expect(viewportScrollHeight - CLIENT_H - vp.scrollTop).toBeLessThanOrEqual(1)

    // Grow the draft again, then clear it after more rows landed: back to the end.
    viewportScrollHeight += 72
    clearanceHeight += 72
    fireResizeOf(content, viewportScrollHeight)
    await settleScroll(3, 2)
    viewportScrollHeight -= 72
    clearanceHeight -= 72
    fireResizeOf(content, viewportScrollHeight)
    await settleScroll(3, 2)
    viewportScrollHeight += 150
    fireResizeOf(content, viewportScrollHeight)
    await settleScroll(3, 2)
    expect(vp.scrollTop).toBe(viewportScrollHeight - CLIENT_H)

    // A draft hold armed here never releases the next chat's restored reading position.
    viewportScrollHeight += 72
    clearanceHeight += 72
    fireResizeOf(content, viewportScrollHeight)
    await settleScroll(3, 2)
    saveThreadScrollPosition('draft-b', { fromBottom: FROM_BOTTOM, kind: 'offset' })
    rerender(<ScrollHarness isRunning messages={sessionMessages('draft-b')} sessionKey="draft-b" />)
    await settleScroll(3, 5)
    const reading = vp.scrollTop
    expect(viewportScrollHeight - CLIENT_H - reading).toBeGreaterThan(FROM_BOTTOM / 2)
    viewportScrollHeight += 200
    fireResizeOf(contentEl(container), viewportScrollHeight)
    await settleScroll(3, 2)
    expect(vp.scrollTop).toBe(reading)
  })
})
