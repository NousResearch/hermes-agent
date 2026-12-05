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

  fire(target = [...this.targets][0]) {
    this.callback(
      [
        {
          borderBoxSize: [],
          contentBoxSize: [],
          contentRect: {
            bottom: 1,
            height: 1,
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

function fireContentResizes() {
  act(() => {
    for (const observer of [...observers]) {
      observer.fire()
    }
  })
}

/** Deliver a resize of `target` only to observers that actually observe it. */
function fireResizeOf(target: Element) {
  act(() => {
    for (const observer of [...observers]) {
      if (observer.targets.has(target)) {
        observer.fire(target)
      }
    }
  })
}

async function settleScroll(ticks = 3) {
  await act(async () => {
    for (let tick = 0; tick < ticks; tick += 1) {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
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

function ScrollHarness({ messages, sessionKey }: { messages: ThreadMessage[]; sessionKey: string | null }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    isRunning: false,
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

    // CONTROL: real transcript growth re-pins the bottom target.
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
})
