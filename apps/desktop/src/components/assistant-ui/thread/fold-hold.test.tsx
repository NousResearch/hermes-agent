import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, fireEvent, render } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { performScopedFind, releaseFindScope } from '@/lib/find-in-page-scope'
import { jumpToReplyTarget } from '@/lib/reply-jump'
import { $toolDisclosureStates } from '@/store/tool-view'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { TranscriptWindowProvider } from './transcript-window'
import { registerInlineEditor } from './use-thread-resize-pin'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

const SCROLL_H = 5000
const CLIENT_H = 600
let scrollHeightValue = SCROLL_H

for (const [name, get] of [
  ['scrollHeight', () => scrollHeightValue],
  ['clientHeight', () => CLIENT_H]
] as const) {
  Object.defineProperty(HTMLElement.prototype, name, { configurable: true, get })
}

beforeEach(() => {
  scrollHeightValue = SCROLL_H
  window.localStorage.clear()
  $toolDisclosureStates.set({})
})

async function settleScroll(ticks: number) {
  await act(async () => {
    for (let tick = 0; tick < ticks; tick += 1) {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    }
  })
}

/** One for the whole file: `useResizeObserver` keeps the first observer it made for every later test. */
const observers = new Map<Element, Set<ResizeObserverCallback>>()

/** ResizeObserver stub: jsdom lays nothing out, so the test says when the transcript changed height. */
function installRecordingResizeObserver() {
  const previous = globalThis.ResizeObserver

  vi.stubGlobal(
    'ResizeObserver',
    class {
      constructor(private readonly callback: ResizeObserverCallback) {}

      disconnect() {
        observers.forEach(callbacks => callbacks.delete(this.callback))
      }

      observe(target: Element) {
        observers.set(target, (observers.get(target) ?? new Set()).add(this.callback))
      }

      unobserve(target: Element) {
        observers.get(target)?.delete(this.callback)
      }
    }
  )

  return {
    deliverContentResize(selector = '[data-slot="aui_thread-content"]') {
      for (const [target, callbacks] of observers) {
        if (target.matches(selector)) {
          const entry = { target, contentRect: { height: scrollHeightValue } } as unknown as ResizeObserverEntry

          callbacks.forEach(callback => callback([entry], {} as ResizeObserver))
        }
      }
    },
    restore: () => vi.stubGlobal('ResizeObserver', previous)
  }
}

function exchange(key: string): ThreadMessage[] {
  const common = { createdAt: new Date('2026-08-01T00:00:00.000Z') }

  return [
    {
      ...common,
      id: `u-${key}`,
      role: 'user',
      content: [{ type: 'text', text: `question ${key}` }],
      attachments: [],
      metadata: { custom: {} }
    } as ThreadMessage,
    {
      ...common,
      id: `a-${key}`,
      role: 'assistant',
      content: [{ type: 'text', text: `reply ${key}` }],
      status: { type: 'complete', reason: 'stop' },
      metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
    } as ThreadMessage
  ]
}

function Chat({ messages, sessionKey }: { messages: ThreadMessage[]; sessionKey: string }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ isRunning: false, messages, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <TranscriptWindowProvider value={{ olderAvailable: false, expandWindow: () => {} }}>
        <Thread clampToComposer sessionId="live" sessionKey={sessionKey} />
      </TranscriptWindowProvider>
    </AssistantRuntimeProvider>
  )
}

describe('when a closed "Worked for" line leaves the view short of the end', () => {
  const worked = (key: string): ThreadMessage[] => {
    const [prompt, reply] = exchange(key)
    const call = { type: 'tool-call', toolCallId: 'a', toolName: 'terminal', args: {}, argsText: '{}', result: {} }
    const answer = { type: 'text', text: 'Build is green.' }

    const metadata = { ...reply!.metadata, custom: { durationS: 42 } }

    return [prompt!, { ...reply!, content: [call, answer], metadata } as unknown as ThreadMessage]
  }

  const stretch = (el: Element, height: number) =>
    Object.defineProperty(el, 'clientHeight', { configurable: true, value: height })

  interface OpenChat {
    setMessages: (messages: ThreadMessage[]) => void
    viewport: HTMLElement
  }

  const notice = (id: string, text: string) =>
    ({
      createdAt: new Date('2026-08-01T00:00:00.000Z'),
      id,
      role: 'system',
      content: [{ type: 'text', text }],
      metadata: { custom: { asyncResultKind: 'process' } }
    }) as unknown as ThreadMessage

  type Meanwhile = (chat: OpenChat) => (() => void) | void
  type WhileOpen = (chat: OpenChat) => Promise<void> | void
  type Case = [name: string, meanwhile: Meanwhile, follows: boolean, whileOpen?: WhileOpen]

  /** Code that scrolls for the reader. jsdom lays nothing out, so the scroll itself is played here. */
  const playJump = (viewport: HTMLElement, distance: number, jump: () => void) => {
    const move = () => {
      viewport.scrollTop += distance
    }

    let later: (() => void) | undefined

    // A smooth scroll starts after the call returned.
    const scroll = vi.fn((options?: boolean | ScrollIntoViewOptions) => {
      if (typeof options === 'object' && options.behavior === 'smooth') {
        later = move
      } else {
        move()
      }
    })

    HTMLElement.prototype.scrollIntoView = scroll

    try {
      act(jump)
      expect(scroll).toHaveBeenCalledOnce()
      later?.()
      fireEvent.scroll(viewport) // the browser sends it after the jump returned
    } finally {
      Reflect.deleteProperty(HTMLElement.prototype, 'scrollIntoView')
    }
  }

  // What else happens before the closed rows give their height back.
  const cases: Case[] = [
    ['follows again', () => undefined, true],
    [
      'follows again when a longer draft grew the space for the composer',
      ({ viewport }) => {
        stretch(viewport.querySelector('[data-slot="aui_composer-clearance"]')!, CLIENT_H + 120)
        scrollHeightValue += 120
      },
      true
    ],
    [
      'follows again when the stored reply replaced the live one',
      ({ setMessages }) => {
        const [prompt, reply] = worked('short')

        setMessages([
          { ...prompt!, id: 'stored-u' },
          { ...reply!, id: 'stored-a', metadata: { ...reply!.metadata, custom: {} } } as ThreadMessage
        ])
      },
      true
    ],
    [
      'follows again when the live reply was replaced while its line was open',
      () => undefined,
      true,
      async ({ setMessages, viewport }) => {
        setMessages(worked('other'))
        await settleScroll(10)
        const line = viewport.querySelector<HTMLElement>('[data-slot="aui_turn-work-summary"] button')!
        expect(line.getAttribute('aria-expanded')).toBe('false')
        act(() => line.click())
      }
    ],
    ...[-200, 200].map((distance): Case => [
      `stays when the reader jumped ${distance < 0 ? 'up' : 'down'} to a quoted message`,
      () => undefined,
      false,
      ({ viewport }) =>
        playJump(viewport, distance, () => void jumpToReplyTarget({ messageId: 'u-short' }, viewport.firstElementChild))
    ]),
    ...[-200, 200].map((distance): Case => [
      `stays when Find in page went ${distance < 0 ? 'up' : 'down'} to a match`,
      () => releaseFindScope,
      false,
      ({ viewport }) =>
        playJump(
          viewport,
          distance,
          () => void performScopedFind(viewport, 'question', { forward: true, findNext: false })
        )
    ]),
    [
      'stays when the reader scrolled up in the middle of an edit',
      () => undefined,
      false,
      ({ viewport }) => {
        const close = registerInlineEditor(viewport.querySelector('[data-slot="aui_user-message-root"]')!)
        fireEvent.wheel(viewport, { deltaY: -200 })
        viewport.scrollTop -= 200
        fireEvent.scroll(viewport)
        close()
      }
    ],
    [
      'stays when the reader dragged the scrollbar up in the middle of an edit',
      () => undefined,
      false,
      ({ viewport }) => {
        const close = registerInlineEditor(viewport.querySelector('[data-slot="aui_user-message-root"]')!)
        fireEvent.pointerDown(viewport, { button: 0, pointerId: 1 })
        viewport.scrollTop -= 200
        fireEvent.scroll(viewport)
        fireEvent.pointerUp(viewport, { button: 0, pointerId: 1 })
        close()
      }
    ],
    [
      'stays when a background result arrived below',
      ({ setMessages }) => {
        setMessages([...worked('short'), notice('background', 'Backup finished.')])
        scrollHeightValue += 32
      },
      false
    ],
    [
      'stays when a reply arrived below',
      ({ setMessages }) => {
        setMessages([...worked('short'), ...exchange('new')])
        scrollHeightValue += 400
      },
      false
    ],
    [
      'stays when a reply arrived below and a wider pane then made the chat shorter',
      ({ setMessages, viewport }) => {
        setMessages([...worked('short'), ...exchange('new')])
        Object.defineProperty(viewport, 'clientWidth', { configurable: true, value: viewport.clientWidth + 200 })
        scrollHeightValue -= 40
      },
      false
    ],
    [
      'stays while a message is being edited',
      ({ viewport }) => registerInlineEditor(viewport.querySelector('[data-slot="aui_user-message-root"]')!),
      false
    ]
  ]

  it.each(cases)('%s', async (name, meanwhile, follows, whileOpen) => {
    const observer = installRecordingResizeObserver()
    let cleanup: (() => void) | void = undefined

    try {
      const harness = (messages: ThreadMessage[]) => <Chat messages={messages} sessionKey={name} />

      const { container, rerender } = render(harness(worked('short')))
      await settleScroll(10)
      const viewport = container.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
      const line = () => container.querySelector<HTMLElement>('[data-slot="aui_turn-work-summary"] button')!

      act(() => line().click())
      scrollHeightValue = SCROLL_H + 900
      await settleScroll(10)
      const chat = { setMessages: (messages: ThreadMessage[]) => rerender(harness(messages)), viewport }
      await whileOpen?.(chat)
      await settleScroll(10)
      act(() => line().click())
      const reading = SCROLL_H - CLIENT_H - 147
      viewport.scrollTop = reading
      await settleScroll(10)
      expect(viewport.dataset.following).toBe('false')

      // The closed rows give their height back a few frames later.
      scrollHeightValue = SCROLL_H
      cleanup = meanwhile(chat)
      await settleScroll(10)
      act(() => observer.deliverContentResize())
      await settleScroll(10)
      expect(viewport.dataset.following).toBe(String(follows))
      expect(viewport.scrollTop).toBe(follows ? scrollHeightValue - CLIENT_H : reading)
    } finally {
      cleanup?.()
      observer.restore()
    }
  })

  it('stays with the line being read when an earlier, longer one closes', async () => {
    const observer = installRecordingResizeObserver()

    try {
      const { container } = render(<Chat messages={[...worked('early'), ...worked('last')]} sessionKey="two lines" />)
      await settleScroll(10)
      const viewport = container.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
      const line = (at: number) =>
        container.querySelectorAll<HTMLElement>('[data-slot="aui_turn-work-summary"] button')[at]!

      act(() => line(0).click())
      await settleScroll(10)
      expect(viewport.dataset.following).toBe('true')

      act(() => line(1).click())
      scrollHeightValue = SCROLL_H + 300
      await settleScroll(10)
      viewport.scrollTop = SCROLL_H - CLIENT_H - 700
      act(() => line(0).click())
      scrollHeightValue = SCROLL_H - 600
      act(() => observer.deliverContentResize())
      await settleScroll(10)
      expect(line(1).getAttribute('aria-expanded')).toBe('true')
      expect(viewport.dataset.following).toBe('false')
    } finally {
      observer.restore()
    }
  })

  it('stays at the top of a long command answer the reader opened, and follows again once it is folded', async () => {
    const observer = installRecordingResizeObserver()

    const answer = {
      ...notice('slash', 'slash:/help\nfirst line\nlast line'),
      metadata: { custom: {} }
    } as unknown as ThreadMessage

    try {
      const { container, findByRole } = render(<Chat messages={[answer, ...exchange('next')]} sessionKey="command" />)
      await settleScroll(10)
      act(() => observer.deliverContentResize('[data-slot="aui_command-output"] *'))
      const viewport = container.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
      const before = viewport.scrollTop

      fireEvent.click(await findByRole('button', { name: 'Expand' }))
      scrollHeightValue = SCROLL_H + 2000
      act(() => observer.deliverContentResize())
      await settleScroll(10)
      expect(viewport.dataset.following).toBe('false')
      expect(viewport.scrollTop).toBe(before)

      fireEvent.click(await findByRole('button', { name: 'Collapse' }))
      scrollHeightValue = SCROLL_H
      act(() => observer.deliverContentResize())
      await settleScroll(10)
      expect(viewport.dataset.following).toBe('true')
    } finally {
      observer.restore()
    }
  })
})
