import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, render } from '@testing-library/react'
import { beforeEach, describe, expect, it } from 'vitest'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { SCROLLBACK_RELEASE_DELAY_MS, shouldReleaseScrollback } from './use-scrollback-release'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

const CLIENT_H = 600
// The content height tracks what is mounted, so paging older turns in really
// grows the tree and releasing them really shrinks it.
const GROUP_H = 400
const scrollHeightNow = () =>
  CLIENT_H + window.document.querySelectorAll('[data-slot="aui_message-group"]').length * GROUP_H

Object.defineProperty(HTMLElement.prototype, 'scrollHeight', {
  configurable: true,
  get: scrollHeightNow
})
Object.defineProperty(HTMLElement.prototype, 'clientHeight', {
  configurable: true,
  get: () => CLIENT_H
})

beforeEach(() => {
  window.localStorage.clear()
  window.document.getSelection()?.removeAllRanges()
})

async function settle(ticks = 20) {
  await act(async () => {
    for (let tick = 0; tick < ticks; tick += 1) {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    }
  })
}

async function waitMs(ms: number) {
  await act(async () => {
    await new Promise<void>(resolve => window.setTimeout(resolve, ms))
  })
}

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

function Harness({ isRunning = false, messages }: { isRunning?: boolean; messages: ThreadMessage[] }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ isRunning, messages, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread sessionKey="scrollback" />
    </AssistantRuntimeProvider>
  )
}

const mountedGroups = (container: HTMLElement) => container.querySelectorAll('[data-slot="aui_message-group"]').length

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

async function scrollTo(viewport: HTMLElement, top: number) {
  viewport.scrollTop = top
  await act(async () => {
    viewport.dispatchEvent(new Event('scroll'))
  })
}

/** Read back through history: leave the bottom, then page older turns in at the clamped top. */
async function readBack(viewport: HTMLElement, container: HTMLElement, pages: number) {
  await scrollTo(viewport, scrollHeightNow() - CLIENT_H)
  await scrollTo(viewport, 2000)
  await settle(5)

  for (let page = 0; page < pages; page += 1) {
    await scrollTo(viewport, 0)
    await settle(5)
    await act(async () => {
      viewport.dispatchEvent(new WheelEvent('wheel', { deltaY: -120 }))
    })
    await settledGroupCount(container)
  }
}

/** Return to the live bottom the way a reader scrolls down to it. */
async function returnToBottom(viewport: HTMLElement) {
  await scrollTo(viewport, Math.max(0, scrollHeightNow() - CLIENT_H - 400))
  await scrollTo(viewport, scrollHeightNow() - CLIENT_H)
}

describe('scrolled-back pages are released at the live bottom', () => {
  it('drops the pages a reader scrolled back through once they settle back at the bottom', async () => {
    const { container } = render(<Harness messages={heavyTranscript(60)} />)
    const viewport = container.querySelector('[data-slot="aui_thread-viewport"]') as HTMLElement
    const page = await settledGroupCount(container)

    await readBack(viewport, container, 2)
    const scrolledBack = mountedGroups(container)

    expect(scrolledBack).toBeGreaterThan(page)

    await returnToBottom(viewport)
    await settle(10)
    await waitMs(SCROLLBACK_RELEASE_DELAY_MS + 200)

    expect(await settledGroupCount(container)).toBe(page)
    // The released turns stay one Show earlier away.
    expect(container.textContent).toContain('Show earlier messages')
  })

  it('keeps the pages while the reader is still up in the history', async () => {
    const { container } = render(<Harness messages={heavyTranscript(60)} />)
    const viewport = container.querySelector('[data-slot="aui_thread-viewport"]') as HTMLElement
    await settledGroupCount(container)

    await readBack(viewport, container, 2)
    const scrolledBack = mountedGroups(container)

    await scrollTo(viewport, 2000)
    await waitMs(SCROLLBACK_RELEASE_DELAY_MS + 200)

    expect(await settledGroupCount(container)).toBe(scrolledBack)
  })

  it('keeps the pages while the reader holds a text selection, and releases them once it clears', async () => {
    const { container } = render(<Harness messages={heavyTranscript(60)} />)
    const viewport = container.querySelector('[data-slot="aui_thread-viewport"]') as HTMLElement
    const page = await settledGroupCount(container)

    await readBack(viewport, container, 2)
    const scrolledBack = mountedGroups(container)

    const firstRow = container.querySelector('[data-slot="aui_message-group"]') as HTMLElement
    const range = window.document.createRange()
    range.selectNodeContents(firstRow)
    window.document.getSelection()?.addRange(range)

    await returnToBottom(viewport)
    await settle(10)
    await waitMs(SCROLLBACK_RELEASE_DELAY_MS + 200)

    expect(await settledGroupCount(container)).toBe(scrolledBack)

    // Still resting at the bottom: the release retries rather than giving up.
    window.document.getSelection()?.removeAllRanges()
    await waitMs(SCROLLBACK_RELEASE_DELAY_MS + 200)

    expect(await settledGroupCount(container)).toBe(page)
  })

  it('a mid-stream release keeps the live turn mounted (DT-20261208-171200)', async () => {
    // H1 (research verdict): the release fires during streaming — its busy gate
    // never checks isRunning — and was suspected of unmounting the streaming
    // reply. It cannot: the budget cut walks newest-first and the newest group
    // is always kept. This pins that contract: the release provably lands
    // mid-stream and every streamed token stays in the DOM across it.
    const streamed = heavyTranscript(60)
    const runMessages = (): ThreadMessage[] => [
      ...streamed,
      {
        id: 'u-live',
        role: 'user',
        content: [{ type: 'text', text: 'live prompt' }],
        attachments: [],
        createdAt,
        metadata: { custom: {} }
      } as ThreadMessage,
      {
        id: 'a-live',
        role: 'assistant',
        content: [{ type: 'text', text: body }],
        status: { type: 'running' },
        createdAt,
        metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
      } as ThreadMessage
    ]

    let body = 'tok0'
    const { container, rerender } = render(<Harness isRunning messages={runMessages()} />)
    const viewport = container.querySelector('[data-slot="aui_thread-viewport"]') as HTMLElement
    const page = await settledGroupCount(container)

    await readBack(viewport, container, 2)
    const scrolledBack = mountedGroups(container)

    expect(scrolledBack).toBeGreaterThan(page)

    await returnToBottom(viewport)

    // Stream tokens across the release delay while pinned at the bottom.
    let vanished: string | null = null

    for (let tick = 0; tick < 30; tick += 1) {
      body = `${body} STREAMTOKEN-${tick}`
      await act(async () => {
        rerender(<Harness isRunning messages={runMessages()} />)
      })
      await waitMs(100)

      if (!container.textContent?.includes(`STREAMTOKEN-${tick}`)) {
        vanished = `STREAMTOKEN-${tick}`

        break
      }

      if (tick >= 15 && mountedGroups(container) <= page) {
        // The release cut landed mid-stream (mounted dropped back to the page)
        // and the token check above already proved the live tail survived it.
        break
      }
    }

    expect(vanished).toBeNull()
    expect(mountedGroups(container)).toBeLessThanOrEqual(page + 1)
    expect(container.textContent).toContain('Show earlier messages')
  })
})

describe('shouldReleaseScrollback', () => {
  const base = { followingBottom: true, paneBudget: 600, paneVisible: true, renderBudget: 1200 }

  it('releases only a visible pane following the live bottom with more than one page mounted', () => {
    expect(shouldReleaseScrollback(base)).toBe(true)
    expect(shouldReleaseScrollback({ ...base, followingBottom: false })).toBe(false)
    expect(shouldReleaseScrollback({ ...base, paneVisible: false })).toBe(false)
    expect(shouldReleaseScrollback({ ...base, renderBudget: 600 })).toBe(false)
    expect(shouldReleaseScrollback({ ...base, renderBudget: 290 })).toBe(false)
  })
})
