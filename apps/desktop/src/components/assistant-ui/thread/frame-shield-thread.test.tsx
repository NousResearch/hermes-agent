// REAL THREAD integration (jsdom): the real <Thread>, its real scroll hooks, the real InlinePreviewDirective and the host
// wheel shield, mounted the way the app mounts them (the `preview` directive is registered as in app/contrib/controller.tsx).
// What this proves: the shield lives INSIDE the thread's scroll viewport, so a wheel on it reaches the thread's own wheel
// listeners, which is what lets the reader's upward scroll hold (and a scroll with no wheel behind it is still re-pinned).
// What it cannot prove: that a browser sends a real wheel to the shield (that is the Playwright spike), or layout.
import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { registry } from '@/contrib/registry'
import { TRANSCRIPT_DIRECTIVE_AREA, type TranscriptDirectiveContribution } from '@/lib/transcript-directives'
import { $currentCwd } from '@/store/session'

import { InlinePreviewDirective } from '../inline-preview-directive'
import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

const CLIENT_H = 600
const CONTENT_H = 3000
const END = CONTENT_H - CLIENT_H

Object.defineProperty(HTMLElement.prototype, 'scrollHeight', { configurable: true, get: () => CONTENT_H })
Object.defineProperty(HTMLElement.prototype, 'clientHeight', { configurable: true, get: () => CLIENT_H })

const createdAt = new Date('2026-08-01T00:00:00.000Z')

const messages: ThreadMessage[] = [
  {
    id: 'u-1',
    role: 'user',
    content: [{ type: 'text', text: 'show me the decision' }],
    attachments: [],
    createdAt,
    metadata: { custom: {} }
  } as ThreadMessage,
  {
    id: 'a-1',
    role: 'assistant',
    content: [{ type: 'text', text: '::preview{file="/work/box.html"}' }],
    status: { type: 'complete', reason: 'stop' },
    createdAt,
    metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
  } as ThreadMessage
]

function Harness() {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ isRunning: false, messages, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread sessionKey="frame-shield" />
    </AssistantRuntimeProvider>
  )
}

const original = window.hermesDesktop
let dispose: () => void

beforeEach(() => {
  window.localStorage.clear()
  $currentCwd.set('/work')

  window.hermesDesktop = {
    ...original,
    readFileText: async (path: string) => ({
      path,
      text: '<html><body><button id="yes">Approve</button></body></html>'
    })
  }

  dispose = registry.register({
    id: 'test:preview-shield',
    area: TRANSCRIPT_DIRECTIVE_AREA,
    source: 'plugin:test',
    data: {
      name: 'preview',
      render: ({ attrs, streaming }) => <InlinePreviewDirective attrs={attrs} streaming={streaming} />
    } satisfies TranscriptDirectiveContribution
  })
})

afterEach(() => {
  dispose()
  cleanup()
  $currentCwd.set('')
  window.hermesDesktop = original
})

async function settle(ticks = 20) {
  await act(async () => {
    for (let tick = 0; tick < ticks; tick += 1) {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    }
  })
}

async function mount() {
  const { container } = render(<Harness />)
  const viewport = container.querySelector('[data-slot="aui_thread-viewport"]') as HTMLElement

  const shield = await waitFor(() => {
    const node = container.querySelector('[data-slot="aui_frame-shield"]') as HTMLElement | null

    if (!node) {
      throw new Error('shield not mounted yet')
    }

    return node
  })

  await settle()
  await scroll(viewport, END)

  return { container, shield, viewport }
}

async function scroll(viewport: HTMLElement, top: number) {
  viewport.scrollTop = top
  await act(async () => {
    viewport.dispatchEvent(new Event('scroll'))
  })
  await settle(10)
}

describe('host wheel shield inside the real thread', () => {
  it('sits inside the thread viewport, before the frame, with the frame out of the tab order', async () => {
    const { container, shield, viewport } = await mount()
    const frame = container.querySelector('iframe') as HTMLIFrameElement

    expect(viewport.contains(shield)).toBe(true)
    expect(viewport.contains(frame)).toBe(true)
    expect(shield.parentElement).toBe(frame.parentElement)
    expect(shield.compareDocumentPosition(frame) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(frame.tabIndex).toBe(-1)
    expect(shield.getAttribute('aria-label')).toBe('Interact with this box: box.html')
  })

  it("a wheel on the shield reaches the thread's own wheel listener and the reader's upward scroll holds", async () => {
    const { shield, viewport } = await mount()
    let seen = 0
    viewport.addEventListener('wheel', () => (seen += 1))

    await act(async () => {
      shield.dispatchEvent(new WheelEvent('wheel', { bubbles: true, deltaY: -120 }))
    })
    expect(seen).toBe(1)

    await scroll(viewport, END - 300)
    expect(viewport.scrollTop).toBe(END - 300)
  })

  it('control: the same upward scroll with no wheel behind it (a script) is re-pinned to the end', async () => {
    const { viewport } = await mount()

    await scroll(viewport, END - 300)
    await settle(20)
    expect(viewport.scrollTop).toBe(END)
  })
})
