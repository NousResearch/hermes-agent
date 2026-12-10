import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, render } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { rescopeConnectionScopedStores } from '@/lib/connection-scoped'
import { setActiveProfile } from '@/store/profile'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'
import { TranscriptWindowProvider } from './transcript-window'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

const CLIENT_H = 600
const SCROLL_H = 5000

Object.defineProperty(HTMLElement.prototype, 'scrollHeight', {
  configurable: true,
  get() {
    return SCROLL_H
  }
})
Object.defineProperty(HTMLElement.prototype, 'clientHeight', {
  configurable: true,
  get() {
    return CLIENT_H
  }
})

const createdAt = new Date('2026-08-01T00:00:00.000Z')

function turnMessages(lastRunning: boolean): ThreadMessage[] {
  const metadata = {
    unstable_state: null,
    unstable_annotations: [],
    unstable_data: [],
    steps: [],
    custom: {}
  }

  return [
    {
      id: 'u-park-0',
      role: 'user',
      content: [{ type: 'text', text: 'question' }],
      attachments: [],
      createdAt,
      metadata: { custom: {} }
    },
    {
      id: 'a-park-0',
      role: 'assistant',
      content: [{ type: 'text', text: 'first sentence of the answer' }],
      status: lastRunning ? ({ type: 'running' } as ThreadMessage['status']) : ({ type: 'complete', reason: 'stop' } as ThreadMessage['status']),
      attachments: [],
      createdAt,
      metadata
    }
  ] as ThreadMessage[]
}

function ParkHarness({ isRunning, messages }: { isRunning: boolean; messages: ThreadMessage[] }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    isRunning,
    messages,
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <TranscriptWindowProvider value={{ olderAvailable: false, expandWindow: () => {} }}>
        <Thread sessionKey="park" />
      </TranscriptWindowProvider>
    </AssistantRuntimeProvider>
  )
}

describe('park-on-settle', () => {
  it('parks a scrolled-up reader at the answer first sentence when the turn settles', async () => {
    const { container, rerender } = render(<ParkHarness isRunning messages={turnMessages(true)} />)

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 50))
    })

    const vp = container.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
    expect(vp).toBeTruthy()

    // The reader follows the stream to the bottom, then scrolls up to re-read.
    expect(vp.scrollTop).toBeGreaterThanOrEqual(SCROLL_H - CLIENT_H - 1)

    const containerRect = { top: 150, height: CLIENT_H }
    const contentRect = { top: 900, height: 100 }
    vi.spyOn(vp, 'getBoundingClientRect').mockReturnValue(containerRect as DOMRect)

    await act(async () => {
      vp.scrollTop = 200
      vp.dispatchEvent(new Event('scroll'))
      await new Promise(resolve => setTimeout(resolve, 50))
    })

    // The turn settles. The settle rerender replaces the message subtree, so
    // the content node is re-queried and mocked after the rerender, before
    // the park's animation frame fires.
    rerender(<ParkHarness isRunning={false} messages={turnMessages(false)} />)

    const freshContent = vp.querySelector<HTMLElement>('[data-slot="aui_assistant-message-content"]')!
    const firstBlock = [...freshContent.children].find(
      child => (child as HTMLElement).dataset.slot !== 'aui_turn-activity'
    ) as HTMLElement | undefined
    const target = firstBlock ?? freshContent
    vi.spyOn(target, 'getBoundingClientRect').mockReturnValue(contentRect as DOMRect)

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 100))
    })

    // Parked at the answer's first sentence: 200 + (900 - 150).
    expect(vp.scrollTop).toBe(200 + contentRect.top - containerRect.top)
  })
})
