// The tail activity row must not collapse between gaps of a running turn.
// Collapsing it (sr-only) pulled a bottom-pinned transcript down by one line
// every time a tool call or text arrived, so text bounced up and down for the
// whole turn (#172596). Mid-turn the row hides but keeps its box; once the
// turn is over it collapses as before.
import { AssistantRuntimeProvider, type ThreadMessage } from '@assistant-ui/react'
import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useRuntimeMessageRepository } from '@/app/chat/runtime-repository'
import { __resetElapsedTimerRegistryForTests } from '@/components/chat/activity-timer'
import type { ChatMessage } from '@/lib/chat-messages'
import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'
import { $activeSessionId, $busy, $turnStartedAt } from '@/store/session'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

const question: ChatMessage = { id: 'user-1', role: 'user', parts: [{ type: 'text', text: 'Check the config' }] }

const reply = (body: string, pending: boolean): ChatMessage => ({
  id: 'assistant-1',
  role: 'assistant',
  parts: [{ type: 'text', text: body }],
  ...(pending ? { pending: true } : {})
})

function Harness({ messages, busy }: { busy: boolean; messages: ChatMessage[] }) {
  const messageRepository = useRuntimeMessageRepository(messages)
  const runtime = useIncrementalExternalStoreRuntime<ThreadMessage>({
    messageRepository,
    isRunning: busy,
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

let host: HTMLElement
const row = () => host.querySelector<HTMLElement>('[data-slot="aui_turn-activity"]')

describe('TurnActivityIndicator keeps its height mid-turn', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-01-01T00:00:00.000Z'))
    __resetElapsedTimerRegistryForTests()
    $activeSessionId.set('session-reserve')
    $turnStartedAt.set(Date.now())
    $busy.set(true)
  })

  afterEach(() => {
    cleanup()
    $busy.set(false)
    $activeSessionId.set(null)
    $turnStartedAt.set(null)
    __resetElapsedTimerRegistryForTests()
    vi.useRealTimers()
  })

  it('hides without collapsing between gaps, and collapses once the turn ends', async () => {
    const view = render(<Harness busy messages={[question, reply('Looking at it.', true)]} />)
    host = view.container

    // A quiet gap shows the row.
    act(() => {
      vi.advanceTimersByTime(2_500)
    })
    expect(row()?.getAttribute('data-state')).toBe('active')
    expect(row()?.className).not.toMatch(/\b(sr-only|invisible)\b/)

    // Transcript updates flush on animation frames, which fake timers do not drive.
    vi.useRealTimers()

    // New output ends the gap: the row hides but keeps its box.
    view.rerender(<Harness busy messages={[question, reply('Looking at it. Found two files.', true)]} />)
    await waitFor(() => expect(row()?.getAttribute('data-state')).toBe('idle'))
    expect(row()?.className).toMatch(/\binvisible\b/)
    expect(row()?.className).not.toMatch(/\bsr-only\b/)
    expect(row()?.childElementCount).toBeGreaterThan(0)

    // The turn ends: nothing more will arrive, so the row collapses.
    act(() => {
      $busy.set(false)
    })
    view.rerender(<Harness busy={false} messages={[question, reply('Looking at it. Found two files. Done.', false)]} />)
    await waitFor(() => expect(row()?.className ?? 'sr-only').not.toMatch(/\binvisible\b/))
    const settled = row()

    if (settled) {
      expect(settled.className).toMatch(/\bsr-only\b/)
    }
  })
})
