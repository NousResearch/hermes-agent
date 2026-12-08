import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, fireEvent, render, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { $reasoningCollapsedByDefault } from '@/store/reasoning-disclosure'
import { $activeSessionId } from '@/store/session'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { TranscriptWindowProvider } from './transcript-window'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

const createdAt = new Date('2026-08-01T00:00:00.000Z')

/**
 * The same stored turns as a newest-page read returns them: renderer ids carry
 * the row's position in that page (`<ts>-<index>-<role>`), the durable row id
 * rides metadata.custom.rowId.
 */
function storedTurns(pageOffset: number, turns = 4): ThreadMessage[] {
  return Array.from({ length: turns }, (_, turn) => {
    const userRow = 100 + turn * 2

    return [
      {
        id: `1793025691.78-${turn * 2 + pageOffset}-user`,
        role: 'user',
        content: [{ type: 'text', text: `prompt ${turn}` }],
        attachments: [],
        createdAt,
        metadata: { custom: { rowId: userRow } }
      } as ThreadMessage,
      {
        id: `1793025691.78-${turn * 2 + 1 + pageOffset}-assistant`,
        role: 'assistant',
        content: [{ type: 'text', text: `reply ${turn}` }],
        status: { type: 'complete', reason: 'stop' },
        createdAt,
        metadata: {
          unstable_state: null,
          unstable_annotations: [],
          unstable_data: [],
          steps: [],
          custom: { rowId: userRow + 1 }
        }
      } as ThreadMessage
    ]
  }).flat()
}

function Harness({ isRunning = false, messages }: { isRunning?: boolean; messages: ThreadMessage[] }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ isRunning, messages, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <TranscriptWindowProvider value={{ olderAvailable: false, expandWindow: () => {} }}>
        <Thread sessionId="s1" sessionKey="s1" />
      </TranscriptWindowProvider>
    </AssistantRuntimeProvider>
  )
}

const assistantMeta = (custom: Record<string, unknown>) => ({
  unstable_state: null,
  unstable_annotations: [],
  unstable_data: [],
  steps: [],
  custom
})

/**
 * One turn as it goes from streaming to settled: live ids while it streams, the
 * same ids bound to their durable rows at completion, then the stored rows under
 * their own renderer ids once the background refresh re-reads the transcript.
 */
function settlingTurn(phase: 'live' | 'bound' | 'stored'): ThreadMessage[] {
  const live = phase === 'live'
  const stored = phase === 'stored'
  const rows = (rowId: number) => (live ? {} : { rowId })
  const status = live ? { type: 'running' as const } : { type: 'complete' as const, reason: 'stop' as const }

  return [
    {
      id: stored ? '1796608018.44-0-user' : 'user-7d3f',
      role: 'user',
      content: [{ type: 'text', text: 'write me a long poem about new york' }],
      attachments: [],
      createdAt,
      metadata: { custom: rows(13) }
    } as ThreadMessage,
    {
      id: stored ? '1796608030.58-1-assistant' : 'assistant-stream-1796608021907-1',
      role: 'assistant',
      // Reasoning streams first; the answer lands with the settle.
      content: [
        { type: 'reasoning', text: 'Stanzas about the river first.' },
        ...(live ? [] : [{ type: 'text', text: 'Dawn comes up over the East River', sourceRowId: 14 }])
      ],
      status,
      createdAt,
      metadata: assistantMeta(rows(14))
    } as unknown as ThreadMessage
  ]
}

const turnRows = (container: HTMLElement) => [
  ...container.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
]

describe('transcript row identity', () => {
  it('keeps every stored turn mounted when a slid newest page re-reads it under new renderer ids', async () => {
    // A remounted row is a new element with no remembered size: off screen it
    // drops to the contain-intrinsic-size placeholder, the transcript height
    // jumps, and the clamp reads as a scroll-up that stops the follow.
    const { container, rerender } = render(<Harness messages={storedTurns(0)} />)

    await act(async () => {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    })

    const before = turnRows(container)
    expect(before).toHaveLength(4)

    rerender(<Harness messages={storedTurns(12)} />)

    await act(async () => {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    })

    const after = turnRows(container)
    expect(after).toHaveLength(4)
    expect(after.map((row, index) => row === before[index])).toEqual([true, true, true, true])
    expect(after.map(row => row.textContent?.match(/prompt \d/)?.[0])).toEqual([
      'prompt 0',
      'prompt 1',
      'prompt 2',
      'prompt 3'
    ])
  })

  it('keeps a settling turn mounted and its live reasoning open while its ids change', async () => {
    // Remounted at settle, the reasoning preview the reader watched snapped shut
    // above them and everything below jumped up.
    const settle = async () =>
      act(async () => {
        await new Promise<void>(resolve => window.setTimeout(resolve, 0))
      })

    const { container, rerender } = render(<Harness isRunning messages={settlingTurn('live')} />)
    await settle()

    const [liveRow] = turnRows(container)
    expect(container.textContent).toContain('Stanzas about the river first.')

    rerender(<Harness messages={settlingTurn('bound')} />)
    await settle()

    expect(turnRows(container)[0]).toBe(liveRow)

    rerender(<Harness messages={settlingTurn('stored')} />)
    await settle()

    expect(turnRows(container)[0]).toBe(liveRow)
    expect(container.textContent).toContain('Stanzas about the river first.')
    expect(container.textContent).toContain('Dawn comes up over the East River')
  })

  it('keeps reasoning the reader closed mid-stream closed once the turn settles', async () => {
    const settle = async () =>
      act(async () => {
        await new Promise<void>(resolve => window.setTimeout(resolve, 0))
      })

    // Distinct block key from the case above: the disclosure memory is per block.
    const turn = (phase: 'live' | 'bound' | 'stored') =>
      settlingTurn(phase).map(message =>
        message.role === 'assistant' ? { ...message, id: `${message.id}-closed` } : message
      )

    // The reader who keeps live reasoning previews on, then closes one.
    $reasoningCollapsedByDefault.set(false)
    // The collapsed row keeps a one-line snippet of the thought; the body is what the reader closed.
    const body = () => container.querySelector('[data-slot="aui_thinking-body"]')
    const { container, rerender } = render(<Harness isRunning messages={turn('live')} />)
    await settle()

    fireEvent.click(within(container).getByRole('button', { name: /thinking/i }))
    expect(body()).toBeNull()

    rerender(<Harness messages={turn('bound')} />)
    await settle()
    rerender(<Harness messages={turn('stored')} />)
    await settle()

    expect(body()).toBeNull()
    expect(container.textContent).toContain('Dawn comes up over the East River')
    $reasoningCollapsedByDefault.set(true)
  })

  it("keeps a reader's reasoning choice to the session that made it", async () => {
    // Row ids are per profile database: another session can hold the same row.
    const settle = async () =>
      act(async () => {
        await new Promise<void>(resolve => window.setTimeout(resolve, 0))
      })

    const reasoningShown = (container: HTMLElement) =>
      Boolean(container.querySelector('[data-slot="aui_thinking-body"]'))

    $activeSessionId.set('profile-a-session')
    const first = render(<Harness messages={settlingTurn('stored')} />)
    await settle()
    expect(reasoningShown(first.container)).toBe(false)

    fireEvent.click(within(first.container).getByRole('button', { name: /thought/i }))
    expect(reasoningShown(first.container)).toBe(true)
    first.unmount()

    $activeSessionId.set('profile-b-session')
    const second = render(<Harness messages={settlingTurn('stored')} />)
    await settle()

    expect(reasoningShown(second.container)).toBe(false)
    second.unmount()
    $activeSessionId.set(null)
  })
})
