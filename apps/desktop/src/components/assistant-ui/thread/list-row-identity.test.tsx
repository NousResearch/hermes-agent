import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $reasoningCollapsedByDefault } from '@/store/reasoning-disclosure'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { TranscriptWindowProvider } from './transcript-window'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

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

function Harness({
  isRunning = false,
  messages,
  sessionKey = 's1'
}: {
  isRunning?: boolean
  messages: ThreadMessage[]
  sessionKey?: string
}) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ isRunning, messages, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <TranscriptWindowProvider value={{ olderAvailable: false, expandWindow: () => {} }}>
        <Thread sessionId="s1" sessionKey={sessionKey} />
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

const echoCall = (n: number, sourceRowId?: number) => ({
  type: 'tool-call',
  toolCallId: `echo-${n}`,
  toolName: 'terminal',
  args: { command: `echo ${n}` },
  argsText: JSON.stringify({ command: `echo ${n}` }),
  result: { output: `${n}`, exit_code: 0 },
  ...(sourceRowId === undefined ? {} : { sourceRowId })
})

/**
 * A steered tool turn as the live stream draws it and as the newest-page re-read
 * brings it back. Live: every bubble is drawn from frames (no stored row) but the
 * settled reply, bound to row 37 and carrying the turn's receipt (rows 30-37,
 * prompt row 30, steer row 34). Stored: each answer is one message over its own
 * rows, under page-position ids.
 */
function steeredTurn(phase: 'settled' | 'stored', suffix: string, answer = `Both echoes ran ${suffix}`): ThreadMessage[] {
  const complete = { type: 'complete' as const, reason: 'stop' as const }
  const stored = phase === 'stored'

  const user = (row: number, text: string, liveId: string) =>
    ({
      id: stored ? `1796608100.${row}-user-${suffix}` : liveId,
      role: 'user',
      content: [{ type: 'text', text }],
      attachments: [],
      createdAt,
      metadata: { custom: stored ? { rowId: row } : {} }
    }) as ThreadMessage

  const assistant = (id: string, content: unknown[], custom: Record<string, unknown> = {}) =>
    ({
      id,
      role: 'assistant',
      content,
      status: complete,
      createdAt,
      metadata: assistantMeta(custom)
    }) as unknown as ThreadMessage

  if (stored) {
    return [
      user(30, `run two echoes ${suffix}`, ''),
      assistant(
        `1796608100.31-assistant-${suffix}`,
        [
          { type: 'text', text: 'First echo.', sourceRowId: 31 },
          echoCall(1, 31),
          { type: 'text', text: `Cut by the steer ${suffix}`, sourceRowId: 33 }
        ],
        { rowId: 31 }
      ),
      user(34, `change course ${suffix}`, ''),
      assistant(
        `1796608100.35-assistant-${suffix}`,
        [
          { type: 'text', text: 'Second echo.', sourceRowId: 35 },
          echoCall(2, 35),
          { type: 'text', text: answer, sourceRowId: 37 }
        ],
        { rowId: 35 }
      )
    ]
  }

  return [
    user(30, `run two echoes ${suffix}`, `user-${suffix}`),
    assistant(`assistant-stream-${suffix}-1`, [{ type: 'text', text: 'First echo.' }, echoCall(1)]),
    assistant(`assistant-stream-${suffix}-2`, [{ type: 'text', text: `Cut by the steer ${suffix}` }]),
    user(34, `change course ${suffix}`, `user-steer-${suffix}`),
    assistant(`assistant-stream-${suffix}-3`, [{ type: 'text', text: 'Second echo.' }, echoCall(2)]),
    assistant(`assistant-stream-${suffix}-4`, [{ type: 'text', text: answer }], {
      rowId: 37,
      turnRowIds: [30, 31, 32, 33, 34, 35, 36, 37],
      turnUserRowIds: [30, 34]
    })
  ]
}

const workFoldToggles = (container: HTMLElement) => [
  ...container.querySelectorAll<HTMLButtonElement>('[data-slot="aui_turn-work-summary"] [aria-expanded]')
]

const workFoldToggle = (container: HTMLElement) => workFoldToggles(container)[0]
const foldsOpen = (container: HTMLElement) =>
  workFoldToggles(container).map(toggle => toggle.getAttribute('aria-expanded'))

const turnRows = (container: HTMLElement) => [
  ...container.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')
]

describe('transcript row identity', () => {
  it('keeps every stored turn mounted when a slid newest page re-reads it under new renderer ids', async () => {
    // A remounted row is a new element with no remembered size: off screen it
    // drops to the contain-intrinsic-size placeholder, the transcript height
    // jumps, and the clamp reads as a scroll-up that stops the follow.
    const { container, rerender } = render(<Harness messages={storedTurns(0)} />)

    // The remount commit paints the newest turns and backfill mounts the older
    // ones on the next frames: compare identities once all four are in.
    await waitFor(() => expect(turnRows(container)).toHaveLength(4))

    const before = turnRows(container)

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

  it('rebinds a standalone answer when a page starts after its prompt and the live id retires', async () => {
    const answer = (id: string, text: string): ThreadMessage => ({
      id,
      role: 'assistant',
      content: [{ type: 'text', text }],
      status: { type: 'complete', reason: 'stop' },
      createdAt,
      metadata: assistantMeta({ rowId: 12 })
    })
    const { container, rerender } = render(<Harness messages={[answer('assistant-stream-s1', 'first paragraph')]} />)
    await waitFor(() => expect(container.textContent).toContain('first paragraph'))
    const [row] = turnRows(container)

    rerender(<Harness messages={[answer('stored-answer', 'complete answer')]} />)
    await waitFor(() => expect(container.textContent).toContain('complete answer'))
    expect(turnRows(container)[0]).toBe(row)
    expect(container.textContent).not.toContain('first paragraph')
  })

  it('keeps an inline image in place while rebinding the reply and its sibling to stored ids', async () => {
    const messages = (phase: 'live' | 'bound' | 'stored') => {
      const [prompt, answer] = settlingTurn(phase)
      const stored = phase === 'stored'

      return [
        prompt!,
        {
          ...answer!,
          content: [{ type: 'text', text: 'Above\n\n![chart](https://example.org/chart.png)\n\nBelow' }]
        },
        {
          ...answer!,
          id: stored ? 'stored-second' : 'live-second',
          metadata: assistantMeta(phase === 'live' ? {} : { rowId: 15 }),
          content: [{ type: 'text', text: stored ? 'Updated sibling' : 'Initial sibling' }]
        }
      ] as ThreadMessage[]
    }
    const { container, rerender } = render(<Harness isRunning messages={messages('live')} />)
    const image = await within(container).findByAltText('chart')
    const frame = image.closest<HTMLElement>('[data-slot="aui_markdown-image"]')!
    const size = frame.style.cssText
    Object.defineProperties(image, { naturalWidth: { value: 526 }, naturalHeight: { value: 292 } })
    fireEvent.load(image)
    rerender(<Harness messages={messages('bound')} />)
    await waitFor(() => expect(image.closest('[data-reply-row-id]')?.getAttribute('data-reply-row-id')).toBe('14'))
    rerender(<Harness messages={messages('stored')} />)
    const sibling = await within(container).findByText('Updated sibling')
    const chart = within(container).getByAltText('chart')
    expect(chart.closest('[data-message-id]')?.getAttribute('data-message-id')).toBe('1796608030.58-1-assistant')
    expect(sibling.closest('[data-message-id]')?.getAttribute('data-message-id')).toBe('stored-second')
    expect(container.textContent).not.toContain('Initial sibling')
    expect(chart.closest<HTMLElement>('[data-slot="aui_markdown-image"]')!.style.cssText).toBe(size)
    // The runtime must rebind. A genuinely new row with the same source gets warm geometry.
    const [prompt, answer] = messages('stored')
    const next = { ...answer!, id: 'next-answer', metadata: assistantMeta({ rowId: 16 }) } as ThreadMessage
    rerender(<Harness messages={[prompt!, next]} />)
    await waitFor(() => expect(container.querySelector('[data-message-id="next-answer"]')).not.toBeNull())
    expect(
      within(container).getByAltText('chart').closest<HTMLElement>('[data-slot="aui_markdown-image"]')!.style.cssText
    ).not.toBe(size)
  })

  it('keeps the frame until the last copy of an image leaves the bubble', async () => {
    const messages = (phase: 'live' | 'bound' | 'stored', second = false) => {
      const [prompt, answer] = settlingTurn(phase)
      const url = 'https://example.org/repeated.png'
      const text = `![first](${url})\n\nBelow${second ? `\n\n![second](${url})` : ''}`

      return [prompt!, { ...answer!, content: [{ type: 'text', text }] }] as ThreadMessage[]
    }
    const { container, rerender } = render(<Harness isRunning messages={messages('live', true)} />)
    const first = await within(container).findByAltText('first')
    const second = await within(container).findByAltText('second')
    const frame = (element: HTMLElement) => element.closest<HTMLElement>('[data-slot="aui_markdown-image"]')!
    const size = frame(first).style.cssText
    Object.defineProperties(first, { naturalWidth: { value: 526 }, naturalHeight: { value: 292 } })
    fireEvent.load(first)
    rerender(<Harness messages={messages('bound')} />)
    await waitFor(() => expect(second.isConnected).toBe(false))
    expect(first.isConnected).toBe(true)
    rerender(<Harness messages={messages('stored')} />)
    await waitFor(() => expect(first.isConnected).toBe(false))
    expect(frame(await within(container).findByAltText('first')).style.cssText).toBe(size)
  })

  it('keeps the final image frame when stored history folds earlier narration into the tool reply', async () => {
    const answer = 'Above\n\n![result](https://example.org/steered.png)\n\nBelow'
    const messages = (phase: 'settled' | 'stored') => steeredTurn(phase, 'image', answer)
    const { container, rerender } = render(<Harness messages={messages('settled')} />)
    const image = await within(container).findByAltText('result')
    const frame = (element: HTMLElement) => element.closest<HTMLElement>('[data-slot="aui_markdown-image"]')!
    const size = frame(image).style.cssText
    Object.defineProperties(image, { naturalWidth: { value: 526 }, naturalHeight: { value: 292 } })
    fireEvent.load(image)

    rerender(<Harness messages={messages('stored')} />)
    await waitFor(() => expect(image.isConnected).toBe(false))
    const stored = await within(container).findByAltText('result')
    expect(stored.closest('[data-message-id]')?.getAttribute('data-message-id')).toBe('1796608100.35-assistant-image')
    expect(frame(stored).style.cssText).toBe(size)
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

  it('rebuilds every row when one mounted Thread switches sessionKey to a session with the same row numbers', async () => {
    // Row ids are per profile database: both sessions can hold rows 13/14. A
    // fresh ledger that still derives the same `row:13` fallback key hands the
    // previous session's row to React as the same element.
    const settle = async () =>
      act(async () => {
        await new Promise<void>(resolve => window.setTimeout(resolve, 0))
      })

    const sessionTurn = (suffix: string): ThreadMessage[] => [
      {
        id: `1796608018.44-0-user-${suffix}`,
        role: 'user',
        content: [{ type: 'text', text: `prompt ${suffix}` }],
        attachments: [],
        createdAt,
        metadata: { custom: { rowId: 13 } }
      } as ThreadMessage,
      {
        id: `1796608030.58-1-assistant-${suffix}`,
        role: 'assistant',
        content: [{ type: 'text', text: `reply ${suffix}`, sourceRowId: 14 }],
        status: { type: 'complete', reason: 'stop' },
        createdAt,
        metadata: assistantMeta({ rowId: 14 })
      } as unknown as ThreadMessage
    ]

    const { container, rerender } = render(<Harness messages={sessionTurn('a')} sessionKey="session-a" />)
    await settle()
    const before = turnRows(container)
    expect(before.length).toBeGreaterThan(0)

    rerender(<Harness messages={sessionTurn('b')} sessionKey="session-b" />)
    await settle()
    const after = turnRows(container)

    expect(after).toHaveLength(before.length)
    expect(after.map((row, index) => row === before[index])).toEqual(before.map(() => false))
  })

  it('keeps a "Worked for" fold the reader opened open when the newest page re-reads the turn', async () => {
    // The re-read replaces every live bubble. The fold had keyed on the
    // response's first bubble, which no stored row stands for, and snapped shut.
    const settle = async () =>
      act(async () => {
        await new Promise<void>(resolve => window.setTimeout(resolve, 0))
      })

    const { container, rerender } = render(<Harness messages={steeredTurn('settled', 'reread')} />)
    await settle()

    expect(foldsOpen(container)).toEqual(['false', 'false'])
    fireEvent.click(workFoldToggle(container)!)
    expect(container.textContent).toContain('Ran echo 1')

    rerender(<Harness messages={steeredTurn('stored', 'reread')} />)
    await settle()

    // The answer the reader opened stays open; the steered answer stays as it was.
    // A closed line holds its notes too, never the turn's final message.
    expect(foldsOpen(container)).toEqual(['true', 'false'])
    expect(container.textContent).toContain('Ran echo 1')
    expect(container.textContent).not.toContain('Ran echo 2')
    expect(container.textContent).toContain('First echo.')
    expect(container.textContent).not.toContain('Second echo.')
    expect(container.textContent).toContain('Both echoes ran reread')
  })

  it('keeps a "Worked for" fold the reader opened open when the stored chat\'s runtime attaches', async () => {
    const settle = async () =>
      act(async () => {
        await new Promise<void>(resolve => window.setTimeout(resolve, 0))
      })

    $selectedStoredSessionId.set('stored-chat-1')
    const { container } = render(<Harness messages={steeredTurn('stored', 'attach')} />)
    await settle()

    fireEvent.click(workFoldToggle(container)!)
    expect(foldsOpen(container)).toEqual(['true', 'false'])

    await act(async () => {
      $activeSessionId.set('runtime-attached-1')
    })
    await settle()

    expect(foldsOpen(container)).toEqual(['true', 'false'])
    expect(container.textContent).toContain('First echo.')
    $activeSessionId.set(null)
    $selectedStoredSessionId.set(null)
  })

  it('clears the settle hold on user wheel cancel so backfill runs on the next frame', () => {
    const queue = new Map<number, FrameRequestCallback>()
    let nextId = 1

    vi.spyOn(window, 'requestAnimationFrame').mockImplementation(cb => {
      const id = nextId++
      queue.set(id, cb)

      return id
    })
    vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(id => {
      queue.delete(id)
    })

    const flushOneFrame = () => {
      const batch = [...queue.entries()]
      queue.clear()

      for (const [, cb] of batch) {
        cb(performance.now())
      }
    }

    const { container } = render(<Harness messages={storedTurns(0, 12)} />)
    const viewport = container.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!

    const initialRows = turnRows(container).length
    expect(initialRows).toBeLessThan(12)

    act(() => {
      fireEvent.wheel(viewport, { deltaY: -40 })
    })

    act(() => {
      flushOneFrame()
      flushOneFrame()
    })

    expect(turnRows(container).length).toBeGreaterThan(initialRows)
  })
})

it('reserves one line, not one row per call, for the folded work of an unrendered settled turn', async () => {
  const messages = storedTurns(0)
  const calls = Array.from({ length: 100 }, (_, n) => echoCall(n))
  messages[1] = { ...messages[1]!, content: [...calls, { type: 'text', text: 'All echoes ran.' }] } as ThreadMessage
  const { container } = render(<Harness messages={messages} />)
  await waitFor(() => expect(turnRows(container)).toHaveLength(4))

  // Prompt (2) and answer (2) as in the text-only turn below it, plus the "Worked for" line (1), at 75px each.
  const reserved = turnRows(container).map(row => row.style.getPropertyValue('contain-intrinsic-size'))
  expect(reserved.slice(0, 2)).toEqual(['auto 375px', 'auto 300px'])
})
