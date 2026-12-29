// @vitest-environment jsdom
import { AssistantRuntimeProvider, type ThreadMessage, useAuiState } from '@assistant-ui/react'
import { act, cleanup, render } from '@testing-library/react'
import { memo, useState } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { useRuntimeMessageRepository } from '@/app/chat/runtime-repository'
import { type ChatMessage } from '@/lib/chat-messages'
import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'

import { SettledTurnAuiGate } from './turn-aui-gate'

afterEach(cleanup)

const TURN1_IDS = ['u1', 'a1'] as const
const TURN2_IDS = ['u2', 'a2'] as const

const msg = (id: string, role: ChatMessage['role'], text: string, pending = false): ChatMessage => ({
  id,
  role,
  parts: [{ type: 'text', text }],
  ...(pending ? { pending: true } : {})
})

const Probe = memo(function Probe({
  id,
  label,
  onSelect
}: {
  /** Absent: the thread's last message. */
  id?: string
  label: string
  onSelect: (label: string) => void
}) {
  const text = useAuiState(s => {
    onSelect(label)
    const found = id ? s.thread.messages.find(m => m.id === id) : s.thread.messages.at(-1)
    const first = found?.content[0]

    return first && first.type === 'text' ? first.text : ''
  })

  return <span data-probe={label}>{text}</span>
})

let renameTurn: (ids: readonly string[]) => void

/** A turn whose ids change by themselves: nothing else renders, and the runtime sends no update of its own. */
function RenamedTurn({ onSelect }: { onSelect: (label: string) => void }) {
  const [ids, setIds] = useState<readonly string[]>(TURN1_IDS)
  renameTurn = setIds

  return (
    <SettledTurnAuiGate ids={ids}>
      <Probe label="renamed" onSelect={onSelect} />
    </SettledTurnAuiGate>
  )
}

function Harness({
  isRunning,
  messages,
  onSelect,
  turn1Ids = TURN1_IDS
}: {
  isRunning: boolean
  messages: ChatMessage[]
  turn1Ids?: readonly string[]
  onSelect: (label: string) => void
}) {
  const messageRepository = useRuntimeMessageRepository(messages)
  const runtime = useIncrementalExternalStoreRuntime<ThreadMessage>({
    messageRepository,
    isRunning,
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Probe id="a2" label="raw" onSelect={onSelect} />
      <SettledTurnAuiGate ids={turn1Ids}>
        <Probe id={turn1Ids[1]!} label="a1" onSelect={onSelect} />
      </SettledTurnAuiGate>
      <RenamedTurn onSelect={onSelect} />
      <SettledTurnAuiGate ids={TURN2_IDS}>
        <Probe id="a2" label="a2" onSelect={onSelect} />
      </SettledTurnAuiGate>
    </AssistantRuntimeProvider>
  )
}

describe('SettledTurnAuiGate', () => {
  it('skips settled turn selectors on pure tail text deltas and broadcasts on settlement or edits', async () => {
    const counts = { a1: 0, a2: 0, raw: 0 }
    const onSelect = (label: string) => {
      counts[label as keyof typeof counts] += 1
    }

    const u1 = msg('u1', 'user', 'q1')
    const a1 = msg('a1', 'assistant', 'settled-1')
    const u2 = msg('u2', 'user', 'q2')
    const a2Initial = msg('a2', 'assistant', 'tok0', true)

    const { container, rerender } = render(<Harness isRunning messages={[u1, a1, u2, a2Initial]} onSelect={onSelect} />)
    await act(async () => {})
    expect(container.querySelector('[data-probe="a1"]')?.textContent).toBe('settled-1')
    expect(container.querySelector('[data-probe="a2"]')?.textContent).toBe('tok0')

    counts.a1 = 0
    counts.a2 = 0
    counts.raw = 0

    for (let i = 1; i <= 5; i += 1) {
      const nextA2 = msg('a2', 'assistant', `tok0${' x'.repeat(i)}`, true)
      await act(async () => {
        rerender(<Harness isRunning messages={[u1, a1, u2, nextA2]} onSelect={onSelect} />)
      })
    }

    expect(container.querySelector('[data-probe="raw"]')?.textContent).toBe('tok0 x x x x x')
    expect(container.querySelector('[data-probe="a2"]')?.textContent).toBe('tok0 x x x x x')
    expect(counts.a2).toBeGreaterThanOrEqual(5)
    expect(counts.a1).toBe(0)

    // Adding a part to the tail message must broadcast to all turns
    counts.a1 = 0
    const multiPartA2: ChatMessage = {
      id: 'a2',
      role: 'assistant',
      pending: true,
      parts: [
        { type: 'text', text: 'tok0 x x x x x' },
        {
          type: 'tool-call',
          toolCallId: 'tc-1',
          toolName: 'terminal',
          args: { command: 'ls' },
          argsText: '{"command":"ls"}'
        }
      ] as ChatMessage['parts']
    }
    await act(async () => {
      rerender(<Harness isRunning messages={[u1, a1, u2, multiPartA2]} onSelect={onSelect} />)
    })
    expect(counts.a1).toBeGreaterThan(0)

    // Metadata change on the tail message (e.g. completedAt) must broadcast
    counts.a1 = 0
    const metaChangedA2: ChatMessage = {
      ...multiPartA2,
      completedAt: 1_700_000_001
    }
    await act(async () => {
      rerender(<Harness isRunning messages={[u1, a1, u2, metaChangedA2]} onSelect={onSelect} />)
    })
    expect(counts.a1).toBeGreaterThan(0)

    // Editing a prefix message must immediately wake the settled turn
    counts.a1 = 0
    const editedA1 = msg('a1', 'assistant', 'edited-1')
    await act(async () => {
      rerender(<Harness isRunning messages={[u1, editedA1, u2, a2Initial]} onSelect={onSelect} />)
    })
    expect(container.querySelector('[data-probe="a1"]')?.textContent).toBe('edited-1')
    expect(counts.a1).toBeGreaterThan(0)

    // Settlement must broadcast to all turns
    counts.a1 = 0
    const settledA2 = msg('a2', 'assistant', 'done', false)
    await act(async () => {
      rerender(<Harness isRunning={false} messages={[u1, editedA1, u2, settledA2]} onSelect={onSelect} />)
    })
    expect(counts.a1).toBeGreaterThan(0)
  })

  it('leaves a turn asleep once the thread holds none of its messages, and catches it up under a new id', async () => {
    const counts = { a1: 0, a2: 0, raw: 0 }
    const onSelect = (label: string) => void (counts[label as keyof typeof counts] += 1)
    const chat = [
      msg('u1', 'user', 'q1'),
      msg('a1', 'assistant', 'one'),
      msg('u2', 'user', 'q2'),
      msg('a2', 'assistant', 'two')
    ]
    const { container, rerender } = render(<Harness isRunning={false} messages={chat} onSelect={onSelect} />)
    await act(async () => {})
    counts.a1 = 0
    counts.a2 = 0

    // Another chat takes over the thread while the old turns are still mounted.
    const other = [msg('u9', 'user', 'q9'), msg('a9', 'assistant', 'nine')]
    await act(async () => rerender(<Harness isRunning={false} messages={other} onSelect={onSelect} />))
    expect(counts.raw).toBeGreaterThan(0)
    expect(counts.a1).toBe(0)
    expect(counts.a2).toBe(0)

    // A surviving turn whose messages were renamed reads the thread again, woken by nothing but its new ids.
    const renamed = () => container.querySelector('[data-probe="renamed"]')?.textContent
    expect(renamed()).toBe('two')
    await act(async () => renameTurn(['u9', 'a9']))
    expect(renamed()).toBe('nine')

    await act(async () =>
      rerender(<Harness isRunning={false} messages={other} onSelect={onSelect} turn1Ids={['u9', 'a9']} />)
    )
    expect(container.querySelector('[data-probe="a1"]')?.textContent).toBe('nine')

    // Switching back wakes the turns the thread holds again.
    await act(async () => rerender(<Harness isRunning={false} messages={chat} onSelect={onSelect} />))
    expect(container.querySelector('[data-probe="a1"]')?.textContent).toBe('one')
    expect(container.querySelector('[data-probe="a2"]')?.textContent).toBe('two')
  })
})
