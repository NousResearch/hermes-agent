// The gap case: the agent is working, the composer's arc border is on and Stop
// is armed, but the tail bubble has settled — a sealed interim row, or a turn
// whose last message completed while the agent kept going. The transcript used
// to show nothing there, and the seconds went uncounted.
import { AssistantRuntimeProvider, type ThreadMessage } from '@assistant-ui/react'
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useRuntimeMessageRepository } from '@/app/chat/runtime-repository'
import { __resetElapsedTimerRegistryForTests } from '@/components/chat/activity-timer'
import type { ChatMessage } from '@/lib/chat-messages'
import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'
import {
  $finishingSessions,
  $thinkingSessions,
  setSessionFinishing,
  setSessionModelThinking
} from '@/store/provider-wait'
import { $showReasoning } from '@/store/reasoning-disclosure'
import { $activeSessionId, $busy, $messages, $turnStartedAt } from '@/store/session'
import { $draftingToolSessions, setSessionDraftingTool } from '@/store/tool-drafting'

import { stubThreadEnvironment, ThreadRuntime, userMessage } from '../test-utils'

import { Thread } from '.'
stubThreadEnvironment()

const createdAt = new Date('2026-05-01T00:00:00.000Z')
const sessionId = 'session-turn-gap'

function assistant(id: string, content: unknown[], running: boolean): ThreadMessage {
  return {
    id,
    role: 'assistant',
    content,
    status: running ? { type: 'running' } : { type: 'complete', reason: 'stop' },
    createdAt,
    metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
  } as unknown as ThreadMessage
}

const toolCall = (toolName: string, settled: boolean) => ({
  type: 'tool-call',
  toolCallId: `${toolName}-1`,
  toolName,
  args: {},
  ...(settled ? { result: 'ok' } : {})
})

const Harness = ({ messages }: { messages: ThreadMessage[] }) => (
  <ThreadRuntime messages={messages}>
    <Thread />
  </ThreadRuntime>
)

// Exercise the production conversion/adapter: reconnect may retire busy
// before a pending transcript row receives its terminal message.complete.
const RuntimeHarness = ({ messages }: { messages: ChatMessage[] }) => {
  const messageRepository = useRuntimeMessageRepository(messages)
  const runtime = useIncrementalExternalStoreRuntime({ messageRepository, isRunning: false, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

const timerText = (value: string) => screen.getAllByText((_, node) => node?.textContent === value)

describe('the turn timer covers the gaps, not just the streaming', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-01-01T00:00:00.000Z'))
    vi.spyOn(globalThis.document, 'hasFocus').mockReturnValue(true)
    __resetElapsedTimerRegistryForTests()
    $activeSessionId.set(sessionId)
    $messages.set([])
    $turnStartedAt.set(Date.now())
    $busy.set(true)
  })

  afterEach(() => {
    cleanup()
    $activeSessionId.set(null)
    $turnStartedAt.set(null)
    $busy.set(false)
    $draftingToolSessions.set({})
    $finishingSessions.set({})
    $thinkingSessions.set({})
    $showReasoning.set(true)
    __resetElapsedTimerRegistryForTests()
    vi.restoreAllMocks()
    vi.useRealTimers()
  })

  it('times a settled tail bubble while the session is still working', () => {
    // The sealed-bubble gap. Nothing is running at message level; the session
    // is busy, so the transcript owes the user a line and a count — measured
    // from the last thing the turn produced, not from when the row appeared.
    const { container } = render(
      <Harness
        messages={[userMessage('u1', 'do the thing'), assistant('a1', [{ type: 'text', text: 'On it.' }], false)]}
      />
    )

    act(() => vi.advanceTimersByTime(7_000))

    expect(container.querySelector('[data-slot="aui_turn-activity"]')).not.toBeNull()
    expect(timerText('7s').length).toBeGreaterThan(0)
  })

  it('times the gap between a finished tool call and the next thing', () => {
    const { container } = render(
      <Harness messages={[userMessage('u1', 'read it'), assistant('a1', [toolCall('read_file', true)], true)]} />
    )

    act(() => vi.advanceTimersByTime(9_000))

    expect(container.querySelector('[data-slot="aui_turn-activity"]')).not.toBeNull()
    expect(timerText('9s').length).toBeGreaterThan(0)
  })

  it('says what the wait is half a second after a tool finishes', () => {
    render(<Harness messages={[userMessage('u1', 'read it'), assistant('a1', [toolCall('read_file', true)], true)]} />)

    void act(() => vi.advanceTimersByTime(450))
    expect(screen.queryByText('Reviewing tool output')).toBeNull()

    void act(() => vi.advanceTimersByTime(100))
    expect(screen.getByText('Reviewing tool output')).toBeTruthy()
  })

  it('never flashes a row through a run of quick tool calls', async () => {
    // Finish-to-start gaps measured on a real gateway whose model answers in 80-400 ms.
    const gaps = [187, 255, 343, 443, 162, 303, 395]
    const call = (index: number, settled: boolean) => ({
      ...toolCall('terminal', settled),
      toolCallId: `call-${index}`
    })

    const run = (calls: number, settled: boolean) => (
      <Harness
        messages={[
          userMessage('u1', 'look around'),
          assistant(
            'a1',
            Array.from({ length: calls }, (_, index) => call(index, index < calls - 1 || settled)),
            true
          )
        ]}
      />
    )

    const { container, rerender } = render(run(1, false))
    const row = () => container.querySelector('[data-slot="aui_turn-activity"][data-state="active"]')
    const flashed: number[] = []

    for (const [index, gap] of gaps.entries()) {
      rerender(run(index + 1, false))
      await act(() => vi.advanceTimersByTimeAsync(40))
      rerender(run(index + 1, true))
      await act(() => vi.advanceTimersByTimeAsync(gap))

      if (row()) {
        flashed.push(gap)
      }
    }

    expect(flashed).toEqual([])

    // The run then really waits, and the row speaks.
    await act(() => vi.advanceTimersByTimeAsync(200))
    expect(row()?.textContent).toContain('Reviewing tool output')
  })

  it.each([
    ['terminal', 'Writing command…'],
    ['write_file', 'Preparing edit…'],
    ['web_search', 'Preparing search…'],
    ['mcp_custom_thing', 'Preparing tool call…']
  ])('says %s is being written, not running, until it starts', async (tool, label) => {
    const text = { type: 'text', text: 'On it.' }
    const user = userMessage('u1', 'do it')
    const { container, rerender } = render(<Harness messages={[user, assistant('a1', [text], true)]} />)
    const status = () => container.querySelector('[data-slot="aui_turn-activity"]')

    act(() => setSessionDraftingTool(sessionId, tool))
    await act(() => vi.advanceTimersByTimeAsync(300))
    expect(status()?.getAttribute('aria-label')).toBe(label)
    expect(container.textContent).not.toMatch(/Running|Editing|Searching|Using/)

    act(() => setSessionDraftingTool(sessionId, ''))
    rerender(<Harness messages={[user, assistant('a1', [text, toolCall(tool, false)], true)]} />)
    await act(() => vi.advanceTimersByTimeAsync(300))
    expect(container.textContent).not.toContain(label)
  })

  it('keeps the longer pause after text, where an ending turn would flash a row', () => {
    const { container } = render(
      <Harness messages={[userMessage('u1', 'hi'), assistant('a1', [{ type: 'text', text: 'Done.' }], true)]} />
    )

    void act(() => vi.advanceTimersByTime(1_900))
    expect(container.querySelector('[data-slot="aui_turn-activity"]')).toBeNull()

    void act(() => vi.advanceTimersByTime(200))
    expect(container.querySelector('[data-slot="aui_turn-activity"]')).not.toBeNull()
  })

  it('says it is finishing up, not continuing, once the model has answered', () => {
    const answered = [userMessage('u1', 'hi'), assistant('a1', [{ type: 'text', text: 'Done.' }], true)]
    const { container } = render(<Harness messages={answered} />)
    const status = () => container.querySelector('[data-slot="aui_turn-activity"]')

    // An older gateway never says so: its wait reads as it always has.
    void act(() => vi.advanceTimersByTime(2_100))
    const row = status()
    expect(row?.getAttribute('aria-label')).toBe('Continuing…')

    act(() => setSessionFinishing(sessionId, true))
    expect(row?.getAttribute('aria-label')).toBe('Finishing up')
    expect(status()).toBe(row)
    // Only the words change: the session still counts as working.
    expect($busy.get()).toBe(true)

    // However long a hook takes, the wait is not the model's.
    void act(() => vi.advanceTimersByTime(60_000))
    expect(row?.getAttribute('aria-label')).toBe('Finishing up')
    expect(row?.hasAttribute('data-prolonged')).toBe(false)
  })

  // Nothing of the reply is on screen yet: it was not streamed, or only thought with the thinking hidden.
  it.each([
    ['an empty reply', []],
    ['a reply that only holds hidden thinking', [{ type: 'reasoning', text: 'hmm' }]]
  ])('says it is finishing up under %s', (_, content) => {
    $showReasoning.set(false)
    const { container } = render(<Harness messages={[userMessage('u1', 'hi'), assistant('a1', content, true)]} />)
    const label = () => container.querySelector('[data-slot="aui_response-loading"]')?.getAttribute('aria-label')
    const waiting = label()
    expect(waiting).toBeTruthy()

    // Another chat finishing says nothing about this one.
    act(() => setSessionFinishing('another-session', true))
    expect(label()).toBe(waiting)

    act(() => setSessionModelThinking(sessionId, true))
    act(() => setSessionFinishing(sessionId, true))
    expect(label()).toBe('Finishing up')

    void act(() => vi.advanceTimersByTime(60_000))
    expect(label()).toBe('Finishing up')
    expect(container.querySelector('[data-slot="aui_response-loading"]')?.hasAttribute('data-prolonged')).toBe(false)

    // The next turn waits on the model again.
    act(() => setSessionModelThinking(sessionId, false))
    act(() => setSessionFinishing(sessionId, false))
    expect(label()).not.toBe('Finishing up')
  })

  it('seats the live row as the tool card’s direct next sibling', async () => {
    // The portal inset keys off `[data-tool-group]/[data-tool-row] +` at the
    // message-content level. Parts renders its ranges as bare children (no
    // wrapper) and AssistantStatusSlot sits after MESSAGE_PARTS, so the tool
    // wrapper must be that row's previous sibling for the 1rem inset to reach
    // it — a wrapper here would silently kill the selector.
    const { container } = render(
      <Harness messages={[userMessage('u1', 'read it'), assistant('a1', [toolCall('read_file', true)], true)]} />
    )

    await act(() => vi.advanceTimersByTime(9_000))

    expect(
      container.querySelector(
        '[data-slot="aui_assistant-message-content"] > :is([data-tool-group], [data-tool-row]) + [data-slot="aui_turn-activity"]'
      )
    ).not.toBeNull()
  })

  it('stays silent under a tool call still in flight — that row has its own timer', () => {
    const { container } = render(
      <Harness messages={[userMessage('u1', 'run it'), assistant('a1', [toolCall('terminal', false)], true)]} />
    )

    act(() => vi.advanceTimersByTime(9_000))

    expect(container.querySelector('[data-slot="aui_turn-activity"]')).toBeNull()
  })

  it('stops when the session stops working', () => {
    $busy.set(false)

    const { container } = render(
      <Harness
        messages={[userMessage('u1', 'do the thing'), assistant('a1', [{ type: 'text', text: 'Done.' }], false)]}
      />
    )

    act(() => vi.advanceTimersByTime(7_000))

    expect(container.querySelector('[data-slot="aui_turn-activity"]')).toBeNull()
  })

  it('keeps one live region across working/idle flips so screen readers do not re-announce it', () => {
    const { container } = render(
      <Harness
        messages={[userMessage('u1', 'do the thing'), assistant('a1', [{ type: 'text', text: 'On it.' }], false)]}
      />
    )

    act(() => vi.advanceTimersByTime(7_000))
    const row = container.querySelector<HTMLElement>('[data-slot="aui_turn-activity"]')
    expect(row?.dataset.state).toBe('active')
    // The ticking timer must not feed the live region.
    const hidden = [...(row?.querySelectorAll('[aria-hidden="true"]') ?? [])].map(n => n.textContent)
    expect(hidden.some(text => /\d+s/.test(text ?? ''))).toBe(true)

    act(() => $busy.set(false))
    // Idle: same node, still an exposed live region — visually hidden via
    // sr-only, never display:none / [hidden], which would drop it from the
    // accessibility tree and re-announce on the next flip.
    expect(container.querySelector('[data-slot="aui_turn-activity"]')).toBe(row)
    expect(row?.dataset.state).toBe('idle')
    expect(row?.hidden).toBe(false)
    expect(row?.classList.contains('hidden')).toBe(false)
    expect(row?.getAttribute('aria-live')).toBe('polite')
    expect(row?.textContent).toBe('')
    expect(row?.getAttribute('aria-label')).toBeFalsy()

    act(() => $busy.set(true))
    act(() => vi.advanceTimersByTime(7_000))
    expect(container.querySelector('[data-slot="aui_turn-activity"][data-state="active"]')).toBe(row)
  })

  it('does not revive a tail timer from a pending row after the session retires its busy claim', () => {
    $busy.set(false)
    $turnStartedAt.set(null)

    const messages: ChatMessage[] = [
      { id: 'u1', role: 'user', parts: [{ type: 'text', text: 'do the thing' }] },
      { id: 'a1', role: 'assistant', parts: [{ type: 'text', text: 'Done.' }], pending: true }
    ]

    const { container } = render(<RuntimeHarness messages={messages} />)

    act(() => vi.advanceTimersByTime(7_000))

    expect(container.querySelector('[data-slot="aui_turn-activity"]')).toBeNull()
  })

  it('still narrates a pending first bubble before the session busy flush arrives', () => {
    $busy.set(false)
    // Submit has armed the turn clock; the non-critical busy=true view flush
    // can trail the first streamed message by a frame.

    const messages: ChatMessage[] = [
      { id: 'u1', role: 'user', parts: [{ type: 'text', text: 'do the thing' }] },
      { id: 'a1', role: 'assistant', parts: [{ type: 'text', text: 'Working.' }], pending: true }
    ]

    const { container } = render(<RuntimeHarness messages={messages} />)

    act(() => vi.advanceTimersByTime(7_000))

    expect(container.querySelector('[data-slot="aui_turn-activity"]')).not.toBeNull()
  })
})
