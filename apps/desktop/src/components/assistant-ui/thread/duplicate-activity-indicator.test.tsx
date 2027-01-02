// Loading and activity indicators mount only on the thread's last message.
// The tail-only gate from ba756333 keeps non-tail running bubbles silent,
// including assistants followed only by a user or system row. The optimistic
// placeholder flow renders exactly one status row. These contracts pin the
// duplicate-indicator regression tracked in #68634.
import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PRIMARY_SESSION_VIEW, type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { __resetElapsedTimerRegistryForTests } from '@/components/chat/activity-timer'
import { en } from '@/i18n/en'
import { setSessionCompacting } from '@/store/compaction'
import { endReplyPause, markReplyPaused } from '@/store/paused-replies'
import { clearAllPrompts, setApprovalRequest } from '@/store/prompts'
import { $activeSessionId, $busy, $currentModel, $selectedStoredSessionId, $turnStartedAt } from '@/store/session'

import { stubThreadEnvironment, stubThreadViewportSize, userMessage } from '../test-utils'

import { Thread } from '.'

// Layout/observer stubs mirrored from streaming.test.tsx. jsdom has no
// ResizeObserver, rAF, or real layout, and the Thread scroll container needs
// non-zero dimensions to mount without throwing.
stubThreadEnvironment()

stubThreadViewportSize()

const createdAt = new Date('2026-05-01T00:00:00.000Z')
const sessionId = 'session-68634'

// This shape mirrors the `/steer` note appended by appendSessionTextMessage
// in apps/desktop/src/app/session/hooks/use-prompt-actions/index.ts.
function systemMessage(id: string, text: string): ThreadMessage {
  return {
    id,
    role: 'system',
    content: [{ type: 'text', text }],
    createdAt,
    metadata: { custom: {} }
  } as ThreadMessage
}

function runningAssistantMessage(id: string, text: string): ThreadMessage {
  return {
    id,
    role: 'assistant',
    content: [{ type: 'text', text }],
    status: { type: 'running' },
    createdAt,
    metadata: {
      unstable_state: null,
      unstable_annotations: [],
      unstable_data: [],
      steps: [],
      custom: {}
    }
  } as ThreadMessage
}

function Harness({
  messages,
  isRunning = false,
  view = PRIMARY_SESSION_VIEW
}: {
  messages: ThreadMessage[]
  isRunning?: boolean
  view?: SessionView
}) {
  // The runtime adapter is idle to avoid auto-appending a placeholder to
  // trailing user/system rows. The session's busy claim independently owns
  // whether the tail activity row may render.
  // Passing isRunning: true makes useExternalStoreRuntime auto-append a
  // synthetic empty trailing assistant placeholder whenever the last message
  // is not already a running assistant, such as the trailing user prompt
  // cases below. That is the real production flow. The isRunning:true tests
  // prove that the placeholder is treated as the tail and renders its own
  // loading row while the real bubble's activity row stays silent.
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages,
    isRunning,
    onNew: async () => {}
  })

  return (
    <SessionViewProvider value={view}>
      <AssistantRuntimeProvider runtime={runtime}>
        <Thread />
      </AssistantRuntimeProvider>
    </SessionViewProvider>
  )
}

// A settled tail whose turn edited db.py: once the turn is done it ends on Review.
function settledEdit(): ThreadMessage {
  return {
    ...runningAssistantMessage('edit', ''),
    status: { type: 'complete', reason: 'stop' },
    content: [
      {
        type: 'tool-call',
        toolCallId: 'edit-file',
        toolName: 'patch',
        args: { path: 'db.py' },
        argsText: '{"path":"db.py"}',
        result: { diff: '@@ -0,0 +1 @@\n+enabled = True' }
      },
      { type: 'text', text: 'Checking the result.' }
    ]
  } as ThreadMessage
}

describe('TurnActivityIndicator tail gating (#68634)', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-01-01T00:00:00.000Z'))
    __resetElapsedTimerRegistryForTests()
    $activeSessionId.set(sessionId)
    $turnStartedAt.set(Date.now())
    setSessionCompacting(sessionId, true)
  })

  afterEach(() => {
    cleanup()
    clearAllPrompts(sessionId)
    setSessionCompacting(sessionId, false)
    $busy.set(false)
    $activeSessionId.set(null)
    $turnStartedAt.set(null)
    __resetElapsedTimerRegistryForTests()
    vi.useRealTimers()
  })

  it('keeps the compaction indicator visible above a still-running tool', () => {
    $busy.set(true)
    const toolTail = {
      ...runningAssistantMessage('assistant-1', ''),
      content: [{ type: 'tool-call', toolCallId: 'terminal-1', toolName: 'terminal', args: {}, argsText: '{}' }]
    } as ThreadMessage

    render(<Harness messages={[userMessage('user-1', 'Keep going'), toolTail]} />)
    expect(screen.getAllByRole('status', { name: 'Summarizing thread' })).toHaveLength(1)
  })

  it('gives compaction precedence over a stale awaiting-input card', () => {
    $busy.set(true)
    setApprovalRequest({ command: 'npm test', description: 'run tests', requestId: 'approval-1', sessionId })

    render(
      <Harness messages={[userMessage('user-1', 'Keep going'), runningAssistantMessage('assistant-1', 'Working')]} />
    )
    expect(screen.getAllByRole('status', { name: 'Summarizing thread' })).toHaveLength(1)
  })

  it('waits for the session to finish before offering Review on a settled tail', () => {
    $busy.set(true)
    render(<Harness messages={[settledEdit()]} />)

    expect(screen.getByRole('status', { name: 'Summarizing thread' })).toBeTruthy()
    expect(screen.queryByText('Review')).toBeNull()

    act(() => $busy.set(false))
    expect(screen.getByText('Review')).toBeTruthy()
  })

  it('renders exactly one indicator, on the later bubble, when two assistant bubbles are running with content', () => {
    $busy.set(true)

    const { container } = render(
      <Harness
        messages={[
          userMessage('user-1', 'Summarize this thread for me'),
          runningAssistantMessage('assistant-1', 'Working on it'),
          userMessage('user-2', 'hola?'),
          runningAssistantMessage('assistant-2', 'On it too')
        ]}
      />
    )

    act(() => {
      vi.advanceTimersByTime(5_000)
    })

    const indicators = screen.getAllByRole('status', { name: 'Summarizing thread' })
    expect(indicators.length).toBe(1)

    const roots = container.querySelectorAll('[data-slot="aui_assistant-message-root"]')
    expect(roots.length).toBe(2)
    // The second assistant root is also the thread's any-role tail.
    expect(roots[0]?.querySelector('[data-slot="aui_turn-activity"]')).toBeNull()
    expect(roots[1]?.querySelector('[data-slot="aui_turn-activity"]')).not.toBeNull()
  })

  it('keeps a running assistant silent when a queued user prompt trails it and the runtime is idle', () => {
    const { container } = render(
      <Harness
        messages={[
          userMessage('user-1', 'Summarize this thread for me'),
          runningAssistantMessage('assistant-1', 'Working on it'),
          userMessage('user-2', 'hola?')
        ]}
      />
    )

    act(() => {
      vi.advanceTimersByTime(5_000)
    })

    expect(container.querySelector('[data-slot="aui_response-loading"]')).toBeNull()
    expect(container.querySelector('[data-slot="aui_turn-activity"]')).toBeNull()
  })

  it('keeps a running assistant silent when a steer system note trails it and the runtime is idle', () => {
    const { container } = render(
      <Harness
        messages={[
          userMessage('user-1', 'Summarize this thread for me'),
          runningAssistantMessage('assistant-1', 'Working on it'),
          systemMessage('system-steer-1', 'steer:focus on the errors')
        ]}
      />
    )

    act(() => {
      vi.advanceTimersByTime(5_000)
    })

    expect(container.querySelector('[data-slot="aui_response-loading"]')).toBeNull()
    expect(container.querySelector('[data-slot="aui_turn-activity"]')).toBeNull()
  })

  // In the production flow, isRunning: true with a trailing queued user prompt
  // makes the runtime append an empty optimistic assistant placeholder after
  // the real running bubble. The placeholder renders ResponseLoadingIndicator.
  // During compaction, that row carries the same accessible label as the stall
  // indicator. The real non-tail bubble must remain silent so there is exactly
  // one status row.
  it('still renders the indicator when the runtime appends an optimistic placeholder (isRunning:true)', () => {
    render(
      <Harness
        isRunning
        messages={[
          userMessage('user-1', 'Summarize this thread for me'),
          runningAssistantMessage('assistant-1', 'Working on it'),
          userMessage('user-2', 'hola?')
        ]}
      />
    )

    act(() => {
      vi.advanceTimersByTime(5_000)
    })

    const indicators = screen.getAllByRole('status', { name: 'Summarizing thread' })
    expect(indicators.length).toBe(1)
    // The surviving row belongs to the placeholder, while the real running
    // bubble's stall row stays silent.
    expect(document.querySelectorAll('[data-slot="aui_response-loading"]').length).toBe(1)
    expect(document.querySelectorAll('[data-slot="aui_turn-activity"]').length).toBe(0)
  })

  // Outside compaction, the placeholder uses the plain loading label and the
  // real bubble's stall row must remain silent after the stall threshold.
  it('keeps a single status row for the placeholder outside compaction (isRunning:true)', () => {
    setSessionCompacting(sessionId, false)

    render(
      <Harness
        isRunning
        messages={[
          userMessage('user-1', 'Summarize this thread for me'),
          runningAssistantMessage('assistant-1', 'Working on it'),
          userMessage('user-2', 'hola?')
        ]}
      />
    )

    act(() => {
      vi.advanceTimersByTime(5_000)
    })

    expect(document.querySelectorAll('[data-slot="aui_response-loading"]').length).toBe(1)
    expect(document.querySelectorAll('[data-slot="aui_turn-activity"]').length).toBe(0)
  })
})

// A row landing under a working reply (a review note, a steer, the user's next message) makes the runtime
// append an empty reply under it. That reply's row must not claim the model is slow while a tool runs above.
describe('wait row under a running tool', () => {
  const SLOW = 'Waiting for Opus 4.6 · taking longer than usual'
  const REVIEW = systemMessage('review-1', "review:Self-improvement review: Skill 'demo' patched")

  const toolReply = (result?: string, status = 'running', interim = false): ThreadMessage =>
    ({
      ...runningAssistantMessage('assistant-1', ''),
      status: status === 'running' ? { type: 'running' } : { type: 'complete', reason: 'stop' },
      metadata: { ...runningAssistantMessage('assistant-1', '').metadata, custom: interim ? { interim } : {} },
      content: [
        { type: 'text', text: 'Running the tests.' },
        {
          type: 'tool-call',
          toolCallId: 'c1',
          toolName: 'terminal',
          args: {},
          argsText: '{}',
          ...(result && { completedAt: Date.now() / 1000, result })
        }
      ]
    }) as ThreadMessage

  const chat = (reply: ThreadMessage, below: ThreadMessage) => (
    <Harness isRunning messages={[userMessage('user-1', 'Fix it'), reply, below]} />
  )

  // The wait rows only: the running tool's own spinner is a status too.
  const waits = () =>
    [
      ...globalThis.document.querySelectorAll(
        '[data-slot="aui_response-loading"], [data-state="active"][data-slot="aui_turn-activity"]'
      )
    ].map(row => row.getAttribute('aria-label'))

  // Async: the runtime publishes a changed message in a microtask.
  const wait = (seconds: number) => act(() => vi.advanceTimersByTimeAsync(seconds * 1000))

  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-01-01T00:00:00.000Z'))
    __resetElapsedTimerRegistryForTests()
    $activeSessionId.set(sessionId)
    $currentModel.set('anthropic/claude-opus-4.6')
    $turnStartedAt.set(Date.now() - 1_680_000)
    vi.spyOn(globalThis.document, 'hasFocus').mockReturnValue(true)
    $busy.set(true)
  })

  afterEach(() => {
    cleanup()
    setSessionCompacting(sessionId, false)
    $busy.set(false)
    $currentModel.set('')
    vi.restoreAllMocks()
    $activeSessionId.set(null)
    $turnStartedAt.set(null)
    __resetElapsedTimerRegistryForTests()
    vi.useRealTimers()
  })

  it.each([
    ['a review note', REVIEW, 'Reviewing tool output'],
    ['a message sent mid-turn', userMessage('user-2', 'also check lint'), 'Waiting for Opus 4.6']
  ])('stays silent over %s, then times the wait from the result', async (_, below, next) => {
    const view = render(chat(toolReply(), below))
    await wait(260)
    expect(waits()).toEqual([])

    view.rerender(chat(toolReply('ok'), below))
    await wait(3)
    expect(waits()).toEqual([next])

    await wait(60)
    expect(waits()).toEqual([SLOW])
  })

  it.each([
    ['a review note', REVIEW],
    ['a message sent mid-turn', userMessage('user-2', 'also check lint')]
  ])('shows compaction over a running tool under %s, then clears without a duplicate', async (_, below) => {
    render(chat(toolReply(), below))
    await wait(1)
    expect(waits()).toEqual([])

    act(() => setSessionCompacting(sessionId, true))
    expect(waits()).toEqual(['Summarizing thread'])

    act(() => setSessionCompacting(sessionId, false))
    expect(waits()).toEqual([])
  })

  it('times a steered turn from its last result, not from the start of the turn', async () => {
    const steer = systemMessage('steer-1', 'steer:focus on the errors')
    const view = render(chat(toolReply(undefined, 'running', true), steer))
    await wait(60)
    expect(waits()).toEqual([])

    view.rerender(chat(toolReply('ok', 'complete', true), steer))
    await wait(3)
    expect(waits()).toEqual(['Reviewing tool output'])
  })

  it('keeps the plain wait when the note came after a finished reply', async () => {
    $turnStartedAt.set(Date.now())
    render(chat(toolReply('ok', 'complete'), REVIEW))
    expect(waits()).toEqual(['Waiting for Opus 4.6'])
    await wait(45)
    expect(waits()).toEqual([SLOW])
  })
})

// Review waits until THIS surface's turn is really over. The edit itself stays
// in the transcript throughout: only the closing Review card is held back.
describe('Review on a settled tail', () => {
  const review = () => screen.queryByText(en.assistant.thread.reviewChanges)
  // The patch call's own transcript row, apart from the Review card's file list.
  const editRow = (root: HTMLElement) => root.querySelector('[data-slot="tool-title"]')

  afterEach(() => {
    cleanup()
    endReplyPause(sessionId)
    $busy.set(false)
    $selectedStoredSessionId.set(null)
  })

  it("follows a tile's own busy state, not the primary chat's", () => {
    const $tileBusy = atom(true)
    const tile: SessionView = { ...PRIMARY_SESSION_VIEW, kind: 'tile', $busy: $tileBusy, $cwd: atom('/work') }
    // The primary chat is idle while the tile works: the tile must still hold Review back.
    $busy.set(false)
    const { container } = render(<Harness messages={[settledEdit()]} view={tile} />)

    expect(review()).toBeNull()
    expect(editRow(container)).toBeTruthy()

    // And the reverse: a busy primary chat does not hold back an idle tile.
    act(() => {
      $busy.set(true)
      $tileBusy.set(false)
    })
    expect(review()).toBeTruthy()
    expect(editRow(container)).toBeTruthy()
  })

  it('waits out a reply paused for an automatic continuation, then returns', () => {
    $selectedStoredSessionId.set(sessionId)
    markReplyPaused(sessionId)
    const { container } = render(<Harness messages={[settledEdit()]} />)

    expect(screen.getByText(en.assistant.thread.responseContinuing)).toBeTruthy()
    expect(review()).toBeNull()
    expect(editRow(container)).toBeTruthy()

    // A pause that is never continued ends at its cap: the reply is done, Review is back.
    act(() => endReplyPause(sessionId))
    expect(review()).toBeTruthy()
    expect(editRow(container)).toBeTruthy()
  })
})
