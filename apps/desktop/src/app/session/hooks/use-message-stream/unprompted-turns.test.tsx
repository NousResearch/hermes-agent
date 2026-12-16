import type { GatewayEvent } from '@hermes/shared'
// A turn the gateway starts on its own (a cron job's output, another bot's message) arrives as a bare
// message.start: its prompt row is stored (display_kind=internal_notification) but never painted live.
// Back-to-back such turns therefore land in one response on screen, and a later turn's tool call used to
// fold every earlier turn's answer away under "Worked for" until the chat was reloaded. Each answer has
// to stay painted, live and after a reload, while a real turn's own work still folds.
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { stubThreadEnvironment, ThreadRuntime } from '@/components/assistant-ui/test-utils'
import { Thread } from '@/components/assistant-ui/thread'
import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import { coalesceToolOnlyAssistants, createToolMergeCache, toRuntimeMessage } from '@/lib/chat-runtime'
import type { SessionMessage } from '@/types/hermes'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'
import { STREAM_DELTA_FLUSH_MS } from './utils'

const SID = 'unprompted-turns-session'
const CRON = '[Cronjob "watcher" output — scheduled job, not the user.]\n\nJOB-OUTPUT'

const ANSWERS = ['ALPHA job one finished', 'BRAVO four decisions for you', 'CHARLIE checked the job']

let stream: MessageStreamHarness

const emit = async (type: GatewayEvent['type'], payload: Record<string, unknown> = {}) => {
  act(() => stream.handleEvent({ payload, session_id: SID, type } as GatewayEvent))
  await act(async () => {
    await vi.advanceTimersByTimeAsync(STREAM_DELTA_FLUSH_MS)
  })
}

const answer = async (text: string) => {
  await emit('message.delta', { text })
  await emit('message.complete', { text })
}

const tool = async (id: string) => {
  await emit('tool.start', { args: { command: 'ls' }, name: 'terminal', tool_id: id })
  await emit('tool.complete', { name: 'terminal', result: 'ok', tool_id: id })
}

const setMessages = (messages: ChatMessage[]) =>
  act(() => {
    stream.states.set(SID, { ...stream.state(), messages })
  })

const opening: SessionMessage[] = [
  { id: 1, role: 'user', content: 'Watch the jobs.', timestamp: 1 },
  { id: 2, role: 'assistant', content: 'Watching.', timestamp: 2 }
]

// The same three turns as stored: each behind its hidden prompt row.
const stored: SessionMessage[] = [
  ...opening,
  { id: 3, role: 'user', content: CRON, display_kind: 'internal_notification', timestamp: 3 },
  { id: 4, role: 'assistant', content: ANSWERS[0], timestamp: 4 },
  { id: 5, role: 'user', content: CRON, display_kind: 'internal_notification', timestamp: 5 },
  { id: 6, role: 'assistant', content: ANSWERS[1], timestamp: 6 },
  { id: 7, role: 'user', content: CRON, display_kind: 'internal_notification', timestamp: 7 },
  {
    id: 8,
    role: 'assistant',
    content: '',
    timestamp: 8,
    tool_calls: [{ id: 'c1', type: 'function', function: { name: 'terminal', arguments: '{"command":"ls"}' } }]
  },
  { id: 9, role: 'tool', content: 'ok', tool_call_id: 'c1', timestamp: 9 },
  { id: 10, role: 'assistant', content: ANSWERS[2], timestamp: 10 }
]

/** What the thread paints for `messages`, through the app's runtime boundary (runtime-repository.ts),
 *  with "Show earlier" paged until the whole transcript is mounted. */
async function painted(messages: ChatMessage[]): Promise<string> {
  const runtime = coalesceToolOnlyAssistants(messages, createToolMergeCache())
    .filter(message => !message.hidden)
    .map(toRuntimeMessage)

  const { container, unmount } = render(
    <ThreadRuntime messages={runtime}>
      <Thread />
    </ThreadRuntime>
  )

  for (let page = 0; ; page += 1) {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(50)
    })
    const earlier = [...container.querySelectorAll('button')].find(
      button => button.textContent === 'Show earlier messages'
    )

    if (!earlier) {
      break
    }

    expect(page).toBeLessThan(50)
    act(() => {
      fireEvent.click(earlier)
    })
  }

  // Only what a reader can see: text kept mounted but hidden does not count.
  const visible = container.cloneNode(true) as HTMLElement
  visible.querySelectorAll('[hidden], [aria-hidden="true"], .hidden, .sr-only').forEach(node => node.remove())
  const text = visible.textContent ?? ''
  unmount()

  return text
}

const occurrences = (text: string, needle: string) => text.split(needle).length - 1

function expectEachAnswerOnceInOrder(text: string, answers: readonly string[]) {
  for (const value of answers) {
    expect(occurrences(text, value), value).toBe(1)
  }

  const positions = answers.map(value => text.indexOf(value))

  expect(positions).toEqual([...positions].sort((a, b) => a - b))
}

describe('turns started without a painted prompt', () => {
  beforeEach(() => {
    stubThreadEnvironment()
    vi.useFakeTimers({ shouldAdvanceTime: true })
    stream = renderMessageStream(SID)
    setMessages(toChatMessages(opening))
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('keeps every answer painted live when a later unprompted turn calls a tool', async () => {
    for (const [index, text] of ANSWERS.entries()) {
      await emit('message.start', { turn_id: `turn-${index}` })

      if (index === ANSWERS.length - 1) {
        await tool('c1')
      }

      await answer(text)
    }

    const live = await painted(stream.state().messages)

    expectEachAnswerOnceInOrder(live, ANSWERS)
    expect(live).not.toContain('JOB-OUTPUT')
  })

  it('still folds a prompted turn’s own commentary, and keeps its answer', async () => {
    for (const [index, text] of ANSWERS.slice(0, 2).entries()) {
      await emit('message.start', { turn_id: `turn-${index}` })
      await answer(text)
    }

    setMessages([...stream.state().messages, ...toChatMessages([{ id: 20, role: 'user', content: 'Check it twice.' }])])
    await emit('message.start', { turn_id: 'turn-prompted' })
    await emit('message.delta', { text: 'DELTA looking first' })
    await emit('message.interim', { already_streamed: true, text: 'DELTA looking first' })
    await tool('d1')
    await tool('d2')
    await answer('ECHO all good')

    const live = await painted(stream.state().messages)

    expectEachAnswerOnceInOrder(live, [...ANSWERS.slice(0, 2), 'ECHO all good'])
    expect(live).not.toContain('DELTA looking first')
  })

  it('paints every answer once from stored history, and after a stored read replaces the live view', async () => {
    expectEachAnswerOnceInOrder(await painted(toChatMessages(stored)), ANSWERS)

    for (const [index, text] of ANSWERS.entries()) {
      await emit('message.start', { turn_id: `turn-${index}` })

      if (index === ANSWERS.length - 1) {
        await tool('c1')
      }

      await answer(text)
    }

    setMessages(toChatMessages(stored))
    expectEachAnswerOnceInOrder(await painted(stream.state().messages), ANSWERS)
  })
})
