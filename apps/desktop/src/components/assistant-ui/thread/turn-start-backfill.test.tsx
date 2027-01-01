import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, render } from '@testing-library/react'
import { useMemo, useState } from 'react'
import { beforeEach, expect, it, vi } from 'vitest'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { TranscriptWindowProvider } from './transcript-window'
import { TURN_START_MAX_PAGES } from './use-turn-start-backfill'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()
beforeEach(() => window.localStorage.clear())

const createdAt = new Date('2026-08-01T00:00:00.000Z')

const prompt = (id: string) =>
  ({
    id,
    role: 'user',
    content: [{ type: 'text', text: id }],
    attachments: [],
    createdAt,
    metadata: { custom: {} }
  }) as ThreadMessage

const work = (id: string) =>
  ({
    id,
    role: 'assistant',
    content: [{ type: 'text', text: id }],
    status: { type: 'complete', reason: 'stop' },
    createdAt,
    metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
  }) as ThreadMessage

/** A chat opened on `tail`, whose older pages arrive over the network newest first. */
function openChat(tail: ThreadMessage[], older: ThreadMessage[][]) {
  const pages = [...older]
  const reads = vi.fn()
  let bind!: () => void

  function Chat() {
    const [messages, setMessages] = useState(tail)
    const [bound, setBound] = useState(false)
    bind = () => setBound(true)
    const runtime = useExternalStoreRuntime<ThreadMessage>({ isRunning: false, messages, onNew: async () => {} })

    const value = useMemo(
      () => ({
        olderAvailable: true,
        expandWindow: async (beforePrepend?: () => void) => {
          // As ChatRuntimeBoundary: nothing can be paged in before the chat has its runtime.
          if (!bound) {
            return false
          }

          reads()
          await Promise.resolve()
          const page = pages.shift()

          if (!page) {
            return false
          }

          beforePrepend?.()
          setMessages(current => [...page, ...current])

          return true
        }
      }),
      [bound]
    )

    return (
      <AssistantRuntimeProvider runtime={runtime}>
        <TranscriptWindowProvider value={value}>
          <Thread sessionKey="long-turn" />
        </TranscriptWindowProvider>
      </AssistantRuntimeProvider>
    )
  }

  return { ...render(<Chat />), bind: () => act(() => bind()), reads }
}

async function settle() {
  await act(async () => {
    for (let tick = 0; tick < 60; tick += 1) {
      await new Promise<void>(resolve => window.setTimeout(resolve, 0))
    }
  })
}

const prompts = (container: HTMLElement) =>
  [...container.querySelectorAll('[data-slot="aui_user-message-root"]')].map(el => el.getAttribute('data-message-id'))

it('opens a chat whose last turn outgrew the first page on the prompt of that turn, and reads no further', async () => {
  const chat = openChat([work('w-3')], [[work('w-2')], [prompt('question'), work('w-1')], [prompt('older')]])
  await settle()
  expect(chat.reads).not.toHaveBeenCalled()

  chat.bind()
  await settle()

  expect(prompts(chat.container)).toEqual(['question'])
  expect(chat.reads).toHaveBeenCalledTimes(2)
})

it.each([
  ['an unreachable page once', [] as ThreadMessage[][], 1],
  ['a chat without any prompt to a limit', Array.from({ length: 40 }, (_, i) => [work(`p-${i}`)]), TURN_START_MAX_PAGES]
])('reads %s', async (_name, older, reads) => {
  const chat = openChat([work('tail')], older)
  chat.bind()
  await settle()
  await settle()

  expect(chat.reads).toHaveBeenCalledTimes(reads)
})
