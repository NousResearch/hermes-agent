import { type AppendMessage, useThreadRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ChatRuntimeBoundary } from '@/app/chat'
import { stubThreadEnvironment, stubThreadViewportSize } from '@/components/assistant-ui/test-utils'
import { Thread } from '@/components/assistant-ui/thread'
import type { ChatMessage } from '@/lib/chat-messages'
import { setActiveSessionId, setMessages, setSelectedStoredSessionId } from '@/store/session'

stubThreadEnvironment()
stubThreadViewportSize()

const STEPS = 6

type Phase = 'bound' | 'live' | 'stored'

const storedUserId = '1796609000.10-0-user'
const storedStepId = (step: number) => `1796609000.10-${step + 1}-assistant`
const liveStepId = (step: number) => `assistant-stream-long-${step}`

/**
 * One long agent turn as the store holds it: a bubble per step under live ids
 * while it streams, the same ids bound to their durable rows at completion, then
 * the stored re-read's rows under their own renderer ids.
 */
function longTurn(phase: Phase): ChatMessage[] {
  const live = phase === 'live'
  const stored = phase === 'stored'
  const row = (rowId: number) => (live ? {} : { rowId })

  return [
    {
      id: stored ? storedUserId : 'user-long-turn',
      role: 'user',
      parts: [{ type: 'text', text: 'run the long build check' }],
      ...row(200)
    },
    ...Array.from({ length: STEPS }, (_, step): ChatMessage => ({
      id: stored ? storedStepId(step) : liveStepId(step),
      role: 'assistant',
      parts: [{ type: 'text', text: `## Step ${step}\n\nchecked **part ${step}** of the build` }],
      ...(live && step === STEPS - 1 ? { pending: true } : {}),
      ...row(201 + step)
    }))
  ]
}

let threadRuntime: NonNullable<ReturnType<typeof useThreadRuntime>>

function CaptureRuntime() {
  threadRuntime = useThreadRuntime()!

  return null
}

const onEdit = vi.fn(async (_message: AppendMessage) => undefined)
const onReload = vi.fn(async (_parentId: string | null) => undefined)
const onBranchInNewChat = vi.fn((_messageId: string) => undefined)

function Harness({ busy }: { busy: boolean }) {
  return (
    <ChatRuntimeBoundary
      busy={busy}
      onCancel={() => undefined}
      onEdit={onEdit}
      onReload={onReload}
      onThreadMessagesChange={() => undefined}
      suppressMessages={false}
    >
      <CaptureRuntime />
      <Thread onBranchInNewChat={onBranchInNewChat} sessionId="settle-runtime" sessionKey="settle-runtime" />
    </ChatRuntimeBoundary>
  )
}

const settle = () =>
  act(async () => {
    await new Promise<void>(resolve => window.setTimeout(resolve, 0))
  })

const bubbles = (container: HTMLElement) => [
  ...container.querySelectorAll<HTMLElement>('[data-slot="aui_assistant-message-root"]')
]

const markdown = (container: HTMLElement) => [...container.querySelectorAll<HTMLElement>('.aui-md')]

/** Stream the turn, bind it, then settle it onto the stored rows. */
async function settleLongTurn() {
  act(() => setMessages(longTurn('live')))
  const view = render(<Harness busy />)
  await settle()

  act(() => setMessages(longTurn('bound')))
  view.rerender(<Harness busy={false} />)
  await settle()

  const before = { bubbles: bubbles(view.container), markdown: markdown(view.container) }

  act(() => setMessages(longTurn('stored')))
  await settle()

  return { before, container: view.container }
}

beforeEach(() => {
  setActiveSessionId('settle-runtime')
  setSelectedStoredSessionId('settle-stored')
  onEdit.mockClear()
  onReload.mockClear()
  onBranchInNewChat.mockClear()
})

afterEach(() => {
  cleanup()
  setMessages([])
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
})

describe('a long turn settling onto its stored rows', () => {
  it('keeps every message and markdown surface of the turn mounted', async () => {
    // Keyed by id, the stored re-read replaced every bubble of the turn in one
    // commit: at the end of a long run, a 300 ms frame re-rendering, re-parsing
    // and re-measuring all of them at once.
    const { before, container } = await settleLongTurn()

    expect(before.bubbles).toHaveLength(STEPS)
    expect(before.markdown).toHaveLength(STEPS)
    expect(bubbles(container).map((bubble, index) => bubble === before.bubbles[index])).toEqual(Array(STEPS).fill(true))
    expect(markdown(container).map((surface, index) => surface === before.markdown[index])).toEqual(
      Array(STEPS).fill(true)
    )
    expect(bubbles(container).map(bubble => bubble.textContent?.match(/Step \d/)?.[0])).toEqual(
      Array.from({ length: STEPS }, (_, step) => `Step ${step}`)
    )
  })

  it('acts on the stored rows when the settled turn is retried, edited or branched', async () => {
    // The turn stays on screen under its live ids; the store and the backend
    // only know the stored ones.
    await settleLongTurn()

    await act(async () => {
      await threadRuntime.getMessageById(liveStepId(STEPS - 1)).reload()
    })
    expect(onReload).toHaveBeenLastCalledWith(storedStepId(STEPS - 2))

    await act(async () => {
      const composer = threadRuntime.getMessageById('user-long-turn').composer
      composer.beginEdit()
      composer.setText('run the short build check')
      await composer.send()
    })
    expect(onEdit).toHaveBeenCalledTimes(1)
    expect(onEdit.mock.calls[0]![0]).toMatchObject({ parentId: null, sourceId: storedUserId })

    const branch = screen.getAllByRole('button', { name: 'Branch in new chat' }).at(-1)!
    fireEvent.click(branch)
    expect(onBranchInNewChat).toHaveBeenLastCalledWith(storedStepId(STEPS - 1))
  })
})
