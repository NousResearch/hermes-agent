import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { stubThreadEnvironment } from '../test-utils'

import { Thread } from '.'

stubThreadEnvironment()

const at = new Date('2026-05-01T00:00:00.000Z')

function message(id: string, role: 'assistant' | 'system' | 'user', text: string): ThreadMessage {
  return {
    id,
    role,
    content: [{ type: 'text', text }],
    createdAt: at,
    metadata: { custom: {} },
    ...(role === 'assistant' && { status: { type: 'complete', reason: 'stop' } }),
    ...(role === 'user' && { attachments: [] })
  } as unknown as ThreadMessage
}

const review = (n: number) =>
  message(`review-summary-${n}`, 'system', `review:Self-improvement review: Skill 'note-${n}' patched`)

function Chat({ messages }: { messages: ThreadMessage[] }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ messages, isRunning: false, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

const turn = [message('u1', 'user', 'tidy my notes'), message('a1', 'assistant', 'Done.')]
const reviewRows = (container: HTMLElement) => container.querySelectorAll('[data-review-entrance]')

afterEach(() => {
  cleanup()
})

describe('self-improvement review notices in a row', () => {
  it('fold into one line that expands into every notice', () => {
    const { container } = render(<Chat messages={[...turn, review(1), review(2), review(3)]} />)

    const groups = container.querySelectorAll('[data-slot="aui_review-group"]')
    expect(groups).toHaveLength(1)
    expect(groups[0].textContent).toBe('3 self-improvement reviews')
    expect(reviewRows(container)).toHaveLength(0)

    fireEvent.click(groups[0].querySelector('button')!)

    expect([...reviewRows(container)].map(row => row.textContent)).toEqual([
      "Self-improvement review Skill 'note-1' patched",
      "Self-improvement review Skill 'note-2' patched",
      "Self-improvement review Skill 'note-3' patched"
    ])
  })

  it('leaves a lone notice, and notices with a reply between them, as their own rows', () => {
    const { container } = render(
      <Chat
        messages={[...turn, review(1), message('u2', 'user', 'again'), message('a2', 'assistant', 'Sure.'), review(2)]}
      />
    )

    expect(container.querySelector('[data-slot="aui_review-group"]')).toBeNull()
    expect(reviewRows(container)).toHaveLength(2)
  })
})
