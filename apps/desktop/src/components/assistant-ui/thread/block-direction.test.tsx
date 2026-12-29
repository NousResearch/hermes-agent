// Lists and blockquotes have chrome that sits beside the text (markers, the
// quote border) whose side is driven by the box's CSS direction, which the
// unicode-bidi:plaintext rules do not touch. Under Auto each box resolves that
// direction in code from its own text, so an RTL list gets its markers on the
// right even when a sibling or outer list is English, while list items inherit
// the list's resolved side. jsdom does not resolve dir, so the contract is
// asserted at the attribute level.
import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { Thread } from '.'

const createdAt = new Date('2026-06-01T00:00:00.000Z')
stubThreadEnvironment()

stubThreadViewportSize()

function userMessage(): ThreadMessage {
  return {
    id: 'user-1',
    role: 'user',
    content: [{ type: 'text', text: 'hi' }],
    attachments: [],
    createdAt,
    metadata: { custom: {} }
  } as ThreadMessage
}

function assistantMessage(text: string): ThreadMessage {
  return {
    id: 'assistant-1',
    role: 'assistant',
    content: [{ type: 'text', text }],
    status: { type: 'complete', reason: 'stop' },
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

function Harness({ text }: { text: string }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages: [userMessage(), assistantMessage(text)],
    isRunning: false,
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

describe('block-level direction chrome', () => {
  it('lists resolve the direction their markers need', async () => {
    render(<Harness text={'מקומות:\n\n1. חוף גורדון\n2. שוק הכרמל\n\n- פריט\n- item'} />)

    const item = await screen.findByText(/חוף גורדון/)

    expect(item.closest('ol')?.getAttribute('dir')).toBe('rtl')

    const bullet = await screen.findByText(/פריט/)

    expect(bullet.closest('ul')?.getAttribute('dir')).toBe('rtl')
    // The list item itself inherits that resolved side.
    expect(bullet.closest('li')?.hasAttribute('dir')).toBe(false)
  })

  it('a nested list resolves independently of its outer list', async () => {
    render(<Harness text={'Places:\n\n- item\n  1. חוף גורדון\n  2. שוק הכרמל'} />)

    const hebrewItem = await screen.findByText(/חוף גורדון/)
    const nested = hebrewItem.closest('ol')
    const outer = nested?.closest('ul')

    expect(outer?.getAttribute('dir')).toBe('ltr')
    expect(nested?.getAttribute('dir')).toBe('rtl')
  })
})
