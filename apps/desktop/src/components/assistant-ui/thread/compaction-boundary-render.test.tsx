import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { en } from '@/i18n/en'

import { stubThreadEnvironment } from '../test-utils'

import { Thread } from '.'

const timestamp = new Date('2026-12-09T00:00:00.000Z')
stubThreadEnvironment()

function Harness({ compacted }: { compacted: boolean }) {
  const messages: ThreadMessage[] = compacted
    ? [
        {
          id: 'compaction-1',
          role: 'system',
          content: [{ type: 'text', text: '' }],
          createdAt: timestamp,
          metadata: { custom: { compactionBoundary: true, timelineTimestamp: timestamp.getTime() / 1000 } }
        } as unknown as ThreadMessage
      ]
    : [
        {
          id: 'user-1',
          role: 'user',
          content: [{ type: 'text', text: 'plain message' }],
          createdAt: timestamp,
          metadata: { custom: {} }
        } as unknown as ThreadMessage
      ]

  const runtime = useExternalStoreRuntime<ThreadMessage>({
    messages,
    isRunning: false,
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread />
    </AssistantRuntimeProvider>
  )
}

afterEach(cleanup)

it('renders the exact i18n compaction boundary label without restore/undo/rewind controls', () => {
  const { container } = render(<Harness compacted />)

  const marker = container.querySelector('[data-slot="aui_compaction-boundary"]')
  expect(marker).toBeTruthy()
  expect(marker?.getAttribute('role')).toBe('note')
  expect(marker?.getAttribute('aria-label')).toBe(
    'Context summarized. This is a continuation summary, not a request to restore an earlier chat.'
  )
  expect(marker?.textContent).toContain(en.assistant.thread.compactionBoundaryLabel)
  expect(marker?.querySelector('button, a')).toBeNull()
})

it('renders no compaction boundary label when a session has never compacted', () => {
  const { container } = render(<Harness compacted={false} />)
  expect(container.querySelector('[data-slot="aui_compaction-boundary"]')).toBeNull()
})
