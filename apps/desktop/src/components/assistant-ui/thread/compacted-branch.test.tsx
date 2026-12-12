import { cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { toChatMessages } from '@/lib/chat-messages'
import { toRuntimeMessage } from '@/lib/chat-runtime'
import type { SessionMessage } from '@/types/hermes'

import { stubThreadEnvironment, ThreadRuntime } from '../test-utils'

import { Thread } from '.'

beforeEach(stubThreadEnvironment)
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

// History pages and the live backfill both read with include_compacted, so a
// pre-compression turn arrives as compaction-archived rows (active 0,
// compacted 1). The backend branches only through an active row, so such a
// reply must not offer Branch; the active reply after compression still does.
it('offers no Branch on a reply made only of compaction-archived rows', async () => {
  const stored = [
    { id: 1, role: 'user', content: 'Before compression', timestamp: 1, active: 0, compacted: 1 },
    { id: 2, role: 'assistant', content: 'Archived answer', timestamp: 2, active: 0, compacted: 1 },
    { id: 3, role: 'user', content: 'After compression', timestamp: 3, active: 1, compacted: 0 },
    { id: 4, role: 'assistant', content: 'Active answer', timestamp: 4, active: 1, compacted: 0 }
  ] as SessionMessage[]

  const { container } = render(
    <ThreadRuntime messages={toChatMessages(stored).map(toRuntimeMessage)}>
      <Thread onBranchInNewChat={() => {}} />
    </ThreadRuntime>
  )

  await waitFor(() => expect(container.textContent).toContain('Active answer'))

  const branchable = [...container.querySelectorAll('[data-role="assistant"]')].map(reply => ({
    branch: !!reply.querySelector('button[aria-label="Branch in new chat"]'),
    text: reply.querySelector('[data-slot="aui_assistant-message-content"]')?.textContent?.trim()
  }))

  expect(branchable).toEqual([
    { branch: false, text: 'Archived answer' },
    { branch: true, text: 'Active answer' }
  ])
})
