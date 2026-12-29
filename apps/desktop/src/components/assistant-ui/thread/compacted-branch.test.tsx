import { cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { toChatMessages, transcriptTipSession } from '@/lib/chat-messages'
import { toRuntimeMessage } from '@/lib/chat-runtime'
import type { SessionMessage } from '@/types/hermes'

import { stubThreadEnvironment, ThreadRuntime } from '../test-utils'

import { BranchTipProvider } from './branch-tip'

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

// Rotating compression (compression.in_place: false) seals the old segment and continues in a
// new session; a lineage read shows the sealed segment's rows (active in THEIR session) before
// the continuation's. The backend branches only through a row of the current segment, so the
// ancestor's replies offer no Branch while the kept tail, copied into the continuation, does.
it('offers no Branch on a reply from an ancestor segment of a rotated chat', async () => {
  const stored = [
    { id: 1, session_id: 'seg-1', role: 'user', content: 'Early question', timestamp: 1, active: 1, compacted: 0 },
    { id: 2, session_id: 'seg-1', role: 'assistant', content: 'Sealed answer', timestamp: 2, active: 1, compacted: 0 },
    { id: 7, session_id: 'seg-2', role: 'user', content: 'Kept question', timestamp: 3, active: 1, compacted: 0 },
    { id: 8, session_id: 'seg-2', role: 'assistant', content: 'Kept answer', timestamp: 4, active: 1, compacted: 0 }
  ] as SessionMessage[]

  const messages = toChatMessages(stored)

  const { container } = render(
    <BranchTipProvider value={transcriptTipSession(messages)}>
      <ThreadRuntime messages={messages.map(toRuntimeMessage)}>
        <Thread onBranchInNewChat={() => {}} />
      </ThreadRuntime>
    </BranchTipProvider>
  )

  await waitFor(() => expect(container.textContent).toContain('Kept answer'))

  const branchable = [...container.querySelectorAll('[data-role="assistant"]')].map(reply => ({
    branch: !!reply.querySelector('button[aria-label="Branch in new chat"]'),
    text: reply.querySelector('[data-slot="aui_assistant-message-content"]')?.textContent?.trim()
  }))

  expect(transcriptTipSession(messages)).toBe('seg-2')
  expect(branchable).toEqual([
    { branch: false, text: 'Sealed answer' },
    { branch: true, text: 'Kept answer' }
  ])
})
