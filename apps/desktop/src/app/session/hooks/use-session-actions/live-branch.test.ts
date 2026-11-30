import { describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'

import { branchThroughRowId } from './branch-boundary'
import { branchUsesForeground, resolveLiveBranch } from './live-branch'

vi.mock('@/store/notifications', () => ({ notify: vi.fn() }))

const messages: ChatMessage[] = [
  { id: 'q', rowId: 40, role: 'user', parts: [{ type: 'text', text: 'Question' }] },
  { id: 'a', rowId: 41, role: 'assistant', parts: [{ type: 'text', text: 'Finished', sourceRowId: 44 }] },
  { id: 'stream', role: 'assistant', parts: [{ type: 'text', text: 'Streaming' }] }
]

const copy = { sessionBusy: 'Busy', branchStopCurrent: 'Wait', nothingToBranch: 'No branch', branchNoText: 'No message' }
const supported = Promise.resolve({ capabilities: ['branch-completed-v1'] })

describe('a running Desktop chat', () => {
  it('branches through the exact clicked bubble and leaves the foreground parent intact', async () => {
    const picked = await resolveLiveBranch({ messages, messageId: 'a', describe: supported, copy })
    expect(picked?.prefix.map(message => message.source.id)).toEqual(['q', 'a'])
    expect(branchThroughRowId(picked!.prefix)).toBe(44)
    expect(branchUsesForeground('completed', 'parent', 'parent')).toBe(false)
  })

  it('does not substitute a durable neighbor for an absent or streaming message', async () => {
    for (const messageId of ['stream', 'missing']) {
      await expect(resolveLiveBranch({ messages, messageId, describe: supported, copy })).resolves.toBeNull()
    }

    await expect(resolveLiveBranch({ messages, messageId: 'a', describe: Promise.resolve({}), copy })).resolves.toBeNull()
  })

  it('requests a server-owned progress snapshot only with its separate capability', async () => {
    const input = { messages, messageId: undefined, copy }

    await expect(resolveLiveBranch({ ...input, describe: supported })).resolves.toBeNull()
    await expect(resolveLiveBranch({ ...input, describe: Promise.resolve({ capabilities: ['branch-progress-v1'] }) }))
      .resolves.toEqual({ prefix: [], snapshot: 'progress' })
    expect(branchUsesForeground('progress', 'parent', 'parent')).toBe(false)
  })
})
