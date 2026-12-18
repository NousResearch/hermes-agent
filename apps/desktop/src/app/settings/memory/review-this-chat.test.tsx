import { describe, expect, it } from 'vitest'

import { enMemoryLayers } from '@/i18n/en_memory_layers'
import type { ChatReview } from '@/store/chat-review'

import { chatReviewOutcome } from './review-this-chat'

const c = enMemoryLayers.reviewChat
const line = (review: Omit<ChatReview, 'title'>) => chatReviewOutcome(c, { title: 'Deploy notes', ...review })

describe('Review this chat outcome', () => {
  it('never words no changes, a failure and pending approval alike', () => {
    const unchanged = line({ messages: 3, saved: 0, staged: 0, state: 'unchanged' })
    const failed = line({ error: 'HTTP 400', messages: 3, state: 'failed' })
    const staged = line({ messages: 3, saved: 0, staged: 2, state: 'staged' })
    const pending = line({ state: 'pending' })

    expect(new Set([unchanged, failed, staged, pending]).size).toBe(4)
    expect(unchanged).toMatch(/unchanged/i)
    expect(failed).toContain('HTTP 400')
    expect(failed).toMatch(/nothing was changed/i)
    expect(staged).toMatch(/2 changes wait for your approval/)
    expect(staged).toMatch(/not active until approved/i)
    expect(pending).toMatch(/nothing is saved until it finishes/i)
  })

  it('says when saved changes take effect, and that only this chat was read', () => {
    expect(line({ messages: 3, saved: 1, staged: 0, state: 'saved' })).toMatch(/new chats load them/i)
    expect(c.scopeDesc('Deploy notes')).toMatch(/only “Deploy notes”.*other chats are not read/i)
  })
})
