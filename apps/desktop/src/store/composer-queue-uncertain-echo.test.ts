import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { type ComposerAttachment } from '@/store/composer'
import {
  $queuedPromptsBySession,
  enqueueQueuedPrompt,
  getQueuedPrompts,
  markQueuedPromptDeliveryUncertain,
  removeQueuedPrompt,
  retireEchoedQueuedPrompts,
  simulateComposerQueueReloadForTests
} from '@/store/composer-queue'

const KEY = 'stored-echo-chat'
const QUEUE_STORAGE_KEY = 'hermes.desktop.composerQueue.v1'

beforeEach(() => {
  window.localStorage.removeItem(QUEUE_STORAGE_KEY)
  $queuedPromptsBySession.set({})
})

afterEach(() => {
  window.localStorage.removeItem(QUEUE_STORAGE_KEY)
  $queuedPromptsBySession.set({})
})

const queueOne = (id: string, text: string, attachments: ComposerAttachment[] = []) => {
  expect(enqueueQueuedPrompt(KEY, { id, text, attachments })).toBeTruthy()
}

describe('uncertain legacy drain retirement', () => {
  it('retires the card when the delivered user message echoes its text', () => {
    queueOne('sub-1', 'are you thinking? why does it say queued??')
    markQueuedPromptDeliveryUncertain('sub-1')

    expect(retireEchoedQueuedPrompts(KEY, { role: 'user', text: 'are you thinking? why does it say queued??' })).toBe(true)
    expect(getQueuedPrompts(KEY)).toEqual([])
  })

  it('matches an attachment send on the text prefix of the persisted row', () => {
    queueOne('sub-att', 'What do you see in this image?', [{ id: 'image:ynud9lk2.png', kind: 'image' } as ComposerAttachment])
    markQueuedPromptDeliveryUncertain('sub-att')

    const persisted = 'What do you see in this image?\n\n[Image attached at: /home/user/.hermes/images/upload.png]'

    expect(retireEchoedQueuedPrompts(KEY, { role: 'user', text: persisted })).toBe(true)
    expect(getQueuedPrompts(KEY)).toEqual([])
  })

  it('needs both the mark and the match: text alone never removes a queue entry', () => {
    queueOne('sub-2', 'not sent yet')

    expect(retireEchoedQueuedPrompts(KEY, { role: 'user', text: 'not sent yet' })).toBe(false)
    expect(getQueuedPrompts(KEY).map(entry => entry.id)).toEqual(['sub-2'])
  })

  it('burns no mark on an unrelated echo and retires later on the matching one', () => {
    queueOne('sub-3', 'the real words')
    markQueuedPromptDeliveryUncertain('sub-3')

    expect(retireEchoedQueuedPrompts(KEY, { role: 'user', text: 'something else arrived' })).toBe(false)
    expect(getQueuedPrompts(KEY).map(entry => entry.id)).toEqual(['sub-3'])
    expect(retireEchoedQueuedPrompts(KEY, { role: 'user', text: 'the real words' })).toBe(true)
    expect(getQueuedPrompts(KEY)).toEqual([])
  })

  it('retires one card per delivered message when two carry identical text', () => {
    queueOne('sub-4a', 'ok')
    queueOne('sub-4b', 'ok')
    markQueuedPromptDeliveryUncertain('sub-4a')
    markQueuedPromptDeliveryUncertain('sub-4b')

    expect(retireEchoedQueuedPrompts(KEY, { role: 'user', text: 'ok' })).toBe(true)
    expect(getQueuedPrompts(KEY).map(entry => entry.id)).toEqual(['sub-4b'])
  })

  it('forgets the mark when the entry left the queue by another path (manual discard)', () => {
    queueOne('sub-5', 'discarded then requeued')
    markQueuedPromptDeliveryUncertain('sub-5')
    removeQueuedPrompt(KEY, 'sub-5')
    queueOne('sub-5b', 'discarded then requeued')

    expect(retireEchoedQueuedPrompts(KEY, { role: 'user', text: 'discarded then requeued' })).toBe(false)
    expect(getQueuedPrompts(KEY).map(entry => entry.id)).toEqual(['sub-5b'])
  })

  it('ignores assistant echoes and unknown submissions', () => {
    queueOne('sub-6', 'hello')
    markQueuedPromptDeliveryUncertain('sub-6')

    expect(retireEchoedQueuedPrompts(KEY, { role: 'assistant', text: 'hello' })).toBe(false)
    expect(getQueuedPrompts(KEY).map(entry => entry.id)).toEqual(['sub-6'])

    markQueuedPromptDeliveryUncertain('never-queued-id')
    expect(retireEchoedQueuedPrompts('other-key', { role: 'user', text: 'hello' })).toBe(false)
  })

  it('matches the drain submission id when an edited entry keeps a separate id', () => {
    // The edited-entry shape (a new display id, the admitted submission id retained) is what the
    // discard/replace path writes into the queue; seed the persisted state directly.
    window.localStorage.setItem(
      QUEUE_STORAGE_KEY,
      JSON.stringify({
        [KEY]: [{ attachments: [], id: 'queued-original', queuedAt: 1, submissionId: 'sub-7', text: 'edited then stranded' }]
      })
    )
    simulateComposerQueueReloadForTests()
    markQueuedPromptDeliveryUncertain('sub-7')

    expect(retireEchoedQueuedPrompts(KEY, { role: 'user', text: 'edited then stranded' })).toBe(true)
    expect(getQueuedPrompts(KEY)).toEqual([])
  })
})
