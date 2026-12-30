import { beforeEach, expect, it, vi } from 'vitest'

import type * as Hermes from '@/hermes'
import {
  enqueueQueuedPrompt,
  getQueuedPrompts,
  isQueueParked,
  simulateComposerQueueReloadForTests
} from '@/store/composer-queue'

import { noteImageSteer, settleImageSteers } from './unread-steers'

const { getSessionMessages } = vi.hoisted(() => ({ getSessionMessages: vi.fn() }))

vi.mock('@/hermes', async importOriginal => ({ ...(await importOriginal<typeof Hermes>()), getSessionMessages }))

const image = { id: 'shot', kind: 'image' as const, label: 'shot.png', path: '/pictures/shot.png' }
const stored = (submission_id: string) => [
  { role: 'user', content: 'restyle the page' },
  { role: 'user', content: 'match this', display_kind: 'steer', display_metadata: { submission_id } }
]

const steer = (storedSessionId: string) =>
  noteImageSteer({
    bubbleId: 'user-1',
    onUnread: key => void enqueueQueuedPrompt(key, { attachments: [image], stopped: true, text: 'match this' }),
    runtimeId: 'live',
    storedSessionId,
    submissionId: 'steer-image-1'
  })

beforeEach(() => {
  getSessionMessages.mockReset()
})

it('a Stop hands an image steer nobody read back to the queue, paused across a restart', async () => {
  const dropBubble = vi.fn()
  steer('chat-unread')
  // Ended before the Stop: the gateway runs the steer as the next prompt, whose end answers for it.
  getSessionMessages.mockResolvedValue({ messages: [{ role: 'user', content: 'restyle the page' }] })
  await settleImageSteers({ runtimeId: 'live', stopped: false, storedSessionId: 'chat-unread' }, dropBubble)
  expect(getQueuedPrompts('chat-unread')).toEqual([])

  await settleImageSteers({ runtimeId: 'live', stopped: true, storedSessionId: 'chat-unread' }, dropBubble)
  await settleImageSteers({ runtimeId: 'live', stopped: true, storedSessionId: 'chat-unread' }, dropBubble)
  simulateComposerQueueReloadForTests()

  expect(getQueuedPrompts('chat-unread')).toEqual([expect.objectContaining({ attachments: [image], text: 'match this' })])
  expect(isQueueParked('chat-unread')).toBe(true)
  expect(dropBubble).toHaveBeenCalledExactlyOnceWith('user-1')
})

it('a Stop after the turn took the image steer queues nothing', async () => {
  const dropBubble = vi.fn()
  steer('chat-read')
  getSessionMessages.mockResolvedValue({ messages: stored('steer-image-1') })
  await settleImageSteers({ runtimeId: 'live', stopped: true, storedSessionId: 'chat-read' }, dropBubble)

  expect(getQueuedPrompts('chat-read')).toEqual([])
  expect(dropBubble).not.toHaveBeenCalled()
})

it('a Stop queues nothing when the turn took the image steer and then compacted it away', async () => {
  const dropBubble = vi.fn()
  steer('chat-compacted')
  const [prompt, taken] = stored('steer-image-1')
  // The store's two views: the active one no longer has a row the turn summarized.
  getSessionMessages.mockImplementation(async (_id, _scope, page) => ({
    messages: page.includeCompacted ? [prompt, taken] : [prompt]
  }))
  await settleImageSteers({ runtimeId: 'live', stopped: true, storedSessionId: 'chat-compacted' }, dropBubble)

  expect(getQueuedPrompts('chat-compacted')).toEqual([])
  expect(dropBubble).not.toHaveBeenCalled()
})
