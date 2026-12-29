import { act, cleanup, renderHook } from '@testing-library/react'
import type { PropsWithChildren } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import type { BusyInputMode } from '@/store/busy-input-mode'
import type { ComposerAttachment } from '@/store/composer'
import { $queuedPromptsBySession, getQueuedPrompts } from '@/store/composer-queue'
import { $notifications, clearNotifications } from '@/store/notifications'
import { endReplyPause, markReplyPaused } from '@/store/paused-replies'
import { clearReplyTarget, replyTargetFor, setReplyTarget } from '@/store/reply-target'
import { $connection } from '@/store/session'

import type { QueueEditState } from '../composer-utils'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'
import type { ChatBarProps } from '../types'

import { useComposerQueue } from './use-composer-queue'
import { useComposerSubmit } from './use-composer-submit'

// A typed /queue or /steer with a staged image, through the composer's real submit and queue
// engines: /queue is the queue action on its words, /steer dispatches with the image.

const SESSION_KEY = 'stored-session-queue-attachments'
const image: ComposerAttachment = { id: 'shot', kind: 'image', label: 'shot.png', path: '/tmp/shot.png' }

function renderComposer(
  text: string,
  {
    attachments = [image],
    busy = true,
    busyInputMode = 'interrupt' as BusyInputMode,
    disabled = false,
    steered = true
  } = {}
) {
  const draftRef = { current: text }
  const editor = window.document.createElement('div')
  editor.textContent = text
  const onSubmit = vi.fn<ChatBarProps['onSubmit']>(async () => true)
  const onSteer = vi.fn<NonNullable<ChatBarProps['onSteer']>>(async () => steered)

  const clearDraft = () => {
    draftRef.current = ''
    editor.textContent = ''
  }

  const Wrapper = ({ children }: PropsWithChildren) => (
    <ComposerScopeProvider value={MAIN_COMPOSER_SCOPE}>{children}</ComposerScopeProvider>
  )

  const shared = {
    activeQueueSessionKey: SESSION_KEY,
    attachments,
    busy,
    clearDraft,
    draftRef,
    editorRef: { current: editor },
    focusInput: () => undefined,
    loadIntoComposer: () => undefined,
    onCancel: vi.fn(),
    onSteer,
    onSubmit,
    sessionId: 'runtime-session-queue-attachments'
  }

  const hook = renderHook(
    () => {
      const queueEditRef: { current: QueueEditState | null } = { current: null }
      const queue = useComposerQueue({ ...shared, queueEditRef, queueSessionKey: SESSION_KEY })

      return useComposerSubmit({
        ...shared,
        activeQueueSessionKeyRef: { current: SESSION_KEY },
        busyInputMode,
        disabled,
        draftScopeRef: { current: SESSION_KEY },
        drainNextQueued: async () => false,
        exitQueuedEdit: () => false,
        inputDisabled: false,
        onSteerHidden: vi.fn(async () => true),
        queueCurrentDraft: queue.queueCurrentDraft,
        queueEdit: null,
        queuedPrompts: queue.queuedPrompts,
        setComposerText: () => undefined,
        stashAt: () => undefined
      })
    },
    { wrapper: Wrapper }
  )

  return { draftRef, editor, hook, onSteer, onSubmit }
}

describe('a typed /queue or /steer with an attachment while a turn runs', () => {
  beforeEach(() => {
    // A canonical session: the queue action admits the prompt into the owner's queue via submit.
    $connection.set({ mode: 'local', wsUrl: 'ws://localhost/api/ws?native_dial=unminted' } as HermesConnection)
    $queuedPromptsBySession.set({})
    clearNotifications()
  })

  afterEach(() => {
    cleanup()
    $queuedPromptsBySession.set({})
    clearNotifications()
  })

  it.each([true, false])('steer mode sends an image into the running turn; refused, it queues once (taken: %s)', async taken => {
    const { editor, hook, onSteer, onSubmit } = renderComposer('match this', { busyInputMode: 'steer', steered: taken })

    await act(async () => hook.result.current.submitDraft())

    expect(onSteer).toHaveBeenCalledExactlyOnceWith(
      'match this', 'steer', undefined, [expect.objectContaining(image)], expect.any(Function)
    )
    expect(editor.textContent).toBe('')
    expect(onSubmit.mock.calls.map(([text, options]) => [text, options?.fromQueue, options?.attachments])).toEqual(
      taken ? [] : [['match this', true, [expect.objectContaining(image)]]]
    )
  })

  it('queues the words after /queue with the image, as the queue action would', async () => {
    const { editor, hook, onSteer, onSubmit } = renderComposer('/queue hi')

    await act(async () => hook.result.current.submitDraft())

    expect(onSubmit).toHaveBeenCalledExactlyOnceWith(
      'hi',
      expect.objectContaining({ attachments: [image], fromQueue: true, storedSessionId: SESSION_KEY })
    )
    expect(onSteer).not.toHaveBeenCalled()
    expect(editor.textContent).toBe('')
    expect($notifications.get()).toEqual([])
  })

  // The input is off while the reply waits for its continuation; the words queue behind it.
  it('queues the words after /queue with the image behind a paused reply', async () => {
    markReplyPaused(SESSION_KEY)
    const { hook, onSubmit } = renderComposer('/queue hi', { busy: false, disabled: true })

    try {
      await act(async () => hook.result.current.submitDraft())

      expect(onSubmit).not.toHaveBeenCalled()
      expect(getQueuedPrompts(SESSION_KEY).map(({ attachments, text }) => ({ attachments, text }))).toEqual([
        { attachments: [image], text: 'hi' }
      ])
    } finally {
      endReplyPause(SESSION_KEY)
    }
  })

  it('keeps an oversized /queue draft without enqueuing it', async () => {
    const attachments = Array.from({ length: 11 }, (_, index) => ({ ...image, occurrenceId: String(index) }))
    const { draftRef, hook, onSubmit } = renderComposer('/queue hi', { attachments })

    await act(async () => hook.result.current.submitDraft())

    expect(onSubmit).not.toHaveBeenCalled()
    expect(getQueuedPrompts(SESSION_KEY)).toEqual([])
    expect(draftRef.current.trimEnd()).toBe('/queue hi')
    expect($notifications.get()).toContainEqual(expect.objectContaining({ id: 'prompt-image-limit' }))
  })

  it.each(['/steer', '/btw'])('dispatches %s with the image while busy', async command => {
    const { hook, onSteer, onSubmit } = renderComposer(`${command} look at this`)

    await act(async () => hook.result.current.submitDraft())

    expect(onSubmit).toHaveBeenCalledTimes(1)
    const [text, options] = onSubmit.mock.calls[0]!
    expect(text.trim()).toBe(`${command} look at this`)
    expect(options?.attachments).toEqual([image])
    expect(onSteer).not.toHaveBeenCalled()
    expect($notifications.get()).toEqual([])
  })

  // Busy Send with attachments takes the interrupt path; the armed quote must ride it (and the
  // composer bar must clear) instead of lingering on for the next turn.
  it('forwards the armed quote on a busy attachment interrupt', async () => {
    const reply = { author: 'assistant' as const, excerpt: 'the earlier answer', messageId: 'assistant-1' }
    setReplyTarget(SESSION_KEY, reply)

    try {
      const { hook, onSubmit } = renderComposer('look at this')

      await act(async () => hook.result.current.submitDraft())

      expect(onSubmit).toHaveBeenCalledTimes(1)
      const [text, options] = onSubmit.mock.calls[0]!

      expect(text.trim()).toBe('look at this')
      expect(options).toMatchObject({ attachments: [image], replyTo: reply })
      expect(replyTargetFor(SESSION_KEY)).toBeUndefined()
    } finally {
      clearReplyTarget(SESSION_KEY)
    }
  })
})
