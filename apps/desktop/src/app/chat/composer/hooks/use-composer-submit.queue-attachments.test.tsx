import { act, cleanup, renderHook } from '@testing-library/react'
import type { PropsWithChildren } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { en } from '@/i18n/en'
import type { ComposerAttachment } from '@/store/composer'
import { $queuedPromptsBySession, getQueuedPrompts } from '@/store/composer-queue'
import { $notifications, clearNotifications } from '@/store/notifications'
import { endReplyPause, markReplyPaused } from '@/store/paused-replies'
import { $connection } from '@/store/session'

import type { QueueEditState } from '../composer-utils'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'
import type { ChatBarProps } from '../types'

import { useComposerQueue } from './use-composer-queue'
import { useComposerSubmit } from './use-composer-submit'

// A typed /queue or /steer with a staged image, through the composer's real submit and queue
// engines: /queue is the queue action on its words, /steer says why it can't take the image.

const SESSION_KEY = 'stored-session-queue-attachments'
const image: ComposerAttachment = { id: 'shot', kind: 'image', label: 'shot.png', path: '/tmp/shot.png' }

function renderComposer(text: string, { attachments = [image], busy = true, disabled = false } = {}) {
  const draftRef = { current: text }
  const editor = window.document.createElement('div')
  editor.textContent = text
  const onSubmit = vi.fn<ChatBarProps['onSubmit']>(async () => true)
  const onSteer = vi.fn(async () => true)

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
        busyInputMode: 'interrupt',
        disabled,
        draftScopeRef: { current: SESSION_KEY },
        drainNextQueued: async () => false,
        editorRef: { current: editor },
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

  return { draftRef, hook, onSteer, onSubmit }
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

  it('queues the words after /queue with the image, as the queue action would', async () => {
    const { hook, onSteer, onSubmit } = renderComposer('/queue hi')

    await act(async () => hook.result.current.submitDraft())

    expect(onSubmit).toHaveBeenCalledExactlyOnceWith(
      'hi',
      expect.objectContaining({ attachments: [image], fromQueue: true, storedSessionId: SESSION_KEY })
    )
    expect(onSteer).not.toHaveBeenCalled()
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

  it('refuses /steer with an image, saying a steer cannot carry it', async () => {
    const { hook, onSteer, onSubmit } = renderComposer('/steer look at this')

    await act(async () => hook.result.current.submitDraft())

    expect(onSubmit).not.toHaveBeenCalled()
    expect(onSteer).not.toHaveBeenCalled()
    expect($notifications.get().map(({ message }) => message)).toEqual([en.desktop.steerAttachmentsIgnoredBody])
  })
})
