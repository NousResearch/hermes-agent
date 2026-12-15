import { act, cleanup, renderHook } from '@testing-library/react'
import type { PropsWithChildren } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import type { ComposerAttachment } from '@/store/composer'
import { $queuedPromptsBySession, enqueueQueuedPrompt, getQueuedPrompts } from '@/store/composer-queue'
import { $notifications, clearNotifications } from '@/store/notifications'
import { endReplyPause, markReplyPaused } from '@/store/paused-replies'
import { $connection } from '@/store/session'

import type { QueueEditState } from '../composer-utils'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'
import type { ChatBarProps } from '../types'

import { useComposerQueue } from './use-composer-queue'
import { useComposerSubmit } from './use-composer-submit'

// A Library chip is rechecked right before its send. Through the composer's real submit and queue
// engines, no path parks it on a queue (where it would send later, past that check): the draft
// stays as typed, with one notice saying why. Other attachments still queue.

const SESSION_KEY = 'stored-session-library-chip'

const chip: ComposerAttachment = {
  detail: '/work/q4.xlsx',
  id: 'file:q4',
  kind: 'file',
  label: 'q4.xlsx',
  libraryRevision: { owner: { connectionId: 'local', profile: 'default' }, sessionId: 'older-chat', stamp: 'v1' },
  refText: '@file:`/work/q4.xlsx`'
}

const image: ComposerAttachment = { id: 'shot', kind: 'image', label: 'shot.png', path: '/tmp/shot.png' }

function renderComposer(
  text: string,
  attachments: ComposerAttachment[],
  { busy = true, disabled = false, editing = false } = {}
) {
  const draftRef = { current: text }
  const editor = window.document.createElement('div')
  editor.textContent = text
  const onSubmit = vi.fn<ChatBarProps['onSubmit']>(async () => true)
  const queueEditRef: { current: QueueEditState | null } = { current: null }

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
    onSteer: vi.fn(async () => true),
    onSubmit,
    sessionId: 'runtime-session-library-chip'
  }

  const hook = renderHook(
    () => {
      const queue = useComposerQueue({ ...shared, queueEditRef, queueSessionKey: SESSION_KEY })

      const submit = useComposerSubmit({
        ...shared,
        activeQueueSessionKeyRef: { current: SESSION_KEY },
        busyInputMode: 'queue',
        disabled,
        draftScopeRef: { current: SESSION_KEY },
        drainNextQueued: async () => false,
        editorRef: { current: editor },
        exitQueuedEdit: queue.exitQueuedEdit,
        inputDisabled: false,
        onSteerHidden: vi.fn(async () => true),
        queueCurrentDraft: queue.queueCurrentDraft,
        queueEdit: editing ? queueEditRef.current : null,
        queuedPrompts: queue.queuedPrompts,
        setComposerText: () => undefined,
        stashAt: () => undefined
      })

      return { queue, submit }
    },
    { wrapper: Wrapper }
  )

  return { draftRef, hook, onSubmit }
}

const notices = () => $notifications.get().map(({ message, title }) => ({ message, title }))

describe('a Library chip never waits on a queue', () => {
  beforeEach(() => {
    window.localStorage.clear()
    $connection.set(null)
    $queuedPromptsBySession.set({})
    clearNotifications()
  })

  afterEach(() => {
    cleanup()
    window.localStorage.clear()
    $connection.set(null)
    $queuedPromptsBySession.set({})
    clearNotifications()
  })

  it("is refused before the owner's queue admits it while a turn runs, keeping the draft", async () => {
    // A native-dial window: a busy send is admitted into the owner's FIFO through submit.
    $connection.set({ mode: 'local', wsUrl: 'ws://localhost/api/ws?native_dial=unminted' } as HermesConnection)
    const { draftRef, hook, onSubmit } = renderComposer('compare these', [chip])

    await act(async () => hook.result.current.submit.submitDraft())

    expect(onSubmit).not.toHaveBeenCalled()
    expect(draftRef.current.trim()).toBe('compare these')
    expect(notices()).toEqual([{ message: expect.stringContaining('q4.xlsx'), title: 'Not queued' }])
  })

  it('is refused by the local queue behind a paused reply, keeping the draft', async () => {
    markReplyPaused(SESSION_KEY)

    try {
      const { draftRef, hook, onSubmit } = renderComposer('compare these', [chip], { busy: false, disabled: true })

      await act(async () => hook.result.current.submit.submitDraft())

      expect(onSubmit).not.toHaveBeenCalled()
      expect(getQueuedPrompts(SESSION_KEY)).toEqual([])
      expect(draftRef.current.trim()).toBe('compare these')
      expect(notices()).toHaveLength(1)
    } finally {
      endReplyPause(SESSION_KEY)
    }
  })

  it('cannot be saved into a queued row being edited; the edit stays open', async () => {
    const row = enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'queued words' })!
    const { draftRef, hook } = renderComposer('', [chip])

    act(() => hook.result.current.queue.beginQueuedEdit(row))
    draftRef.current = 'queued words, edited'

    let saved = true
    act(() => {
      saved = hook.result.current.queue.exitQueuedEdit('save')
    })

    expect(saved).toBe(false)
    expect(hook.result.current.queue.queueEdit?.entryId).toBe(row.id)
    expect(getQueuedPrompts(SESSION_KEY).map(({ attachments, text }) => ({ attachments, text }))).toEqual([
      { attachments: [], text: 'queued words' }
    ])
    expect(notices()).toHaveLength(1)
  })

  it('leaves other attachments queueing as before', async () => {
    const { hook } = renderComposer('look', [image])

    await act(async () => hook.result.current.submit.submitDraft())

    expect(getQueuedPrompts(SESSION_KEY).map(({ attachments, text }) => ({ attachments, text }))).toEqual([
      { attachments: [image], text: 'look' }
    ])
    expect(notices()).toEqual([])
  })
})
