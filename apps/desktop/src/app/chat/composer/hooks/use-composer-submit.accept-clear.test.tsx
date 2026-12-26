import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import {
  $freshDraftKey,
  clearSessionDraft,
  mainComposerScope,
  rotateFreshDraftKey,
  takeSessionDraft
} from '@/store/composer'
import { readDraftRetry } from '@/store/composer-draft-retry'
import { $notifications, clearNotifications } from '@/store/notifications'
import { clearReplyTarget, type ReplyTarget, replyTargetFor, setReplyTarget } from '@/store/reply-target'
import { $connection } from '@/store/session'

import { DRAFT_PERSIST_DEBOUNCE_MS, type QueueEditState } from '../composer-utils'
import { composerPlainText, RICH_INPUT_SLOT } from '../rich-editor'

import type { returnSlashFiles } from './return-slash-files'
import { useComposerDraft } from './use-composer-draft'
import { useComposerDrop } from './use-composer-drop'
import { useComposerSubmit } from './use-composer-submit'

// The draft hook, submit hook, shared draft store and outgoing journal are real.
const runtime = vi.hoisted(() => {
  let text = ''
  const listeners = new Set<() => void>()

  const setText = vi.fn((next: string) => {
    text = next
    listeners.forEach(listener => listener())
  })

  return {
    composer: { setText },
    getState: () => ({ text }),
    reset: () => {
      text = ''
      listeners.clear()
    },
    subscribe: (listener: () => void) => {
      listeners.add(listener)

      return () => listeners.delete(listener)
    }
  }
})

vi.mock('@assistant-ui/react', () => ({
  useAui: () => ({ composer: () => runtime.composer }),
  useAuiState: (selector: (state: { composer: { text: string } }) => unknown) =>
    selector({ composer: runtime.getState() }),
  useComposerRuntime: () => runtime
}))

vi.mock('@/store/composer-outbox-landed', () => ({ sendLanded: async () => false }))

const SCOPE = 'accept-clear-session'
const OTHER = 'accept-clear-other'
const queueEditRef = { current: null as QueueEditState | null }
let returnUnconsumed: ReturnType<typeof returnSlashFiles> | undefined
let lastSubmissionId: string | undefined
let lastQuote: ReplyTarget | undefined
let finishDrop: () => void
let submitDraft: () => void
let accept: (accepted: boolean) => void

const submitToGateway = vi.fn(() => new Promise<boolean>(resolve => (accept = resolve)))

function Harness({
  attachments,
  scope
}: {
  attachments?: Parameters<typeof useComposerSubmit>[0]['attachments']
  scope: string
}) {
  const draft = useComposerDraft({
    activeQueueSessionKey: scope,
    focusKey: null,
    inputDisabled: false,
    queueEditRef,
    sessionId: scope
  })

  const drop = useComposerDrop({
    cwd: null,
    fileGeneration: draft.fileGeneration,
    inputDisabled: false,
    insertInlineRefs: () => false,
    queueEntryId: undefined,
    recordUndoPoint: vi.fn(),
    requestMainFocus: vi.fn(),
    sessionKey: scope,
    onAttachDroppedItems: ([file], isCurrent) =>
      new Promise<boolean>(resolve => {
        finishDrop = () => {
          if (isCurrent?.()) {
            mainComposerScope.$attachments.set([{ id: 'next-file', kind: 'file', label: file!.file!.name }])
          }
          resolve(true)
        }
      })
  })
  const storedAttachments = useStore(mainComposerScope.$attachments)
  const submit = useComposerSubmit({
    ...draft,
    activeQueueSessionKey: scope,
    attachments: attachments ?? storedAttachments,
    busy: false,
    disabled: false,
    drainNextQueued: async () => false,
    exitQueuedEdit: () => false,
    inputDisabled: false,
    onCancel: () => {},
    onSteer: async () => true,
    onSteerHidden: async () => true,
    onSubmit: (_text, options) => {
      lastSubmissionId = options?.submission_id
      lastQuote = options?.replyTo
      returnUnconsumed = options?.onAttachmentsUnconsumed

      return submitToGateway()
    },
    queueCurrentDraft: () => false,
    queueEdit: null,
    queuedPrompts: [],
    sessionId: scope
  })

  submitDraft = submit.submitDraft

  return (
    <div
      contentEditable
      data-slot={RICH_INPUT_SLOT}
      data-testid="editor"
      onDrop={drop.handleInputDrop}
      ref={draft.editorRef}
      suppressContentEditableWarning
    />
  )
}

function typeAndSave(editor: HTMLElement, text: string) {
  editor.textContent = text
  editor.dispatchEvent(new Event('input', { bubbles: true }))
  act(() => {
    runtime.composer.setText(text)
  })
  act(() => void vi.advanceTimersByTime(DRAFT_PERSIST_DEBOUNCE_MS + 50))
}

beforeEach(() => {
  vi.useFakeTimers()
  runtime.reset()
  submitToGateway.mockClear()
})

afterEach(() => {
  cleanup()
  clearNotifications()
  $connection.set(null)
  vi.useRealTimers()
  mainComposerScope.clear()
  clearReplyTarget(SCOPE)
  clearSessionDraft(SCOPE)
  clearSessionDraft(OTHER)
  window.localStorage.clear()
})

it('keeps the draft when 11 images are attached and sends after one is removed', () => {
  $connection.set({ connectionId: 'local', wsUrl: 'ws://localhost/ws?native_dial=1' } as never)

  const imageAttachments = Array.from({ length: 11 }, (_, index) => ({
    id: 'same-image',
    occurrenceId: String(index),
    kind: 'image' as const,
    label: 'photo.png',
    path: '/cache/photo.png'
  }))

  const document = { id: 'doc', kind: 'file' as const, label: 'report.pdf', path: '/cache/report.pdf' }
  const { getByTestId, rerender } = render(<Harness attachments={[...imageAttachments, document]} scope={SCOPE} />)
  const editor = getByTestId('editor')

  typeAndSave(editor, 'compare these images')
  act(() => submitDraft())
  expect(submitToGateway).not.toHaveBeenCalled()
  expect(composerPlainText(editor).trim()).toBe('compare these images')
  expect($notifications.get().map(notice => notice.message)).toContain(
    'A message can include up to 10 images. Remove extras and send again.'
  )

  rerender(<Harness attachments={[...imageAttachments.slice(0, 10), document]} scope={SCOPE} />)
  act(() => submitDraft())
  expect(submitToGateway).toHaveBeenCalledOnce()
})

it('a send accepted after the next message was typed and saved keeps that message', async () => {
  const { getByTestId, rerender } = render(<Harness scope={SCOPE} />)
  const editor = getByTestId('editor')

  typeAndSave(editor, 'first message')
  act(() => submitDraft())
  typeAndSave(editor, 'next message')
  expect(takeSessionDraft(SCOPE).text).toBe('next message')

  // The gateway's accept for "first message" lands only now.
  await act(async () => accept(true))

  rerender(<Harness scope={OTHER} />)
  rerender(<Harness scope={SCOPE} />)
  expect(takeSessionDraft(SCOPE).text).toBe('next message')
  expect(composerPlainText(editor).trim()).toBe('next message')
})

it('keeps an independently retyped copy when the original send is accepted after navigation', async () => {
  const { getByTestId, rerender } = render(<Harness scope={SCOPE} />)
  const editor = getByTestId('editor')
  typeAndSave(editor, 'same words')
  act(() => submitDraft())
  typeAndSave(editor, 'same words')
  rerender(<Harness scope={OTHER} />)
  await act(async () => accept(true))
  rerender(<Harness scope={SCOPE} />)
  expect(composerPlainText(editor).trim()).toBe('same words')
  expect(takeSessionDraft(SCOPE).text.trim()).toBe('same words')
})

it('keeps the newer retry when two identical sends settle in reverse order', async () => {
  const { getByTestId, rerender } = render(<Harness scope={SCOPE} />)
  const editor = getByTestId('editor')

  typeAndSave(editor, 'same words')
  act(() => submitDraft())
  const finishFirst = accept
  const firstId = lastSubmissionId
  typeAndSave(editor, 'same words')
  act(() => submitDraft())
  const secondId = lastSubmissionId
  expect(secondId).toEqual(expect.any(String))
  expect(secondId).not.toBe(firstId)

  await act(async () => accept(false))
  rerender(<Harness scope={OTHER} />)
  await act(async () => finishFirst(true))
  rerender(<Harness scope={SCOPE} />)
  expect(composerPlainText(editor).trim()).toBe('same words')
  act(() => submitDraft())
  expect(lastSubmissionId).toBe(secondId)
  await act(async () => accept(true))
})

it.each([false, true])(
  'keeps the newer draft and recovers the rejected send (navigate away: %s)',
  async navigateAway => {
    const { getByTestId, rerender } = render(<Harness scope={SCOPE} />)
    const editor = getByTestId('editor')

    const attachment = { id: 'link', kind: 'url' as const, label: 'first reference' }
    act(() => mainComposerScope.$attachments.set([attachment]))
    typeAndSave(editor, 'first message')
    act(() => submitDraft())
    const sentId = lastSubmissionId
    expect(sentId).toEqual(expect.any(String))
    typeAndSave(editor, 'next message')

    if (navigateAway) {
      rerender(<Harness scope={OTHER} />)
    }

    await act(async () => accept(false))

    if (navigateAway) {
      expect(composerPlainText(editor).trim()).toBe('')
      rerender(<Harness scope={SCOPE} />)
    }

    expect(composerPlainText(editor).trim()).toBe('next message')
    expect(takeSessionDraft(SCOPE).text).toBe('next message')
    expect(readDraftRetry(SCOPE)).toBeUndefined()

    typeAndSave(editor, '')
    rerender(<Harness scope={OTHER} />)
    await act(async () => rerender(<Harness scope={SCOPE} />))
    expect(composerPlainText(editor).trim()).toBe('first message')
    expect(mainComposerScope.$attachments.get()).toEqual([attachment])
    expect(readDraftRetry(SCOPE)?.id).toBe(sentId)
  }
)

it('keeps text typed before the next frame when a slash command returns its draft', async () => {
  const { getByTestId } = render(<Harness scope={SCOPE} />)
  const editor = getByTestId('editor')
  const text = '/steer check this'
  typeAndSave(editor, text)
  act(() => submitDraft())

  // The editor already has the next draft, but the coalesced input flush has not run yet.
  editor.textContent = 'next message'
  await act(async () => {
    returnUnconsumed?.([], { prefill: true, text })
    accept(true)
  })

  expect(composerPlainText(editor).trim()).toBe(`next message\n${text}`)
})

it('keeps a rejected send separate from a pending drop before its chip appears', async () => {
  const { getByTestId, rerender } = render(<Harness scope={SCOPE} />)
  const editor = getByTestId('editor')
  typeAndSave(editor, 'first message')
  act(() => submitDraft())
  const sentId = lastSubmissionId
  const file = new File(['clip'], 'next.mp4', { type: 'video/mp4' })
  fireEvent.drop(editor, {
    dataTransfer: { types: ['Files'], files: { length: 1, item: () => file }, items: [], getData: () => '' }
  })
  await act(async () => accept(false))
  expect(composerPlainText(editor).trim()).toBe('')
  const chip = { id: 'next-file', kind: 'file' as const, label: 'next.mp4' }
  await act(async () => finishDrop())
  expect(composerPlainText(editor).trim()).toBe('')
  expect(mainComposerScope.$attachments.get()).toEqual([chip])
  act(() => mainComposerScope.clear())
  rerender(<Harness scope={OTHER} />)
  await act(async () => rerender(<Harness scope={SCOPE} />))
  expect(composerPlainText(editor).trim()).toBe('first message')
  expect(readDraftRetry(SCOPE)?.id).toBe(sentId)
})

it('does not merge a rejected send into a new quote-only draft', async () => {
  const { getByTestId, rerender } = render(<Harness scope={SCOPE} />)
  const editor = getByTestId('editor')
  typeAndSave(editor, 'first message')
  act(() => submitDraft())
  const sentId = lastSubmissionId
  const next = { author: 'assistant' as const, messageId: 'next', excerpt: 'A different answer' }
  setReplyTarget(SCOPE, next)
  await act(async () => accept(false))
  expect(composerPlainText(editor).trim()).toBe('')
  expect(replyTargetFor(SCOPE)).toBe(next)
  clearReplyTarget(SCOPE)
  rerender(<Harness scope={OTHER} />)
  await act(async () => rerender(<Harness scope={SCOPE} />))
  expect(composerPlainText(editor).trim()).toBe('first message')
  expect(readDraftRetry(SCOPE)?.id).toBe(sentId)
})

it('recovers the deferred quote only with the original draft and retry id', async () => {
  const { getByTestId, rerender } = render(<Harness scope={SCOPE} />)
  const editor = getByTestId('editor')
  const quote = { author: 'assistant' as const, messageId: 'reply', excerpt: 'Original answer' }
  setReplyTarget(SCOPE, quote)
  typeAndSave(editor, 'first message')
  act(() => submitDraft())
  const sentId = lastSubmissionId
  typeAndSave(editor, 'new draft')
  await act(async () => accept(false))
  expect(replyTargetFor(SCOPE)).toBeUndefined()
  typeAndSave(editor, '')
  rerender(<Harness scope={OTHER} />)
  await act(async () => rerender(<Harness scope={SCOPE} />))
  expect(replyTargetFor(SCOPE)).toEqual(quote)
  act(() => submitDraft())
  expect(lastSubmissionId).toBe(sentId)
  expect(lastQuote).toEqual(quote)
  await act(async () => accept(true))
})

it('preserves an attachment added to the empty editor before a late rejection', async () => {
  const { getByTestId } = render(<Harness scope={SCOPE} />)
  const editor = getByTestId('editor')
  typeAndSave(editor, 'first message')
  act(() => submitDraft())
  const next = { id: 'next-file', kind: 'file' as const, label: 'next.txt' }
  act(() => mainComposerScope.$attachments.set([next]))

  await act(async () => accept(false))
  expect(composerPlainText(editor).trim()).toBe('')
  expect(mainComposerScope.$attachments.get()).toEqual([next])
})

it('restores a rejected first send to its original fresh chat after another New Chat', async () => {
  const previous = $freshDraftKey.get()
  const first = rotateFreshDraftKey()
  const { getByTestId, rerender, unmount } = render(<Harness scope={first} />)
  const editor = getByTestId('editor')
  typeAndSave(editor, 'first question')
  act(() => submitDraft())
  const sentId = lastSubmissionId
  const second = rotateFreshDraftKey()

  try {
    rerender(<Harness scope={second} />)
    await act(async () => accept(false))
    expect(composerPlainText(editor).trim()).toBe('')
    expect(takeSessionDraft(second).text).toBe('')
    expect(takeSessionDraft(first).text).toBe('first question')
    expect(readDraftRetry(first)?.id).toBe(sentId)
  } finally {
    unmount()
    clearSessionDraft(first)
    clearSessionDraft(second)
    $freshDraftKey.set(previous)
  }
})
