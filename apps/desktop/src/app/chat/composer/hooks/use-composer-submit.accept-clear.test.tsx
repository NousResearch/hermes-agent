import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { clearSessionDraft, mainComposerScope, takeSessionDraft } from '@/store/composer'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $connection } from '@/store/session'

import { DRAFT_PERSIST_DEBOUNCE_MS, type QueueEditState } from '../composer-utils'
import { composerPlainText, RICH_INPUT_SLOT } from '../rich-editor'

import { useComposerDraft } from './use-composer-draft'
import { useComposerSubmit } from './use-composer-submit'

// Only the assistant-ui adapter is substituted; the draft hook, the submit
// hook and the shared stash are the real ones.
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

const SCOPE = 'accept-clear-session'
const OTHER = 'accept-clear-other'
const queueEditRef = { current: null as QueueEditState | null }
let submitDraft: () => void
let accept: (accepted: boolean) => void

const submitToGateway = vi.fn(() => new Promise<boolean>(resolve => (accept = resolve)))

function Harness({
  attachments = [],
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

  const submit = useComposerSubmit({
    ...draft,
    activeQueueSessionKey: scope,
    attachments,
    busy: false,
    disabled: false,
    drainNextQueued: async () => false,
    exitQueuedEdit: () => false,
    inputDisabled: false,
    onCancel: () => {},
    onSteer: async () => true,
    onSteerHidden: async () => true,
    onSubmit: submitToGateway,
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
  clearSessionDraft(SCOPE)
  clearSessionDraft(OTHER)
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
