import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $parkedQueueSessions,
  $queuedPromptsBySession,
  acquireQueuedPromptEditHold,
  enqueueQueuedPrompt,
  getQueuedPrompts,
  migrateQueuedPrompts,
  QUEUE_EDIT_HOLD_TTL_MS,
  queuedPromptEditHeld,
  queuedPromptEditHoldStorageKey,
  releaseQueuedPromptEditHold,
  removeQueuedPrompt,
  resetQueuedPromptEditHoldsForTests
} from '@/store/composer-queue'
import { clearNotifications } from '@/store/notifications'
import { setSessionsLoading } from '@/store/session'

import type { ChatBarProps } from '../types'

import { useComposerQueue } from './use-composer-queue'

// HADESK-651 review: the edit hold on a queued row is shared by everything that can drain the
// queue. A second composer on the same chat (or another window) must not send a head that is open
// in an editor, or the editor closes and the half-typed revision is lost.

const SESSION_KEY = 'stored-session-edit-hold'

type Submit = ChatBarProps['onSubmit']

function renderComposer(onSubmit: Submit, busy = true, onSteer: ChatBarProps['onSteer'] = vi.fn(async () => true)) {
  const draftRef = { current: '' }
  const queueEditRef: { current: { entryId: string; sessionKey: string } | null } = { current: null }
  const onCancel = vi.fn()

  return renderHook(
    (props: { busy: boolean }) =>
      useComposerQueue({
        activeQueueSessionKey: SESSION_KEY,
        attachments: [],
        busy: props.busy,
        clearDraft: () => undefined,
        draftRef,
        focusInput: () => undefined,
        loadIntoComposer: () => undefined,
        onCancel,
        onSteer,
        onSubmit,
        queueEditRef,
        queueSessionKey: SESSION_KEY,
        sessionId: 'rt-session-edit-hold'
      }),
    { initialProps: { busy } }
  )
}

const queueTwo = () => {
  enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'first' })
  enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'second' })

  return getQueuedPrompts(SESSION_KEY)
}

const settle = () =>
  act(async () => {
    await new Promise(resolve => window.setTimeout(resolve, 0))
  })

const queuedTexts = () => getQueuedPrompts(SESSION_KEY).map(entry => entry.text)

const onSubmitNever: Submit = async () => false

/** Another window's lease on a row (or, with `expiresAt` null, its release): written to that
 *  row's storage key, then announced the way the browser does. */
function holdFromAnotherWindow(entryId: string, expiresAt: null | number = Date.now() + QUEUE_EDIT_HOLD_TTL_MS) {
  const key = queuedPromptEditHoldStorageKey(entryId)

  act(() => {
    if (expiresAt === null) {
      window.localStorage.removeItem(key)
    } else {
      window.localStorage.setItem(key, JSON.stringify({ expiresAt, ownerId: 'other-window' }))
    }

    window.dispatchEvent(new StorageEvent('storage', { key }))
  })
}

describe('useComposerQueue edit hold across consumers', () => {
  let sent: string[]
  let onSubmit: Submit

  beforeEach(() => {
    window.localStorage.clear()
    $queuedPromptsBySession.set({})
    $parkedQueueSessions.set({})
    resetQueuedPromptEditHoldsForTests()
    clearNotifications()
    setSessionsLoading(false)
    sent = []
    onSubmit = vi.fn<Submit>(async text => {
      sent.push(text)

      return true
    })
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    $queuedPromptsBySession.set({})
    $parkedQueueSessions.set({})
    resetQueuedPromptEditHoldsForTests()
    clearNotifications()
    setSessionsLoading(true)
  })

  it('a peer composer does not send #1 while another composer is editing it', async () => {
    const [first] = queueTwo()
    const editor = renderComposer(onSubmit)
    const peer = renderComposer(onSubmit)

    act(() => editor.result.current.beginQueuedEdit(first!))
    act(() => editor.result.current.setQueuedEditText('first, half ty'))
    editor.rerender({ busy: false })
    peer.rerender({ busy: false })
    await settle()

    // Neither the half-typed head nor the row behind it went out, from either composer.
    expect(sent).toEqual([])
    expect(queuedTexts()).toEqual(['first', 'second'])
    // The editor is still open on its row with the live revision.
    expect(editor.result.current.queueEdit?.entryId).toBe(first!.id)
    expect(editor.result.current.getQueuedEditText()).toBe('first, half ty')
    expect(editor.result.current.queueEditHoldsHead).toBe(true)
    // An empty Enter in the peer composer does not jump the held head either.
    await act(async () => {
      expect(await peer.result.current.drainNextQueued()).toBe(false)
    })
    expect(sent).toEqual([])
  })

  it('saving the held #1 sends the edited text, never the original', async () => {
    const [first] = queueTwo()
    const editor = renderComposer(onSubmit)
    const peer = renderComposer(onSubmit)

    act(() => editor.result.current.beginQueuedEdit(first!))
    editor.rerender({ busy: false })
    peer.rerender({ busy: false })
    await settle()
    act(() => editor.result.current.setQueuedEditText('first, edited'))
    act(() => {
      editor.result.current.exitQueuedEdit('save')
    })

    await waitFor(() => expect(sent).toContain('first, edited'))
    expect(sent).not.toContain('first')
    expect(sent[0]).toBe('first, edited')
  })

  it('cancelling the held #1 releases it and the original is sent', async () => {
    const [first] = queueTwo()
    const editor = renderComposer(onSubmit)
    const peer = renderComposer(onSubmit)

    act(() => editor.result.current.beginQueuedEdit(first!))
    editor.rerender({ busy: false })
    peer.rerender({ busy: false })
    await settle()
    act(() => editor.result.current.setQueuedEditText('thrown away'))
    act(() => {
      editor.result.current.exitQueuedEdit('cancel')
    })

    await waitFor(() => expect(sent[0]).toBe('first'))
    expect(sent).not.toContain('thrown away')
  })

  it('editing #2 still lets #1 drain at once, and #2 is not sent under its editor', async () => {
    const [, second] = queueTwo()
    const editor = renderComposer(onSubmit)
    const peer = renderComposer(onSubmit)

    act(() => editor.result.current.beginQueuedEdit(second!))
    act(() => editor.result.current.setQueuedEditText('second, half ty'))
    editor.rerender({ busy: false })
    peer.rerender({ busy: false })

    await waitFor(() => expect(sent).toContain('first'))
    await settle()
    // #2 is now the head, still open in its editor, and held against both composers.
    expect(sent).not.toContain('second')
    expect(queuedTexts()).toEqual(['second'])
    expect(editor.result.current.queueEdit?.entryId).toBe(second!.id)
    expect(editor.result.current.getQueuedEditText()).toBe('second, half ty')
  })

  it('unmounting the editing composer releases the hold and wakes the peer to drain #1', async () => {
    const [first] = queueTwo()
    const editor = renderComposer(onSubmit)
    const peer = renderComposer(onSubmit)

    act(() => editor.result.current.beginQueuedEdit(first!))
    editor.rerender({ busy: false })
    peer.rerender({ busy: false })
    await settle()
    expect(sent).toEqual([])
    expect(queuedPromptEditHeld(first!.id)).toBe(true)

    editor.unmount()

    expect(queuedPromptEditHeld(first!.id)).toBe(false)
    await waitFor(() => expect(sent[0]).toBe('first'))
  })

  it('removing the row being edited releases its hold', () => {
    const [first] = queueTwo()
    const editor = renderComposer(onSubmit)

    act(() => editor.result.current.beginQueuedEdit(first!))
    expect(queuedPromptEditHeld(first!.id)).toBe(true)
    act(() => {
      removeQueuedPrompt(SESSION_KEY, first!.id)
    })

    expect(editor.result.current.queueEdit).toBeNull()
    expect(queuedPromptEditHeld(first!.id)).toBe(false)
  })

  it('a row held by another editor cannot be opened, sent or steered by a peer', async () => {
    const [first] = queueTwo()
    const editor = renderComposer(onSubmit)
    const peer = renderComposer(onSubmit)

    act(() => editor.result.current.beginQueuedEdit(first!))
    act(() => peer.result.current.beginQueuedEdit(first!))
    expect(peer.result.current.queueEdit).toBeNull()

    // Busy: no interrupt-and-send, no steer of the row under its editor.
    await act(async () => {
      expect(await peer.result.current.sendQueuedNow(first!.id)).toBe(false)
      expect(await peer.result.current.steerQueuedNow(first!.id)).toBe(false)
    })
    // Idle: no direct send either.
    peer.rerender({ busy: false })
    await act(async () => {
      expect(await peer.result.current.sendQueuedNow(first!.id)).toBe(false)
    })

    expect(sent).toEqual([])
    expect(queuedTexts()).toEqual(['first', 'second'])
  })

  it('a head held by an editor in another window holds this composer, until it is released', async () => {
    const [first] = queueTwo()
    holdFromAnotherWindow(first!.id)
    const composer = renderComposer(onSubmit, false)
    await settle()

    expect(sent).toEqual([])
    expect(queuedTexts()).toEqual(['first', 'second'])

    holdFromAnotherWindow(first!.id, null)

    await waitFor(() => expect(sent[0]).toBe('first'))
    expect(composer.result.current.queueEdit).toBeNull()
  })

  it('a hold whose window stopped renewing it runs out and does not wedge the queue', async () => {
    const [first] = queueTwo()
    // Already past its lease: the window that took it is gone.
    holdFromAnotherWindow(first!.id, Date.now() - 1)
    renderComposer(onSubmit, false)

    await waitFor(() => expect(sent[0]).toBe('first'))
  })

  it('a live lease that runs out while a composer waits on it wakes that composer', async () => {
    const [first] = queueTwo()
    holdFromAnotherWindow(first!.id, Date.now() + 60)
    renderComposer(onSubmit, false)
    await settle()
    expect(sent).toEqual([])

    await waitFor(() => expect(sent[0]).toBe('first'))
  })
})

// Review round 2 on the shared hold: sends in flight, re-keyed queues, and what wakes a drain.
describe('useComposerQueue edit hold: sends, re-keys and wake-ups', () => {
  beforeEach(() => {
    window.localStorage.clear()
    $queuedPromptsBySession.set({})
    $parkedQueueSessions.set({})
    resetQueuedPromptEditHoldsForTests()
    clearNotifications()
    setSessionsLoading(false)
  })

  afterEach(() => {
    cleanup()
    $queuedPromptsBySession.set({})
    $parkedQueueSessions.set({})
    resetQueuedPromptEditHoldsForTests()
    clearNotifications()
    setSessionsLoading(true)
  })

  /** A submit the test answers by hand, one call at a time. */
  function manualSubmit() {
    const answers: ((accepted: boolean) => void)[] = []
    const texts: string[] = []

    const onSubmit = vi.fn<Submit>(text => {
      texts.push(text)

      return new Promise<boolean>(resolve => answers.push(resolve))
    })

    return { answers, onSubmit, texts }
  }

  it('does not open an editor on a row whose send is in flight, from the sender or a peer', async () => {
    const [first] = queueTwo()
    const { answers, onSubmit, texts } = manualSubmit()
    const sender = renderComposer(onSubmit, false)
    const peer = renderComposer(onSubmit, true)

    await waitFor(() => expect(texts).toEqual(['first']))
    // The original text is with the gateway and not yet accepted: the row is still in the queue.
    expect(queuedTexts()).toEqual(['first', 'second'])

    act(() => sender.result.current.beginQueuedEdit(first!))
    act(() => peer.result.current.beginQueuedEdit(first!))

    expect(sender.result.current.queueEdit).toBeNull()
    expect(peer.result.current.queueEdit).toBeNull()
    expect(queuedPromptEditHeld(first!.id)).toBe(false)

    await act(async () => answers[0]!(true))
    await waitFor(() => expect(queuedTexts()).toEqual(['second']))
    // A row that has left the queue is not opened from a stale panel either.
    act(() => peer.result.current.beginQueuedEdit(first!))
    expect(peer.result.current.queueEdit).toBeNull()
  })

  it('a refused send frees the row for editing again', async () => {
    const [first] = queueTwo()
    const { answers, onSubmit, texts } = manualSubmit()
    const sender = renderComposer(onSubmit, false)

    await waitFor(() => expect(texts).toEqual(['first']))
    await act(async () => answers[0]!(false))

    act(() => sender.result.current.beginQueuedEdit(first!))
    expect(sender.result.current.queueEdit?.entryId).toBe(first!.id)
  })

  it('keeps the hold on a row when its queue is re-keyed (store)', () => {
    enqueueQueuedPrompt('rt-old', { attachments: [], text: 'first' })
    const [first] = getQueuedPrompts('rt-old')

    acquireQueuedPromptEditHold(first!.id, 'an-editor')
    migrateQueuedPrompts('rt-old', 'rt-new')

    expect(getQueuedPrompts('rt-new').map(entry => entry.id)).toEqual([first!.id])
    expect(queuedPromptEditHeld(first!.id)).toBe(true)
    releaseQueuedPromptEditHold(first!.id, 'an-editor')
  })

  it('keeps the editor open across a runtime re-key: still held, and Save writes under the new key', async () => {
    enqueueQueuedPrompt('rt-old', { attachments: [], text: 'first' })
    enqueueQueuedPrompt('rt-old', { attachments: [], text: 'second' })
    const [first] = getQueuedPrompts('rt-old')
    const sent: string[] = []

    const onSubmit = vi.fn<Submit>(async text => {
      sent.push(text)

      return true
    })

    // No stored id yet: the queue is keyed by the runtime id, which a backend bounce replaces.
    const composer = renderHook(
      (props: { busy: boolean; runtimeId: string }) =>
        useComposerQueue({
          activeQueueSessionKey: props.runtimeId,
          attachments: [],
          busy: props.busy,
          clearDraft: () => undefined,
          draftRef: { current: '' },
          focusInput: () => undefined,
          loadIntoComposer: () => undefined,
          onCancel: vi.fn(),
          onSteer: undefined,
          onSubmit,
          queueEditRef: { current: null },
          queueSessionKey: null,
          sessionId: props.runtimeId
        }),
      { initialProps: { busy: true, runtimeId: 'rt-old' } }
    )

    act(() => composer.result.current.beginQueuedEdit(first!))
    act(() => composer.result.current.setQueuedEditText('first, half ty'))
    composer.rerender({ busy: true, runtimeId: 'rt-new' })

    // The same row, under the new key, still open in the same editor and still held.
    expect(getQueuedPrompts('rt-old')).toEqual([])
    expect(getQueuedPrompts('rt-new').map(entry => entry.text)).toEqual(['first', 'second'])
    expect(composer.result.current.queueEdit).toEqual({ entryId: first!.id, sessionKey: 'rt-new' })
    expect(composer.result.current.getQueuedEditText()).toBe('first, half ty')
    expect(queuedPromptEditHeld(first!.id)).toBe(true)

    // The run settles under the new key: the held head is not sent, nor the row behind it.
    composer.rerender({ busy: false, runtimeId: 'rt-new' })
    await settle()
    expect(sent).toEqual([])

    act(() => composer.result.current.setQueuedEditText('first, edited'))
    act(() => {
      expect(composer.result.current.exitQueuedEdit('save')).toBe(true)
    })

    await waitFor(() => expect(sent[0]).toBe('first, edited'))
    expect(onSubmit.mock.calls[0]![1]).toEqual(expect.objectContaining({ sessionId: 'rt-new' }))
    expect(queuedPromptEditHeld(first!.id)).toBe(false)
  })

  it('a hold on row #2 (here or elsewhere) or in another chat does not cancel the retry of a failed send of #1', async () => {
    const [, second] = queueTwo()
    const { answers, onSubmit, texts } = manualSubmit()

    const composer = renderComposer(onSubmit, false)
    await waitFor(() => expect(texts).toEqual(['first']))

    // While that send is in flight, open row #2 in THIS composer and toggle an unrelated hold.
    act(() => {
      composer.result.current.beginQueuedEdit(second!)
      acquireQueuedPromptEditHold('a-row-in-another-chat', 'editor-elsewhere')
    })
    act(() => releaseQueuedPromptEditHold('a-row-in-another-chat', 'editor-elsewhere'))

    // The send fails. Its retry must still be scheduled, and must still be for #1.
    await act(async () => answers[0]!(false))

    await waitFor(() => expect(texts).toEqual(['first', 'first']), { timeout: 3000 })
  })

  it('does not open an editor on a row whose manual steer is in flight', async () => {
    const [first] = queueTwo()
    let finishSteer!: (accepted: boolean) => void
    const onSteer = vi.fn(() => new Promise<boolean>(resolve => {
      finishSteer = resolve
    }))

    const composer = renderComposer(onSubmitNever, true, onSteer)

    let steerDone: Promise<boolean> | undefined
    act(() => {
      steerDone = composer.result.current.steerQueuedNow(first!.id)
    })
    await waitFor(() => expect(onSteer).toHaveBeenCalledWith('first'))

    // Opening Edit while the steer is still awaiting acceptance must be refused.
    act(() => composer.result.current.beginQueuedEdit(first!))
    expect(composer.result.current.queueEdit).toBeNull()

    await act(async () => {
      finishSteer(true)
      await steerDone
    })

    expect(getQueuedPrompts(SESSION_KEY).map(entry => entry.text)).toEqual(['second'])
  })

  it('closes its editor when another window turns out to have taken the same row', () => {
    const [first] = queueTwo()
    const composer = renderComposer(onSubmitNever)

    act(() => composer.result.current.beginQueuedEdit(first!))
    expect(composer.result.current.queueEdit?.entryId).toBe(first!.id)

    // Both windows saw the row free and wrote; the other window's write landed last.
    holdFromAnotherWindow(first!.id)

    expect(composer.result.current.queueEdit).toBeNull()
    // The row is the other window's now: still held, and this composer did not release it.
    expect(queuedPromptEditHeld(first!.id)).toBe(true)
  })
})
