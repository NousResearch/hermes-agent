import { JsonRpcGatewayError } from '@hermes/shared'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import type { HermesGateway } from '@/hermes'
import { clearComposerTerminalSelections, mainComposerScope, setComposerTerminalSelection } from '@/store/composer'
import {
  $parkedQueueSessions,
  $queuedPromptsBySession,
  enqueueQueuedPrompt,
  getFrozenQueuedTransport,
  getQueuedPrompts,
  isQueueParked,
  MAX_AUTO_DRAIN_ATTEMPTS,
  parkQueuedPrompts,
  resetFrozenQueuedTransportsForTests,
  simulateComposerQueueReloadForTests
} from '@/store/composer-queue'
import { setPrimaryGateway } from '@/store/gateway'
import { $notifications, clearNotifications } from '@/store/notifications'
import { endReplyPause, markReplyPaused } from '@/store/paused-replies'
import { reconcilePendingSubmissions } from '@/store/pending-submissions'
import {
  $connection,
  $sessions,
  forgetSessionOwnerHintsForSession,
  setSessionOwnerHint,
  setSessionsLoading
} from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

import type { QueueEditState } from '../composer-utils'
import type { ChatBarProps } from '../types'

import { useComposerQueue } from './use-composer-queue'

// The park ↔ drain contract at the hook level. The store tests pin the pure
// pieces (shouldAutoDrain, park bookkeeping); these pin the wiring — the
// auto-drain effect honoring the park, and send-now-while-busy lifting it so
// the settle drain still flows (the regression that sank the old blanket
// interrupt latch).

const SESSION_KEY = 'stored-session-queue-hook'

/** A reply the test settles by hand. */
function deferred() {
  let resolve!: (value: unknown) => void
  let reject!: (reason: unknown) => void

  const promise = new Promise<unknown>((onResolve, onReject) => {
    resolve = onResolve
    reject = onReject
  })

  return { promise, reject, resolve }
}

function renderQueueHook(
  overrides: {
    busy?: boolean
    draft?: string
    onCancel?: () => void
    onSteer?: ChatBarProps['onSteer']
    replaceServerQueued?: (admissionId: string, text: string, submissionId: string) => Promise<unknown>
  } = {}
) {
  const onSubmit = vi.fn<ChatBarProps['onSubmit']>(async () => true)
  const onCancel = overrides.onCancel ?? vi.fn()
  const onSteer = overrides.onSteer
  const queueEditRef: { current: QueueEditState | null } = { current: null }
  const draftRef = { current: overrides.draft ?? '' }

  const hook = renderHook(
    ({ busy }: { busy: boolean }) =>
      useComposerQueue({
        activeQueueSessionKey: SESSION_KEY,
        attachments: [],
        busy,
        clearDraft: () => {
          draftRef.current = ''
        },
        draftRef,
        focusInput: () => undefined,
        loadIntoComposer: (text: string) => {
          draftRef.current = text
        },
        onCancel,
        onSteer,
        onSubmit,
        queueEditRef,
        queueSessionKey: SESSION_KEY,
        replaceServerQueued: overrides.replaceServerQueued,
        sessionId: 'rt-session-queue-hook'
      }),
    { initialProps: { busy: overrides.busy ?? false } }
  )

  return { draftRef, hook, onCancel, onSubmit }
}

describe('useComposerQueue park integration', () => {
  beforeEach(() => {
    window.localStorage.clear()
    $queuedPromptsBySession.set({})
    $parkedQueueSessions.set({})
    resetFrozenQueuedTransportsForTests()
    clearNotifications()
    clearComposerTerminalSelections()
    clearNotifications()
    resetFrozenQueuedTransportsForTests()
    setSessionsLoading(false)
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    // Queue writes merge into the localStorage copy (the cross-window source of truth), not the atom:
    // resetting only the atom leaves this test's rows in storage, and the next test's first enqueue
    // brings them back.
    window.localStorage.clear()
    $queuedPromptsBySession.set({})
    $parkedQueueSessions.set({})
    resetFrozenQueuedTransportsForTests()
    clearNotifications()
    clearComposerTerminalSelections()
    clearNotifications()
    resetFrozenQueuedTransportsForTests()
    setSessionsLoading(true)
  })

  it('admits native Queue through submit and retains an uncertain draft without a local replay', async () => {
    $connection.set({ mode: 'local', wsUrl: 'ws://localhost/api/ws?native_dial=unminted' } as HermesConnection)
    const draftRef = { current: 'durable queue' }
    const clearDraft = vi.fn(() => {
      draftRef.current = ''
    })
    const onSubmit = vi.fn<ChatBarProps['onSubmit']>().mockResolvedValue(false)

    const hook = renderHook(
      ({ busy }) =>
        useComposerQueue({
          activeQueueSessionKey: SESSION_KEY,
          attachments: [],
          busy,
          clearDraft,
          draftRef,
          focusInput: () => undefined,
          loadIntoComposer: () => undefined,
          onCancel: vi.fn(),
          onSteer: undefined,
          onSubmit,
          queueEditRef: { current: null },
          queueSessionKey: SESSION_KEY,
          sessionId: 'rt-session-queue-hook'
        }),
      { initialProps: { busy: true } }
    )

    try {
      await act(async () => {
        await hook.result.current.queueCurrentDraft()
      })
      expect(onSubmit).toHaveBeenCalledWith(
        'durable queue',
        expect.objectContaining({ fromQueue: true, storedSessionId: SESSION_KEY })
      )
      expect(draftRef.current).toBe('durable queue')
      expect(getQueuedPrompts(SESSION_KEY)).toEqual([])
      onSubmit.mockResolvedValue(true)
      await act(async () => {
        await hook.result.current.queueCurrentDraft()
      })
      expect(clearDraft).toHaveBeenCalledTimes(1)
      hook.rerender({ busy: false })
      await act(async () => {
        await Promise.resolve()
      })
      expect(onSubmit).toHaveBeenCalledTimes(2)
    } finally {
      $connection.set(null)
    }
  })

  it('removes only the queued file occurrence when an edit beats the ACK', async () => {
    $connection.set({ mode: 'local', wsUrl: 'ws://localhost/api/ws?native_dial=unminted' } as HermesConnection)
    const sent = { id: 'clip', occurrenceId: 'sent', label: 'clip.mp4', kind: 'file' as const }
    const added = { ...sent, occurrenceId: 'added' }
    const ack = Promise.withResolvers<boolean>()
    const clearDraft = vi.fn()
    const editorRevisionRef = { current: 1 }
    mainComposerScope.$attachments.set([sent])
    const hook = renderHook(() =>
      useComposerQueue({
        activeQueueSessionKey: SESSION_KEY,
        attachments: [sent],
        busy: true,
        clearDraft,
        editorRevisionRef,
        draftRef: { current: 'queued' },
        focusInput: vi.fn(),
        loadIntoComposer: vi.fn(),
        onCancel: vi.fn(),
        onSteer: undefined,
        onSubmit: () => ack.promise,
        queueEditRef: { current: null },
        queueSessionKey: SESSION_KEY,
        sessionId: 'rt-session-queue-hook'
      })
    )
    try {
      const pending = hook.result.current.queueCurrentDraft()
      editorRevisionRef.current++
      mainComposerScope.$attachments.set([sent, added])
      await act(async () => {
        ack.resolve(true)
        await pending
      })
      expect(clearDraft).not.toHaveBeenCalled()
      expect(mainComposerScope.$attachments.get()).toEqual([added])
    } finally {
      mainComposerScope.clear()
      $connection.set(null)
    }
  })

  it('does not clear the next session draft when a queue ACK arrives after navigation', async () => {
    $connection.set({ mode: 'local', wsUrl: 'ws://localhost/api/ws?native_dial=unminted' } as HermesConnection)
    let accept!: (value: boolean) => void
    const clearDraft = vi.fn()
    const draftRef = { current: 'same text' }

    const hook = renderHook(
      ({ key }) =>
        useComposerQueue({
          activeQueueSessionKey: key,
          attachments: [],
          busy: true,
          clearDraft,
          draftRef,
          focusInput: () => undefined,
          loadIntoComposer: () => undefined,
          onCancel: vi.fn(),
          onSteer: undefined,
          onSubmit: () =>
            new Promise<boolean>(resolve => {
              accept = resolve
            }),
          queueEditRef: { current: null },
          queueSessionKey: key,
          sessionId: key
        }),
      { initialProps: { key: 'outgoing' } }
    )

    try {
      let pending: boolean | Promise<boolean> = false
      act(() => {
        pending = hook.result.current.queueCurrentDraft()
      })
      hook.rerender({ key: 'incoming' })
      await act(async () => {
        accept(true)
        await pending
      })
      expect(clearDraft).not.toHaveBeenCalled()
    } finally {
      $connection.set(null)
    }
  })

  it('reschedules rejected foreground drains to a bounded stop and keeps manual recovery', async () => {
    vi.useFakeTimers()

    try {
      const entry = enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'recoverable' })!
      const { hook, onSubmit } = renderQueueHook({ busy: true })
      onSubmit.mockResolvedValue(false)
      hook.rerender({ busy: false })
      await act(async () => {
        await Promise.resolve()
      })

      for (let attempt = 1; attempt < MAX_AUTO_DRAIN_ATTEMPTS; attempt++) {
        await act(async () => {
          await vi.advanceTimersByTimeAsync(30_000)
        })
      }

      expect(onSubmit).toHaveBeenCalledTimes(MAX_AUTO_DRAIN_ATTEMPTS)

      for (const [, options] of onSubmit.mock.calls) {
        expect(options).toMatchObject({ submission_id: entry.id })
      }

      await act(async () => {
        await vi.advanceTimersByTimeAsync(300_000)
      })
      expect(onSubmit).toHaveBeenCalledTimes(MAX_AUTO_DRAIN_ATTEMPTS)
      expect(getQueuedPrompts(SESSION_KEY).map(item => item.text)).toEqual(['recoverable'])
      onSubmit.mockResolvedValue(true)
      await act(async () => {
        await hook.result.current.sendQueuedNow(entry.id)
      })
      expect(getQueuedPrompts(SESSION_KEY)).toEqual([])
    } finally {
      vi.useRealTimers()
    }
  })

  it('cancels a pending retry on unmount without losing the queued entry', async () => {
    vi.useFakeTimers()

    try {
      enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'keep on disconnect' })
      const { hook, onSubmit } = renderQueueHook({ busy: true })
      onSubmit.mockRejectedValue(new Error('unavailable'))
      hook.rerender({ busy: false })
      await act(async () => {
        await Promise.resolve()
      })
      expect(vi.getTimerCount()).toBeGreaterThan(0)
      hook.unmount()
      await act(async () => {
        await vi.advanceTimersByTimeAsync(300_000)
      })
      expect(onSubmit).toHaveBeenCalledTimes(1)
      expect(getQueuedPrompts(SESSION_KEY)).toHaveLength(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it('sends every entry waiting at a pop as one message with all attachments; a command and a lone entry go unchanged', async () => {
    const shot = { id: 'img-a', kind: 'image', label: 'a.png', path: '/home/u/a.png' } as const
    const doc = { id: 'file-b', kind: 'file', label: 'b.md', path: '/home/u/b.md' } as const
    const one = enqueueQueuedPrompt(SESSION_KEY, { attachments: [shot], text: 'one' })!
    const two = enqueueQueuedPrompt(SESSION_KEY, { attachments: [doc], text: 'two' })!
    enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: '/usage' })
    const three = enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'three' })!

    const { hook, onSubmit } = renderQueueHook()

    // Each pop starts a turn; the next pop happens when that turn settles.
    for (const calls of [1, 2, 3]) {
      await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(calls))
      hook.rerender({ busy: true })
      hook.rerender({ busy: false })
    }

    const [batch, command, lone] = onSubmit.mock.calls

    expect(batch?.[0]).toBe('one\n\ntwo')
    expect(batch?.[1]?.attachments?.map(a => a.id)).toEqual(['img-a', 'file-b'])
    expect(batch?.[1]?.submission_id).toMatch(new RegExp(`^${one.id}\\+1\\.`))
    expect(batch?.[1]?.submission_id).not.toBe(two.id)
    expect(command?.[0]).toBe('/usage')
    expect(lone?.[0]).toBe('three')
    expect(lone?.[1]).toMatchObject({ attachments: [], fromQueue: true, submission_id: three.id })
    expect(lone?.[1]?.displayText).toBeUndefined()
    expect(getQueuedPrompts(SESSION_KEY)).toHaveLength(0)
  })

  it('holds a parked queue at the idle settle (the Stop edge)', async () => {
    enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'halted' })
    parkQueuedPrompts(SESSION_KEY)

    const { hook, onSubmit } = renderQueueHook({ busy: true })

    // The Stop settle: busy flips false with the park in place.
    hook.rerender({ busy: false })

    await act(async () => {
      await Promise.resolve()
    })

    expect(onSubmit).not.toHaveBeenCalled()
    expect(getQueuedPrompts(SESSION_KEY)).toHaveLength(1)
  })

  it('holds the queue while the reply is paused for an automatic continuation, then drains it', async () => {
    enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'after the continuation' })
    markReplyPaused(SESSION_KEY)

    try {
      const { onSubmit } = renderQueueHook()

      await act(async () => {
        await Promise.resolve()
      })
      expect(onSubmit).not.toHaveBeenCalled()

      act(() => endReplyPause(SESSION_KEY))

      await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1))
    } finally {
      endReplyPause(SESSION_KEY)
    }
  })

  // The composer's key is the chat's lineage root; a compressed chat's pause is marked under the id its
  // runtime shows (the compression tip).
  it("holds a compressed chat's queue while its reply is paused under its tip id", async () => {
    $sessions.set([{ _lineage_root_id: SESSION_KEY, id: 'compression-tip' } as SessionInfo])
    enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'after the continuation' })
    markReplyPaused('compression-tip')

    try {
      const { onSubmit } = renderQueueHook()

      await act(async () => {
        await Promise.resolve()
      })
      expect(onSubmit).not.toHaveBeenCalled()

      act(() => endReplyPause('compression-tip'))

      await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1))
    } finally {
      endReplyPause('compression-tip')
      $sessions.set([])
    }
  })

  // A gateway-owned queue would admit the send into the owner's FIFO at once and
  // draw it in the thread as the next turn's prompt: a visible row between the
  // paused reply and its continuation, so the reply read "Response stopped".
  it('keeps a send made while the reply is paused in the local queue, then sends it after the pause', async () => {
    $connection.set({ mode: 'local', wsUrl: 'ws://localhost/api/ws?native_dial=unminted' } as HermesConnection)
    markReplyPaused(SESSION_KEY)

    try {
      const { draftRef, hook, onSubmit } = renderQueueHook({ draft: 'after the continuation' })

      await act(async () => {
        await hook.result.current.queueCurrentDraft()
      })

      expect(onSubmit).not.toHaveBeenCalled()
      expect(getQueuedPrompts(SESSION_KEY).map(entry => [entry.text, entry.serverStatus])).toEqual([
        ['after the continuation', undefined]
      ])
      expect(draftRef.current).toBe('')

      act(() => endReplyPause(SESSION_KEY))

      await waitFor(() =>
        expect(onSubmit).toHaveBeenCalledWith(
          'after the continuation',
          expect.objectContaining({ fromQueue: true, storedSessionId: SESSION_KEY })
        )
      )
    } finally {
      endReplyPause(SESSION_KEY)
      $connection.set(null)
    }
  })

  it('does not deliver a held message into the running continuation on a second Enter', async () => {
    enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'after the continuation' })
    markReplyPaused(SESSION_KEY)
    const onSteer = vi.fn(async () => true)
    const onCancel = vi.fn()

    try {
      const { hook, onSubmit } = renderQueueHook({ busy: true, onCancel, onSteer })
      const [head] = getQueuedPrompts(SESSION_KEY)

      await act(async () => {
        await hook.result.current.deliverQueuedNow(head.id)
        await hook.result.current.drainNextQueued()
      })

      expect(onSteer).not.toHaveBeenCalled()
      expect(onCancel).not.toHaveBeenCalled()
      expect(onSubmit).not.toHaveBeenCalled()
      expect(getQueuedPrompts(SESSION_KEY)).toHaveLength(1)
    } finally {
      endReplyPause(SESSION_KEY)
    }
  })

  // The queue panel's row buttons call sendQueuedNow / steerQueuedNow themselves (queue-slot.tsx).
  it.each([
    ['while the reply waits for its continuation', false],
    ['while the continuation runs', true]
  ])("holds a queued row against the panel's send and steer buttons %s", async (_phase, busy) => {
    enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'after the continuation' })
    markReplyPaused(SESSION_KEY)
    const onSteer = vi.fn(async () => true)
    const onCancel = vi.fn()

    try {
      const { hook, onSubmit } = renderQueueHook({ busy, onCancel, onSteer })
      const [head] = getQueuedPrompts(SESSION_KEY)

      await act(async () => {
        expect(await hook.result.current.sendQueuedNow(head.id)).toBe(false)
        expect(await hook.result.current.steerQueuedNow(head.id)).toBe(false)
      })

      expect(onSubmit).not.toHaveBeenCalled()
      expect(onCancel).not.toHaveBeenCalled()
      expect(onSteer).not.toHaveBeenCalled()
      expect(getQueuedPrompts(SESSION_KEY)).toHaveLength(1)

      // Once the pause is over the queue drains by itself.
      act(() => endReplyPause(SESSION_KEY))
      hook.rerender({ busy: false })
      await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1))
      expect(onCancel).not.toHaveBeenCalled()
    } finally {
      endReplyPause(SESSION_KEY)
    }
  })

  // The actions ask the store as they run: the panel can still hold the pair it was handed before the reply paused.
  it('holds a queued row against send and steer actions handed out before the reply paused', async () => {
    enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'after the continuation' })
    const onSteer = vi.fn(async () => true)
    const onCancel = vi.fn()

    try {
      const { hook, onSubmit } = renderQueueHook({ busy: true, onCancel, onSteer })
      const [head] = getQueuedPrompts(SESSION_KEY)
      const { sendQueuedNow, steerQueuedNow } = hook.result.current

      act(() => markReplyPaused(SESSION_KEY))

      await act(async () => {
        expect(await sendQueuedNow(head.id)).toBe(false)
        expect(await steerQueuedNow(head.id)).toBe(false)
      })

      expect(onCancel).not.toHaveBeenCalled()
      expect(onSteer).not.toHaveBeenCalled()
      expect(onSubmit).not.toHaveBeenCalled()
      expect(getQueuedPrompts(SESSION_KEY)).toHaveLength(1)
    } finally {
      endReplyPause(SESSION_KEY)
    }
  })

  // A second Enter falls back to send-now's interrupt when its steer is refused. The reply can pause while that
  // steer is still being answered, and the interrupt would then stop the continuation.
  it('does not interrupt the continuation when a steer asked before the pause is refused', async () => {
    const entry = enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'after the continuation' })!

    let answer: (accepted: boolean) => void = () => {}

    const onSteer = vi.fn(() => new Promise<boolean>(resolve => (answer = resolve)))
    const onCancel = vi.fn()

    try {
      const { hook, onSubmit } = renderQueueHook({ busy: true, onCancel, onSteer })

      let delivered: Promise<unknown> = Promise.resolve()

      await act(async () => {
        delivered = hook.result.current.deliverQueuedNow(entry.id)
        await Promise.resolve()
      })
      expect(onSteer).toHaveBeenCalledTimes(1)

      act(() => markReplyPaused(SESSION_KEY))

      await act(async () => {
        answer(false)
        expect(await delivered).toBe(false)
      })

      expect(onCancel).not.toHaveBeenCalled()
      expect(onSubmit).not.toHaveBeenCalled()
      expect(getQueuedPrompts(SESSION_KEY).map(queued => queued.id)).toEqual([entry.id])
    } finally {
      endReplyPause(SESSION_KEY)
    }
  })

  it('drainNextQueued sends a parked entry and lifts the park (manual resume)', async () => {
    enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'resumed' })
    parkQueuedPrompts(SESSION_KEY)

    const { hook, onSubmit } = renderQueueHook()

    await act(async () => {
      await hook.result.current.drainNextQueued()
    })

    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(isQueueParked(SESSION_KEY)).toBe(false)
  })

  it('sendQueuedNow while busy unparks so the settle drain flows (no stale latch)', async () => {
    const first = enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'first' })
    enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'send me now' })
    parkQueuedPrompts(SESSION_KEY)

    const { hook, onCancel, onSubmit } = renderQueueHook({ busy: true })
    const target = getQueuedPrompts(SESSION_KEY).find(e => e.id !== first!.id)!

    act(() => {
      hook.result.current.sendQueuedNow(target.id)
    })

    // The interrupt fired and the park lifted — this interrupt exists to reach
    // the queue, not to halt it, so it is never replayed as a Stop.
    expect(onCancel).toHaveBeenCalledTimes(1)
    expect(onCancel).toHaveBeenCalledWith('advance')
    expect(isQueueParked(SESSION_KEY)).toBe(false)

    // Turn settles → the promoted entry drains.
    hook.rerender({ busy: false })

    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1))
    expect(onSubmit.mock.calls[0]?.[0]).toBe('send me now')
  })

  it('Send pressed while the machine drops mid-reply reaches for the machine once, not on every retry', async () => {
    setSessionOwnerHint(SESSION_KEY, { connectionId: 'away', profile: 'default' })

    try {
      enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'lentil soup' })
      const { hook, onSubmit } = renderQueueHook({ busy: true })
      onSubmit.mockResolvedValue(false)

      act(() => void hook.result.current.sendQueuedNow(getQueuedPrompts(SESSION_KEY)[0]!.id))
      vi.useFakeTimers()
      hook.rerender({ busy: false })
      await act(async () => void (await vi.advanceTimersByTimeAsync(10_000)))

      expect(onSubmit).toHaveBeenCalledTimes(1)
      expect(onSubmit.mock.calls[0]?.[1]).not.toHaveProperty('automatic')
      expect(getQueuedPrompts(SESSION_KEY)).toHaveLength(1)
    } finally {
      vi.useRealTimers()
      forgetSessionOwnerHintsForSession(SESSION_KEY)
    }
  })

  it('a rejected steer leaves the entry queued so the settle drain still sends it', async () => {
    const entry = enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'kept on reject' })
    const onSteer = vi.fn(async () => false)
    const { hook, onSubmit } = renderQueueHook({ busy: true, onSteer })

    await act(async () => {
      expect(await hook.result.current.steerQueuedNow(entry!.id)).toBe(false)
    })

    expect(getQueuedPrompts(SESSION_KEY)).toHaveLength(1)

    // Turn settles → the surviving entry drains normally.
    hook.rerender({ busy: false })
    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1))
    expect(onSubmit.mock.calls[0]?.[0]).toBe('kept on reject')
  })

  it('steerQueuedNow refuses unsteerable entries (slash commands execute, never steer)', async () => {
    const slash = enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: '/compress' })
    const onSteer = vi.fn(async () => true)

    // Busy, but a slash command never steers. (Idle needs no case of its own:
    // an idle session auto-drains its queue, so there is never an entry left
    // to steer — asserting that here would just re-test auto-drain.)
    const busy = renderQueueHook({ busy: true, onSteer })

    await act(async () => {
      expect(await busy.hook.result.current.steerQueuedNow(slash!.id)).toBe(false)
    })

    expect(onSteer).not.toHaveBeenCalled()
    expect(getQueuedPrompts(SESSION_KEY)).toHaveLength(1)
  })

  it('a delivered steer lifts the park so the rest of the queue flows', async () => {
    const steerable = enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'redirect' })
    enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'follows after' })
    parkQueuedPrompts(SESSION_KEY)

    const onSteer = vi.fn(async () => true)
    const { hook } = renderQueueHook({ busy: true, onSteer })

    await act(async () => {
      expect(await hook.result.current.steerQueuedNow(steerable!.id)).toBe(true)
    })

    expect(isQueueParked(SESSION_KEY)).toBe(false)
    expect(getQueuedPrompts(SESSION_KEY)).toHaveLength(1)
  })

  it('auto-drains a restored queue once the session list finishes loading', async () => {
    setSessionsLoading(true)
    enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'send after load' })

    const { hook, onSubmit } = renderQueueHook()

    await act(async () => {
      await Promise.resolve()
    })
    expect(onSubmit).not.toHaveBeenCalled()

    setSessionsLoading(false)
    hook.rerender({ busy: false })

    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1))
    expect(getQueuedPrompts(SESSION_KEY)).toHaveLength(0)
  })

  describe('deliverQueuedNow (double-Enter while busy)', () => {
    it('steers a text entry into the live turn instead of interrupting it', async () => {
      const entry = enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'fix the header too' })!
      const onSteer = vi.fn(async () => true)
      const { hook, onCancel, onSubmit } = renderQueueHook({ busy: true, onSteer })

      await act(async () => {
        expect(await hook.result.current.deliverQueuedNow(entry.id)).toBe(true)
      })

      expect(onSteer).toHaveBeenCalledWith('fix the header too', 'interrupt')
      expect(onCancel).not.toHaveBeenCalled()
      expect(onSubmit).not.toHaveBeenCalled()
      expect(getQueuedPrompts(SESSION_KEY)).toHaveLength(0)
    })

    it.each(['accepted', 'refused'])(
      'steers a message the gateway holds and never stops the turn (%s)',
      async answer => {
        $queuedPromptsBySession.set({
          [SESSION_KEY]: [
            {
              attachments: [],
              id: 'adm-1',
              queuedAt: 1,
              serverControls: ['steer', 'replace'],
              serverStatus: 'queued',
              text: 'what day is it'
            }
          ]
        })

        const request = vi.fn(async (_method: string, _params?: unknown) => {
          if (answer === 'refused') {
            throw new JsonRpcGatewayError('runtime_draining', { data: { reason: 'runtime_draining' } })
          }

          return {}
        })

        setPrimaryGateway({ request } as unknown as HermesGateway)
        $sessions.set([{ id: SESSION_KEY } as SessionInfo])

        try {
          const { hook, onCancel } = renderQueueHook({ busy: true, onSteer: vi.fn(async () => true) })

          await act(async () => {
            expect(await hook.result.current.deliverQueuedNow('adm-1')).toBe(answer === 'accepted')
          })

          expect(request).toHaveBeenCalledTimes(1)
          expect(request.mock.calls[0].slice(0, 2)).toEqual([
            'prompt.steer_queued',
            expect.objectContaining({ admission_id: 'adm-1' })
          ])
          expect(onCancel).not.toHaveBeenCalled()
        } finally {
          setPrimaryGateway(null)
          $sessions.set([])
        }
      }
    )

    it('sends a message the gateway holds through its owner, and never interrupts on its own (#143689)', async () => {
      const row = { attachments: [], queuedAt: 1, serverControls: ['send_next'], serverStatus: 'queued' }
      $queuedPromptsBySession.set({
        [SESSION_KEY]: [
          { ...row, id: 'adm-1', text: 'first' },
          { ...row, id: 'adm-2', text: 'second' }
        ]
      })
      const request = vi.fn(async (_method: string, _params?: unknown) => ({}))
      setPrimaryGateway({ request } as unknown as HermesGateway)
      $sessions.set([{ id: SESSION_KEY } as SessionInfo])

      try {
        const { hook, onCancel, onSubmit } = renderQueueHook({ busy: true })

        await act(async () => {
          expect(await hook.result.current.sendQueuedNow('adm-2')).toBe(true)
        })

        expect(request.mock.calls.map(call => call.slice(0, 2))).toEqual([
          ['prompt.send_queued_next', expect.objectContaining({ admission_id: 'adm-2' })]
        ])
        expect(onCancel).not.toHaveBeenCalled()
        expect(onSubmit).not.toHaveBeenCalled()
      } finally {
        setPrimaryGateway(null)
        $sessions.set([])
      }
    })

    it('falls back to send-now (interrupt) when the live turn refuses the steer', async () => {
      const other = enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'older' })!
      const entry = enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'refused' })!
      const onSteer = vi.fn(async () => false)
      const { hook, onCancel } = renderQueueHook({ busy: true, onSteer })

      await act(async () => {
        await hook.result.current.deliverQueuedNow(entry.id)
      })

      expect(onSteer).toHaveBeenCalledTimes(1)
      expect(onCancel).toHaveBeenCalledTimes(1)
      expect(onCancel).toHaveBeenCalledWith('advance')
      expect(getQueuedPrompts(SESSION_KEY).map(e => e.id)).toEqual([entry.id, other.id])
    })

    it('interrupts directly for a payload a steer cannot carry', async () => {
      const entry = enqueueQueuedPrompt(SESSION_KEY, {
        attachments: [{ id: 'shot', kind: 'image', label: 'shot.png' }],
        text: 'look at this'
      })!

      const onSteer = vi.fn(async () => true)
      const { hook, onCancel } = renderQueueHook({ busy: true, onSteer })

      await act(async () => {
        await hook.result.current.deliverQueuedNow(entry.id)
      })

      expect(onSteer).not.toHaveBeenCalled()
      expect(onCancel).toHaveBeenCalledTimes(1)
    })

    it('a repeat Enter while the steer is in flight never escalates to an interrupt', async () => {
      const entry = enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'once' })!

      let accept: (value: boolean) => void = () => {}

      const onSteer = vi.fn(() => new Promise<boolean>(resolve => (accept = resolve)))
      const { hook, onCancel } = renderQueueHook({ busy: true, onSteer })

      let first: Promise<unknown> = Promise.resolve()

      await act(async () => {
        first = hook.result.current.deliverQueuedNow(entry.id)
        expect(await hook.result.current.deliverQueuedNow(entry.id)).toBe(true)
      })

      await act(async () => {
        accept(true)
        await first
      })

      expect(onSteer).toHaveBeenCalledTimes(1)
      expect(onCancel).not.toHaveBeenCalled()
    })
  })

  it('freezes @terminal selection at enqueue so a later label collision cannot inject unrelated output', async () => {
    setComposerTerminalSelection('zsh:23-58', 'selection A')

    const { draftRef, hook, onSubmit } = renderQueueHook({
      busy: true,
      draft: 'look at @terminal:`zsh:23-58`'
    })

    act(() => {
      expect(hook.result.current.queueCurrentDraft()).toBe(true)
    })

    const queued = getQueuedPrompts(SESSION_KEY)

    expect(queued).toHaveLength(1)
    expect(queued[0]?.text).toBe('look at @terminal:`zsh:23-58`')
    expect(queued[0]?.displayText).toBe('look at @terminal:`zsh:23-58`')
    expect(queued[0]?.text).not.toContain('selection A')
    expect(getFrozenQueuedTransport(queued[0]!.id)).toContain('selection A')
    expect(draftRef.current).toBe('')

    setComposerTerminalSelection('zsh:23-58', 'selection B from another tab')

    await act(async () => {
      await hook.result.current.drainNextQueued()
    })

    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(onSubmit.mock.calls[0]?.[0]).toContain('selection A')
    expect(onSubmit.mock.calls[0]?.[0]).not.toContain('selection B')
    expect(onSubmit.mock.calls[0]?.[1]).toMatchObject({
      displayText: 'look at @terminal:`zsh:23-58`',
      fromQueue: true
    })
  })

  it('blocks drain after a simulated reload when the runtime terminal payload is gone', async () => {
    setComposerTerminalSelection('zsh:23-58', 'selection A')

    const { hook, onSubmit } = renderQueueHook({
      busy: true,
      draft: 'look at @terminal:`zsh:23-58`'
    })

    act(() => {
      expect(hook.result.current.queueCurrentDraft()).toBe(true)
    })

    simulateComposerQueueReloadForTests()

    await act(async () => {
      expect(await hook.result.current.drainNextQueued()).toBe(false)
    })

    expect(onSubmit).not.toHaveBeenCalled()
    expect(getQueuedPrompts(SESSION_KEY)).toHaveLength(1)
    expect($notifications.get().some(n => n.message.includes('Re-select the lines'))).toBe(true)
  })
})

describe('useComposerQueue scope', () => {
  afterEach(() => {
    cleanup()
    window.localStorage.clear()
    $queuedPromptsBySession.set({})
  })

  it('leaving a session for a new chat does not move its queue there (#139190)', () => {
    enqueueQueuedPrompt('session-a', { attachments: [], text: 'for A' })

    type Scope = { activeQueueSessionKey: string; queueSessionKey: null | string; sessionId: null | string }

    const hook = renderHook(
      (scope: Scope) =>
        useComposerQueue({
          ...scope,
          attachments: [],
          busy: true,
          clearDraft: () => undefined,
          draftRef: { current: '' },
          focusInput: () => undefined,
          loadIntoComposer: () => undefined,
          onCancel: vi.fn(),
          onSteer: undefined,
          onSubmit: vi.fn(async () => true),
          queueEditRef: { current: null }
        }),
      {
        initialProps: {
          activeQueueSessionKey: 'session-a',
          queueSessionKey: 'session-a',
          sessionId: 'session-a'
        } as Scope
      }
    )

    expect(hook.result.current.queuedPrompts.map(entry => entry.text)).toEqual(['for A'])
    hook.rerender({ activeQueueSessionKey: '__new__:fresh', queueSessionKey: null, sessionId: null })

    expect(hook.result.current.queuedPrompts).toEqual([])
    expect(getQueuedPrompts('session-a').map(entry => entry.text)).toEqual(['for A'])
  })

  // RT-35: a server-queued row is an admission in the owner's FIFO. Saving its edit asks the owner
  // to replace it; the owner's pending fanout then repaints the card (no client-side edit).
  it('saving an edit of a server-queued row replaces its admission at the owner', async () => {
    reconcilePendingSubmissions(SESSION_KEY, [
      { admission_id: 'adm-1', status: 'queued', user: 'old words', controls: ['steer', 'replace'] }
    ])
    const replaceServerQueued = vi.fn(async () => ({}))
    const { draftRef, hook } = renderQueueHook({ busy: true, draft: 'my draft', replaceServerQueued })

    act(() => hook.result.current.beginQueuedEdit(getQueuedPrompts(SESSION_KEY)[0]!))
    expect(draftRef.current).toBe('old words')
    draftRef.current = 'new words'
    act(() => {
      expect(hook.result.current.exitQueuedEdit('save')).toBe(true)
    })

    expect(replaceServerQueued).toHaveBeenCalledWith('adm-1', 'new words', expect.any(String))
    expect(getQueuedPrompts(SESSION_KEY).map(entry => entry.text)).toEqual(['old words'])
    // The pre-edit draft comes back once the owner accepted the replacement.
    await waitFor(() => expect(draftRef.current).toBe('my draft'))
    expect(hook.result.current.queueEdit).toBeNull()
  })

  it('a refused replacement keeps the edited text as an unsent draft and says why', async () => {
    reconcilePendingSubmissions(SESSION_KEY, [
      { admission_id: 'adm-1', status: 'queued', user: 'old words', controls: ['steer', 'replace'] }
    ])
    clearNotifications()

    const replaceServerQueued = vi.fn(async () => {
      throw Object.assign(new Error('admission_started'), { data: { reason: 'admission_started' } })
    })

    const { draftRef, hook } = renderQueueHook({ busy: true, draft: 'my draft', replaceServerQueued })

    act(() => hook.result.current.beginQueuedEdit(getQueuedPrompts(SESSION_KEY)[0]!))
    draftRef.current = 'new words'
    act(() => {
      expect(hook.result.current.exitQueuedEdit('save')).toBe(true)
    })

    await waitFor(() => expect(hook.result.current.queueEdit).toBeNull())
    // Nothing typed is lost: the edit, then the draft it interrupted.
    expect(draftRef.current).toBe('new words\n\nmy draft')
    expect($notifications.get().some(n => n.kind === 'warning')).toBe(true)
  })

  // Review: the composer stays editable while the owner answers a Save. That answer settles only the
  // save it belongs to and never overwrites text typed since.
  it.each([
    ['accepted', true],
    ['refused', false]
  ])('a %s Save reply keeps the text typed after Save', async (_label, accepted) => {
    reconcilePendingSubmissions(SESSION_KEY, [
      { admission_id: 'adm-1', status: 'queued', user: 'old words', controls: ['steer', 'replace'] }
    ])
    const reply = deferred()
    const { draftRef, hook } = renderQueueHook({
      busy: true,
      draft: 'my draft',
      replaceServerQueued: () => reply.promise
    })

    act(() => hook.result.current.beginQueuedEdit(getQueuedPrompts(SESSION_KEY)[0]!))
    draftRef.current = 'new words'
    act(() => {
      hook.result.current.exitQueuedEdit('save')
    })
    draftRef.current = 'typed after save'
    await act(async () => (accepted ? reply.resolve({}) : reply.reject({ data: { reason: 'admission_started' } })))

    expect(hook.result.current.queueEdit).toBeNull()
    expect(draftRef.current).toBe('typed after save\n\nmy draft')
  })

  // Review: a reply lost in transport leaves the outcome unknown (the owner may have committed the
  // replacement). The edit stays open under the same identity, so Save retries prompt.replace_queued
  // with it (the owner replays a committed one) instead of turning the text into a fresh send.
  it('an unconfirmed Save keeps the edit open and retries under the same identity', async () => {
    reconcilePendingSubmissions(SESSION_KEY, [
      { admission_id: 'adm-1', status: 'queued', user: 'old words', controls: ['steer', 'replace'] }
    ])
    clearNotifications()
    const replies = [deferred(), deferred(), deferred()]
    const replaceServerQueued = vi.fn(
      (_admissionId: string, _text: string, _submissionId: string) =>
        replies[replaceServerQueued.mock.calls.length - 1]!.promise
    )
    const { draftRef, hook } = renderQueueHook({ busy: true, draft: 'my draft', replaceServerQueued })

    act(() => hook.result.current.beginQueuedEdit(getQueuedPrompts(SESSION_KEY)[0]!))
    draftRef.current = 'new words'
    act(() => {
      hook.result.current.exitQueuedEdit('save')
    })
    await act(async () => replies[0]!.reject(new Error('Hermes gateway is not connected')))

    expect(hook.result.current.queueEdit?.entryId).toBe('adm-1')
    expect(draftRef.current).toBe('new words')
    expect($notifications.get().some(n => n.kind === 'warning')).toBe(true)

    // The replacement committed: the owner's snapshot lists it, and the old row is gone. The edit
    // stays open (no plain draft a later Enter would send again).
    act(() =>
      reconcilePendingSubmissions(SESSION_KEY, [{ admission_id: 'adm-2', status: 'queued', user: 'new words' }])
    )
    expect(hook.result.current.queueEdit?.entryId).toBe('adm-1')

    act(() => {
      expect(hook.result.current.exitQueuedEdit('save')).toBe(true)
    })
    const [first, second] = replaceServerQueued.mock.calls
    expect(second).toEqual(['adm-1', 'new words', first![2]])
    await act(async () => replies[1]!.resolve({ admission_id: 'adm-2' }))

    expect(hook.result.current.queueEdit).toBeNull()
    expect(draftRef.current).toBe('my draft')
  })

  it('a changed edit after an unconfirmed Save is a new identity', async () => {
    reconcilePendingSubmissions(SESSION_KEY, [
      { admission_id: 'adm-1', status: 'queued', user: 'old words', controls: ['steer', 'replace'] }
    ])
    const replaceServerQueued = vi.fn(async (_admissionId: string, _text: string, _submissionId: string) => {
      throw new Error('socket closed')
    })
    const { draftRef, hook } = renderQueueHook({ busy: true, replaceServerQueued })

    act(() => hook.result.current.beginQueuedEdit(getQueuedPrompts(SESSION_KEY)[0]!))
    draftRef.current = 'new words'
    await act(async () => {
      hook.result.current.exitQueuedEdit('save')
    })
    draftRef.current = 'other words'
    await act(async () => {
      hook.result.current.exitQueuedEdit('save')
    })

    expect(replaceServerQueued).toHaveBeenCalledTimes(2)
    const [first, second] = replaceServerQueued.mock.calls
    expect(second![1]).toBe('other words')
    expect(second![2]).not.toBe(first![2])
  })

  it('a Save reply for an edit that was cancelled and reopened leaves the reopened edit alone', async () => {
    reconcilePendingSubmissions(SESSION_KEY, [
      { admission_id: 'adm-1', status: 'queued', user: 'old words', controls: ['steer', 'replace'] }
    ])
    const reply = deferred()
    const { draftRef, hook } = renderQueueHook({
      busy: true,
      draft: 'my draft',
      replaceServerQueued: () => reply.promise
    })

    act(() => hook.result.current.beginQueuedEdit(getQueuedPrompts(SESSION_KEY)[0]!))
    draftRef.current = 'new words'
    act(() => {
      hook.result.current.exitQueuedEdit('save')
    })
    act(() => {
      hook.result.current.exitQueuedEdit('cancel')
    })
    act(() => hook.result.current.beginQueuedEdit(getQueuedPrompts(SESSION_KEY)[0]!))
    draftRef.current = 'reopened edit'
    await act(async () => reply.resolve({}))

    expect(hook.result.current.queueEdit?.entryId).toBe('adm-1')
    expect(draftRef.current).toBe('reopened edit')
  })

  it('a started-row snapshot arriving mid-edit keeps the edit as a draft', () => {
    reconcilePendingSubmissions(SESSION_KEY, [
      { admission_id: 'adm-1', status: 'queued', user: 'old words', controls: ['steer', 'replace'] }
    ])
    clearNotifications()
    const replaceServerQueued = vi.fn(async () => ({}))
    const { draftRef, hook } = renderQueueHook({ busy: true, replaceServerQueued })

    act(() => hook.result.current.beginQueuedEdit(getQueuedPrompts(SESSION_KEY)[0]!))
    draftRef.current = 'half-typed edit'
    // The owner claimed the row: the next pending snapshot carries it as started.
    act(() =>
      reconcilePendingSubmissions(SESSION_KEY, [{ admission_id: 'adm-1', status: 'started', user: 'old words' }])
    )

    expect(hook.result.current.queueEdit).toBeNull()
    expect(draftRef.current).toBe('half-typed edit')
    expect(replaceServerQueued).not.toHaveBeenCalled()
    expect($notifications.get().some(n => n.kind === 'warning')).toBe(true)
  })

  it('a server-queued row whose owner serves no replace stays read-only', () => {
    reconcilePendingSubmissions(SESSION_KEY, [{ admission_id: 'adm-1', status: 'queued', user: 'old words' }])
    const { hook } = renderQueueHook({ busy: true, replaceServerQueued: vi.fn(async () => ({})) })

    act(() => hook.result.current.beginQueuedEdit(getQueuedPrompts(SESSION_KEY)[0]!))

    expect(hook.result.current.queueEdit).toBeNull()
  })

  it('holds auto-drain while the routed session loads, then drains once it settles', async () => {
    setSessionsLoading(false)
    enqueueQueuedPrompt(SESSION_KEY, { attachments: [], text: 'after the switch' })
    const onSubmit = vi.fn<ChatBarProps['onSubmit']>(async () => true)
    const draftRef = { current: '' }

    const hook = renderHook(
      ({ sessionLoading }: { sessionLoading: boolean }) =>
        useComposerQueue({
          activeQueueSessionKey: SESSION_KEY,
          attachments: [],
          busy: false,
          clearDraft: () => undefined,
          draftRef,
          focusInput: () => undefined,
          loadIntoComposer: () => undefined,
          onCancel: vi.fn(),
          onSteer: undefined,
          onSubmit,
          queueEditRef: { current: null },
          queueSessionKey: SESSION_KEY,
          sessionId: SESSION_KEY,
          sessionLoading
        }),
      { initialProps: { sessionLoading: true } }
    )

    await act(async () => {
      await Promise.resolve()
    })
    expect(onSubmit).not.toHaveBeenCalled()

    hook.rerender({ sessionLoading: false })
    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1))
    expect(onSubmit).toHaveBeenCalledWith('after the switch', expect.objectContaining({ storedSessionId: SESSION_KEY }))
  })
})
