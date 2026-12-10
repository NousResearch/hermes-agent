import { act, cleanup, render, waitFor } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { rotateFreshDraftKey } from '@/store/composer'
import {
  $parkedQueueSessions,
  $queuedPromptsBySession,
  acquireQueuedPromptEditHold,
  enqueueQueuedPrompt,
  getQueuedPrompts,
  isQueuedEntrySubmitting,
  MAX_AUTO_DRAIN_ATTEMPTS,
  migrateQueuedPrompts,
  parkQueuedPrompts,
  promoteQueuedPrompt,
  QUEUE_EDIT_HOLD_TTL_MS,
  queuedPromptEditHoldStorageKey,
  releaseQueuedPromptEditHold,
  resetFrozenQueuedTransportsForTests,
  resetQueuedPromptEditHoldsForTests
} from '@/store/composer-queue'
import { $notifications, clearNotifications } from '@/store/notifications'
import { endReplyPause, markReplyPaused } from '@/store/paused-replies'
import {
  $sessions,
  _resetSessionOwnerHintsForTests,
  setSessionOwnerHint,
  setSessionProfilesTruncated,
  setSessions,
  setSessionsLoading
} from '@/store/session'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

import { useBackgroundQueueDrain } from './use-background-queue-drain'
import type { SubmitTextOptions } from './use-prompt-actions/utils'

const lineageSession = (over: Partial<SessionInfo>): SessionInfo =>
  ({
    archived: false,
    cwd: null,
    ended_at: null,
    id: 'live',
    input_tokens: 0,
    is_active: false,
    last_active: 0,
    message_count: 0,
    model: null,
    output_tokens: 0,
    preview: null,
    source: null,
    started_at: 0,
    title: null,
    tool_call_count: 0,
    ...over
  }) as SessionInfo

function Harness({
  enabled = true,
  runtimeMap,
  selectedStoredSessionId = 'stored-session-b',
  submitText
}: {
  enabled?: boolean
  runtimeMap: MutableRefObject<Map<string, string>>
  selectedStoredSessionId?: string | null
  submitText: (text: string, options?: SubmitTextOptions) => Promise<boolean> | boolean
}) {
  useBackgroundQueueDrain({
    enabled,
    runtimeIdByStoredSessionIdRef: runtimeMap,
    selectedStoredSessionId,
    submitText
  })

  return null
}

describe('useBackgroundQueueDrain', () => {
  beforeEach(() => {
    vi.useRealTimers()
    clearAllSessionStates()
    _resetSessionOwnerHintsForTests()
    // The queue store merges over live localStorage on save (cross-window sync,
    // #46732) — stale persisted entries from an earlier test would be adopted
    // into the atom and drained here as if they were fresh queue state.
    window.localStorage.removeItem('hermes.desktop.composerQueue.v1')
    resetFrozenQueuedTransportsForTests()
    // Production drain waits for the sidebar list. Tests that assert drain
    // behavior are post-load unless they opt into the loading gate.
    setSessionsLoading(false)
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    vi.useRealTimers()
    $queuedPromptsBySession.set({})
    $parkedQueueSessions.set({})
    resetFrozenQueuedTransportsForTests()
    $sessions.set([])
    setSessionsLoading(true)
    clearNotifications()
    clearAllSessionStates()
  })

  it('drains an idle queued prompt for a non-selected background session', async () => {
    const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
    const submitText = vi.fn(async () => true)

    const entry = enqueueQueuedPrompt('stored-session-a', { text: 'continue in the background', attachments: [] })!
    clearAllSessionStates()

    render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

    await waitFor(() => {
      expect(submitText).toHaveBeenCalledWith('continue in the background', {
        submission_id: entry.id,
        attachments: [],
        fromQueue: true,
        sessionId: 'rt-session-a',
        storedSessionId: 'stored-session-a'
      })
    })

    await waitFor(() => expect(getQueuedPrompts('stored-session-a')).toHaveLength(0))
  })

  it('submits a queued entry once when two idle windows both drain it', async () => {
    // Web Locks are arbitrated across windows by the browser; jsdom has none.
    // A FIFO mutex per lock name stands in for it.
    const tails = new Map<string, Promise<unknown>>()

    const request = (name: string, callback: () => Promise<unknown>) => {
      const granted = (tails.get(name) ?? Promise.resolve()).then(callback)
      tails.set(
        name,
        granted.catch(() => {})
      )

      return granted
    }

    Object.defineProperty(window.navigator, 'locks', { configurable: true, value: { request } })

    try {
      const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
      let accept!: (accepted: boolean) => void
      const submitText = vi.fn(() => new Promise<boolean>(resolve => (accept = resolve)))

      enqueueQueuedPrompt('stored-session-a', { text: 'send me once', attachments: [] })
      clearAllSessionStates()

      // Two windows, each viewing another chat, share session A's queue.
      render(<Harness runtimeMap={runtimeMap} selectedStoredSessionId="stored-session-b" submitText={submitText} />)
      render(<Harness runtimeMap={runtimeMap} selectedStoredSessionId="stored-session-c" submitText={submitText} />)

      await waitFor(() => expect(submitText).toHaveBeenCalled())
      await new Promise(resolve => window.setTimeout(resolve, 0))
      await act(async () => accept(true))

      await waitFor(() => expect(getQueuedPrompts('stored-session-a')).toHaveLength(0))
      // Let the window that waited on the claim finish its turn at the queue.
      await act(async () => {
        await Promise.all(tails.values())
      })

      expect(submitText).toHaveBeenCalledTimes(1)
    } finally {
      delete (window.navigator as { locks?: unknown }).locks
    }
  })

  it('forwards queued displayText so frozen @terminal chips render in the bubble', async () => {
    const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
    const submitText = vi.fn(async () => true)

    enqueueQueuedPrompt('stored-session-a', {
      text: 'look at @terminal:`zsh:23-58`',
      displayText: 'look at @terminal:`zsh:23-58`',
      attachments: [],
      frozenTransport: '```terminal\nselection A\n```\n\nlook at'
    })
    clearAllSessionStates()

    render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

    await waitFor(() => {
      expect(submitText).toHaveBeenCalledWith('```terminal\nselection A\n```\n\nlook at', {
        attachments: [],
        displayText: 'look at @terminal:`zsh:23-58`',
        fromQueue: true,
        submission_id: expect.any(String),
        sessionId: 'rt-session-a',
        storedSessionId: 'stored-session-a'
      })
    })
  })

  it('leaves the selected session queue to the mounted ChatBar drainer', async () => {
    const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
    const submitText = vi.fn(async () => true)

    enqueueQueuedPrompt('stored-session-a', { text: 'visible queue entry', attachments: [] })
    clearAllSessionStates()

    render(<Harness runtimeMap={runtimeMap} selectedStoredSessionId="stored-session-a" submitText={submitText} />)

    await new Promise(resolve => window.setTimeout(resolve, 0))

    expect(submitText).not.toHaveBeenCalled()
    expect(getQueuedPrompts('stored-session-a')).toHaveLength(1)
  })

  it('does not drain a background session that is still marked working', async () => {
    const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
    const submitText = vi.fn(async () => true)

    enqueueQueuedPrompt('stored-session-a', { text: 'wait for current turn', attachments: [] })
    // Mark the session as working (busy) so the drain should skip it
    publishSessionState('rt-session-a', { ...createClientSessionState('stored-session-a'), busy: true })

    render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

    await new Promise(resolve => window.setTimeout(resolve, 0))

    expect(submitText).not.toHaveBeenCalled()
    expect(getQueuedPrompts('stored-session-a')).toHaveLength(1)
  })

  it('treats a tip working id as busy for a root queue key via lineage', async () => {
    // Queue keys use the lineage root (resolveComposerSessionKey) while
    // $workingSessionIds may hold the compression tip — strict equality misses.
    const runtimeMap = { current: new Map([['root-a', 'rt-tip-a']]) }
    const submitText = vi.fn(async () => true)

    setSessions([lineageSession({ id: 'tip-a', _lineage_root_id: 'root-a' })])
    enqueueQueuedPrompt('root-a', { text: 'wait for tip turn', attachments: [] })
    publishSessionState('rt-tip-a', { ...createClientSessionState('tip-a'), busy: true })

    render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

    await new Promise(resolve => window.setTimeout(resolve, 0))

    expect(submitText).not.toHaveBeenCalled()
    expect(getQueuedPrompts('root-a')).toHaveLength(1)
  })

  it('leaves a root queue to ChatBar when the selected id is the compression tip', async () => {
    const runtimeMap = { current: new Map([['root-a', 'rt-tip-a']]) }
    const submitText = vi.fn(async () => true)

    setSessions([lineageSession({ id: 'tip-a', _lineage_root_id: 'root-a' })])
    enqueueQueuedPrompt('root-a', { text: 'visible after tip select', attachments: [] })
    clearAllSessionStates()

    render(<Harness runtimeMap={runtimeMap} selectedStoredSessionId="tip-a" submitText={submitText} />)

    await new Promise(resolve => window.setTimeout(resolve, 0))

    expect(submitText).not.toHaveBeenCalled()
    expect(getQueuedPrompts('root-a')).toHaveLength(1)
  })

  it('does not drain a parked background session, even when idle', async () => {
    // A Stop in a tile parks that session's queue; when the user then focuses
    // another chat, THIS drainer takes over the tile's queue — it must honor
    // the park just like the mounted ChatBar drainer does.
    const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
    const submitText = vi.fn(async () => true)

    enqueueQueuedPrompt('stored-session-a', { text: 'halted by stop', attachments: [] })
    parkQueuedPrompts('stored-session-a')
    clearAllSessionStates()

    render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

    await new Promise(resolve => window.setTimeout(resolve, 0))

    expect(submitText).not.toHaveBeenCalled()
    expect(getQueuedPrompts('stored-session-a')).toHaveLength(1)
  })

  // A send held for a paused reply (store/paused-replies.ts) waits for the
  // continuation to complete even when the user switched to another chat.
  // The queue is keyed by the chat's lineage root; the pause was marked under the id its runtime showed
  // (a compression tip).
  it('holds a compressed chat\'s background queue while its reply is paused under its tip id', async () => {
    const runtimeMap = { current: new Map([['lineage-root', 'rt-session-a']]) }
    const submitText = vi.fn(async () => true)

    setSessions([lineageSession({ _lineage_root_id: 'lineage-root', id: 'compression-tip' })])
    enqueueQueuedPrompt('lineage-root', { text: 'after the continuation', attachments: [] })
    clearAllSessionStates()
    markReplyPaused('compression-tip')

    try {
      render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

      await new Promise(resolve => window.setTimeout(resolve, 0))
      expect(submitText).not.toHaveBeenCalled()

      act(() => endReplyPause('compression-tip'))

      await waitFor(() => expect(submitText).toHaveBeenCalledTimes(1))
    } finally {
      endReplyPause('compression-tip')
    }
  })

  it('holds a background queue while its reply is paused, then drains it', async () => {
    const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
    const submitText = vi.fn(async () => true)

    enqueueQueuedPrompt('stored-session-a', { text: 'after the continuation', attachments: [] })
    clearAllSessionStates()
    markReplyPaused('stored-session-a')

    try {
      render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

      await new Promise(resolve => window.setTimeout(resolve, 0))
      expect(submitText).not.toHaveBeenCalled()

      act(() => endReplyPause('stored-session-a'))

      await waitFor(() => expect(submitText).toHaveBeenCalledTimes(1))
    } finally {
      endReplyPause('stored-session-a')
    }
  })

  // A request another surface sends through the composer during the pause is held in this queue too. A
  // preview widget's is hidden: an instruction for the model, never a message the user wrote. If the user
  // opens another chat before the continuation has completed, this drainer sends it, still hidden.
  it('sends a hidden request held for a paused reply as hidden once the pause ends', async () => {
    const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
    const submitText = vi.fn<(text: string, options?: SubmitTextOptions) => Promise<boolean>>(async () => true)

    const entry = enqueueQueuedPrompt('stored-session-a', {
      text: 'the widget choice',
      attachments: [],
      displayKind: 'hidden'
    })!

    clearAllSessionStates()
    markReplyPaused('stored-session-a')

    try {
      render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

      await new Promise(resolve => window.setTimeout(resolve, 0))
      expect(submitText).not.toHaveBeenCalled()

      act(() => endReplyPause('stored-session-a'))

      await waitFor(() => expect(submitText).toHaveBeenCalledTimes(1))
      expect(submitText).toHaveBeenCalledWith('the widget choice', {
        submission_id: entry.id,
        attachments: [],
        displayKind: 'hidden',
        fromQueue: true,
        sessionId: 'rt-session-a',
        storedSessionId: 'stored-session-a'
      })
    } finally {
      endReplyPause('stored-session-a')
    }
  })

  it('passes a null runtime id so submitText can resume stale background sessions by stored id', async () => {
    const runtimeMap = { current: new Map<string, string>() }
    const submitText = vi.fn(async () => true)

    const entry = enqueueQueuedPrompt('stored-session-a', { text: 'resume then send', attachments: [] })!

    render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

    await waitFor(() => {
      expect(submitText).toHaveBeenCalledWith('resume then send', {
        submission_id: entry.id,
        attachments: [],
        fromQueue: true,
        sessionId: null,
        storedSessionId: 'stored-session-a'
      })
    })
  })

  it('retries a rejected background drain without waiting for another queue or busy-state change', async () => {
    vi.useFakeTimers()

    const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
    const submitText = vi.fn().mockResolvedValueOnce(false).mockResolvedValueOnce(true)

    enqueueQueuedPrompt('stored-session-a', { text: 'retry me', attachments: [] })

    render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

    await act(async () => {
      await Promise.resolve()
    })

    expect(submitText).toHaveBeenCalledTimes(1)
    expect(getQueuedPrompts('stored-session-a')).toHaveLength(1)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(750)
      await Promise.resolve()
    })

    expect(submitText).toHaveBeenCalledTimes(2)
    expect(getQueuedPrompts('stored-session-a')).toHaveLength(0)
  })

  it('does not drain restored queues while the session list is still loading', async () => {
    vi.useFakeTimers()
    setSessionsLoading(true)

    const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
    const submitText = vi.fn(async () => true)

    enqueueQueuedPrompt('stored-session-a', { text: 'wait for session list', attachments: [] })

    render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

    // Four 750ms retries is what used to burn the drain budget and toast on boot.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(750 * 4)
      await Promise.resolve()
    })

    expect(submitText).not.toHaveBeenCalled()
    expect(getQueuedPrompts('stored-session-a')).toHaveLength(1)
  })

  it('drains a restored background queue once the session list finishes loading', async () => {
    setSessionsLoading(true)

    const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
    const submitText = vi.fn(async () => true)

    enqueueQueuedPrompt('stored-session-a', { text: 'send after load', attachments: [] })

    const queuedId = getQueuedPrompts('stored-session-a')[0].id

    render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

    await new Promise(resolve => window.setTimeout(resolve, 0))
    expect(submitText).not.toHaveBeenCalled()

    act(() => setSessionsLoading(false))

    await waitFor(() => {
      expect(submitText).toHaveBeenCalledWith('send after load', {
        attachments: [],
        fromQueue: true,
        sessionId: 'rt-session-a',
        storedSessionId: 'stored-session-a',
        submission_id: queuedId
      })
    })

    await waitFor(() => expect(getQueuedPrompts('stored-session-a')).toHaveLength(0))
  })

  it("drops a gone session's queued prompt quietly at drain exhaustion instead of erroring (#98015)", async () => {
    vi.useFakeTimers()

    // The session list has settled and no row answers to the queued session:
    // the conversation is gone from this backend (reaped runtime whose stored
    // resume refuses — the post-restart shape the issue reports).
    setSessions([])
    const runtimeMap = { current: new Map<string, string>() }
    const submitText = vi.fn(async () => false)

    enqueueQueuedPrompt('stored-session-a', { text: 'never sends', attachments: [] })

    render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

    await act(async () => {
      await Promise.resolve()
    })

    for (let attempt = 1; attempt < MAX_AUTO_DRAIN_ATTEMPTS; attempt++) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(750)
      })
    }

    expect(submitText).toHaveBeenCalledTimes(MAX_AUTO_DRAIN_ATTEMPTS)

    // The entry is dropped and the notice is a quiet info, not the old
    // "message not sent" error banner.
    await act(async () => {
      await Promise.resolve()
    })
    expect(getQueuedPrompts('stored-session-a')).toHaveLength(0)
    const stuck = $notifications.get().find(n => n.id === 'composer-background-queue-stuck-stored-session-a')
    expect(stuck?.kind).toBe('info')
  })

  it('keeps the queued prompt for a session the loaded list still knows, with a quiet notice (#98015)', async () => {
    vi.useFakeTimers()

    setSessions([lineageSession({ id: 'stored-session-a' })])
    const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
    const submitText = vi.fn(async () => false)

    enqueueQueuedPrompt('stored-session-a', { text: 'retry from the panel', attachments: [] })

    render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

    await act(async () => {
      await Promise.resolve()
    })

    for (let attempt = 1; attempt < MAX_AUTO_DRAIN_ATTEMPTS; attempt++) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(750)
      })
    }

    // The conversation exists — the entry survives for a manual send, and the
    // notice is downgraded from the error banner.
    expect(getQueuedPrompts('stored-session-a')).toHaveLength(1)
    const stuck = $notifications.get().find(n => n.id === 'composer-background-queue-stuck-stored-session-a')
    expect(stuck?.kind).toBe('info')
  })

  it('keeps the queued prompt when the session is reachable but its owner hint is ambiguous (#122083 review)', async () => {
    vi.useFakeTimers()

    // Two routes for the same id (cloud gateway + local backend, or a profile
    // switch that re-stamped the route) make getSessionOwnerHint return
    // undefined — a POSITIVE liveness signal, not absence. Reading the
    // singular accessor as an existence test dropped the user's queued
    // prompt at drain exhaustion.
    setSessions([])
    setSessionOwnerHint('stored-session-a', { connectionId: 'conn-cloud', profile: 'default' })
    setSessionOwnerHint('stored-session-a', { connectionId: 'conn-local', profile: 'work' })
    const runtimeMap = { current: new Map<string, string>() }
    const submitText = vi.fn(async () => false)

    enqueueQueuedPrompt('stored-session-a', { text: 'still alive', attachments: [] })

    render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

    await act(async () => {
      await Promise.resolve()
    })

    for (let attempt = 1; attempt < MAX_AUTO_DRAIN_ATTEMPTS; attempt++) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(750)
      })
    }

    expect(submitText).toHaveBeenCalledTimes(MAX_AUTO_DRAIN_ATTEMPTS)
    expect(getQueuedPrompts('stored-session-a')).toHaveLength(1)
  })

  it('keeps the queued prompt when the loaded list page cannot prove the session gone (#122083 review)', async () => {
    vi.useFakeTimers()

    // $sessions is one PAGE of the sidebar list: a queued session that simply
    // fell off the loaded window ($sessionProfilesTruncated) is unknown by
    // row and by hint — but "not on this page" is not "deleted". Dropping the
    // entry there destroyed real data.
    setSessionProfilesTruncated({ default: true })
    setSessions([])
    const runtimeMap = { current: new Map<string, string>() }
    const submitText = vi.fn(async () => false)

    enqueueQueuedPrompt('stored-session-a', { text: 'below the fold', attachments: [] })

    render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

    await act(async () => {
      await Promise.resolve()
    })

    for (let attempt = 1; attempt < MAX_AUTO_DRAIN_ATTEMPTS; attempt++) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(750)
      })
    }

    expect(submitText).toHaveBeenCalledTimes(MAX_AUTO_DRAIN_ATTEMPTS)
    expect(getQueuedPrompts('stored-session-a')).toHaveLength(1)
    setSessionProfilesTruncated({})
  })

  it('does not replay the retry ladder for a queue restored after prior exhaustion (#98015)', async () => {
    vi.useFakeTimers()

    // A queue restored from localStorage with the persisted drain budget
    // already spent: no attempts, no notice — the every-boot replay of four
    // rejections plus a banner is the reported symptom.
    const runtimeMap = { current: new Map<string, string>() }
    const submitText = vi.fn(async () => true)

    setSessions([lineageSession({ id: 'stored-session-a' })])
    $queuedPromptsBySession.set({
      'stored-session-a': [
        {
          id: 'queued-restored',
          text: 'already exhausted in a previous process',
          attachments: [],
          queuedAt: 1,
          drainFailures: MAX_AUTO_DRAIN_ATTEMPTS
        }
      ]
    })

    render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(750 * 6)
    })

    expect(submitText).not.toHaveBeenCalled()
    expect(getQueuedPrompts('stored-session-a').map(e => e.id)).toEqual(['queued-restored'])
    expect($notifications.get()).toHaveLength(0)
  })

  it('leaves a follow-up queued under a fresh draft key for the creation handoff', async () => {
    vi.useFakeTimers()

    // A follow-up queued while session.create is in flight sits under the
    // fresh draft key. No session answers to it yet, so a rejecting drain
    // used to exhaust the budget and drop it as a gone session.
    setSessions([])
    const fresh = rotateFreshDraftKey()
    const runtimeMap = { current: new Map<string, string>() }
    const submitText = vi.fn(async () => false)

    enqueueQueuedPrompt(fresh, { text: 'follow-up during pending create', attachments: [] })

    render(<Harness runtimeMap={runtimeMap} selectedStoredSessionId={null} submitText={submitText} />)

    for (let attempt = 0; attempt < MAX_AUTO_DRAIN_ATTEMPTS + 2; attempt++) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(750)
      })
    }

    expect(submitText).not.toHaveBeenCalled()
    expect(getQueuedPrompts(fresh)).toHaveLength(1)
    expect($notifications.get()).toHaveLength(0)
  })

  it('sends a create-window follow-up under the stored id once the creation handoff moves it', async () => {
    vi.useFakeTimers()

    setSessions([])
    const fresh = rotateFreshDraftKey()
    const runtimeMap = { current: new Map([['stored-new-chat', 'rt-new-chat']]) }
    const submitText = vi.fn(async () => true)

    const entry = enqueueQueuedPrompt(fresh, { text: 'follow-up during pending create', attachments: [] })!

    render(<Harness runtimeMap={runtimeMap} selectedStoredSessionId={null} submitText={submitText} />)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(750 * 2)
    })

    expect(submitText).not.toHaveBeenCalled()

    // The creation announcement's handoff (use-composer-draft) re-keys the
    // fresh bucket onto the stored id; the drain then handles it normally.
    await act(async () => {
      setSessions([lineageSession({ id: 'stored-new-chat' })])
      migrateQueuedPrompts(fresh, 'stored-new-chat')
      await vi.advanceTimersByTimeAsync(0)
    })

    expect(submitText).toHaveBeenCalledTimes(1)
    expect(submitText).toHaveBeenCalledWith('follow-up during pending create', {
      submission_id: entry.id,
      attachments: [],
      fromQueue: true,
      sessionId: 'rt-new-chat',
      storedSessionId: 'stored-new-chat'
    })
    expect(getQueuedPrompts(fresh)).toHaveLength(0)
    expect(getQueuedPrompts('stored-new-chat')).toHaveLength(0)
  })

  // HADESK-651 review: a local head open in an inline editor (in this window or another) is held
  // for that edit. Sending it from here would close the editor and drop the unsaved revision.
  describe('edit holds', () => {
    const HOLDER = 'editor-in-a-chat-bar'

    const leaseFromAnotherWindow = (entryId: string, expiresAt: null | number = Date.now() + QUEUE_EDIT_HOLD_TTL_MS) =>
      act(() => {
        const key = queuedPromptEditHoldStorageKey(entryId)

        if (expiresAt === null) {
          window.localStorage.removeItem(key)
        } else {
          window.localStorage.setItem(key, JSON.stringify({ expiresAt, ownerId: 'other-window' }))
        }

        window.dispatchEvent(new StorageEvent('storage', { key }))
      })

    const queueTwo = () => {
      const first = enqueueQueuedPrompt('stored-session-a', { text: 'first', attachments: [] })!
      const second = enqueueQueuedPrompt('stored-session-a', { text: 'second', attachments: [] })!
      clearAllSessionStates()

      return { first, second }
    }

    const sentTexts = (submitText: { mock: { calls: unknown[][] } }) => submitText.mock.calls.map(call => call[0])
    const tick = () => act(async () => { await new Promise(resolve => window.setTimeout(resolve, 0)) })

    beforeEach(() => resetQueuedPromptEditHoldsForTests())
    afterEach(() => resetQueuedPromptEditHoldsForTests())

    it('skips a session whose local head is held for an edit, then drains it once released', async () => {
      const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
      const submitText = vi.fn(async () => true)
      const { first } = queueTwo()

      expect(acquireQueuedPromptEditHold(first.id, HOLDER)).toBe(true)
      render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)
      await tick()

      // Not the held head, and not the row behind it.
      expect(submitText).not.toHaveBeenCalled()
      expect(getQueuedPrompts('stored-session-a')).toHaveLength(2)

      act(() => releaseQueuedPromptEditHold(first.id, HOLDER))

      await waitFor(() => expect(sentTexts(submitText)[0]).toBe('first'))
    })

    it('skips a head held by an editor in another window, then drains it once that hold is released', async () => {
      const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
      const submitText = vi.fn(async () => true)
      const { first } = queueTwo()

      leaseFromAnotherWindow(first.id)
      render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)
      await tick()
      expect(submitText).not.toHaveBeenCalled()

      leaseFromAnotherWindow(first.id, null)

      await waitFor(() => expect(sentTexts(submitText)[0]).toBe('first'))
    })

    it('still drains #1 when #2 is the row held for an edit, and leaves #2 alone', async () => {
      const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
      const submitText = vi.fn(async () => true)
      const { second } = queueTwo()

      acquireQueuedPromptEditHold(second.id, HOLDER)
      render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)

      await waitFor(() => expect(sentTexts(submitText)).toEqual(['first']))
      await tick()
      expect(sentTexts(submitText)).toEqual(['first'])
      expect(getQueuedPrompts('stored-session-a').map(entry => entry.id)).toEqual([second.id])
    })

    it('does not send a head whose hold was taken between scheduling the drain and claiming the queue', async () => {
      const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
      const submitText = vi.fn(async () => true)
      const { first } = queueTwo()
      let grant!: () => void
      const gate = new Promise<void>(resolve => (grant = resolve))

      // The claim is granted late, as when another window holds it.
      Object.defineProperty(window.navigator, 'locks', {
        configurable: true,
        value: { request: (_name: string, callback: () => Promise<unknown>) => gate.then(callback) }
      })

      try {
        render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)
        await tick()
        acquireQueuedPromptEditHold(first.id, HOLDER)
        await act(async () => {
          grant()
          await gate
        })
        await tick()

        expect(submitText).not.toHaveBeenCalled()
        // Skipping a held head is not a failed send: no retry budget is spent on it.
        expect(getQueuedPrompts('stored-session-a')[0]?.drainFailures ?? 0).toBe(0)
      } finally {
        delete (window.navigator as { locks?: unknown }).locks
      }
    })

    it('does not stay wedged on a hold whose window stopped renewing it', async () => {
      const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
      const submitText = vi.fn(async () => true)
      const { first } = queueTwo()

      // Live for a moment, then never renewed: the lease runs out and the drain wakes on its own.
      leaseFromAnotherWindow(first.id, Date.now() + 60)
      render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)
      await tick()
      expect(submitText).not.toHaveBeenCalled()

      await waitFor(() => expect(sentTexts(submitText)[0]).toBe('first'))
    })

    // Review: the claim can be granted long after the drain was scheduled. What is sent is the
    // head as it stands inside the claim, never the row that was the head when scheduling.
    it('does not send A when B was promoted ahead of it and A was opened for editing before the claim ran', async () => {
      const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
      const submitText = vi.fn(async () => true)
      const { first, second } = queueTwo()
      let grant!: () => void
      const gate = new Promise<void>(resolve => (grant = resolve))

      Object.defineProperty(window.navigator, 'locks', {
        configurable: true,
        value: { request: (_name: string, callback: () => Promise<unknown>) => gate.then(callback) }
      })

      try {
        // A is scheduled while it is the head.
        render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)
        await tick()

        act(() => {
          promoteQueuedPrompt('stored-session-a', second.id)
          acquireQueuedPromptEditHold(first.id, HOLDER)
        })
        await act(async () => {
          grant()
          await gate
        })
        await tick()

        expect(sentTexts(submitText)).not.toContain('first')
        // Not a failed send of A, and the real head is drained on the next pass.
        expect(getQueuedPrompts('stored-session-a').find(entry => entry.id === first.id)?.drainFailures ?? 0).toBe(0)
        await waitFor(() => expect(sentTexts(submitText)).toEqual(['second']), { timeout: 3000 })
        await tick()
        expect(sentTexts(submitText)).toEqual(['second'])
        expect(getQueuedPrompts('stored-session-a').map(entry => entry.id)).toEqual([first.id])
      } finally {
        delete (window.navigator as { locks?: unknown }).locks
      }
    })

    it('marks the row it is sending, so no editor opens on it until the send has settled', async () => {
      const runtimeMap = { current: new Map([['stored-session-a', 'rt-session-a']]) }
      let accept!: (accepted: boolean) => void
      const submitText = vi.fn(() => new Promise<boolean>(resolve => (accept = resolve)))
      const { first } = queueTwo()

      render(<Harness runtimeMap={runtimeMap} submitText={submitText} />)
      await waitFor(() => expect(submitText).toHaveBeenCalledTimes(1))

      // The original text is out and not yet accepted.
      expect(isQueuedEntrySubmitting(first.id)).toBe(true)
      expect(acquireQueuedPromptEditHold(first.id, HOLDER)).toBe(false)

      await act(async () => accept(false))
      await tick()

      // Refused: the row is still queued, and can be edited again.
      expect(isQueuedEntrySubmitting(first.id)).toBe(false)
      expect(acquireQueuedPromptEditHold(first.id, HOLDER)).toBe(true)
    })
  })
})
