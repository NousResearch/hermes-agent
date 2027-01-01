// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { renderHook } from '@testing-library/react'
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { USER_STOP } from '@/api/pending-stops'
import { chatMessageText, textPart } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'

import { MAIN_COMPOSER_SCOPE } from './composer/scope'

const requestGatewayMock = vi.hoisted(() => vi.fn())

const { $activeSessionId, $sessions, setSessions } = await import('@/store/session')
const { $confirmRequest, settleConfirm } = await import('@/store/confirm')
const { $notifications, clearNotifications } = await import('@/store/notifications')

const { $sessionStates, $sessionTiles, clearAllSessionStates, publishSessionState, setSessionTileDelegate } =
  await import('@/store/session-states')

const { listTileSessionRow, useSessionTileActions } = await import('./session-tile-actions')

const RUNTIME_SESSION_ID = 'rt-tile-current'
const STORED_SESSION_ID = 'stored-tile-db'
const RECOVERED_SESSION_ID = 'rt-tile-recovered'

function renderTileActions() {
  return renderHook(() =>
    useSessionTileActions({
      requestGateway: requestGatewayMock,
      runtimeId: RUNTIME_SESSION_ID,
      scope: MAIN_COMPOSER_SCOPE,
      storedSessionId: STORED_SESSION_ID
    })
  )
}

describe('session tile optimistic owner metadata', () => {
  afterEach(() => {
    $sessions.set([])
    $sessionTiles.set([])
  })

  it('never lists a bots-workspace tile — hidden relationship chats stay off the Sessions list (#113273)', () => {
    expect(
      listTileSessionRow({
        preview: 'hello from the bot chat',
        runtimeId: 'rt-bot-chat',
        sessions: [],
        storedSessionId: 'stored-bot-chat',
        workspaceMode: 'bots'
      })
    ).toBe(false)

    expect($sessions.get()).toEqual([])
  })

  it('keeps the tile source on its first optimistic sidebar row', () => {
    const storedSessionId = 'stored-tile-owner-metadata'
    const ownerRoute = { connectionId: 'source-a', profile: 'default' }
    $sessionTiles.set([{ ownerRoute, storedSessionId }])

    expect(
      listTileSessionRow({
        cwd: '/remote/worktree',
        model: 'model-a',
        preview: 'hello from the tile',
        runtimeId: 'rt-tile-owner-metadata',
        sessions: [],
        storedSessionId
      })
    ).toBe(true)

    expect($sessions.get()[0]).toMatchObject({
      connection_id: 'source-a',
      id: storedSessionId,
      profile: 'default'
    })
  })
})

it('hands a tab the same submit across renders, so a hidden chat does not redraw on a switch', () => {
  const { rerender, result } = renderTileActions()
  const first = result.current.submitText

  rerender()

  expect(result.current.submitText).toBe(first)
})

// A tile's cancelRun/steerPrompt/reloadFromMessage each build their own
// requestGateway call directly instead of going through the shared
// submitPromptText pipeline (which already wraps its call in
// withSessionNotFoundResume) — see use-prompt-actions/index.test.tsx's
// "sleep/wake session recovery" suite for the same regression on the
// primary chat's own reloadFromMessage.
describe('useSessionTileActions sleep/wake session recovery', () => {
  beforeEach(() => {
    $activeSessionId.set('foreground-runtime')
    setSessions([])
    $sessionTiles.set([{ runtimeId: RUNTIME_SESSION_ID, storedSessionId: STORED_SESSION_ID }])
    setSessionTileDelegate({
      archiveSession: vi.fn(async () => undefined),
      branchSession: vi.fn(async () => undefined),
      branchSessionAtMessage: vi.fn(async () => true),
      deleteSession: vi.fn(async () => undefined),
      executeSlash: vi.fn(async () => undefined),
      interruptSession: vi.fn(async () => undefined),
      resumeTile: vi.fn(async () => RUNTIME_SESSION_ID),
      submitToSession: vi.fn(async () => ({
        runtimeSessionId: RUNTIME_SESSION_ID,
        storedSessionId: null
      })),
      updateSession: vi.fn((_runtimeId, updater) =>
        updater({
          attachedImages: [],
          busy: false,
          cwd: null,
          messages: [],
          model: null,
          streamId: null,
          storedSessionId: STORED_SESSION_ID
        } as never)
      )
    })
  })

  afterEach(() => {
    $activeSessionId.set(null)
    setSessions([])
    $sessionTiles.set([])
    requestGatewayMock.mockReset()
    vi.restoreAllMocks()
  })

  it('resumes the stored session and retries once when session.interrupt reports "session not found"', async () => {
    const calls: { method: string; params?: Record<string, unknown> }[] = []
    let interruptAttempts = 0

    requestGatewayMock.mockImplementation(async (method: string, params?: Record<string, unknown>) => {
      calls.push({ method, params })

      if (method === 'session.interrupt') {
        interruptAttempts += 1

        if (interruptAttempts === 1) {
          throw new Error('session not found')
        }

        return {}
      }

      if (method === 'session.resume') {
        return { session_id: RECOVERED_SESSION_ID }
      }

      return {}
    })

    const { result } = renderTileActions()

    await act(async () => {
      await result.current.cancelRun()
    })

    // First interrupt (stale id) → session.resume (stored id) → retry interrupt (fresh id).
    expect(calls.map(c => c.method)).toEqual(['session.interrupt', 'session.resume', 'session.interrupt'])
    expect(calls[0]?.params).toEqual({ session_id: RUNTIME_SESSION_ID, [USER_STOP]: true })
    expect(calls[1]?.params).toMatchObject({ session_id: STORED_SESSION_ID, source: 'desktop', omit_messages: true })
    expect(calls[2]?.params).toEqual({ session_id: RECOVERED_SESSION_ID, [USER_STOP]: true })
    expect($sessionTiles.get()[0]?.runtimeId).toBe(RECOVERED_SESSION_ID)
  })

  it.each(['interrupt', 'steer'] as const)('rejects tile %s RPC failure without converting it to a queue signal', async mode => {
    requestGatewayMock.mockRejectedValue(new Error('correction unsupported'))
    const { result } = renderTileActions()
    await act(async () => {
      await expect(result.current.steerPrompt('keep correction', mode)).rejects.toThrow('correction unsupported')
    })
    expect(requestGatewayMock).toHaveBeenCalledExactlyOnceWith(mode === 'steer' ? 'session.steer' : 'session.redirect', { session_id: RUNTIME_SESSION_ID, text: 'keep correction' })
  })

  // #141644: a correction the owner refused before any agent saw it hands the words back (false)
  // so the composer re-queues them, instead of throwing a "prompt failed" that drops them.
  it('hands back a tile correction the owner refused undelivered', async () => {
    requestGatewayMock.mockRejectedValue(
      new JsonRpcGatewayError('execution_not_ready', { code: 4001, data: { reason: 'execution_not_ready' } })
    )
    const { result } = renderTileActions()
    const ok = await act(async () => result.current.steerPrompt('keep correction'))
    expect(ok).toBe(false)
    expect(requestGatewayMock).toHaveBeenCalledTimes(1)
  })

  it('resumes the stored session and retries once when session.redirect (steer) reports "session not found"', async () => {
    const calls: { method: string; params?: Record<string, unknown> }[] = []
    let redirectAttempts = 0

    requestGatewayMock.mockImplementation(async (method: string, params?: Record<string, unknown>) => {
      calls.push({ method, params })

      if (method === 'session.redirect') {
        redirectAttempts += 1

        if (redirectAttempts === 1) {
          throw new Error('session not found')
        }

        return { status: 'redirected' }
      }

      if (method === 'session.resume') {
        return { session_id: RECOVERED_SESSION_ID }
      }

      return {}
    })

    const { result } = renderTileActions()

    const ok = await act(async () => result.current.steerPrompt('actually use Postgres'))

    expect(ok).toBe(true)
    expect(calls.map(c => c.method)).toEqual(['session.redirect', 'session.resume', 'session.redirect'])
    expect(calls[2]?.params).toEqual({ session_id: RECOVERED_SESSION_ID, text: 'actually use Postgres' })
    expect($sessionTiles.get()[0]?.runtimeId).toBe(RECOVERED_SESSION_ID)
  })

  it('sends hidden widget text to the tile as a prompt even when it resembles a command', async () => {
    requestGatewayMock.mockResolvedValue({ status: 'started' })
    const { result } = renderTileActions()

    await act(async () => {
      await result.current.submitText('/status', { displayKind: 'hidden' })
    })

    expect(requestGatewayMock).toHaveBeenCalledWith(
      'prompt.submit',
      expect.objectContaining({ session_id: RUNTIME_SESSION_ID, display_kind: 'hidden', text: '/status' }),
      expect.anything()
    )
  })

  it('rebinds prompt.submit recovery to the tile without changing the foreground session', async () => {
    const calls: { method: string; params?: Record<string, unknown> }[] = []
    let submitAttempts = 0

    requestGatewayMock.mockImplementation(async (method: string, params?: Record<string, unknown>) => {
      calls.push({ method, params })

      if (method === 'prompt.submit') {
        submitAttempts += 1

        if (submitAttempts === 1) {
          throw new Error('session not found')
        }

        return { admission_id: params?.submission_id, status: 'started' }
      }

      if (method === 'session.resume') {
        return { session_id: RECOVERED_SESSION_ID }
      }

      return {}
    })

    const { result } = renderTileActions()

    await act(async () => {
      await expect(result.current.submitText('continue the bot chat')).resolves.toBe(true)
    })

    expect(calls.map(c => c.method)).toEqual(['prompt.submit', 'session.resume', 'prompt.submit'])
    expect(calls[0]?.params).toMatchObject({ session_id: RUNTIME_SESSION_ID })
    expect(calls[1]?.params).toMatchObject({ session_id: STORED_SESSION_ID, source: 'desktop', omit_messages: true })
    expect(calls[2]?.params).toMatchObject({ session_id: RECOVERED_SESSION_ID })
    expect($sessionTiles.get()[0]?.runtimeId).toBe(RECOVERED_SESSION_ID)
    expect($activeSessionId.get()).toBe('foreground-runtime')
  })
})

describe('useSessionTileActions reloadFromMessage failed-submit rollback (#95745)', () => {
  const seed = [
    { id: 'u1', parts: [textPart('first')], role: 'user' as const, timestamp: 0 },
    { id: 'a1', parts: [textPart('reply')], role: 'assistant' as const, timestamp: 1 },
    { id: 'u2', parts: [textPart('later')], role: 'user' as const, timestamp: 2 },
    { id: 'a2', parts: [textPart('later reply')], role: 'assistant' as const, timestamp: 3 }
  ]

  beforeEach(() => {
    $activeSessionId.set('foreground-runtime')
    setSessions([])
    $sessionTiles.set([{ runtimeId: RUNTIME_SESSION_ID, storedSessionId: STORED_SESSION_ID }])
    publishSessionState(RUNTIME_SESSION_ID, createClientSessionState(STORED_SESSION_ID, seed as never))
    setSessionTileDelegate({
      archiveSession: vi.fn(async () => undefined),
      branchSession: vi.fn(async () => undefined),
      branchSessionAtMessage: vi.fn(async () => true),
      deleteSession: vi.fn(async () => undefined),
      executeSlash: vi.fn(async () => undefined),
      interruptSession: vi.fn(async () => undefined),
      resumeTile: vi.fn(async () => RUNTIME_SESSION_ID),
      submitToSession: vi.fn(async () => ({
        runtimeSessionId: RUNTIME_SESSION_ID,
        storedSessionId: null
      })),
      updateSession: vi.fn((_runtimeId, updater) => {
        const current = $sessionStates.get()[RUNTIME_SESSION_ID]

        if (!current) {
          return undefined
        }

        const next = updater(current)

        publishSessionState(RUNTIME_SESSION_ID, next)

        return next
      })
    })
  })

  afterEach(() => {
    $activeSessionId.set(null)
    setSessions([])
    $sessionTiles.set([])
    clearAllSessionStates()
    requestGatewayMock.mockReset()
    vi.restoreAllMocks()
  })

  it('keeps a tile correction above a message that waits behind the turn', async () => {
    publishSessionState(RUNTIME_SESSION_ID, {
      ...createClientSessionState(STORED_SESSION_ID, [
        { id: 'user-peer', parts: [textPart('Theirs')], role: 'user' },
        { id: 'live', parts: [textPart('Draft')], pending: true, role: 'assistant' },
        { id: 'user-mine', parts: [textPart('Mine')], role: 'user' }
      ]),
      busy: true,
      streamId: 'live',
      turnLive: true,
      waitingSendIds: ['user-mine']
    })
    requestGatewayMock.mockImplementation(async method =>
      method === 'session.redirect' ? { status: 'redirected' } : {}
    )
    const { result } = renderTileActions()

    expect(await act(async () => result.current.steerPrompt('Correction'))).toBe(true)

    expect($sessionStates.get()[RUNTIME_SESSION_ID].messages.map(message => chatMessageText(message))).toEqual([
      'Theirs',
      'Draft',
      'Correction',
      'Mine'
    ])
  })

  it('re-hydrates the tile transcript and retries once when restore hits a stale durable target', async () => {
    // #107593 (tile surface): the tile's cached rowIds go stale after resume
    // drift or a session.branch remap; Restore must recover like Edit does —
    // refresh the stored transcript, recompute the plan, retry once — instead
    // of rolling back and rethrowing as a 4018 dead-end.
    let submitAttempts = 0
    const submitCalls: { params?: Record<string, unknown> }[] = []

    requestGatewayMock.mockImplementation(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'prompt.submit') {
        submitAttempts += 1
        submitCalls.push({ params })

        if (submitAttempts === 1) {
          throw new Error('target user message is no longer in session history')
        }

        return {}
      }

      return {}
    })

    const resumeTile = vi.fn(async () => {
      // The refreshed transcript: same shapes, fresh row ids after the remap.
      publishSessionState(
        RUNTIME_SESSION_ID,
        createClientSessionState(STORED_SESSION_ID, [
          { id: 'u1-fresh', parts: [textPart('first')], role: 'user' as const, rowId: 501, timestamp: 0 },
          { id: 'a1-fresh', parts: [textPart('reply')], role: 'assistant' as const, rowId: 502, timestamp: 1 },
          { id: 'u2-fresh', parts: [textPart('later')], role: 'user' as const, rowId: 503, timestamp: 2 }
        ] as never)
      )

      return RUNTIME_SESSION_ID
    })

    // Re-wire the delegate so resumeTile is the transcript refresher.
    setSessionTileDelegate({
      archiveSession: vi.fn(async () => undefined),
      branchSession: vi.fn(async () => undefined),
      branchSessionAtMessage: vi.fn(async () => true),
      deleteSession: vi.fn(async () => undefined),
      executeSlash: vi.fn(async () => undefined),
      interruptSession: vi.fn(async () => undefined),
      resumeTile,
      submitToSession: vi.fn(async () => ({ runtimeSessionId: RUNTIME_SESSION_ID, storedSessionId: null })),
      updateSession: vi.fn((_runtimeId, updater) => {
        const current = $sessionStates.get()[RUNTIME_SESSION_ID]

        if (!current) {
          return undefined
        }

        const next = updater(current)

        publishSessionState(RUNTIME_SESSION_ID, next)

        return next
      })
    })

    const { result } = renderTileActions()

    await act(async () => {
      await result.current.restoreToMessage('u1')
    })

    expect(resumeTile).toHaveBeenCalledWith(STORED_SESSION_ID, { refreshTranscript: true })
    expect(submitAttempts).toBe(2)
    expect(submitCalls[1]?.params).toMatchObject({
      confirm_deep_truncate: true,
      truncate_before_row_id: 501
    })
  })

  // #177124: the newest prompt is not stored yet, and an earlier one has the same words.
  it.each(['edit', 'restore', 'regenerate'] as const)(
    '%s of a prompt it cannot identify changes nothing and says so',
    async action => {
      const live = { ...seed[0], id: 'user-live', submissionId: 'live', attachmentRefs: ['@file:notes.txt'] }
      const messages = [{ ...seed[0], rowId: 11 }, ...seed.slice(1), live]
      publishSessionState(RUNTIME_SESSION_ID, createClientSessionState(STORED_SESSION_ID, messages as never))
      const before = $sessionStates.get()[RUNTIME_SESSION_ID]
      requestGatewayMock.mockResolvedValue({ messages: [{ role: 'user', text: 'first', row_id: 11 }] })
      clearNotifications()
      const { result } = renderTileActions()
      let outcome: unknown

      await act(async () => {
        const run = {
          edit: () =>
            result.current.editMessage({
              role: 'user',
              sourceId: live.id,
              parentId: null,
              content: [{ type: 'text', text: 'correction' }]
            } as never),
          regenerate: () => result.current.reloadFromMessage(live.id),
          restore: () => result.current.restoreToMessage(live.id)
        }[action]

        outcome = await run().catch((error: Error) => error.message)
      })

      expect(requestGatewayMock.mock.calls.map(([method]) => method)).toEqual(['session.history'])
      expect($sessionStates.get()[RUNTIME_SESSION_ID]).toBe(before)

      // An edit answers `false`, which reopens the editor with the typed text; a restore throws its reason.
      const said = action === 'restore' ? outcome : $notifications.get()[0]?.message
      expect(said).toMatch(/couldn't find this message/)
      expect(outcome).toBe(action === 'edit' ? false : action === 'restore' ? said : undefined)
    }
  )

  it('drops a deep regenerate whose transcript changed while the confirm was open', async () => {
    requestGatewayMock.mockImplementation(async () => ({}))
    const { result } = renderTileActions()

    // Output lands while the user reads the dialog: the plan and its rollback snapshot are stale.
    const stopConfirming = $confirmRequest.listen(request => {
      if (request) {
        const current = $sessionStates.get()[RUNTIME_SESSION_ID]!
        publishSessionState(RUNTIME_SESSION_ID, {
          ...current,
          messages: [...current.messages, { id: 'a3', parts: [textPart('late')], role: 'assistant', timestamp: 4 }]
        } as never)
        settleConfirm(true)
      }
    })

    await act(async () => {
      await result.current.reloadFromMessage('u1')
    })
    stopConfirming()

    expect(requestGatewayMock.mock.calls.some(([method]) => method === 'prompt.submit')).toBe(false)
    expect($sessionStates.get()[RUNTIME_SESSION_ID]?.messages.map(m => m.id)).toEqual(['u1', 'a1', 'u2', 'a2', 'a3'])
  })

  it('a deep-cut 4033 the tile did not predict asks once and resubmits confirmed', async () => {
    const { JsonRpcGatewayError } = await import('@hermes/shared')
    let submits = 0

    requestGatewayMock.mockImplementation(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'prompt.submit') {
        submits += 1

        if (!params?.confirm_deep_truncate) {
          throw new JsonRpcGatewayError('truncation would archive later user turns', { code: 4033 })
        }
      }

      return {}
    })

    const { result } = renderTileActions()
    let asked = 0

    const stopConfirming = $confirmRequest.listen(request => {
      if (request) {
        asked += 1
        settleConfirm(true)
      }
    })

    // Regenerating the tail predicts no deep cut; the server counts one anyway.
    await act(async () => {
      await result.current.reloadFromMessage('a2')
    })
    stopConfirming()

    expect(asked).toBe(1)
    expect(submits).toBe(2)
  })

  it('a turn that lands during the 4033 confirm is kept: accept re-plans, decline leaves it in place', async () => {
    const { JsonRpcGatewayError } = await import('@hermes/shared')
    const submits: Record<string, unknown>[] = []

    requestGatewayMock.mockImplementation(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'prompt.submit') {
        submits.push(params ?? {})

        if (!params?.confirm_deep_truncate) {
          throw new JsonRpcGatewayError('truncation would archive later user turns', { code: 4033 })
        }
      }

      return {}
    })

    for (const accept of [true, false]) {
      publishSessionState(RUNTIME_SESSION_ID, createClientSessionState(STORED_SESSION_ID, seed as never))
      submits.length = 0
      const { result } = renderTileActions()

      // The 4033 dialog: a new turn arrives before the user answers (once; later dialogs just answer).
      let dialogs = 0

      const stopConfirming = $confirmRequest.listen(request => {
        if (request && dialogs++ > 0) {
          settleConfirm(true)
        } else if (request) {
          const current = $sessionStates.get()[RUNTIME_SESSION_ID]!
          publishSessionState(RUNTIME_SESSION_ID, {
            ...current,
            messages: [...current.messages, { id: 'u3', parts: [textPart('new')], role: 'user', timestamp: 5 }]
          } as never)
          settleConfirm(accept)
        }
      })

      await act(async () => {
        await result.current.reloadFromMessage('a2')
      })
      stopConfirming()

      const ids = $sessionStates.get()[RUNTIME_SESSION_ID]?.messages.map(m => m.id)

      // Decline leaves the new turn in place; accept asked again over the transcript that now holds
      // it, so the confirmed regenerate archives it knowingly.
      expect(ids?.includes('u3')).toBe(!accept)
      // Accept re-runs against the current transcript (u3 now follows the target, so it asks again —
      // auto-accepted here — and sends confirmed); decline submits nothing further.
      expect(submits.filter(p => p.confirm_deep_truncate).length).toBe(accept ? 1 : 0)
      expect(dialogs).toBe(accept ? 2 : 1)
    }
  })

  it('restores the full tile transcript when regenerate is rejected', async () => {
    requestGatewayMock.mockImplementation(async (method: string) => {
      if (method === 'prompt.submit') {
        throw new Error('target user message is no longer in session history')
      }

      return {}
    })

    const { result } = renderTileActions()
    let asked = 0

    // Regenerating u1 archives the later u2 turn: accept the deep-cut confirm (#133716).
    const stopConfirming = $confirmRequest.listen(request => {
      if (request) {
        asked += 1
        settleConfirm(true)
      }
    })

    await act(async () => {
      await result.current.reloadFromMessage('u1')
    })
    stopConfirming()

    expect(asked).toBe(1)
    expect(requestGatewayMock.mock.calls.find(([method]) => method === 'prompt.submit')?.[1]).toMatchObject({
      confirm_deep_truncate: true
    })

    const rolledBack = $sessionStates.get()[RUNTIME_SESSION_ID]?.messages

    expect(rolledBack?.map(m => m.id)).toEqual(['u1', 'a1', 'u2', 'a2'])
    expect(rolledBack?.some(m => m.hidden)).toBe(false)
    expect($sessionStates.get()[RUNTIME_SESSION_ID]?.busy).toBe(false)
  })
})
