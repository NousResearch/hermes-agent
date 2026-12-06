// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { clearClarifyRequest, setClarifyRequest } from './clarify'
import {
  $activeSessionAwaitingInput,
  $approvalRequest,
  $secretRequest,
  $sudoRequest,
  answerApproval,
  APPROVAL_RESPOND_REQUEST_TIMEOUT_MS,
  clearAllPrompts,
  clearApprovalRequest,
  clearSecretRequest,
  clearSudoRequest,
  receiveApprovalRequest,
  replayPendingApproval,
  sessionApprovalRequests,
  setApprovalRequest,
  setSecretRequest,
  setSudoRequest
} from './prompts'
import { isSessionGone, resetBackgroundPollingGuard } from './runtime-gone'
import { resetServerRequestsForTests } from './server-requests'
import { $activeSessionId, setActiveSessionId } from './session'

// Prompts are parked per-session; the exported $*Request views are scoped to the
// active session, so each test focuses the session it's asserting on.
beforeEach(() => {
  $activeSessionId.set('s1')
})

afterEach(() => {
  clearAllPrompts()
  clearClarifyRequest()
  $activeSessionId.set(null)
  resetBackgroundPollingGuard()
})

describe('approval prompt store', () => {
  it('parks a background session prompt out of the active view', () => {
    setApprovalRequest({ command: 'x', description: 'd', sessionId: 's2' })

    // Not visible while s1 is focused …
    expect($approvalRequest.get()).toBeNull()

    // … but surfaces once the user switches to the session that raised it.
    $activeSessionId.set('s2')
    expect($approvalRequest.get()?.sessionId).toBe('s2')
  })

  it('clears the active session prompt', () => {
    setApprovalRequest({ command: 'x', description: 'd', sessionId: 's1' })
    clearApprovalRequest('s1')

    expect($approvalRequest.get()).toBeNull()
  })

  it('correlates clearing to the exact approval request id', () => {
    setApprovalRequest({ command: 'x', description: 'd', requestId: 'r1', sessionId: 's1' })

    clearApprovalRequest('s1', 'stale')
    expect($approvalRequest.get()?.requestId).toBe('r1')
    clearApprovalRequest('s1', 'r1')
    expect($approvalRequest.get()).toBeNull()
  })

  it('acknowledges an approval only after parking it', async () => {
    const calls: Array<[string, Record<string, unknown>]> = []

    const gateway = {
      request: async (method: string, params: Record<string, unknown>) => {
        calls.push([method, params])

        return { acknowledged: true }
      }
    }

    await receiveApprovalRequest(gateway, {
      command: 'x',
      description: 'd',
      requestId: 'r1',
      sessionId: 's1'
    })

    expect($approvalRequest.get()?.requestId).toBe('r1')
    expect(calls).toEqual([['approval.received', { request_id: 'r1', session_id: 's1' }]])
  })

  it('replays and acknowledges every unresolved approval after reconnect', async () => {
    const calls: Array<[string, Record<string, unknown>]> = []

    const gateway = {
      request: async (method: string, params: Record<string, unknown>) => {
        calls.push([method, params])

        if (method === 'approval.pending') {
          return {
            approvals: [
              { command: 'first', description: 'd1', request_id: 'r1' },
              { command: 'second', description: 'd2', request_id: 'r2' }
            ]
          }
        }

        return { acknowledged: true }
      }
    }

    await replayPendingApproval(gateway, 's1')

    expect($approvalRequest.get()?.requestId).toBe('r1')
    expect(calls).toEqual([
      ['approval.pending', { session_id: 's1' }],
      ['approval.received', { request_id: 'r1', session_id: 's1' }],
      ['approval.received', { request_id: 'r2', session_id: 's1' }]
    ])
    expect(
      sessionApprovalRequests('s1')
        .get()
        .map(request => request.requestId)
    ).toEqual(['r1', 'r2'])
    clearApprovalRequest('s1', 'r1')
    expect($approvalRequest.get()?.requestId).toBe('r2')
  })

  it('preserves live server request routing for every queued replay entry', async () => {
    for (const id of ['r1', 'r2']) {
      await receiveApprovalRequest(null, {
        command: id,
        description: id,
        requestId: id,
        serverRequestId: `srv-${id}`,
        sessionId: 's1'
      })
    }

    await replayPendingApproval(
      {
        request: async () => ({
          approvals: [
            { command: 'r1', request_id: 'r1' },
            { command: 'r2', request_id: 'r2' }
          ]
        })
      },
      's1'
    )
    expect(
      sessionApprovalRequests('s1')
        .get()
        .map(request => request.serverRequestId)
    ).toEqual(['srv-r1', 'srv-r2'])
  })

  it('deduplicates queued ids and rejects a replay that races an exact response', async () => {
    const first = { command: 'first', description: 'd', requestId: 'r1', sessionId: 's1' }
    const second = { ...first, command: 'second', requestId: 'r2' }
    setApprovalRequest(first)
    setApprovalRequest(second)
    setApprovalRequest(first)
    expect(
      sessionApprovalRequests('s1')
        .get()
        .map(request => request.requestId)
    ).toEqual(['r1', 'r2'])
    let finish!: (result: unknown) => void

    const replay = replayPendingApproval(
      {
        request: () =>
          new Promise(resolve => {
            finish = resolve
          })
      },
      's1'
    )

    clearApprovalRequest('s1', 'r1')
    finish({
      approvals: [
        { command: 'first', request_id: 'r1' },
        { command: 'second', request_id: 'r2' }
      ]
    })
    await replay
    expect(sessionApprovalRequests('s1').get()).toEqual([second])
    clearAllPrompts('s1')
    expect(sessionApprovalRequests('s1').get()).toEqual([])
  })

  it('clears an absent approval without overwriting a newer live request', async () => {
    const old = { command: 'x', description: 'd', requestId: 'old', sessionId: 's1' }
    setApprovalRequest(old)
    await replayPendingApproval({ request: async () => ({ approvals: [] }) }, 's1')
    expect($approvalRequest.get()).toBeNull()

    setApprovalRequest(old)
    let resolve!: (value: unknown) => void

    const pending = replayPendingApproval(
      {
        request: () =>
          new Promise(done => {
            resolve = done
          })
      },
      's1'
    )

    setApprovalRequest({ ...old, requestId: 'new' })
    resolve({ approvals: [] })
    await pending
    expect(
      sessionApprovalRequests('s1')
        .get()
        .map(request => request.requestId)
    ).toEqual(['old', 'new'])
    clearApprovalRequest('s1', 'old')
    expect($approvalRequest.get()?.requestId).toBe('new')
  })

  it('does not replay a pending approval after the runtime is rejected as gone', async () => {
    const request = vi.fn(async () => {
      throw new JsonRpcGatewayError('session not found', { code: 4001 })
    })

    await replayPendingApproval({ request }, 'dead-runtime')
    await replayPendingApproval({ request }, 'dead-runtime')

    expect(request).toHaveBeenCalledTimes(1)
    expect(isSessionGone('dead-runtime')).toBe(true)
    expect($approvalRequest.get()).toBeNull()
  })

  it('propagates transient approval replay failures without latching the runtime', async () => {
    const request = vi.fn(async () => {
      throw new Error('gateway timed out')
    })

    await expect(replayPendingApproval({ request }, 'transient-runtime')).rejects.toThrow('gateway timed out')
    expect(isSessionGone('transient-runtime')).toBe(false)
  })

  it('keeps approval receipt failures contained and marks the runtime gone', async () => {
    const request = vi.fn(async () => {
      throw new JsonRpcGatewayError('session not found', { code: 4001 })
    })

    $activeSessionId.set('dead-runtime')

    await expect(
      receiveApprovalRequest(
        { request },
        { command: 'x', description: 'd', requestId: 'r1', sessionId: 'dead-runtime' }
      )
    ).resolves.toBeUndefined()

    expect(isSessionGone('dead-runtime')).toBe(true)
    expect($approvalRequest.get()?.requestId).toBe('r1')
  })

  it('propagates transient approval receipt failures without latching the runtime', async () => {
    const request = vi.fn(async () => {
      throw new Error('gateway timed out')
    })

    setActiveSessionId('transient-runtime')

    await expect(
      receiveApprovalRequest(
        { request },
        { command: 'x', description: 'd', requestId: 'r2', sessionId: 'transient-runtime' }
      )
    ).rejects.toThrow('gateway timed out')

    expect(isSessionGone('transient-runtime')).toBe(false)
    expect($approvalRequest.get()?.requestId).toBe('r2')
  })
})

describe('answerApproval', () => {
  const target = { requestId: 'r1', serverRequestId: undefined, sessionId: 's1' }

  beforeEach(() => {
    resetServerRequestsForTests()
  })

  it('sends approval.respond with a deadline that covers the backend approvals window', async () => {
    const calls: Array<[string, Record<string, unknown>, number | undefined]> = []

    const gateway = {
      request: async (method: string, params: Record<string, unknown>, timeoutMs?: number) => {
        calls.push([method, params, timeoutMs])

        return { resolved: 1 }
      }
    }

    await answerApproval(gateway as never, target, 'once')

    // #55433: the generic 30s default fires long before the backend's 300s
    // approvals.timeout; the RPC must carry an explicit longer deadline.
    expect(calls).toHaveLength(1)
    expect(calls[0][0]).toBe('approval.respond')
    expect(calls[0][2]).toBe(APPROVAL_RESPOND_REQUEST_TIMEOUT_MS)
    expect(APPROVAL_RESPOND_REQUEST_TIMEOUT_MS).toBeGreaterThanOrEqual(300_000)
  })

  it('retries once when the respond deadline fires behind a stalled WS', async () => {
    let calls = 0

    const gateway = {
      request: async (_method: string, _params: Record<string, unknown>, _timeoutMs?: number) => {
        calls += 1

        if (calls === 1) {
          throw new Error(`request timed out after 330s: approval.respond`)
        }

        return { resolved: 1 }
      }
    }

    // Resolves on the retry; a duplicate resolve is idempotent server-side.
    await expect(answerApproval(gateway as never, target, 'deny')).resolves.toBeUndefined()
    expect(calls).toBe(2)
  })

  it('retires a legacy approval after an ambiguous timeout and replays the newer pending approval', async () => {
    const legacy = { command: 'old command', description: 'old approval', sessionId: 's1' }
    setApprovalRequest(legacy)

    const timeout = new Error('request timed out after 330s: approval.respond')
    let finishPending!: (value: unknown) => void

    const pending = new Promise(resolve => {
      finishPending = resolve
    })

    let serverPending = [{ command: legacy.command, description: legacy.description, request_id: 'old' }]

    const request = vi.fn(async (method: string) => {
      if (method === 'approval.respond') {
        // The first answer landed; the next FIFO entry is now pending, but the reply was lost.
        serverPending = [{ command: 'new command', description: 'new approval', request_id: 'new' }]
        throw timeout
      }

      if (method === 'approval.pending') {
        return pending
      }

      return { acknowledged: true }
    })

    await expect(answerApproval({ request }, legacy, 'once')).rejects.toBe(timeout)
    expect(request.mock.calls.filter(([method]) => method === 'approval.respond')).toHaveLength(1)
    // While the authoritative fetch is in flight, the old UI has nothing to resubmit.
    expect(sessionApprovalRequests('s1').get()).toEqual([])
    expect(request).toHaveBeenCalledWith('approval.pending', { session_id: 's1' })

    finishPending({ approvals: serverPending })
    await vi.waitFor(() => {
      expect(sessionApprovalRequests('s1').get()).toEqual([
        expect.objectContaining({ command: 'new command', description: 'new approval', requestId: 'new' })
      ])
    })
    expect(request.mock.calls.filter(([method]) => method === 'approval.respond')).toHaveLength(1)
  })

  it.each([
    ['rejects', false],
    ['succeeds', true]
  ])('keeps a newer identified prompt and its server route when the legacy timeout settles and the pending read %s', async (_label, pendingOk) => {
    const legacy = { command: 'old command', description: 'old approval', sessionId: 's1' }
    setApprovalRequest(legacy)
    const live = { command: 'new command', description: 'new approval', requestId: 'new', serverRequestId: 'srv-new', sessionId: 's1' }
    const timeout = new Error('request timed out after 330s: approval.respond')

    const request = vi.fn(async (method: string) => {
      if (method === 'approval.respond') {
        // The newer prompt arrives live while the legacy answer is still waiting.
        setApprovalRequest(live)
        throw timeout
      }

      if (method === 'approval.pending') {
        if (!pendingOk) {
          throw new Error('pending read failed')
        }

        return { approvals: [{ command: live.command, description: live.description, request_id: 'new' }] }
      }

      return { acknowledged: true }
    })

    await expect(answerApproval({ request }, legacy, 'once')).rejects.toBe(timeout)
    await vi.waitFor(() => {
      expect(request).toHaveBeenCalledWith('approval.pending', { session_id: 's1' })
    })
    await Promise.resolve()
    expect(sessionApprovalRequests('s1').get()).toEqual([
      expect.objectContaining({ command: 'new command', requestId: 'new', serverRequestId: 'srv-new' })
    ])
  })

  it('propagates non-timeout failures without a retry', async () => {
    let calls = 0

    const gateway = {
      request: async () => {
        calls += 1
        throw new JsonRpcGatewayError('session not found', { code: 4001 })
      }
    }

    await expect(answerApproval(gateway as never, target, 'once')).rejects.toThrow('session not found')
    expect(calls).toBe(1)
  })

  it('answers the live server request without any RPC when one is open', async () => {
    const { rememberServerRequest } = await import('./server-requests')
    const respond = vi.fn()
    rememberServerRequest({ fail: vi.fn(), id: 'srv-1', method: 'approval', params: {}, respond })
    const request = vi.fn()

    await answerApproval({ request } as never, { requestId: 'r1', serverRequestId: 'srv-1', sessionId: 's1' }, 'once')

    expect(respond).toHaveBeenCalledWith({ choice: 'once' })
    expect(request).not.toHaveBeenCalled()
  })
})

describe('sudo prompt store', () => {
  it('clears only when the request id matches the in-flight prompt', () => {
    setSudoRequest({ requestId: 'abc', sessionId: 's1' })

    // A stale clear for a different request must NOT drop the live prompt —
    // otherwise a late response to a prior sudo ask would dismiss the current
    // one and leave the agent blocked.
    clearSudoRequest('s1', 'stale')
    expect($sudoRequest.get()).toEqual({ requestId: 'abc', sessionId: 's1' })

    clearSudoRequest('s1', 'abc')
    expect($sudoRequest.get()).toBeNull()
  })

  it('clears unconditionally when no request id is given', () => {
    setSudoRequest({ requestId: 'abc', sessionId: 's1' })
    clearSudoRequest('s1')

    expect($sudoRequest.get()).toBeNull()
  })
})

describe('secret prompt store', () => {
  it('carries env var and prompt, and clears on id match', () => {
    setSecretRequest({ requestId: 'r1', envVar: 'OPENAI_API_KEY', prompt: 'Paste your key', sessionId: 's1' })

    expect($secretRequest.get()).toEqual({
      requestId: 'r1',
      envVar: 'OPENAI_API_KEY',
      prompt: 'Paste your key',
      sessionId: 's1'
    })

    clearSecretRequest('s1', 'mismatch')
    expect($secretRequest.get()).not.toBeNull()

    clearSecretRequest('s1', 'r1')
    expect($secretRequest.get()).toBeNull()
  })
})

describe('clearAllPrompts', () => {
  it('drops every kind for one session at once (turn end / interrupt)', () => {
    setApprovalRequest({ command: 'x', description: 'd', sessionId: 's1' })
    setSudoRequest({ requestId: 'abc', sessionId: 's1' })
    setSecretRequest({ requestId: 'r1', envVar: 'E', prompt: 'p', sessionId: 's1' })

    clearAllPrompts('s1')

    expect($approvalRequest.get()).toBeNull()
    expect($sudoRequest.get()).toBeNull()
    expect($secretRequest.get()).toBeNull()
  })

  it('leaves other sessions parked prompts intact', () => {
    setApprovalRequest({ command: 'x', description: 'd', sessionId: 's1' })
    setApprovalRequest({ command: 'y', description: 'e', sessionId: 's2' })

    clearAllPrompts('s1')

    $activeSessionId.set('s2')
    expect($approvalRequest.get()?.command).toBe('y')
  })
})

describe('$activeSessionAwaitingInput', () => {
  it('is true while any blocking prompt (clarify or approval/sudo/secret) is parked on the active session', () => {
    expect($activeSessionAwaitingInput.get()).toBe(false)

    setApprovalRequest({ command: 'x', description: 'd', sessionId: 's1' })
    expect($activeSessionAwaitingInput.get()).toBe(true)

    clearApprovalRequest('s1')
    expect($activeSessionAwaitingInput.get()).toBe(false)

    setClarifyRequest({
      questions: [{ choices: null, multiSelect: false, qid: 'q0', question: 'q' }],
      requestId: 'c1',
      sessionId: 's1'
    })
    expect($activeSessionAwaitingInput.get()).toBe(true)
  })

  it('ignores a prompt parked on a background session', () => {
    setSudoRequest({ requestId: 'r', sessionId: 's2' })
    expect($activeSessionAwaitingInput.get()).toBe(false)

    $activeSessionId.set('s2')
    expect($activeSessionAwaitingInput.get()).toBe(true)
  })
})

describe('pending approval replay backoff', () => {
  afterEach(() => {
    resetBackgroundPollingGuard()
  })

  it('stops polling a runtime the gateway no longer holds', async () => {
    const calls: string[] = []

    const gateway = {
      request: async (method: string) => {
        calls.push(method)
        throw new Error('4001: session not found')
      }
    }

    for (let i = 0; i < 5; i++) {
      await replayPendingApproval(gateway, 'dead-1')
    }

    expect(calls).toEqual(['approval.pending'])
  })

  it('keeps polling every other runtime', async () => {
    const calls: string[] = []

    const gateway = {
      request: async (_method: string, params: Record<string, unknown>) => {
        calls.push(String(params.session_id))

        if (params.session_id === 'dead-1') {
          throw new Error('4001: session not found')
        }

        return { approvals: [] }
      }
    }

    await replayPendingApproval(gateway, 'dead-1')
    await replayPendingApproval(gateway, 'dead-1')
    await replayPendingApproval(gateway, 'alive-1')
    await replayPendingApproval(gateway, 'alive-1')

    expect(calls).toEqual(['dead-1', 'alive-1', 'alive-1'])
  })

  it('does not latch on a transient failure', async () => {
    const calls: string[] = []

    const gateway = {
      request: async (method: string) => {
        calls.push(method)
        throw new Error('websocket disconnected')
      }
    }

    await replayPendingApproval(gateway, 's1').catch(() => undefined)
    await replayPendingApproval(gateway, 's1').catch(() => undefined)

    expect(calls).toHaveLength(2)
  })

  it('polls again once the gone-latch is cleared', async () => {
    const calls: string[] = []
    let dead = true

    const gateway = {
      request: async (method: string) => {
        calls.push(method)

        if (dead) {
          throw new Error('4001: session not found')
        }

        return { approvals: [] }
      }
    }

    await replayPendingApproval(gateway, 's1')
    await replayPendingApproval(gateway, 's1')
    expect(calls).toHaveLength(1)

    dead = false
    resetBackgroundPollingGuard()
    await replayPendingApproval(gateway, 's1')

    expect(calls).toHaveLength(2)
  })
})
