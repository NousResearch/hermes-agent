import { beforeEach, describe, expect, it, vi } from 'vitest'

import { isSessionBusyError, markNextSubmitVoice, submitPrompt, type SubmitPromptDeps } from '../app/submissionCore.js'
import { captureDestination } from '../app/submissionDestination.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import type { GatewayClient } from '../gatewayClient.js'
import { $persistedSessions, consumeProgramResumeEnv, resetProgramResumeStateForTests } from '../lib/programResume.js'

// A gateway double whose `input.detect_drop` resolution we control, so we can
// observe UI state DURING the async gap — the exact window the queue-mode race
// lived in.
function makeDeferredGateway() {
  let resolveDrop: (v: unknown) => void = () => {}

  const dropPromise = new Promise(res => {
    resolveDrop = res
  })

  const calls: string[] = []

  const gw = {
    request: vi.fn((method: string) => {
      calls.push(method)

      if (method === 'input.detect_drop') {
        return dropPromise
      }

      // prompt.submit et al: resolve immediately with a success shape.
      return Promise.resolve({ status: 'streaming' })
    })
  } as unknown as GatewayClient

  return { calls, gw, resolveDrop: (v: unknown = { matched: false }) => resolveDrop(v) }
}

function makeDeps(gw: GatewayClient, over: Partial<SubmitPromptDeps> = {}): SubmitPromptDeps {
  return {
    appendMessage: vi.fn(),
    enqueue: vi.fn(),
    expand: (t: string) => t,
    gw,
    setLastUserMsg: vi.fn(),
    sys: vi.fn(),
    ...over
  }
}

describe('submissionCore.submitPrompt — synchronous busy (queue-race fix)', () => {
  beforeEach(() => {
    resetUiState()
    patchUiState({ sid: 'sess-1' })
  })

  it('flips busy=true SYNCHRONOUSLY, before input.detect_drop resolves', () => {
    const { gw, resolveDrop } = makeDeferredGateway()

    expect(getUiState().busy).toBe(false)

    submitPrompt('hello', makeDeps(gw))

    // The critical invariant: busy is already true even though the
    // detect_drop RPC has NOT resolved yet. This is what makes a second,
    // rapid submit take the local-enqueue branch instead of racing a second
    // prompt.submit onto the backend.
    expect(getUiState().busy).toBe(true)

    resolveDrop()
  })

  it('does not submit when there is no session, and does not mark busy', () => {
    resetUiState() // sid: null
    const { gw, calls } = makeDeferredGateway()
    const sys = vi.fn()

    submitPrompt('hello', makeDeps(gw, { sys }))

    expect(getUiState().busy).toBe(false)
    expect(sys).toHaveBeenCalled()
    expect(calls).not.toContain('input.detect_drop')
  })

  it('after detect_drop resolves (no file), it issues prompt.submit', async () => {
    const { calls, gw, resolveDrop } = makeDeferredGateway()

    submitPrompt('hi there', makeDeps(gw))
    expect(calls).toEqual(['input.detect_drop'])

    resolveDrop({ matched: false })
    await Promise.resolve()
    await Promise.resolve()

    expect(calls).toContain('prompt.submit')
  })
})

describe('submissionCore.submitPrompt — literal submissions (startup -q queries)', () => {
  beforeEach(() => {
    resetUiState()
    patchUiState({ sid: 'sess-1' })
  })

  it('skipDetectDrop submits directly without the detect_drop round-trip', async () => {
    const { calls, gw } = makeDeferredGateway()

    submitPrompt('!echo not-a-shell-escape', makeDeps(gw), true, undefined, { skipDetectDrop: true })

    await Promise.resolve()
    await Promise.resolve()

    expect(calls).not.toContain('input.detect_drop')
    expect(calls).toContain('prompt.submit')
  })

  it('literal text reaches prompt.submit verbatim', async () => {
    const submitted: string[] = []

    const gw = {
      request: vi.fn((method: string, params?: { text?: string }) => {
        if (method === 'prompt.submit' && params?.text) {
          submitted.push(params.text)
        }

        return Promise.resolve({ status: 'streaming' })
      })
    } as unknown as GatewayClient

    submitPrompt('/model $(rm -rf ~)', makeDeps(gw), true, undefined, { skipDetectDrop: true })

    await Promise.resolve()
    await Promise.resolve()

    expect(submitted).toEqual(['/model $(rm -rf ~)'])
  })
})

it('keeps the submit destination across preprocessing and never mutates the newly focused session', async () => {
  resetUiState()
  patchUiState({ sid: 'original' })
  const { gw, resolveDrop } = makeDeferredGateway()
  const deps = makeDeps(gw)
  submitPrompt('private', deps)
  patchUiState({ sid: 'other', busy: false, status: 'other ready' })
  resolveDrop()
  await Promise.resolve()
  await Promise.resolve()
  expect(gw.request).toHaveBeenCalledWith(
    'prompt.submit',
    expect.objectContaining({ session_id: 'original', text: 'private' })
  )
  expect(deps.appendMessage).not.toHaveBeenCalled()
  expect(getUiState()).toMatchObject({ sid: 'other', busy: false, status: 'other ready' })
})

it('retains a queued submission on ambiguous response and retries the exact identity until durable acknowledgement', async () => {
  resetUiState()
  patchUiState({ sid: 'owner', info: { model: 'test', tools: {}, skills: {}, stored_session_id: 'stored-owner' } })
  const settle = vi.fn()
  const item = { text: 'private', display: 'private', submissionId: 'stable-id', settle }

  const request = vi.fn().mockResolvedValueOnce({ status: 'streaming' }).mockResolvedValueOnce({
    admission_id: 'stable-id',
    target_session_id: 'stored-owner',
    target_profile_home: captureDestination().profileHome,
    status: 'queued'
  })

  const deps = makeDeps({ request } as unknown as GatewayClient)
  submitPrompt(item.text, deps, true, undefined, { skipDetectDrop: true, queueItem: item })
  await Promise.resolve()
  expect(settle).toHaveBeenLastCalledWith(false)
  submitPrompt(item.text, deps, true, undefined, { skipDetectDrop: true, queueItem: item })
  await Promise.resolve()
  expect(request.mock.calls.map(call => call[1])).toEqual([
    { session_id: 'owner', text: 'private', submission_id: 'stable-id', queued: true },
    { session_id: 'owner', text: 'private', submission_id: 'stable-id', queued: true }
  ])
  expect(settle).toHaveBeenLastCalledWith(true)

  for (const stored_session_id of [undefined, 'wrong-target']) {
    patchUiState({ info: { model: 'test', tools: {}, skills: {}, stored_session_id } })
    request.mockResolvedValueOnce({ admission_id: 'stable-id', target_session_id: 'owner',
      target_profile_home: captureDestination().profileHome, status: 'queued' })
    submitPrompt(item.text, deps, true, undefined, { skipDetectDrop: true, queueItem: item })
    await Promise.resolve()
    expect(settle).toHaveBeenLastCalledWith(false)
  }
})

it('preserves legacy isolated submission after explicit unsupported admission without repeating preprocessing', async () => {
  resetUiState()
  patchUiState({ sid: 'owner' })
  const settle = vi.fn()
  const item = { text: 'private', display: 'private', submissionId: 'unsupported-id', queued: true, settle }
  let reject!: (error: unknown) => void

  const request = vi.fn().mockReturnValueOnce(new Promise((_, fail) => { reject = fail }))
    .mockResolvedValueOnce({ status: 'queued' })

  const deps = makeDeps({ request } as unknown as GatewayClient)
  submitPrompt(item.text, deps, true, undefined, { skipDetectDrop: true, queueItem: item })
  patchUiState({ sid: 'other', busy: false, status: 'other ready' })
  reject(Object.assign(new Error('unsupported'), { code: 4094 }))
  await vi.waitFor(() => expect(settle).toHaveBeenLastCalledWith(true))
  expect(request.mock.calls.map(call => call[1])).toEqual([
    { session_id: 'owner', text: 'private', submission_id: 'unsupported-id', queued: true },
    { session_id: 'owner', text: 'private', queued: true }
  ])
  expect(deps.appendMessage).toHaveBeenCalledTimes(1)
  expect(getUiState()).toMatchObject({ sid: 'other', busy: false, status: 'other ready' })
})

it('never downgrades ambiguous or conflicting durable submissions to legacy delivery', async () => {
  for (const code of [undefined, 4093, 5071]) {
    resetUiState()
    patchUiState({ sid: 'owner' })
    const settle = vi.fn()
    const item = { text: 'private', display: 'private', submissionId: 'retained-id', settle }
    const request = vi.fn().mockRejectedValue(Object.assign(new Error('not admitted'), { code }))
    submitPrompt(item.text, makeDeps({ request } as unknown as GatewayClient), true, undefined,
      { skipDetectDrop: true, queueItem: item })
    await vi.waitFor(() => expect(settle).toHaveBeenLastCalledWith(false))
    expect(request).toHaveBeenCalledTimes(1)
  }
})

describe('submissionCore.isSessionBusyError', () => {
  it('matches the legacy busy rejections but not arbitrary errors', () => {
    expect(isSessionBusyError(new Error('session busy'))).toBe(true)
    expect(isSessionBusyError(new Error('waiting for model response'))).toBe(true)
    expect(isSessionBusyError(new Error('some other failure'))).toBe(false)
    expect(isSessionBusyError('not an error')).toBe(false)
  })
})

describe('submissionCore.submitPrompt — voice marker ownership', () => {
  beforeEach(() => {
    resetUiState()
    patchUiState({ sid: 'sess-1' })
  })

  it('a voice-origin busy correction consumes the marker; the same text typed later is not a voice turn', async () => {
    const request = vi.fn(async (_method: string, _params: Record<string, unknown>) => ({ status: 'accepted' }))
    const gw = { isCanonical: true, request } as unknown as GatewayClient

    markNextSubmitVoice('hello')
    submitPrompt('hello', makeDeps(gw), true, undefined, {
      behindTurn: true,
      queueItem: { controlMethod: 'session.redirect', executionGeneration: 3, submissionId: 'c1', text: 'hello' } as never
    })
    submitPrompt('hello', makeDeps(gw))
    await vi.waitFor(() => expect(request.mock.calls.map(([method]) => method)).toEqual(['session.redirect', 'prompt.submit']))

    for (const [, params] of request.mock.calls) {
      expect(params).not.toHaveProperty('voice_turn')
    }

    markNextSubmitVoice('spoken')
    submitPrompt('spoken', makeDeps(gw))
    await vi.waitFor(() => expect(request.mock.calls.at(-1)?.[1]).toMatchObject({ voice_turn: true }))
  })
})

describe('submissionCore.submitPrompt — clarify batch declaration', () => {
  beforeEach(() => {
    resetUiState()
    patchUiState({ sid: 'sess-1' })
  })

  it('a prompt declares clarify_batch to an owner advertising it; a busy correction does not', async () => {
    const request = vi.fn(async (_method: string, _params: Record<string, unknown>) => ({ status: 'accepted' }))
    const gw = { clarifyBatch: true, isCanonical: true, request } as unknown as GatewayClient

    submitPrompt('fix it', makeDeps(gw), true, undefined, {
      behindTurn: true,
      queueItem: { controlMethod: 'session.redirect', executionGeneration: 3, submissionId: 'c1', text: 'fix it' } as never
    })
    submitPrompt('ask me', makeDeps(gw))
    await vi.waitFor(() => expect(request.mock.calls.map(([method]) => method)).toEqual(['session.redirect', 'prompt.submit']))

    expect(request.mock.calls[0]?.[1]).not.toHaveProperty('clarify_batch')
    expect(request.mock.calls[1]?.[1]).toMatchObject({ clarify_batch: true })
  })

  it('an owner without clarify-batch-v1 never sees the key (its closed submit params would refuse it)', async () => {
    const request = vi.fn(async (_method: string, _params: Record<string, unknown>) => ({ status: 'accepted' }))
    const gw = { clarifyBatch: false, isCanonical: true, request } as unknown as GatewayClient

    submitPrompt('ask me', makeDeps(gw))
    await vi.waitFor(() => expect(request).toHaveBeenCalledTimes(1))

    expect(request.mock.calls[0]?.[0]).toBe('prompt.submit')
    expect(request.mock.calls[0]?.[1]).not.toHaveProperty('clarify_batch')
  })
})

describe('submissionCore.submitPrompt — typed voice stop on the shared gateway (TUI-26)', () => {
  beforeEach(() => {
    resetUiState()
    patchUiState({ sid: 'sess-1' })
  })

  it('renders the voice_stopped reply as the stop-phrase event, settles the item, never as an unconfirmed admission', async () => {
    const request = vi.fn(async () => ({ voice_stopped: true }))
    const publishLocalEvent = vi.fn()
    const gw = { isCanonical: true, publishLocalEvent, request } as unknown as GatewayClient
    const sys = vi.fn()
    const settle = vi.fn()

    submitPrompt('stop', makeDeps(gw, { sys }), true, undefined, {
      destination: captureDestination(),
      queueItem: { settle, submissionId: 's1', text: 'stop' } as never,
      skipDetectDrop: true
    })

    await vi.waitFor(() => expect(settle).toHaveBeenCalledWith(true))
    expect(publishLocalEvent).toHaveBeenCalledWith({
      payload: { stop_phrase: true, typed: true },
      session_id: 'sess-1',
      type: 'voice.transcript'
    })
    expect(getUiState().busy).toBe(false)
    expect(sys).not.toHaveBeenCalled()
  })

  it('the sidecar already emitted the event: no second local one', async () => {
    const request = vi.fn(async () => ({ voice_stopped: true }))
    const publishLocalEvent = vi.fn()
    const gw = { isCanonical: false, publishLocalEvent, request } as unknown as GatewayClient

    submitPrompt('stop', makeDeps(gw), true, undefined, { skipDetectDrop: true })

    await vi.waitFor(() => expect(getUiState().busy).toBe(false))
    expect(publishLocalEvent).not.toHaveBeenCalled()
  })

  it.each(['session.redirect', 'session.steer'] as const)(
    'a stop typed as a %s busy correction settles as the stop-phrase event, not a rejected correction',
    async controlMethod => {
      const request = vi.fn(async () => ({ voice_stopped: true }))
      const publishLocalEvent = vi.fn()
      const gw = { isCanonical: true, publishLocalEvent, request } as unknown as GatewayClient
      const sys = vi.fn()
      const settle = vi.fn()

      patchUiState({ busy: true, status: 'running…' })
      submitPrompt('stop', makeDeps(gw, { sys }), true, undefined, {
        behindTurn: true,
        destination: captureDestination(),
        queueItem: { controlMethod, executionGeneration: 3, settle, submissionId: 'c1', text: 'stop' } as never,
        skipDetectDrop: true
      })

      await vi.waitFor(() => expect(settle).toHaveBeenCalledWith(true))
      expect(publishLocalEvent).toHaveBeenCalledWith({
        payload: { stop_phrase: true, typed: true },
        session_id: 'sess-1',
        type: 'voice.transcript'
      })
      expect(sys).not.toHaveBeenCalled()
      expect(getUiState().busy).toBe(true)
    }
  )

  it('a stop typed behind a running turn (queue mode) ends voice but leaves that turn running', async () => {
    const request = vi.fn(async () => ({ voice_stopped: true }))
    const publishLocalEvent = vi.fn()
    const gw = { isCanonical: true, publishLocalEvent, request } as unknown as GatewayClient
    const settle = vi.fn()

    patchUiState({ busy: true, status: 'running…' })
    submitPrompt('stop', makeDeps(gw), true, undefined, {
      behindTurn: true,
      destination: captureDestination(),
      queueItem: { settle, submissionId: 's2', text: 'stop' } as never,
      skipDetectDrop: true
    })

    await vi.waitFor(() => expect(settle).toHaveBeenCalledWith(true))
    expect(publishLocalEvent).toHaveBeenCalled()
    expect(getUiState().busy).toBe(true)
    expect(getUiState().status).toBe('running…')
  })
})

describe('submissionCore.submitPrompt — OSC 7577 saved-session signal', () => {
  beforeEach(() => {
    resetUiState()
    resetProgramResumeStateForTests()
    consumeProgramResumeEnv({ HERMES_TUI_RESUME_ARGV: JSON.stringify(['hermes', '--tui']), OSC7577_TOKEN: 'dummy-token-replace-me' })
    patchUiState({ info: { model: 'm', skills: {}, stored_session_id: 'stored-1', tools: {} }, sid: 'sess-1' })
  })

  it('an accepted prompt.submit marks the stored session saved (the gateway wrote its row first)', async () => {
    const { gw, resolveDrop } = makeDeferredGateway()

    submitPrompt('hello', makeDeps(gw))
    resolveDrop()
    await vi.waitFor(() => expect($persistedSessions.get().has('stored-1')).toBe(true))
  })

  it('an isolated compute-host turn or a shared gateway receipt marks nothing (no row yet / no attestation)', async () => {
    const request = vi
      .fn()
      .mockResolvedValueOnce({ status: 'streaming', turn_isolation: true })
      .mockResolvedValueOnce({
        admission_id: 'r1',
        status: 'started',
        target_profile_home: captureDestination().profileHome,
        target_session_id: 'stored-1'
      })

    const deps = makeDeps({ request } as unknown as GatewayClient)

    for (const submissionId of ['r0', 'r1']) {
      const item = { display: 'hello', settle: vi.fn(), submissionId, text: 'hello' }
      submitPrompt(item.text, deps, true, undefined, { queueItem: item, skipDetectDrop: true })
      await vi.waitFor(() => expect(item.settle).toHaveBeenCalled())
    }

    expect($persistedSessions.get().size).toBe(0)
  })

  it('a refused prompt.submit marks nothing', async () => {
    const request = vi.fn(async (method: string) =>
      method === 'input.detect_drop' ? { matched: false } : Promise.reject(new Error('storage unavailable'))
    )

    submitPrompt('hello', makeDeps({ request } as unknown as GatewayClient))
    await vi.waitFor(() => expect(request).toHaveBeenCalledTimes(2))
    await Promise.resolve()
    expect($persistedSessions.get().size).toBe(0)
  })
})

describe('submissionCore.submitPrompt — stale-viewer-attach auto-readmit (tac_agent-tcr)', () => {
  beforeEach(() => {
    resetUiState()
    patchUiState({ sid: 'sess-1', storedSid: 'sess-1' })
  })

  // A canonical gateway whose prompt.submit is always refused with the exact
  // wire reason the stale-viewer-attach wedge produces (the session is not in
  // the connection's gateway-side subscriptions dict).
  function permissionDeniedGateway() {
    const calls: string[] = []

    const gw = {
      isCanonical: true,
      request: vi.fn((method: string) => {
        calls.push(method)

        if (method === 'prompt.submit') {
          return Promise.reject(new Error('permission_denied'))
        }

        // input.detect_drop et al: resolve immediately with a success shape.
        return Promise.resolve({ matched: false })
      })
    } as unknown as GatewayClient

    return { calls, gw }
  }

  const retainedItem = () => ({ display: 'hello', submissionId: 'sub-1', text: 'hello' }) as never

  it('re-attaches and readmits the retained input when the canonical sid is unchanged', async () => {
    const { calls, gw } = permissionDeniedGateway()
    const recoverStaleAttach = vi.fn(async (sid: string) => sid)
    const sys = vi.fn()

    submitPrompt('hello', makeDeps(gw, { recoverStaleAttach, sys }), true, undefined, {
      queueItem: retainedItem()
    })

    await vi.waitFor(() => {
      expect(calls.filter(method => method === 'prompt.submit').length).toBe(2)
    })

    expect(recoverStaleAttach).toHaveBeenCalledWith('sess-1')
    expect(sys).toHaveBeenCalledWith(expect.stringContaining('re-attached'))
  })

  it('keeps the input retained without resubmitting when the attach lands on another sid', async () => {
    const { calls, gw } = permissionDeniedGateway()
    const recoverStaleAttach = vi.fn(async () => 'sess-2')
    const sys = vi.fn()

    submitPrompt('hello', makeDeps(gw, { recoverStaleAttach, sys }), true, undefined, {
      queueItem: retainedItem()
    })

    await vi.waitFor(() => {
      expect(sys).toHaveBeenCalledWith(expect.stringContaining('sess-2'))
    })

    expect(calls.filter(method => method === 'prompt.submit').length).toBe(1)
  })

  it('falls back to the retained-input refusal when recovery fails', async () => {
    const { calls, gw } = permissionDeniedGateway()
    const recoverStaleAttach = vi.fn(async () => null)
    const sys = vi.fn()

    submitPrompt('hello', makeDeps(gw, { recoverStaleAttach, sys }), true, undefined, {
      queueItem: retainedItem()
    })

    await vi.waitFor(() => {
      expect(sys).toHaveBeenCalledWith(expect.stringContaining('input retained: permission_denied'))
    })

    expect(calls.filter(method => method === 'prompt.submit').length).toBe(1)
  })

  it('never loops: a second permission_denied refusal is not recovered again', async () => {
    const { calls, gw } = permissionDeniedGateway()
    const recoverStaleAttach = vi.fn(async (sid: string) => sid)
    const sys = vi.fn()

    submitPrompt('hello', makeDeps(gw, { recoverStaleAttach, sys }), true, undefined, {
      queueItem: retainedItem()
    })

    // First recovery readmits once; the replayed submit is refused again and
    // must settle as retained instead of recovering a second time.
    await vi.waitFor(() => {
      expect(recoverStaleAttach).toHaveBeenCalledTimes(1)
    })

    await new Promise(resolve => setTimeout(resolve, 0))

    expect(recoverStaleAttach).toHaveBeenCalledTimes(1)
  })
})
