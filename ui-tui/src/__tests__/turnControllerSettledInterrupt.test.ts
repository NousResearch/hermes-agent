import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createGatewayEventHandler } from '../app/createGatewayEventHandler.js'
import { turnController } from '../app/turnController.js'
import { getTurnState, resetTurnState } from '../app/turnStore.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import type { Msg } from '../types.js'

const BASE_INFO = {
  execution_epoch: 'epoch-1',
  execution_generation: 2,
  model: 'test-model',
  running: true,
  skills: {},
  tools: {}
}

const canonicalGw = (request: ReturnType<typeof vi.fn>) => ({
  isCanonical: true,
  request: request as <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>
})

describe('turnController.interruptTurn — canonical settled-handle recovery', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    resetUiState()
    resetTurnState()
    turnController.fullReset()
  })

  afterEach(() => {
    turnController.fullReset()
    resetUiState()
    resetTurnState()
    vi.clearAllTimers()
    vi.useRealTimers()
  })

  it.each(['idle', 'terminal', 'unknown'] as const)(
    'reconciles stuck busy and live reasoning state when session.interrupt reports %s for the active turn',
    async executionState => {
      const appended: Msg[] = []
      const sys = vi.fn()
      const refreshSession = vi.fn()
      const request = vi.fn(async () => ({
        execution_generation: BASE_INFO.execution_generation,
        execution_state: executionState
      }))

      patchUiState({
        busy: true,
        compacting: true,
        info: { ...BASE_INFO },
        showReasoning: true,
        sid: 'sess-1',
        status: 'running…',
        streaming: true
      })
      turnController.startMessage()
      turnController.showNotice({ key: 'credits.warn90', kind: 'sticky', level: 'warn', text: '⚠ 90% used' })
      turnController.recordReasoningDelta('thinking through the problem')
      turnController.recordToolStart('t-1', 'search', 'query')
      turnController.recordReasoningDelta('still thinking')
      // Re-open live reasoning segment after tool start to verify isLiveReasoning drops.
      turnController.recordMessageDelta({ text: 'partial' })
      turnController.recordReasoningDelta('post-delta thought')

      expect(getUiState().busy).toBe(true)
      expect(getTurnState().reasoningActive).toBe(true)
      expect(getTurnState().streamSegments.some(msg => msg.isLiveReasoning === true)).toBe(true)

      await turnController.interruptTurn(
        {
          appendMessage: msg => appended.push(msg),
          gw: canonicalGw(request),
          refreshSession,
          sid: 'sess-1',
          sys
        },
        { keepBusy: true, userStop: true }
      )

      expect(request).toHaveBeenCalledExactlyOnceWith('session.interrupt', {
        execution_generation: BASE_INFO.execution_generation,
        session_id: 'sess-1'
      })
      expect(turnController.interrupted).toBe(false)
      expect(appended).toEqual([])
      expect(sys).not.toHaveBeenCalled()
      expect(getUiState()).toMatchObject({
        busy: false,
        compacting: false,
        info: { ...BASE_INFO, running: false },
        notice: { key: 'credits.warn90', text: '⚠ 90% used' },
        status: 'ready'
      })
      expect(getTurnState()).toMatchObject({
        reasoningActive: false,
        reasoningStreaming: false,
        streaming: '',
        subagents: [],
        tools: [],
        turnTrail: []
      })
      expect(getTurnState().streamSegments.some(msg => msg.isLiveReasoning === true)).toBe(false)
      expect(refreshSession).toHaveBeenCalledExactlyOnceWith('sess-1')

      // Advance timers to ensure cleared reasoningTimer cannot overwrite settled state.
      const reasoningAfter = getTurnState().reasoning
      vi.runAllTimers()
      expect(getTurnState().reasoning).toBe(reasoningAfter)
      expect(getTurnState().reasoningActive).toBe(false)
    }
  )

  it('keeps parked tail for a late message.complete and clears it if a new turn starts first', async () => {
    const request = vi.fn(async () => ({
      execution_generation: BASE_INFO.execution_generation,
      execution_state: 'idle'
    }))

    patchUiState({ busy: true, info: { ...BASE_INFO }, sid: 'sess-1', status: 'running…', streaming: true })
    turnController.startMessage()
    turnController.recordMessageDelta({ text: 'streamed tail' })

    await turnController.interruptTurn({
      appendMessage: vi.fn(),
      gw: canonicalGw(request),
      sid: 'sess-1',
      sys: vi.fn()
    })

    expect(getUiState().busy).toBe(false)
    expect(getTurnState().streaming).toBe('')
    expect(turnController.bufRef).toBe('streamed tail')

    // If no message.complete arrives, starting the next turn discards the parked tail.
    turnController.startMessage()
    expect(turnController.bufRef).toBe('')
    expect(getTurnState().streaming).toBe('')
    expect(getTurnState().streamSegments).toEqual([])
  })

  it.each(['generation', 'epoch', 'session', 'response-generation', 'already-idle', 'missing-state'] as const)(
    'does not reconcile or refresh when %s no longer matches the active turn',
    async mismatch => {
      let resolve!: (value: unknown) => void
      const request = vi.fn(
        () =>
          new Promise(done => {
            resolve = done
          })
      )
      const refreshSession = vi.fn()
      const appended: Msg[] = []
      const sys = vi.fn()

      patchUiState({
        busy: true,
        info: { ...BASE_INFO },
        showReasoning: true,
        sid: 'sess-1',
        status: 'running…',
        streaming: true
      })
      turnController.startMessage()
      turnController.recordReasoningDelta('thinking')

      const pending = turnController.interruptTurn({
        appendMessage: msg => appended.push(msg),
        gw: canonicalGw(request),
        refreshSession,
        sid: 'sess-1',
        sys
      })

      if (mismatch === 'generation') {
        patchUiState({ info: { ...BASE_INFO, execution_generation: 3 } })
      } else if (mismatch === 'epoch') {
        patchUiState({ info: { ...BASE_INFO, execution_epoch: 'epoch-2' } })
      } else if (mismatch === 'session') {
        patchUiState({ sid: 'sess-2' })
      } else if (mismatch === 'already-idle') {
        patchUiState({ busy: false, status: 'ready' })
      }

      const beforeResolve = { turn: getTurnState(), ui: getUiState() }

      resolve(
        mismatch === 'response-generation'
          ? { execution_generation: BASE_INFO.execution_generation - 1, execution_state: 'idle' }
          : mismatch === 'missing-state'
            ? { execution_generation: BASE_INFO.execution_generation }
            : { execution_generation: BASE_INFO.execution_generation, execution_state: 'idle' }
      )
      await pending

      expect(turnController.interrupted).toBe(false)
      expect(refreshSession).not.toHaveBeenCalled()
      expect(appended).toEqual([])
      expect(sys).not.toHaveBeenCalled()
      expect(getUiState()).toEqual(beforeResolve.ui)
      expect(getTurnState()).toEqual(beforeResolve.turn)
    }
  )

  it('still cancels normally when session.interrupt reports running for the active generation', async () => {
    const appended: Msg[] = []
    const refreshSession = vi.fn()
    const request = vi.fn(async () => ({
      execution_generation: BASE_INFO.execution_generation,
      execution_state: 'running'
    }))

    patchUiState({ busy: true, info: { ...BASE_INFO }, sid: 'sess-1', status: 'running…', streaming: true })
    turnController.startMessage()
    turnController.recordMessageDelta({ text: 'in flight' })

    await turnController.interruptTurn({
      appendMessage: msg => appended.push(msg),
      gw: canonicalGw(request),
      refreshSession,
      sid: 'sess-1',
      sys: vi.fn()
    })

    expect(turnController.interrupted).toBe(true)
    expect(refreshSession).not.toHaveBeenCalled()
    expect(getUiState()).toMatchObject({ busy: false, status: 'interrupted' })
    expect(appended).toEqual([{ role: 'assistant', text: 'in flight\n\n*[interrupted]*' }])
  })

  it.each([false, true])(
    'reconciles settled acknowledgement through gateway events and preserves streamed tail for late completion (keepBusy=%s)',
    async keepBusy => {
      const appended: Msg[] = []
      const sys = vi.fn()
      let resolve!: (value: unknown) => void
      const request = vi.fn(
        () =>
          new Promise(done => {
            resolve = done
          })
      )
      const gw = canonicalGw(request)
      const onEvent = createGatewayEventHandler({
        composer: { enqueue: vi.fn(), setInput: vi.fn() },
        gateway: { gw, rpc: vi.fn(async () => null) },
        session: {
          STARTUP_RESUME_ID: '',
          colsRef: { current: 80 },
          newSession: vi.fn(),
          resetSession: vi.fn(),
          resumeById: vi.fn(),
          setCatalog: vi.fn()
        },
        submission: { submitRef: { current: vi.fn() } },
        system: { bellOnComplete: false, sys },
        transcript: { appendMessage: (msg: Msg) => appended.push(msg), panel: vi.fn(), setHistoryItems: vi.fn() },
        voice: { setProcessing: vi.fn(), setRecording: vi.fn(), setVoiceEnabled: vi.fn() }
      } as any)

      const info = { model: 'test', tools: {}, skills: {}, execution_epoch: 'owner', execution_generation: 2 }
      patchUiState({ sid: 'sess-1', info })
      const emit = (type: string, payload = {}) =>
        onEvent({ type, session_id: 'sess-1', payload: { ...info, ...payload } } as any)

      emit('message.start')
      emit('message.delta', { text: 'partial' })

      const pending = turnController.interruptTurn(
        { appendMessage: msg => appended.push(msg), gw, sid: 'sess-1', sys },
        { keepBusy }
      )

      expect(turnController.interrupted).toBe(false)
      expect(getUiState().busy).toBe(true)
      expect(appended).toEqual([])

      resolve({
        ref: { profile_id: 'default', session_id: 'sess-1' },
        instance_id: 'instance',
        authority_epoch: 1,
        revision: 3,
        execution_generation: 2,
        execution_state: 'idle'
      })
      await pending

      expect(request).toHaveBeenCalledTimes(1)
      expect(sys).not.toHaveBeenCalled()
      expect(turnController.interrupted).toBe(false)
      expect(getUiState()).toMatchObject({ busy: false, status: 'ready', info: { ...info, running: false } })
      expect(getTurnState()).toMatchObject({ reasoningActive: false, reasoningStreaming: false, streaming: '' })
      expect(appended).toEqual([])

      emit('message.complete', { text: 'completed before the interrupt reached the server' })
      // The streamed tail the user watched is kept as its own segment when the final
      // text does not carry it (#61520); the final lands once, after it.
      expect(appended).toEqual([
        { role: 'assistant', text: 'partial' },
        { role: 'assistant', text: 'completed before the interrupt reached the server' }
      ])
      expect(getUiState().busy).toBe(false)
    }
  )
})
