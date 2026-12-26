import { mkdtempSync, realpathSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough } from 'node:stream'

import { renderSync, Text } from '@hermes/ink'
import { canonicalEvent, canonicalResult } from '@hermes/shared/gateway-canonical'
import { useStore } from '@nanostores/react'
import React from 'react'
import { expect, it, vi } from 'vitest'

import { createGatewayEventHandler } from '../app/createGatewayEventHandler.js'
import { captureDestination } from '../app/submissionDestination.js'
import { turnController } from '../app/turnController.js'
import { $uiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { useSubmission } from '../app/useSubmission.js'
import { useQueue } from '../hooks/useQueue.js'
import { loadPendingInputs } from '../lib/pendingInputs.js'

// Canonical authority rows: `pending` carries the server-issued admission_id,
// the client's input_id and the public text under `ref` destination fields.
const row = (admission_id: string, input_id: string, text: string, status = 'queued') => ({
  admission_id, input_id, text, status, sequence: 1, outcome: null, authority_epoch: 1, execution_generation: null,
  ref: { profile_id: '/tmp/profile', session_id: 'stored-owner' }
})

function mount(busyInputMode: 'queue' | 'interrupt' | 'steer' = 'queue', cancel: () => Promise<unknown> = () => Promise.resolve({ status: 'terminal', outcome: 'cancelled' })) {
  // macOS: tmpdir() is /var/..., a symlink to /private/var; captureDestination() realpaths
  // HERMES_HOME, so receipts must carry the canonical home or target_profile_home never matches.
  const home = realpathSync(mkdtempSync(join(tmpdir(), 'ink-busy-admit-')))
  vi.stubEnv('HERMES_HOME', home)
  resetUiState()

  const info = { model: 'test', skills: {}, tools: {}, profile_name: 'default',
    stored_session_id: 'stored-owner', execution_epoch: '1', execution_generation: 1, running: true }

  patchUiState({ sid: 'owner', info, busy: true, status: 'running…', busyInputMode })
  const calls: Array<{ method: string; params: any }> = []

  const request = vi.fn((method: string, params: any) => {
    calls.push({ method, params })

    if (method === 'input.detect_drop') { return Promise.resolve({ matched: false }) }

    if (method === 'prompt.submit') {
      return Promise.resolve({ admission_id: `adm-${params.submission_id}`, input_id: params.submission_id,
        target_session_id: 'stored-owner', target_profile_home: home, status: 'queued' })
    }

    if (method === 'prompt.cancel') { return cancel() }
    throw new Error(`unexpected RPC: ${method}`)
  })

  const gw = { request, isCanonical: true } as any
  const tokensRef = { current: [] as any[] }
  const sys = vi.fn()
  let queue!: ReturnType<typeof useQueue>
  let submission!: ReturnType<typeof useSubmission>

  const noop = () => {}

  const onEvent = createGatewayEventHandler({
    composer: { dequeue: () => undefined, queueEditRef: { current: null }, sendQueued: noop, setInput: noop },
    gateway: { gw, rpc: async () => null },
    session: { STARTUP_RESUME_ID: '', colsRef: { current: 80 }, newSession: noop, resetSession: noop, resumeById: noop, setCatalog: noop },
    submission: { submitRef: { current: noop } }, system: { bellOnComplete: false, sys: noop },
    transcript: { appendMessage: noop, panel: noop, setHistoryItems: noop },
    voice: { setProcessing: noop, setRecording: noop, setVoiceEnabled: noop }
  } as any)

  // The wire shape the gateway fans out; the client translates it exactly once.
  const fanout = (pending: any[]) => onEvent(canonicalEvent({ type: 'session.info', session_id: 'owner',
    payload: { stored_session_id: 'stored-owner', pending, running: true, execution_generation: 1, revision: 3,
      execution_epoch: '1', queue_held: false } } as any) as any)

  function Harness() {
    const ui = useStore($uiState)
    queue = useQueue(gw)
    submission = useSubmission({
      appendMessage: noop,
      composerActions: { ...queue, prependQueue: queue.prependQ, takeQueue: queue.takeQ, removeQueue: queue.removeQ,
        pushHistory: noop, clearIn: noop } as any,
      composerRefs: { queueRef: queue.queueRef, queueEditRef: queue.queueEditRef, tokensRef } as any,
      composerState: { input: '', inputBuf: [], completions: [] } as any,
      gw, setLastUserMsg: noop, slashRef: { current: () => true },
      submitRef: { current: noop }, sys
    })

    return <Text>{ui.status} {queue.queuedDisplay.join('|')}</Text>
  }

  const instance = renderSync(<Harness />, {
    stdin: new PassThrough() as any,
    stdout: Object.assign(new PassThrough(), { columns: 80, rows: 20, isTTY: false }) as any,
    stderr: new PassThrough() as any, patchConsole: false
  })

  return {
    calls, request, fanout, sys, tokensRef,
    get queue() { return queue }, get submission() { return submission },
    cleanup() { instance.unmount(); turnController.fullReset(); resetUiState(); vi.unstubAllEnvs(); rmSync(home, { recursive: true, force: true }) }
  }
}

it('admits busy queue-mode input to the authority immediately with a stable input_id instead of holding it locally', async () => {
  const h = mount('queue')

  try {
    h.submission.dispatchSubmission('follower while busy')
    await expect.poll(() => h.calls.filter(c => c.method === 'prompt.submit').length).toBe(1)
    const submit = h.calls.find(c => c.method === 'prompt.submit')!.params
    expect(submit).toMatchObject({ session_id: 'owner', text: 'follower while busy', queued: true })
    expect(typeof submit.submission_id).toBe('string')
    expect(submit.submission_id.length).toBeGreaterThan(8)
    // The receipt settles the local staging row; the durable FIFO now owns it.
    await expect.poll(() => h.queue.queueRef.current.length).toBe(0)
    // The in-flight turn's streaming buffer and busy latch are untouched.
    expect($uiState.get()).toMatchObject({ busy: true, status: 'running…' })
  } finally { h.cleanup() }
})

it('renders the queue from the session.info pending fanout, excluding the started row, and clears it when the fanout empties', async () => {
  const h = mount('queue')

  try {
    h.fanout([row('adm-1', 'in-1', 'currently running', 'started'), row('adm-2', 'in-2', 'second in line')])
    await expect.poll(() => h.queue.queuedDisplay).toEqual(['second in line'])
    h.fanout([row('adm-1', 'in-1', 'currently running', 'started')])
    await expect.poll(() => h.queue.queuedDisplay).toEqual([])
  } finally { h.cleanup() }
})

it.each([true, false])('double Enter advances a queued server row without signalling Stop (queued=%s)', async queued => {
  const h = mount()

  try {
    h.fanout(queued ? [row('adm-2', 'in-2', 'next')] : [])
    void h.submission.submit('')
    await h.submission.submit('')
    expect(h.request).toHaveBeenCalledWith('session.interrupt', {
      session_id: 'owner', execution_generation: 1, ...(queued ? {} : { hold_queue: false })
    })
  } finally { h.cleanup() }
})

it('deletes a server-queued row through prompt.cancel rather than local removal', async () => {
  const h = mount('queue')

  try {
    h.fanout([row('adm-9', 'in-9', 'cancel me')])
    await expect.poll(() => h.queue.queuedDisplay).toEqual(['cancel me'])
    h.queue.removeQ(0)
    await expect.poll(() => h.calls.filter(c => c.method === 'prompt.cancel').length).toBe(1)
    expect(h.calls.find(c => c.method === 'prompt.cancel')!.params).toEqual({ session_id: 'owner', admission_id: 'adm-9' })
    // Only the authority's next fanout retires the row.
    expect(h.queue.queuedDisplay).toEqual(['cancel me'])
    h.fanout([])
    await expect.poll(() => h.queue.queuedDisplay).toEqual([])
  } finally { h.cleanup() }
})

it('retains disconnected input durably on its old destination without dispatching or draining', async () => {
  const h = mount()

  try {
    patchUiState({ gatewayConnected: false, busy: false } as any)
    const destination = captureDestination()
    h.submission.dispatchSubmission('DISCONNECTED_LOSS_SENTINEL')
    await new Promise(resolve => setImmediate(resolve))
    expect(h.calls).toEqual([])
    expect(loadPendingInputs(destination)).toEqual([expect.objectContaining({ text: 'DISCONNECTED_LOSS_SENTINEL', destination })])
    expect(h.queue.dequeue()).toBeUndefined()
  } finally { h.cleanup() }
})

it('queues an unbound Enter locally without claiming a gateway admission', () => {
  const h = mount()

  try {
    patchUiState({ sid: null })
    h.submission.dispatchSubmission('unbound draft')
    expect(h.queue.queueRef.current.map(item => item.text)).toEqual(['unbound draft'])
    expect(h.calls).toEqual([])
  } finally { h.cleanup() }
})

it('discards unknown execution with its generation, retaining the row on refusal', async () => {
  const h = mount()

  try {
    h.request.mockImplementation(async (method, params) => { h.calls.push({method, params}); throw new Error('stale_generation') })
    h.fanout([{ ...row('unknown-admission', 'unknown-input', 'interrupted input', 'unknown'), execution_generation: 7 }])
    await expect.poll(() => h.queue.queuedDisplay).toEqual(['[paused: lost in restart · ↑ select, Ctrl+X discard] interrupted input'])
    h.queue.removeQ(0)
    await expect.poll(() => h.calls.length).toBe(1)
    expect(h.calls[0]).toEqual({ method: 'prompt.resolve_unknown', params: { session_id: 'owner', admission_id: 'unknown-admission', execution_generation: 7 } })
    await expect.poll(() => $uiState.get().status).toContain('stale_generation')
    expect(h.queue.queuedDisplay).toEqual(['[paused: lost in restart · ↑ select, Ctrl+X discard] interrupted input'])
  } finally { h.cleanup() }
})

it('never replays an ambiguous non-idempotent busy correction or falls back to queue', async () => {
  const h = mount('steer')

  try {
    h.request.mockImplementation(async (method, params) => { h.calls.push({ method, params }); throw new Error('invalid_params') })
    h.submission.dispatchSubmission('correction')
    await expect.poll(() => h.calls.length).toBe(1)
    expect(h.calls[0]).toMatchObject({ method: 'session.steer', params: { session_id: 'owner', text: 'correction', execution_generation: 1 } })
    const first = h.calls[0]!.params
    await expect.poll(() => h.queue.queueRef.current[0]?.failed).toBe(true)
    patchUiState({ busyInputMode: 'interrupt', info: { ...$uiState.get().info!, execution_generation: 2 } })
    h.submission.sendQueued(h.queue.dequeue(true)!)
    await new Promise(resolve => setImmediate(resolve))
    expect(h.calls).toEqual([{ method: 'session.steer', params: first }])
    expect(first).not.toHaveProperty('submission_id')
    expect(loadPendingInputs(captureDestination())[0]).toMatchObject({ controlMethod: 'session.steer', executionGeneration: 1 })
  } finally { h.cleanup() }
})

it('retires a generation-matched redirect acknowledgement without resetting the live turn', async () => {
  const h = mount('interrupt')

  try {
    h.request.mockImplementation(async (method, params) => {
      h.calls.push({method, params});

 return { status: 'redirected', execution_generation: params.execution_generation } as any
    })
    h.submission.dispatchSubmission('redirect correction')
    await expect.poll(() => h.calls.length).toBe(1)
    expect(h.calls[0]).toEqual({ method: 'session.redirect', params: { session_id: 'owner', text: 'redirect correction', execution_generation: 1 } })
    await expect.poll(() => h.queue.queueRef.current.length).toBe(0)
    expect(loadPendingInputs(captureDestination())).toEqual([])
    expect($uiState.get()).toMatchObject({ busy: true, status: 'running…' })
  } finally { h.cleanup() }
})

it('projects canonical pending rows onto the legacy pending_submissions shape for resume snapshots and fanout', () => {
  const pending = [row('adm-3', 'in-3', 'hello')]

  const snapshot = canonicalResult('session.resume', { session_id: 'sid', stored_session_id: 'sid', authority_epoch: 1,
    execution_generation: 2, running: true, messages: [], pending }, {})

  expect(snapshot.info.pending_submissions).toEqual([expect.objectContaining({ admission_id: 'adm-3', input_id: 'in-3', user: 'hello',
    status: 'queued', target_session_id: 'stored-owner', target_profile_home: '/tmp/profile' })])
  const ev = canonicalEvent({ type: 'session.info', session_id: 'sid', payload: { pending } } as any)
  expect((ev.payload as any).pending_submissions[0]).toMatchObject({ admission_id: 'adm-3', user: 'hello' })
})

it('does not admit an edited replacement while the original row is still being retired, and keeps it as a retryable draft when retirement is refused', async () => {
  let release!: (value: unknown) => void
  const h = mount('queue', () => new Promise(resolve => { release = resolve }))

  try {
    h.fanout([row('adm-orig', 'in-orig', 'ORIGINAL_EFFECT')])
    await expect.poll(() => h.queue.queuedDisplay).toEqual(['ORIGINAL_EFFECT'])
    h.queue.setQueueEdit(0)
    h.submission.dispatchSubmission('EDITED_EFFECT')
    await expect.poll(() => h.calls.filter(c => c.method === 'prompt.cancel').length).toBe(1)
    await new Promise(resolve => setTimeout(resolve, 20))
    // Retirement is still pending: nothing has been re-admitted yet.
    expect(h.calls.filter(c => c.method === 'prompt.submit')).toEqual([])
    release({ admission_id: 'adm-orig', status: 'terminal', outcome: 'cancelled' })
    await expect.poll(() => h.calls.filter(c => c.method === 'prompt.submit').length).toBe(1)
    expect(h.calls.find(c => c.method === 'prompt.submit')!.params).toMatchObject({ text: 'EDITED_EFFECT', queued: true })
  } finally { h.cleanup() }
})

it('keeps the edited text as an unconfirmed durable draft when the store refuses to cancel the original', async () => {
  const h = mount('queue', () => Promise.reject(new Error('stale_generation')))

  try {
    h.fanout([row('adm-orig', 'in-orig', 'ORIGINAL_EFFECT')])
    await expect.poll(() => h.queue.queuedDisplay).toEqual(['ORIGINAL_EFFECT'])
    h.queue.setQueueEdit(0)
    h.submission.dispatchSubmission('EDITED_EFFECT')
    await expect.poll(() => h.calls.filter(c => c.method === 'prompt.cancel').length).toBe(1)
    await expect.poll(() => $uiState.get().status).toContain('discard failed')
    await new Promise(resolve => setTimeout(resolve, 20))
    expect(h.calls.filter(c => c.method === 'prompt.submit')).toEqual([])
    expect(h.queue.queuedDisplay).toEqual(['[unconfirmed · Alt+K retry] EDITED_EFFECT', 'ORIGINAL_EFFECT'])
    expect(loadPendingInputs(captureDestination()).map(item => [item.text, item.failed])).toEqual([['EDITED_EFFECT', true]])
  } finally { h.cleanup() }
})

it('re-admits an edited row to the session it was edited in, even when the user has switched to another busy session before retirement', async () => {
  let release!: (value: unknown) => void
  const h = mount('queue', () => new Promise(resolve => { release = resolve }))

  try {
    h.fanout([row('adm-orig', 'in-orig', 'ORIGINAL_A')])
    await expect.poll(() => h.queue.queuedDisplay).toEqual(['ORIGINAL_A'])
    h.queue.setQueueEdit(0)
    h.submission.dispatchSubmission('EDITED_A')
    await expect.poll(() => h.calls.filter(c => c.method === 'prompt.cancel').length).toBe(1)
    // Focus moves to a different busy session while A's retirement is pending.
    patchUiState({ sid: 'session-B', busy: true,
      info: { ...$uiState.get().info!, stored_session_id: 'stored-B', execution_generation: 9 } })
    await new Promise(resolve => setImmediate(resolve))
    release({ admission_id: 'adm-orig', status: 'terminal', outcome: 'cancelled' })
    await expect.poll(() => h.calls.filter(c => c.method === 'prompt.submit').length).toBe(1)
    expect(h.calls.find(c => c.method === 'prompt.submit')!.params).toMatchObject({ session_id: 'owner', text: 'EDITED_A' })
  } finally { h.cleanup() }
})

// A pasted image in the composer: the label is what the user sees, the payload rides out-of-band.
const IMAGE = { kind: 'image', index: 1, label: '[[ image #1 ]]', path: '/tmp/shot.png', mime: 'image/png' }

for (const mode of ['steer', 'interrupt'] as const) {
  it(`admits ${mode}-mode input carrying an image behind the turn instead of as a text-only busy correction`, async () => {
    const h = mount(mode)

    try {
      h.tokensRef.current = [IMAGE]
      h.submission.dispatchSubmission(`look at this ${IMAGE.label}`)
      await expect.poll(() => h.calls.filter(c => c.method === 'prompt.submit').length).toBe(1)
      expect(h.calls.map(c => c.method)).not.toContain('session.steer')
      expect(h.calls.map(c => c.method)).not.toContain('session.redirect')
      const submit = h.calls.find(c => c.method === 'prompt.submit')!.params
      // Caption and image travel together in one admission.
      expect(submit).toMatchObject({ session_id: 'owner', queued: true, attachments: [{ path: IMAGE.path, mime: IMAGE.mime }] })
      expect(submit.text).toContain('look at this')
      expect(typeof submit.submission_id).toBe('string')
      expect(submit).not.toHaveProperty('execution_generation')
      expect(h.sys).toHaveBeenCalledWith(expect.stringContaining('queued for the next turn'))
      // The durable receipt settles the row: nothing is left retained as unconfirmed.
      await expect.poll(() => h.queue.queueRef.current.length).toBe(0)
      expect(loadPendingInputs(captureDestination())).toEqual([])
      expect($uiState.get()).toMatchObject({ busy: true, status: 'running…' })
    } finally { h.cleanup() }
  })
}

it('keeps order: a text steer goes into the running turn, a later image waits for the next one', async () => {
  const h = mount('steer')

  try {
    h.request.mockImplementation(async (method, params) => {
      h.calls.push({ method, params })

      return method === 'session.steer'
        ? { status: 'steered', execution_generation: params.execution_generation } as any
        : { admission_id: 'adm-img', input_id: params.submission_id, status: 'queued' } as any
    })
    h.submission.dispatchSubmission('first, a correction')
    await expect.poll(() => h.calls.length).toBe(1)
    h.tokensRef.current = [IMAGE]
    h.submission.dispatchSubmission(`then this ${IMAGE.label}`)
    await expect.poll(() => h.calls.length).toBe(2)
    expect(h.calls.map(c => c.method)).toEqual(['session.steer', 'prompt.submit'])
    expect(h.calls[0]!.params).not.toHaveProperty('attachments')
    expect(h.calls[1]!.params).toMatchObject({ queued: true, attachments: [{ path: IMAGE.path }] })
  } finally { h.cleanup() }
})

it('still steers text-only busy input (typed or voice-transcribed) through session.steer', async () => {
  const h = mount('steer')

  try {
    h.request.mockImplementation(async (method, params) => {
      h.calls.push({ method, params })

      return { status: 'steered', execution_generation: params.execution_generation } as any
    })
    h.submission.dispatchSubmission('text only correction')
    await expect.poll(() => h.calls.length).toBe(1)
    expect(h.calls[0]).toEqual({ method: 'session.steer', params: { session_id: 'owner', text: 'text only correction', execution_generation: 1 } })
    expect(h.sys).not.toHaveBeenCalledWith(expect.stringContaining('queued for the next turn'))
  } finally { h.cleanup() }
})
