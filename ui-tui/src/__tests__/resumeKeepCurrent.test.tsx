import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough } from 'node:stream'

import { renderSync, Text } from '@hermes/ink'
import { canonicalRequest, canonicalResult } from '@hermes/shared/gateway-canonical'
import React from 'react'
import { expect, it, vi } from 'vitest'

import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { useSessionLifecycle } from '../app/useSessionLifecycle.js'

// Resuming a saved session replaces the view's session. An idle session the view leaves is closed
// (as ever); one that is mid-turn keeps running in the background and keeps this view's canonical
// subscription (the owner asks clarify/approval/sudo/secret/vault questions only while a viewer is
// attached). "Busy" is decided when the resume is adopted, not when the row was picked.

function fixture(isCanonical: boolean) {
  const home = mkdtempSync(join(tmpdir(), 'ink-resume-keep-'))
  vi.stubEnv('HERMES_HOME', home)
  resetUiState()
  const subscriptions = new Map<string, string>()
  const held = new Map<string, () => void>()
  let hold = false
  let nextToken = 0

  const snapshot = (sid: string) => ({
    session_id: sid,
    stored_session_id: sid,
    messages: [],
    running: false,
    info: { model: 'test', tools: {}, skills: {} }
  })

  const request = vi.fn((method: string, original: Record<string, unknown>) => {
    if (!isCanonical) {
      if (method === 'setup.status') {
        return Promise.resolve({ provider_configured: true })
      }

      if (method === 'session.resume') {
        const sid = String(original.session_id)
        const result = snapshot(sid)

        return hold ? new Promise(resolve => held.set(sid, () => resolve(result))) : Promise.resolve(result)
      }

      if (method === 'session.close') {
        return Promise.resolve({ ok: true })
      }

      throw new Error(`unexpected operation: ${method}`)
    }

    const wire = canonicalRequest(method, original)
    const sid = String(wire.params.session_id)

    if (wire.method === 'session.resume') {
      const token = subscriptions.get(sid) ?? `sub-${++nextToken}`
      subscriptions.set(sid, token)

      const result = canonicalResult(method, {
        ...snapshot(sid),
        subscription_id: token,
        authority_epoch: 1,
        execution_generation: 0,
        pending: []
      })

      return hold ? new Promise(resolve => held.set(sid, () => resolve(result))) : Promise.resolve(result)
    }

    if (wire.method === 'session.detach') {
      return Promise.resolve({ ...wire.params, detached: true })
    }

    if (wire.method === 'setup.status') {
      return Promise.resolve({ provider_configured: true })
    }

    throw new Error(`unexpected viewer operation: ${wire.method}`)
  })

  let lifecycle!: ReturnType<typeof useSessionLifecycle>

  function Harness() {
    lifecycle = useSessionLifecycle({
      colsRef: { current: 80 },
      composerActions: { setComposerTokens: vi.fn() },
      gw: { isCanonical, request },
      rpc: request,
      scrollRef: { current: null },
      panel: vi.fn(),
      sys: vi.fn(),
      setHistoryItems: vi.fn(),
      setLastUserMsg: vi.fn(),
      setSessionStartedAt: vi.fn(),
      setStickyPrompt: vi.fn(),
      setVoiceProcessing: vi.fn(),
      setVoiceRecording: vi.fn()
    } as any)

    return <Text>keep current</Text>
  }

  const instance = renderSync(<Harness />, {
    stdin: new PassThrough() as any,
    stdout: Object.assign(new PassThrough(), { columns: 80, rows: 20, isTTY: false }) as any,
    stderr: new PassThrough() as any,
    patchConsole: false
  })

  return {
    request,
    lifecycle: () => lifecycle,
    /** Resume *sid* and wait until the view shows it. */
    async resume(sid: string) {
      await lifecycle.resumeById(sid)
      await vi.waitFor(() => expect(getUiState().sid).toBe(sid))
    },
    /** Make later session.resume replies wait until `release(sid)`. */
    holdResumes() {
      hold = true
    },
    async release(sid: string) {
      await vi.waitFor(() => expect(held.has(sid)).toBe(true))
      held.get(sid)!()
      held.delete(sid)
    },
    cleanup() {
      instance.unmount()
      resetUiState()
      vi.unstubAllEnvs()
      rmSync(home, { recursive: true, force: true })
    }
  }
}

const calls = (request: ReturnType<typeof vi.fn>, method: string) =>
  request.mock.calls.filter(([m]) => m === method).map(([, params]) => params)

const settle = () => new Promise(resolve => setImmediate(resolve))

it.each([
  { busy: false, closes: 1 },
  { busy: true, closes: 0 }
])('legacy gateway: resuming while busy=$busy issues $closes session.close calls', async ({ busy, closes }) => {
  const f = fixture(false)

  try {
    await f.resume('x')
    patchUiState({ busy })
    await f.resume('a')
    await settle()
    expect(calls(f.request, 'session.close')).toHaveLength(closes)

    if (closes) {
      expect(calls(f.request, 'session.close')[0]).toEqual({ session_id: 'x' })
    }

    expect(getUiState().sid).toBe('a')
  } finally {
    f.cleanup()
  }
})

it('canonical gateway, idle: the view detaches the session it leaves with the tui_close stamp', async () => {
  const f = fixture(true)

  try {
    await f.resume('x')
    await f.resume('a')
    await vi.waitFor(() => expect(calls(f.request, 'session.detach')).toHaveLength(1))
    expect(calls(f.request, 'session.detach')[0]).toEqual({
      end_reason: 'tui_close',
      session_id: 'x',
      subscription_id: 'sub-1'
    })
  } finally {
    f.cleanup()
  }
})

it('canonical gateway, busy: the busy session is not detached and keeps this view’s subscription', async () => {
  const f = fixture(true)

  try {
    await f.resume('x')
    patchUiState({ busy: true })
    await f.resume('a')
    await settle()
    expect(calls(f.request, 'session.detach')).toEqual([])

    // Both subscriptions are still held: exiting releases each of them with the shutdown stamp.
    patchUiState({ busy: false })
    await f.lifecycle().closeForExit()
    const detached = calls(f.request, 'session.detach')

    expect(detached).toHaveLength(2)
    expect(detached).toContainEqual({ end_reason: 'tui_shutdown', session_id: 'x', subscription_id: 'sub-1' })
    expect(detached).toContainEqual({ end_reason: 'tui_shutdown', session_id: 'a', subscription_id: 'sub-2' })
  } finally {
    f.cleanup()
  }
})

it.each([false, true])(
  'busy is read at adoption: canonical=%s, turn starts while the resume is in flight',
  async canonical => {
    const f = fixture(canonical)

    try {
      await f.resume('x')
      expect(getUiState().busy).toBe(false)

      f.holdResumes()
      const pending = f.lifecycle().resumeById('a')
      await vi.waitFor(() => expect(calls(f.request, 'session.resume')).toHaveLength(2))

      // The row was picked while idle; the turn starts before session.resume answers.
      patchUiState({ busy: true })
      await f.release('a')
      await pending
      await vi.waitFor(() => expect(getUiState().sid).toBe('a'))
      await settle()

      expect(calls(f.request, canonical ? 'session.detach' : 'session.close')).toEqual([])
    } finally {
      f.cleanup()
    }
  }
)

it.each([false, true])(
  'busy is read at adoption: canonical=%s, turn ends while the resume is in flight',
  async canonical => {
    const f = fixture(canonical)

    try {
      await f.resume('x')
      patchUiState({ busy: true })

      f.holdResumes()
      const pending = f.lifecycle().resumeById('a')
      await vi.waitFor(() => expect(calls(f.request, 'session.resume')).toHaveLength(2))

      // The row was picked mid-turn; the turn finished before session.resume answers: close as usual.
      patchUiState({ busy: false })
      await f.release('a')
      await pending
      await vi.waitFor(() => expect(getUiState().sid).toBe('a'))

      await vi.waitFor(() => expect(calls(f.request, canonical ? 'session.detach' : 'session.close')).toHaveLength(1))

      if (canonical) {
        expect(calls(f.request, 'session.detach')[0]).toEqual({
          end_reason: 'tui_close',
          session_id: 'x',
          subscription_id: 'sub-1'
        })
      }
    } finally {
      f.cleanup()
    }
  }
)

it('canonical gateway, busy: resuming the session already shown keeps it and sends no detach', async () => {
  const f = fixture(true)

  try {
    await f.resume('x')
    patchUiState({ busy: true })
    await f.lifecycle().resumeById('x')
    await settle()

    expect(getUiState().sid).toBe('x')
    expect(calls(f.request, 'session.detach')).toEqual([])
  } finally {
    f.cleanup()
  }
})

it.each([
  { busy: true, status: 'running…' },
  { busy: false, status: 'ready' }
])('a refused resume while busy=$busy leaves the status at $status', async ({ busy, status }) => {
  const f = fixture(true)

  try {
    await f.resume('x')
    patchUiState({ busy })
    f.request.mockImplementationOnce(() => Promise.reject(new Error('not_found')))
    await f.lifecycle().resumeById('typo')

    expect(getUiState()).toMatchObject({ busy, sid: 'x', status })
  } finally {
    f.cleanup()
  }
})
