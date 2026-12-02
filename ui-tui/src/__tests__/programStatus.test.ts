import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { applyAgentSnapshot } from '../app/agentRoster.js'
import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { useProgramStatus } from '../app/useProgramStatus.js'
import {
  $programStatusEnabled,
  $turnOutcome,
  clearProgramStatus,
  completionOutcome,
  deriveProgramStatus,
  encodeProgramStatus,
  encodeProgramStatusClear,
  markProgramStatusReported,
  PROGRAM_STATUS_CLEAR,
  programStatusId
} from '../lib/programStatus.js'
import type { ApprovalReq } from '../types.js'

const decode = (seq: string) => {
  const msg = /:msg=([A-Za-z0-9+/=]+)/.exec(seq)?.[1]

  return msg ? Buffer.from(msg, 'base64').toString('utf8') : ''
}

describe('OSC 7501 program status', () => {
  afterEach(() => resetOverlayState())

  it('matches the classic CLI encoder and strips every control the spec refuses', () => {
    const seq = encodeProgramStatus('blocked', 'permission', 'Allow\ncommand?\u0085 x')

    expect(seq.startsWith('\x1b]7501;state=blocked:app=hermes:kind=permission:msg=')).toBe(true)
    expect(seq.endsWith('\x1b\\')).toBe(true)
    expect(decode(seq)).toBe('Allow command? x')
    expect(encodeProgramStatus('working', 'permission')).toBe('\x1b]7501;state=working:app=hermes\x1b\\')
  })

  it('a prompt outranks busy, and an answered prompt falls back to working, then the turn outcome', () => {
    patchOverlayState({ approval: { command: 'rm -rf build' } as ApprovalReq })
    expect(deriveProgramStatus(true, getOverlayState(), null)).toEqual({
      kind: 'permission',
      msg: 'rm -rf build',
      state: 'blocked'
    })

    patchOverlayState({ approval: null })
    expect(deriveProgramStatus(true, getOverlayState(), null)).toEqual({ state: 'working' })
    expect(deriveProgramStatus(false, getOverlayState(), { msg: 'HTTP 401', state: 'error' })).toEqual({
      msg: 'HTTP 401',
      state: 'error'
    })
    expect(deriveProgramStatus(false, getOverlayState(), null)).toEqual({ state: 'idle' })
  })

  it('a connection card blocks only while a row waits on the user; backend interrupts read idle', () => {
    patchOverlayState({ connection: { opId: 'op' } })
    const target = (state: string, connect_url?: string) => ({ connect_url, name: 'x', state }) as never

    expect(deriveProgramStatus(true, getOverlayState(), null, [target('initiated')])).toEqual({ state: 'working' })
    expect(deriveProgramStatus(true, getOverlayState(), null, [target('connected')])).toEqual({ state: 'working' })
    expect(deriveProgramStatus(true, getOverlayState(), null, [target('initiated', 'https://x')])).toEqual({
      kind: 'auth',
      state: 'blocked'
    })
    expect(completionOutcome(false, { status: 'interrupted' })).toEqual({ state: 'idle' })
    expect(completionOutcome(false, { error: 'HTTP 429', status: 'error' })).toEqual({ msg: 'HTTP 429', state: 'error' })
    expect(completionOutcome(false, { status: 'error', text: 'HTTP 401: bad key' })).toEqual({
      msg: 'HTTP 401: bad key',
      state: 'error'
    })
    expect(completionOutcome(false, { error: 'HTTP 429', partial: true, status: 'error' })).toEqual({ state: 'done' })
  })

  it('a clarify prompt carries its first unanswered question, like the classic CLI', () => {
    const q = (qid: string, question: string) => ({ choices: null, qid, question })

    patchOverlayState({
      clarify: { answers: { a: 'yes' }, questions: [q('a', 'Deploy?'), q('b', 'Which region?')], requestId: 'r' }
    } as never)
    expect(deriveProgramStatus(true, getOverlayState(), null)).toEqual({
      kind: 'question',
      msg: 'Which region?',
      state: 'blocked'
    })
  })

  it('a confirm dialog such as the billing wall blocks with its title', () => {
    patchOverlayState({ confirm: { onConfirm: () => {}, title: 'Out of credits' } })
    expect(deriveProgramStatus(false, getOverlayState(), { state: 'error' })).toEqual({
      kind: 'question',
      msg: 'Out of credits',
      state: 'blocked'
    })
  })

  it('quit clears the record only after one was written, and only once', () => {
    const out: string[] = []
    const write = (seq: string) => void out.push(seq)

    expect(clearProgramStatus(write)).toBe(false)
    expect(out).toEqual([])

    markProgramStatusReported()
    expect(clearProgramStatus(write)).toBe(true)
    expect(clearProgramStatus(write)).toBe(false)
    expect(out).toEqual([PROGRAM_STATUS_CLEAR])
    expect(PROGRAM_STATUS_CLEAR).toBe('\x1b]7501;state=clear\x1b\\')
  })

  it('a dead terminal at exit never throws out of the clear', () => {
    markProgramStatusReported()
    expect(
      clearProgramStatus(() => {
        throw new Error('EIO')
      })
    ).toBe(false)
  })
})

const b64 = (text: string) => Buffer.from(text, 'utf8').toString('base64')

describe('OSC 7501 helper records', () => {
  it('a helper record carries its id and a one-line title capped at 192 bytes', () => {
    expect(encodeProgramStatus('working', undefined, '', { id: 'sa-1', title: 'Research\nthe UK company' })).toBe(
      `\x1b]7501;state=working:id=sa-1:app=hermes:title=${b64('Research the UK company')}\x1b\\`
    )

    const long = encodeProgramStatus('working', undefined, '', { id: 'sa-1', title: 'é'.repeat(200) })
    const title = Buffer.from(long.split(':title=')[1]!.split('\x1b')[0]!, 'base64').toString('utf8')

    expect(title).toBe('é'.repeat(96))
    expect(encodeProgramStatusClear('sa-1')).toBe('\x1b]7501;state=clear:id=sa-1\x1b\\')
  })

  it('an id the spec refuses becomes a stable digest, the same one the classic CLI sends', () => {
    expect(programStatusId('a'.repeat(32))).toBe('a'.repeat(32))
    expect(programStatusId('parent/child')).toBe('0c914695c45624b5')
    expect(programStatusId('x'.repeat(33))).toMatch(/^[0-9a-f]{16}$/)
  })
})

// useProgramStatus against a TTY stand-in: `writes` collects what reaches the terminal.
function mountStatusProbe() {
  vi.useFakeTimers()
  resetUiState()
  patchUiState({ busy: false, sid: 's1' })
  $turnOutcome.set({ state: 'done' })
  $programStatusEnabled.set(true)

  const writes: string[] = []
  const ttyOut = Object.assign(new PassThrough(), { columns: 80, isTTY: true, rows: 24 })
  const origWrite = ttyOut.write.bind(ttyOut)
  ttyOut.write = ((chunk: unknown, ...rest: unknown[]) => {
    if (String(chunk).includes('\x1b]7501;')) {
      const [, ...reports] = String(chunk).split('\x1b]7501;')

      writes.push(...reports.map(report => `\x1b]7501;${report}`))
    }

    return (origWrite as (...args: unknown[]) => boolean)(chunk, ...rest)
  }) as typeof ttyOut.write

  function Probe() {
    useProgramStatus(ttyOut as unknown as NodeJS.WriteStream)

    return null
  }

  const app = renderSync(React.createElement(Probe), {
    patchConsole: false,
    stderr: Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 }) as unknown as NodeJS.WriteStream,
    stdin: Object.assign(new PassThrough(), { isTTY: false }) as unknown as NodeJS.ReadStream,
    stdout: ttyOut as unknown as NodeJS.WriteStream
  })

  const settle = () => {
    app.rerender(React.createElement(Probe))
    vi.advanceTimersByTime(200)
  }

  const take = () => writes.splice(0)

  return { settle, take, unmount: () => app.unmount() }
}

describe('useProgramStatus helper records', () => {
  afterEach(() => {
    vi.useRealTimers()
    applyAgentSnapshot(null)
    $programStatusEnabled.set(null)
    $turnOutcome.set(null)
    resetUiState()
  })

  it('reports a record while a helper runs after the turn, and clears it when the helper ends', () => {
    const probe = mountStatusProbe()

    const helper = (status: string) => ({
      delegations: [],
      subagents: [{ goal: 'Research the UK company', status, subagent_id: 'sa-1' }]
    })

    probe.settle()
    expect(probe.take()).toEqual(['\x1b]7501;state=done:app=hermes\x1b\\'])

    applyAgentSnapshot('s1', helper('running') as never)
    probe.settle()
    expect(probe.take()).toEqual([
      `\x1b]7501;state=working:id=sa-1:app=hermes:title=${b64('Research the UK company')}\x1b\\`
    ])

    probe.settle()
    expect(probe.take()).toEqual([])

    applyAgentSnapshot('s1')
    probe.settle()
    expect(probe.take()).toEqual(['\x1b]7501;state=clear:id=sa-1\x1b\\'])

    probe.unmount()
  })

  it("another session's helpers are not this pane's", () => {
    const probe = mountStatusProbe()

    applyAgentSnapshot('other', {
      delegations: [],
      subagents: [{ goal: 'x', status: 'running', subagent_id: 'sa-2' }]
    } as never)
    probe.settle()
    expect(probe.take()).toEqual(['\x1b]7501;state=done:app=hermes\x1b\\'])

    probe.unmount()
  })
})
