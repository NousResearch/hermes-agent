import { randomUUID } from 'node:crypto'
import { EventEmitter } from 'node:events'
import { mkdtempSync, realpathSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { expect, it, vi } from 'vitest'

import { App } from '../app.js'
import { turnController } from '../app/turnController.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import type { GatewayClient } from '../gatewayClient.js'
import { loadPendingInputs, savePendingInput } from '../lib/pendingInputs.js'
import { isMac } from '../lib/platform.js'

const retryKey = isMac ? 'Cmd+K' : 'Ctrl+K'

it.each([
  { recovery: 'retry', text: 'use {!fixture-interpolation} here', preparedText: 'original payload' },
  { recovery: 'discard', text: 'retained head', preparedText: 'original payload', legacyAttempted: true },
  { recovery: 'discard', text: '!fixture-shell' },
  { recovery: 'discard', text: 'use {!fixture-interpolation} here' }
])('shows a blocked queue and can $recovery for $text', async ({ recovery, text, preparedText, legacyAttempted }) => {
  const profileHome = realpathSync(mkdtempSync(join(tmpdir(), 'ink-unconfirmed-queue-')))
  vi.stubEnv('HERMES_HOME', profileHome)
  vi.stubEnv('HERMES_TUI_GATEWAY_URL', '')
  resetUiState()
  const destination = { sid: 'queue-session', storedSid: 'queue-session', profile: 'default', profileHome }
  const headId = randomUUID()
  const followerId = randomUUID()
  savePendingInput({
    submissionId: headId, destination, text, display: text, createdAt: 1,
    failed: true, legacyAttempted, preparedText, queued: true
  })
  savePendingInput({
    submissionId: followerId, destination, text: 'waiting follower', display: 'waiting follower', createdAt: 2
  })

  const request = vi.fn(async (method: string, params: Record<string, unknown>) => {
    if (method === 'prompt.submit') {
      return {
        admission_id: params.submission_id,
        target_session_id: destination.sid,
        target_profile_home: profileHome,
        status: 'terminal'
      }
    }

    if (method === 'session.activate') {
      return { session_id: destination.sid, session_key: destination.storedSid, running: false }
    }

    return method === 'subagent.list' ? { subagents: [], delegations: [] } : {}
  })

  const gw = Object.assign(new EventEmitter(), { attached: true, isCanonical: true, drain: () => {}, request })
  const stdin = Object.assign(new PassThrough(), { isTTY: true, ref: () => {}, setRawMode: () => {}, unref: () => {} })
  const stdout = Object.assign(new PassThrough(), { columns: 100, rows: 28, isTTY: false })
  let frame = ''
  stdout.on('data', chunk => { frame += stripAnsi(String(chunk)) })

  const view = renderSync(<App gw={gw as unknown as GatewayClient} />, {
    stdin: stdin as never, stdout: stdout as never, stderr: new PassThrough() as never, patchConsole: false
  })

  const submissions = () => request.mock.calls.filter(([method]) => method === 'prompt.submit').map(([, params]) => params)
  const shellCalls = () => request.mock.calls.filter(([method]) => method === 'shell.exec')

  try {
    patchUiState({ sid: destination.sid, storedSid: destination.storedSid, gatewayConnected: true, status: 'ready' })
    await vi.waitFor(() => expect(frame).toContain('waiting follower'))
    expect(submissions()).toEqual([])
    expect(frame).toContain('queue blocked')
    expect(frame).not.toMatch(/─ ready\s*│/)
    expect(frame).toContain('↑ select, Ctrl+X discard')
    const recoveryHint = frame.includes(`${retryKey} retry`)
    const discardHint = frame.includes('check session before discarding')
    frame = ''

    if (recovery === 'retry') {
      expect(recoveryHint).toBe(true)
      stdin.write(isMac ? '\x1bk' : '\x0b')
    } else {
      expect(recoveryHint).toBe(false)
      expect(discardHint).toBe(true)
      stdin.write('\x1b[A')
      await vi.waitFor(() => expect(frame).toContain('▸ 1.'))
      frame = ''
      stdin.write('\x18')
    }

    const first = recovery === 'retry'
      ? { submission_id: headId, text: 'original payload' }
      : { submission_id: followerId, text: 'waiting follower' }

    await vi.waitFor(() => expect(submissions()[0]).toMatchObject(first))
    await vi.waitFor(() => expect(loadPendingInputs(destination)).toEqual([]))
    expect(submissions().map(({ submission_id }) => submission_id)).toEqual(recovery === 'retry' ? [headId, followerId] : [followerId])
    expect(shellCalls()).toEqual([])
    await vi.waitFor(() => expect(frame).toMatch(/─ ready\s*│/))
  } finally {
    view.unmount()
    view.cleanup()
    turnController.fullReset()
    resetUiState()
    vi.unstubAllEnvs()
    rmSync(profileHome, { recursive: true, force: true })
  }
})
