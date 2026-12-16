import { EventEmitter } from 'node:events'

import { afterEach, expect, test, vi } from 'vitest'

afterEach(() => { vi.useRealTimers(); vi.doUnmock('node:child_process'); vi.resetModules() })

test('an ensure client that ignores termination is killed and its promise rejects within a second deadline', async () => {
  vi.useFakeTimers()

  const child = Object.assign(new EventEmitter(), {
    stdout: new EventEmitter(), stderr: new EventEmitter(), kill: vi.fn(() => true)
  })

  vi.doMock('node:child_process', () => ({ spawn: () => child }))
  const { runGatewayEnsure } = await import('./local-gateway')
  const result = runGatewayEnsure({ command: 'owned-client', args: [], env: {}, shell: false }, '.', 'profile', {}, { timeoutMs: 10 })
  const rejected = expect(result).rejects.toThrow('timed out')
  await vi.advanceTimersByTimeAsync(10)
  expect(child.kill.mock.calls).toEqual([[]])
  await vi.advanceTimersByTimeAsync(1000)
  await rejected
  expect(child.kill.mock.calls).toEqual([[], ['SIGKILL']])
})

// restartLocalGatewayOwner (main.ts) logs a non-zero restart exit and lets the re-ensure report
// what answers. A restart client that times out but exits on SIGTERM must keep that contract:
// resolve exit 7 naming the deadline, then re-ensure and attach — not throw past the restart.
test('a stale-owner restart client that times out but obeys SIGTERM is logged and the re-ensure attaches', async () => {
  vi.useFakeTimers()

  const child = Object.assign(new EventEmitter(), {
    stdout: new EventEmitter(), stderr: new EventEmitter(),
    kill: vi.fn((signal?: string) => {
      if (!signal) { queueMicrotask(() => child.emit('close', null)) }

      return true
    })
  })

  vi.doMock('node:child_process', () => ({ spawn: () => child }))
  const { createStaleGatewayRestarter, ensureLocalGateway, runGatewayEnsure } = await import('./local-gateway')
  const logs: string[] = []

  const restartOwner = async (owner: string) => {
    const result = await runGatewayEnsure({ command: 'owned-client', args: [], env: {}, shell: false }, '.', owner, {}, { timeoutMs: 10, label: 'hermes gateway restart' })
    const reason = `${result.stdout}\n${result.stderr}`.trim().split(/\r?\n/).filter(Boolean).pop()
    logs.push(`gateway restart exited ${result.code}${reason ? `: ${reason}` : ''}`)
  }

  const endpoint = { profile_id: '/h', instance_id: 'old', authority_epoch: 1, runtime_protocol: 1, api_origin: 'http://127.0.0.1:1234', capabilities: ['session-authority-v1'], supervisor: 'none' }
  const answers = [{ ...endpoint, code_sha: 'old' }, { ...endpoint, instance_id: 'new', code_sha: 'new' }]
  let ensures = 0

  const attached = ensureLocalGateway(async () => {
    ensures += 1

    return { code: 0, stdout: JSON.stringify({ state: 'ready', endpoint: answers.shift(), client_code_sha: 'new' }) }
  }, undefined, createStaleGatewayRestarter(restartOwner, () => undefined))

  await vi.advanceTimersByTimeAsync(10)
  await expect(attached).resolves.toMatchObject({ gatewayEndpoint: { instance_id: 'new' } })
  expect(child.kill.mock.calls).toEqual([[]])
  expect(ensures).toBe(2)
  expect(logs).toEqual(['gateway restart exited 7: hermes gateway restart timed out'])
})

// `hermes gateway ensure` owns a 60 s startup deadline (hermes_cli/gateway_runtime.py
// DEFAULT_ENSURE_TIMEOUT) and always answers with a protocol verdict by then. Killing the client
// earlier turned a slow-but-valid cold start into "produced no result … Update Hermes".
test('the default ensure client outlives the protocol deadline and reads a late verdict', async () => {
  vi.useFakeTimers()

  const child = Object.assign(new EventEmitter(), {
    stdout: new EventEmitter(), stderr: new EventEmitter(), kill: vi.fn(() => true)
  })

  vi.doMock('node:child_process', () => ({ spawn: () => child }))
  const { runGatewayEnsure } = await import('./local-gateway')
  const result = runGatewayEnsure({ command: 'owned-client', args: [], env: {}, shell: false }, '.', 'profile', {})
  await vi.advanceTimersByTimeAsync(60_000)
  child.stdout.emit('data', Buffer.from('{"state":"starting","reason_code":"deadline"}'))
  child.emit('close', 5)
  await expect(result).resolves.toEqual({ code: 5, stdout: '{"state":"starting","reason_code":"deadline"}', stderr: '' })
  expect(child.kill).not.toHaveBeenCalled()
})

// A `starting` verdict is a peer this app CAN reach: `gateway ensure` only answers it while it awaits
// a pending start it saw, so the boot keeps re-ensuring instead of failing the way it did when one
// protocol deadline was the whole budget. A Windows cold start publishes no owner PID until its lock
// appears, so its adaptive wait never extends past the 60 s base and this is the common case there.
test('a gateway that answers starting is re-ensured until it is ready, reporting progress', async () => {
  vi.useFakeTimers()

  const { ensureLocalGateway } = await import('./local-gateway')
  const endpoint = { profile_id: '/h', instance_id: 'cold', authority_epoch: 1, runtime_protocol: 1, api_origin: 'http://127.0.0.1:1234', capabilities: ['session-authority-v1'], supervisor: 'none' }
  const starting = { code: 5, stdout: JSON.stringify({ state: 'starting', reason_code: 'deadline' }) }
  const answers = [{ ...starting }, { ...starting }, { code: 0, stdout: JSON.stringify({ state: 'ready', endpoint }) }]
  const reported: number[] = []
  let runs = 0

  const attached = ensureLocalGateway(
    async () => { runs += 1; return answers.shift()! },
    undefined,
    undefined,
    { onStarting: ({ elapsedMs }) => void reported.push(elapsedMs) }
  )

  await vi.advanceTimersByTimeAsync(10_000)
  await expect(attached).resolves.toMatchObject({ gatewayEndpoint: { instance_id: 'cold' } })
  expect(runs).toBe(3)
  expect(reported).toEqual([0, 5_000])
})

// The budget is the larger hard cap, and it is still a cap: a start that never comes up fails with
// the same verdict-derived error the boot always surfaced, not later than the budget.
test('a gateway that never leaves starting fails at the budget', async () => {
  vi.useFakeTimers()

  const { ensureLocalGateway } = await import('./local-gateway')
  const starting = { code: 5, stdout: JSON.stringify({ state: 'starting', reason_code: 'deadline' }) }
  let runs = 0

  const failing = ensureLocalGateway(
    async () => { runs += 1; return starting },
    undefined,
    undefined,
    { startingBudgetMs: 12_000 }
  )

  const outcome = failing.catch((error: Error) => error.message)
  await vi.advanceTimersByTimeAsync(60_000)
  await expect(outcome).resolves.toBe('Gateway starting (deadline). Use hermes gateway status for recovery.')
  expect(runs).toBe(4) // t=0, 5 s, 10 s, 15 s: the budget check ends the loop, never the last attempt
})

// Fail fast stays fail fast: a gateway that cannot be reached answers `inaccessible`, never
// `starting`, so it still costs exactly one attempt and no waiting.
test('an unreachable gateway fails on the first attempt, with no budget wait', async () => {
  vi.useFakeTimers()

  const { ensureLocalGateway } = await import('./local-gateway')
  let runs = 0
  const reported: unknown[] = []

  const failing = ensureLocalGateway(
    async () => { runs += 1; return { code: 7, stdout: JSON.stringify({ state: 'inaccessible', reason_code: 'runtime_start_failed' }) } },
    undefined,
    undefined,
    { onStarting: progress => void reported.push(progress) }
  )

  await expect(failing).rejects.toThrow('Gateway inaccessible (runtime_start_failed)')
  expect(runs).toBe(1)
  expect(reported).toEqual([])
})
