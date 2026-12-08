import { afterEach, expect, test, vi } from 'vitest'

import { ensureLocalGateway, GATEWAY_RESTART_WAIT_BUDGET_MS, gatewayRestartBackoffMs } from './local-gateway'

afterEach(() => { vi.useRealTimers() })

const endpoint = (instance_id = 'new', api_origin = 'http://127.0.0.1:4444') => ({
  profile_id: '/h', instance_id, authority_epoch: 1, runtime_protocol: 1, api_origin,
  capabilities: ['session-authority-v1'], supervisor: 'none'
})

// What `hermes gateway ensure --json` answers while a restart runs: the owner is starting and this
// ensure's own (60 s default / 120 s requested) deadline expired before it published ready.
const STARTING = { code: 3, stdout: JSON.stringify({ state: 'starting', reason_code: 'deadline' }) }
const READY = { code: 0, stdout: JSON.stringify({ state: 'ready', endpoint: endpoint(), client_code_sha: 'x' }) }

test('backoff between starting re-ensures is exponential and capped at 5 s', () => {
  expect([0, 1, 2, 3, 8].map(gatewayRestartBackoffMs)).toEqual([1_000, 2_000, 4_000, 5_000, 5_000])
})

test('a gateway restart that answers starting:deadline is waited out, not reported as a boot failure', async () => {
  vi.useFakeTimers()
  const answers = [STARTING, STARTING, STARTING, READY]
  let calls = 0
  const logs: string[] = []

  const connection = ensureLocalGateway(
    async () => answers[Math.min(calls++, answers.length - 1)],
    undefined,
    undefined,
    message => logs.push(message)
  )

  for (let tick = 0; tick < 8; tick += 1) { await vi.advanceTimersByTimeAsync(5_000) }

  await expect(connection).resolves.toMatchObject({ baseUrl: 'http://127.0.0.1:4444' })
  expect(calls).toBe(4)   // first ensure + three re-arms at 1 s / 2 s / 4 s
  expect(logs[0]).toBe('[gateway] reconnect wait start state=starting reason=deadline')
  expect(logs.at(-1)).toBe('[gateway] reconnect wait end elapsed=7000ms attempts=4 cause=restart_deadline outcome=ready reason=none')
})

test('past the wait budget the last starting verdict is reported as the failure it already was', async () => {
  vi.useFakeTimers()
  const logs: string[] = []
  const connection = ensureLocalGateway(async () => STARTING, undefined, undefined, message => logs.push(message))
  const rejected = expect(connection).rejects.toThrow('Gateway starting (deadline)')

  await vi.advanceTimersByTimeAsync(GATEWAY_RESTART_WAIT_BUDGET_MS + 10_000)
  await rejected

  expect(logs[0]).toBe('[gateway] reconnect wait start state=starting reason=deadline')
  expect(logs.at(-1)).toMatch(/^\[gateway\] reconnect wait end elapsed=\d+ms attempts=\d+ cause=restart_deadline outcome=starting reason=deadline$/)
})
