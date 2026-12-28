import { expect, test } from 'vitest'

import { createStaleGatewayRestarter, ensureLocalGateway, gatewayRestartReason } from './local-gateway'

const endpoint = { profile_id: '/h', instance_id: 'old', authority_epoch: 1, runtime_protocol: 1, api_origin: 'http://127.0.0.1:1234', capabilities: ['session-authority-v1'], supervisor: 'none', code_sha: 'old' }

// #168592: Windows deleted the old package under its gateway; it still answers, but no turn can finish.
test('an owner whose install was deleted is restarted on every dial and never attached to as ready', async () => {
  let owner: Record<string, unknown> = { endpoint }
  let replaced = false
  let state: Record<string, unknown> = { state: 'ready' }
  const restarted: string[] = []

  const restartStale = createStaleGatewayRestarter(async profile => {
    restarted.push(profile)

    if (replaced) {state = { state: 'ready' }; owner = { endpoint: { ...endpoint, instance_id: 'new', code_sha: 'new' } }}
  }, () => undefined)

  const dial = () => ensureLocalGateway(async () => ({ code: 0, stdout: JSON.stringify({ ...state, client_code_sha: 'new', ...owner }) }), undefined, restartStale)

  // Its files are still there: a refused restart keeps attaching, as before, and is not repeated.
  expect((await dial()).gatewayEndpoint.instance_id).toBe('old')
  expect((await dial()).gatewayEndpoint.instance_id).toBe('old')
  expect(restarted).toHaveLength(1)

  owner = { endpoint, owner_install_gone: true }
  await expect(dial()).rejects.toThrow('could not be restarted')
  expect(restarted).toHaveLength(2)

  // Its own restart is waiting for a turn that cannot finish: not something to attach to either.
  state = { state: 'draining', reason_code: 'restart_wait' }
  await expect(dial()).rejects.toThrow('could not be restarted')
  expect(restarted).toHaveLength(3)

  replaced = true
  expect((await dial()).gatewayEndpoint.instance_id).toBe('new')
})

// The commit cannot tell a deleted owner apart: a rebuilt package keeps it, and some builds have none.
test.each([['same', 'same'], [null, null], [null, 'new'], ['old', null]])('a deleted owner is replaced whatever the commits say (%s, %s)', async (gateway, client) => {
  for (const state of [{ state: 'ready' }, { state: 'draining', reason_code: 'restart_wait' }]) {
    let payload: Record<string, unknown> = { ...state, endpoint: { ...endpoint, code_sha: gateway }, owner_install_gone: true }
    let restarts = 0

    const restartStale = createStaleGatewayRestarter(async () => {
      restarts += 1
      payload = { state: 'ready', endpoint: { ...endpoint, instance_id: 'new', code_sha: client } }
    }, () => undefined)

    const attached = await ensureLocalGateway(async () => ({ code: 0, stdout: JSON.stringify({ ...payload, client_code_sha: client }) }), undefined, restartStale)
    expect([attached.gatewayEndpoint.instance_id, restarts]).toEqual(['new', 1])
  }
})

test('the logged restart reason keeps the refusal, not only a later startup hint', () => {
  const stdout = '✗ Refusing to restart the gateway: 1 live session(s) would be interrupted.\n  • chat turn\n'

  expect(gatewayRestartReason({ stdout, stderr: '  Run `hermes update` or `hermes gateway restart`.\n' }))
    .toBe('✗ Refusing to restart the gateway: 1 live session(s) would be interrupted. | Run `hermes update` or `hermes gateway restart`.')
})
