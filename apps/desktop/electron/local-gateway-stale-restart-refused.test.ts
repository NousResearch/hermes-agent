import { expect, test } from 'vitest'

import { createStaleGatewayRestarter, ensureLocalGateway, gatewayRestartDiagnostic, runGatewayOwnerRestart } from './local-gateway'

// Desktop's restart client has no TTY (`stdio` pipes). `refuse_while_sessions_live` therefore
// exits 1 whenever a session, cron job, kanban worker or delegation is live, unless `--yes`
// is passed. After a Windows MSIX / macOS payload update that refusal used to be logged and
// then ignored: Desktop attached to the stale owner and reported the gateway ready (#168592,
// #171355).

const endpoint = {
  profile_id: '/h', instance_id: 'old', authority_epoch: 1, runtime_protocol: 1,
  api_origin: 'http://127.0.0.1:1234', capabilities: ['session-authority-v1'], supervisor: 'none',
  code_sha: 'old'
}

const ready = (owner: typeof endpoint, client = 'new') => ({
  code: 0, stdout: JSON.stringify({ state: 'ready', endpoint: owner, client_code_sha: client })
})

const refused = {
  code: 1,
  stdout: 'Refusing to restart the gateway: 1 live session(s) would be interrupted.\n  Let them finish, or interrupt them deliberately:\n    hermes gateway restart --yes   # interrupts 1 live session(s)\n',
  stderr: '  Run `hermes update` or `hermes gateway restart`.\n'
}

test('restart diagnostics keep the live-session refusal instead of a later stderr hint', () => {
  expect(gatewayRestartDiagnostic(refused)).toBe('Refusing to restart the gateway: 1 live session(s) would be interrupted.')
})

test('a Desktop owner restart passes --yes so a live-session refusal cannot block replacing a stale gateway', async () => {
  const calls: string[][] = []
  const result = await runGatewayOwnerRestart(async args => {
    calls.push(args)

    return { code: 0, stdout: '✓ restarted', stderr: '' }
  }, 'default')

  expect(result.code).toBe(0)
  expect(calls).toEqual([['--profile', 'default', 'gateway', 'restart', '--yes', '--detach']])
})

test('a refused stale-owner restart does not attach to the still-stale gateway or report it ready', async () => {
  const restartStale = createStaleGatewayRestarter(async () => refused, () => undefined)

  await expect(ensureLocalGateway(async () => ready(endpoint), undefined, restartStale))
    .rejects.toThrow(/restart failed \(exit 1\).*still runs old.*--yes/s)
})

test('a later ensure retries a refused stale-owner restart instead of attaching as-is', async () => {
  const restarted: string[] = []
  let attempts = 0
  const restartStale = createStaleGatewayRestarter(async profile => {
    restarted.push(profile)
    attempts += 1

    if (attempts > 1) { owner = { ...endpoint, instance_id: 'new', code_sha: 'new' } }

    return attempts === 1 ? refused : { code: 0, stdout: '✓ restarted', stderr: '' }
  }, () => undefined)

  let owner = endpoint
  const ensure = () => ensureLocalGateway(async () => ready(owner), undefined, restartStale)

  await expect(ensure()).rejects.toThrow(/restart failed \(exit 1\)/)
  expect((await ensure()).gatewayEndpoint.instance_id).toBe('new')
  expect(restarted).toEqual(['default', 'default'])
})

test('a failed restart client still attaches when the re-ensure finds the replacement owner', async () => {
  const restartStale = createStaleGatewayRestarter(async () => ({
    code: 7, stdout: '', stderr: 'hermes gateway restart timed out'
  }), () => undefined)
  const answers = [endpoint, { ...endpoint, instance_id: 'new', code_sha: 'new' }]

  const connection = await ensureLocalGateway(async () => ready(answers.shift()!), undefined, restartStale)

  expect(connection.gatewayEndpoint.instance_id).toBe('new')
})

test('a restart that cannot move a pinned owner still attaches as-is on the next dial', async () => {
  const restarted: string[] = []
  const restartStale = createStaleGatewayRestarter(async owner => {
    restarted.push(owner)

    return { code: 0, stdout: '✓ restarted', stderr: '' }
  }, () => undefined)
  const ensure = () => ensureLocalGateway(async () => ready(endpoint), undefined, restartStale)

  expect((await ensure()).gatewayEndpoint.instance_id).toBe('old')
  expect((await ensure()).gatewayEndpoint.instance_id).toBe('old')
  expect(restarted).toEqual(['default'])
})
