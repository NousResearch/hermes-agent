import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import { expect, test } from 'vitest'

import { createStaleGatewayRestarter, ensureLocalGateway, gatewayRestartDiagnostic, ownerInstallMissing, ownerLaunchPaths, runGatewayOwnerRestart } from './local-gateway'

// A healthy stale owner is asked to restart when idle (`--when-idle`). `--yes` is only for an
// owner whose install is gone or was replaced. A failed forced restart must not attach and
// report the gateway ready (#168592, #171355).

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
  expect(gatewayRestartDiagnostic({
    stdout: '✗ Refusing to restart the gateway: 1 live session(s) would be interrupted.',
    stderr: '  Run `hermes update` or `hermes gateway restart`.\n'
  })).toBe('✗ Refusing to restart the gateway: 1 live session(s) would be interrupted')
})

test('a healthy stale owner schedules an idle restart instead of interrupting live work', async () => {
  const calls: string[][] = []
  const result = await runGatewayOwnerRestart(async args => {
    calls.push(args)

    return { code: 0, stdout: '✓ scheduled', stderr: '' }
  }, 'default')

  expect(result.code).toBe(0)
  expect(calls).toEqual([['--profile', 'default', 'gateway', 'restart', '--when-idle', '--detach']])
})

test('a broken owner whose install paths are gone forces the restart with --yes', async () => {
  const calls: string[][] = []
  const result = await runGatewayOwnerRestart(async args => {
    calls.push(args)

    return { code: 0, stdout: '✓ restarted', stderr: '' }
  }, 'default', { force: true })

  expect(result.code).toBe(0)
  expect(calls).toEqual([['--profile', 'default', 'gateway', 'restart', '--yes', '--detach']])
})

test('an older runtime that rejects --detach still schedules the idle restart', async () => {
  const calls: string[][] = []
  const result = await runGatewayOwnerRestart(async args => {
    calls.push(args)

    return args.includes('--detach')
      ? { code: 2, stdout: '', stderr: 'hermes: error: unrecognized arguments: --detach' }
      : { code: 0, stdout: '✓ scheduled', stderr: '' }
  }, 'work')

  expect(result.code).toBe(0)
  expect(calls).toEqual([
    ['--profile', 'work', 'gateway', 'restart', '--when-idle', '--detach'],
    ['--profile', 'work', 'gateway', 'restart', '--when-idle']
  ])
})

test('an older runtime that rejects --when-idle and --detach still restarts without those flags', async () => {
  const calls: string[][] = []
  const result = await runGatewayOwnerRestart(async args => {
    calls.push(args)
    const unknown = ['--when-idle', '--detach'].filter(flag => args.includes(flag))

    return unknown.length
      ? { code: 2, stdout: '', stderr: `hermes: error: unrecognized arguments: ${unknown.join(' ')}` }
      : { code: 0, stdout: '✓ restarted', stderr: '' }
  }, 'default')

  expect(result.code).toBe(0)
  expect(calls).toEqual([
    ['--profile', 'default', 'gateway', 'restart', '--when-idle', '--detach'],
    ['--profile', 'default', 'gateway', 'restart']
  ])
})

test('a failed idle restart of a healthy stale owner still attaches while the owner can keep working', async () => {
  const restartStale = createStaleGatewayRestarter(async () => refused, () => undefined)

  await expect(ensureLocalGateway(async () => ready(endpoint), undefined, restartStale))
    .resolves.toMatchObject({ gatewayEndpoint: { instance_id: 'old' } })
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

  expect((await ensure()).gatewayEndpoint.instance_id).toBe('old')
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

test('a ready replacement is attached while the restart client is still running', async () => {
  let finishRestart = () => {}
  const restartStale = createStaleGatewayRestarter(() => new Promise(resolve => { finishRestart = resolve }), () => undefined)
  const answers = [endpoint, { ...endpoint, instance_id: 'new', code_sha: 'new' }]
  const attached = ensureLocalGateway(async () => ready(answers.shift()!), undefined, restartStale)
  const outcome = await Promise.race([attached, new Promise(resolve => setTimeout(() => resolve('blocked on the restart'), 500))])
  finishRestart()

  expect(outcome).toMatchObject({ gatewayEndpoint: { instance_id: 'new' } })
})

test('a restart wait is attached while the restart client is still running (#139041)', async () => {
  let finishRestart = () => {}
  const restartStale = createStaleGatewayRestarter(() => new Promise(resolve => { finishRestart = resolve }), () => undefined)
  const answers = [
    ready(endpoint),
    { code: 6, stdout: JSON.stringify({ state: 'draining', reason_code: 'restart_wait', endpoint, client_code_sha: 'new' }) }
  ]
  const attached = ensureLocalGateway(async () => answers.shift()!, undefined, restartStale)
  const outcome = await Promise.race([attached, new Promise(resolve => setTimeout(() => resolve('blocked on the restart'), 500))])
  finishRestart()

  expect(outcome).toMatchObject({ gatewayEndpoint: { instance_id: 'old' } })
})

test('a rejected restart promise still attaches a healthy stale owner and a later ensure retries', async () => {
  let attempts = 0
  let owner = endpoint
  const restartStale = createStaleGatewayRestarter(async () => {
    attempts += 1

    if (attempts === 1) { throw new Error('restart client crashed') }
    owner = { ...endpoint, instance_id: 'new', code_sha: 'new' }

    return { code: 0, stdout: '✓ restarted', stderr: '' }
  }, () => undefined)
  const ensure = () => ensureLocalGateway(async () => ready(owner), undefined, restartStale)

  expect((await ensure()).gatewayEndpoint.instance_id).toBe('old')
  expect((await ensure()).gatewayEndpoint.instance_id).toBe('new')
  expect(attempts).toBe(2)
})

test('a restart timeout that leaves a healthy stale owner in place still attaches', async () => {
  const restartStale = createStaleGatewayRestarter(async () => ({
    code: 7, stdout: '', stderr: 'hermes gateway restart timed out'
  }), () => undefined)

  await expect(ensureLocalGateway(async () => ready(endpoint), undefined, restartStale))
    .resolves.toMatchObject({ gatewayEndpoint: { instance_id: 'old' } })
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

test('launch-path checks ignore Windows slash flags and non-launch arguments', () => {
  expect(ownerLaunchPaths(['C:\\Hermes\\python.exe', '/c', 'gateway', 'C:\\other\\file.py'], 'win32')).toEqual(['C:\\Hermes\\python.exe'])
  expect(ownerLaunchPaths(['\\\\server\\share\\python.exe', '/Q'], 'win32')).toEqual(['\\\\server\\share\\python.exe'])
  expect(ownerLaunchPaths(['/usr/bin/python3', '-m', 'hermes_cli.main', '/tmp/not-a-launch'], 'linux')).toEqual(['/usr/bin/python3'])
  expect(ownerLaunchPaths(['/opt/hermes/python', '/opt/hermes/hermes', 'gateway'], 'linux')).toEqual(['/opt/hermes/python', '/opt/hermes/hermes'])
  expect(ownerLaunchPaths([], 'linux')).toEqual([])
  expect(ownerLaunchPaths(undefined, 'linux')).toEqual([])
})

test('a missing launch executable, a replaced install stamp, or a deleted Linux exe is a broken owner', async () => {
  const home = await fs.mkdtemp(path.join(os.tmpdir(), 'gw-broken-'))
  const missing = path.join(home, 'gone', 'python')

  try {
    await fs.writeFile(path.join(home, 'gateway_state.json'), JSON.stringify({ argv: [missing, '-m', 'hermes_cli.main', '/tmp/ignored'] }))
    expect(await ownerInstallMissing(home)).toBe(true)

    await fs.writeFile(path.join(home, 'gateway_state.json'), JSON.stringify({ argv: [process.execPath, '-m', 'hermes_cli.main'] }))
    expect(await ownerInstallMissing(home)).toBe(false)

    const info = await fs.stat(process.execPath, { bigint: true })
    await fs.writeFile(path.join(home, 'gateway_state.json'), JSON.stringify({
      argv: ['/usr/bin/python3', '-m', 'hermes_cli.main'],
      install_identity: { executable: { path: process.execPath, ino: String(info.ino), dev: String(info.dev), mtime_ns: String(info.mtimeNs + 1n), size: String(info.size) } }
    }))
    expect(await ownerInstallMissing(home)).toBe(true)

    await fs.writeFile(path.join(home, 'gateway_state.json'), JSON.stringify({
      argv: [process.execPath],
      install_identity: { executable: { path: path.join(home, 'was-missing'), missing: true } }
    }))
    expect(await ownerInstallMissing(home)).toBe(true)

    await fs.writeFile(path.join(home, 'gateway_state.json'), JSON.stringify({ argv: [] }))
    expect(await ownerInstallMissing(home)).toBe(false)
  } finally {
    await fs.rm(home, { recursive: true, force: true })
  }
})

test('a failed forced restart of a broken owner refuses attach and surfaces the diagnostic', async () => {
  const home = await fs.mkdtemp(path.join(os.tmpdir(), 'gw-broken-'))
  const broken = { ...endpoint, profile_id: home }

  try {
    await fs.writeFile(path.join(home, 'gateway_state.json'), JSON.stringify({ argv: [path.join(home, 'deleted-python')] }))
    const forced: boolean[] = []
    const restartStale = createStaleGatewayRestarter(async (_profile, opts) => {
      forced.push(opts?.force === true)

      return refused
    }, () => undefined)

    await expect(ensureLocalGateway(async () => ready(broken), undefined, restartStale))
      .rejects.toThrow(/restart failed \(exit 1\).*still runs old.*forced restart did not replace/s)
    expect(forced).toEqual([true])
  } finally {
    await fs.rm(home, { recursive: true, force: true })
  }
})

test('two concurrent ensures share one stale-owner restart', async () => {
  let calls = 0
  let release = () => {}
  const gate = new Promise<void>(resolve => { release = resolve })
  const restartStale = createStaleGatewayRestarter(async () => {
    calls += 1
    await gate

    return { code: 0, stdout: 'Restart scheduled for when the gateway is idle', stderr: '' }
  }, () => undefined)
  const ensure = () => ensureLocalGateway(async () => ready(endpoint), undefined, restartStale)
  const first = ensure()
  const second = ensure()

  await expect.poll(() => calls).toBe(1)
  release()
  await Promise.all([first, second])
  expect(calls).toBe(1)
})

test('a successful idle schedule attaches to the still-stale healthy owner', async () => {
  const restartStale = createStaleGatewayRestarter(async () => ({
    code: 0, stdout: 'Restart scheduled for when the gateway is idle', stderr: ''
  }), () => undefined)

  await expect(ensureLocalGateway(async () => ready(endpoint), undefined, restartStale))
    .resolves.toMatchObject({ gatewayEndpoint: { instance_id: 'old', code_sha: 'old' } })
})
