import assert from 'node:assert/strict'
import type * as ChildProcessAPI from 'node:child_process'
import path from 'node:path'

import { afterEach, test, vi } from 'vitest'

import type { runAppInstallerChecker } from '../appinstaller-checker'
import { ensureLocalGateway, isStaleLocalGatewayError, primaryGatewayLaunch } from '../local-gateway'
import {
  closeGatewayTicketBridges,
  createGatewayTicketResolver,
  mintGatewayTicketWithPython,
  releaseGatewayTicketBridges
} from '../local-gateway-python'

import { packageUpdateGateways } from './package-update-gateways'
import { packageGatewayPauseRecord } from './relaunch-waiter'
import { updateFailureClass } from './update-failure'

const ticketHelpers = vi.hoisted((): ChildProcessAPI.ChildProcess[] => [])

vi.mock('node:child_process', async importOriginal => {
  const actual = await importOriginal<typeof ChildProcessAPI>()

  return {
    ...actual,
    spawn: (...args: Parameters<typeof actual.spawn>) => {
      const child = actual.spawn(...args)

      if (Array.isArray(args[1]) && args[1][0] === '-P') {
        ticketHelpers.push(child)
      }

      return child
    }
  }
})

afterEach(() => {
  releaseGatewayTicketBridges()
  closeGatewayTicketBridges()
  ticketHelpers.length = 0
})

test('the app stops its own ticket helper before the pause waits for the package to be released', async (): Promise<void> => {
  // The helper runs the payload's python.exe from inside the package, so the pause counts it as
  // background work. Only this app can stop it, and it answers every later ticket until it does.
  const root = path.resolve(import.meta.dirname, '../../../..')

  const mint = () =>
    mintGatewayTicketWithPython(
      { command: process.env.HERMES_TEST_PYTHON || 'python3', env: { PYTHONPATH: root } },
      root,
      { profile_id: path.join(root, 'no-such-home'), instance_id: 'owner', runtime_protocol: 1, control_home: null },
      'native-http'
    )

  const running = () => ticketHelpers.filter(helper => !helper.killed && helper.exitCode === null).length

  // No gateway serves this home, so the mint is refused by a helper that stays up for the next one.
  await assert.rejects(mint())
  assert.equal(running(), 1)

  let runningAtPause: number | undefined

  const run = (async () => {
    runningAtPause = running()

    return { code: 0, stdout: JSON.stringify({ gateways: [], all_exited: runningAtPause === 0 }) }
  }) as unknown as typeof runAppInstallerChecker

  await packageUpdateGateways({
    python: 'python.exe',
    pythonPath: 'payload',
    env: {},
    hermesHome: 'home',
    ownerPid: 77,
    log: () => {},
    run,
    record: 'pause.json',
    waitForExitSeconds: 60,
    // A reconnect that is still dialing while the backends stop asks for one more ticket.
    teardown: async () => {
      await assert.rejects(mint())
    },
    restore: async () => {}
  }).teardown()

  assert.equal(runningAtPause, 0)
})

test('a request retried while the update waits starts no new ticket helper, and a failed update allows one again', async (): Promise<void> => {
  const root = path.resolve(import.meta.dirname, '../../../..')
  const backend = { command: process.env.HERMES_TEST_PYTHON || 'python3', env: { PYTHONPATH: root }, kind: 'python' }
  const mint = createGatewayTicketResolver(
    async () => backend,
    () => root
  )
  const endpoint = {
    profile_id: path.join(root, 'no-such-home'),
    instance_id: 'owner',
    runtime_protocol: 1,
    control_home: null
  }
  const running = () => ticketHelpers.filter(helper => !helper.killed && helper.exitCode === null).length

  await assert.rejects(mint(endpoint, 'native-http'))
  assert.equal(running(), 1)

  const run = (async (_python: string, _module: string, options: { args?: readonly string[] }) => {
    if (options.args?.[0] === 'cancel') {
      return { code: 1, stdout: '' }
    }

    // The stopping gateway cut this request off, so its caller asks for a fresh ticket mid-wait.
    await assert.rejects(mint(endpoint, 'native-http'), isStaleLocalGatewayError)

    return { code: 0, stdout: JSON.stringify({ gateways: [], all_exited: running() === 0 }) }
  }) as unknown as typeof runAppInstallerChecker

  const handoff = packageUpdateGateways({
    python: 'python.exe',
    pythonPath: 'payload',
    env: {},
    hermesHome: 'home',
    ownerPid: 77,
    log: () => {},
    run,
    record: 'pause.json',
    waitForExitSeconds: 60,
    teardown: () => {},
    // The app reconnects to its gateway here, which needs a ticket.
    restore: async () => {
      await assert.rejects(mint(endpoint, 'native-http'))
    }
  })

  await handoff.teardown()
  assert.equal(ticketHelpers.length, 1)

  await assert.rejects(handoff.restore(), /could not be resumed/)
  assert.equal(running(), 1)
})

test('the package update pauses its gateways after the app backends stop, and a failed update cancels the pause first', async (): Promise<void> => {
  const events: string[] = []

  const run = (async (
    python: string,
    module: string,
    options: { args?: readonly string[]; env?: NodeJS.ProcessEnv; waitForExit?: boolean }
  ) => {
    events.push(
      `${module} ${(options.args ?? []).join(' ')} home=${options.env?.HERMES_HOME} wait=${options.waitForExit}`
    )

    return { code: 0, stdout: '{"gateways": []}' }
  }) as unknown as typeof runAppInstallerChecker

  const handoff = packageUpdateGateways({
    python: 'python.exe',
    pythonPath: 'payload',
    env: {},
    hermesHome: 'C:\\Users\\me\\.hermes',
    ownerPid: 77,
    log: () => {},
    run,
    record: 'C:\\Temp\\pause.json',
    teardown: () => {
      events.push('teardown')
    },
    restore: async () => {
      events.push('restore')
    }
  })

  await handoff.teardown()
  await handoff.restore()

  assert.deepEqual(events, [
    'teardown',
    'hermes_cli.windows_package_update_gateways pause --owner-pid 77 --record C:\\Temp\\pause.json home=C:\\Users\\me\\.hermes wait=true',
    'hermes_cli.windows_package_update_gateways cancel --record C:\\Temp\\pause.json home=C:\\Users\\me\\.hermes wait=true',
    'restore'
  ])
})

test('Store rollback reconnects without either layer replacing the new owner', async () => {
  const endpoint = {
    profile_id: '/h',
    instance_id: 'replacement',
    authority_epoch: 1,
    runtime_protocol: 1,
    api_origin: 'http://127.0.0.1:1234',
    capabilities: ['session-authority-v1'],
    supervisor: 'none',
    code_sha: 'other'
  }
  const calls: string[] = []
  const run = (async (_python, _module, options) => {
    calls.push(options?.args?.[0] ?? '')

    return { code: 0, stdout: JSON.stringify({ all_exited: false, gateways: [] }) }
  }) as typeof runAppInstallerChecker

  const handoff = packageUpdateGateways({
    python: 'python.exe',
    pythonPath: 'payload',
    env: {},
    hermesHome: 'home',
    ownerPid: 77,
    log: () => {},
    run,
    waitForExitSeconds: 60,
    teardown: () => {},
    restore: async mode => {
      const launch = primaryGatewayLaunch(async () => {
        calls.push('restart')
        return null
      }, mode)
      const connection = await ensureLocalGateway(
        async () => {
          calls.push(launch.args.join(' '))

          return { code: 0, stdout: JSON.stringify({ state: 'ready', endpoint, client_code_sha: 'current' }) }
        },
        undefined,
        launch.restartStale
      )
      assert.equal(connection.gatewayEndpoint.instance_id, 'replacement')
    }
  })

  await assert.rejects(handoff.teardown(), /still finishing/)
  await handoff.restore()
  assert.deepEqual(calls, ['pause', 'cancel', 'gateway ensure --json --no-replace'])
})

test('each quitting app names its own pause record, so concurrent installs never share one', async (): Promise<void> => {
  const records: string[] = []

  const run = (async (_python: string, _module: string, options: { args?: readonly string[] }) => {
    const args = options.args ?? []
    records.push(args[args.indexOf('--record') + 1])

    return { code: 0, stdout: '{"gateways": []}' }
  }) as unknown as typeof runAppInstallerChecker

  for (const ownerPid of [77, 78]) {
    await packageUpdateGateways({
      python: 'python.exe',
      pythonPath: 'payload',
      env: {},
      hermesHome: 'home',
      ownerPid,
      log: () => {},
      run,
      teardown: () => {},
      restore: async () => {}
    }).teardown()
  }

  assert.deepEqual(records, [packageGatewayPauseRecord(77), packageGatewayPauseRecord(78)])
  assert.notEqual(records[0], records[1])
})

test('a Store update installs only once the helper confirms the package released, and never names a stop command', async (): Promise<void> => {
  const outcome = async (stdout: string, code = 0): Promise<string> => {
    const calls: { args?: readonly string[]; timeoutMs?: number }[] = []

    const run = (async (
      _python: string,
      _module: string,
      options: { args?: readonly string[]; timeoutMs?: number }
    ) => {
      calls.push({ args: options.args, timeoutMs: options.timeoutMs })

      return { code, stdout }
    }) as unknown as typeof runAppInstallerChecker

    const teardown = packageUpdateGateways({
      python: 'python.exe',
      pythonPath: 'payload',
      env: {},
      hermesHome: 'home',
      ownerPid: 91,
      log: () => {},
      run,
      record: 'pause.json',
      waitForExitSeconds: 60,
      teardown: () => {},
      restore: async () => {}
    }).teardown()

    const verdict = await teardown.then(
      () => 'installs',
      (error: Error) => `${updateFailureClass(error)}: ${error.message}`
    )

    assert.deepEqual(calls, [
      { args: ['pause', '--owner-pid', '91', '--wait-seconds', '60', '--record', 'pause.json'], timeoutMs: 80_000 }
    ])

    return verdict
  }

  assert.equal(await outcome('{"all_exited": true, "remaining": []}'), 'installs')
  const busy = await outcome('{"all_exited": false, "remaining": [{"pid": 41, "exe": "python.exe"}]}')
  assert.match(busy, /^background_work_running: .*still finishing background work/)

  const unidentified = await outcome('{"package": null, "gateways": [], "all_exited": false}')
  assert.match(unidentified, /^gateway_pause_failed: .*still finishing background work/)
  const gateway = (pid: number, paused: boolean): string => JSON.stringify({ pid, paused })
  const left = (pid: number, ...gateways: string[]): string =>
    `{"package": "p", "gateways": [${gateways.join()}], "remaining": [{"pid": ${pid}}], "all_exited": false}`

  // Still running without confirming the pause, against one that confirmed it and is finishing its work.
  assert.match(await outcome(left(7, gateway(7, false))), /^gateway_pause_failed: .*still finishing background work/)
  assert.match(await outcome(left(7, gateway(7, true), gateway(8, false))), /^background_work_running: /)
  const unmarked = await outcome(
    '{"package": "p", "gateways": [], "all_exited": false, "error": "update_marker_unavailable"}'
  )
  assert.match(unmarked, /^gateway_pause_failed: .*Another Hermes update/)

  for (const failed of [
    await outcome('', 1),
    await outcome('not json'),
    await outcome('{"package": null, "gateways": []}')
  ]) {
    assert.match(failed, /^gateway_pause_failed: .*could not confirm/)
  }

  for (const message of [busy, await outcome('', 1)]) {
    assert.doesNotMatch(message, /gateway stop/)
  }
})

test('a cancel that leaves a paused gateway down still restores the app, then fails the update visibly', async (): Promise<void> => {
  const restoreAfter = async (stdout: string, code = 0): Promise<[string, boolean]> => {
    let restored = false
    const run = (async () => ({ code, stdout })) as unknown as typeof runAppInstallerChecker

    const verdict = await packageUpdateGateways({
      python: 'python.exe',
      pythonPath: 'payload',
      env: {},
      hermesHome: 'home',
      ownerPid: 91,
      log: () => {},
      run,
      record: 'pause.json',
      teardown: () => {},
      restore: async () => {
        restored = true
      }
    })
      .restore()
      .then(
        () => 'resumed',
        (error: Error) => error.message
      )

    return [verdict, restored]
  }

  assert.deepEqual(
    await restoreAfter('{"gateways": [{"pid": 41, "cancelled": true}, {"pid": 42, "restarted": true}]}'),
    ['resumed', true]
  )

  for (const [stdout, code] of [
    ['{"gateways": [{"pid": 41, "cancelled": false, "restarted": false}]}', 0],
    ['', 1]
  ] as const) {
    const [verdict, restored] = await restoreAfter(stdout, code)
    assert.match(verdict, /could not be resumed/)
    assert.equal(restored, true)
  }
})

test('a cancel that could not withdraw the update marker is retried before the app restores', async (): Promise<void> => {
  const outcomes = (...stdouts: string[]) => {
    const calls: string[] = []

    const run = (async (_python: string, _module: string, options: { args?: readonly string[] }) => {
      calls.push((options.args ?? [])[0])

      return { code: 0, stdout: stdouts.shift() ?? '{"gateways": []}' }
    }) as unknown as typeof runAppInstallerChecker

    return [run, calls] as const
  }

  const [retried, retriedCalls] = outcomes('{"gateways": [], "marker_withdrawn": false}', '{"gateways": []}')
  await packageUpdateGateways({
    python: 'python.exe',
    pythonPath: 'payload',
    env: {},
    hermesHome: 'home',
    ownerPid: 77,
    log: () => {},
    run: retried,
    record: 'pause.json',
    teardown: () => {},
    restore: async () => {}
  }).restore()
  assert.deepEqual(retriedCalls, ['cancel', 'cancel'])

  const [stuck] = outcomes('{"gateways": [], "marker_withdrawn": false}', '{"gateways": [], "marker_withdrawn": false}')
  let restored = false
  const verdict = await packageUpdateGateways({
    python: 'python.exe',
    pythonPath: 'payload',
    env: {},
    hermesHome: 'home',
    ownerPid: 77,
    log: () => {},
    run: stuck,
    record: 'pause.json',
    teardown: () => {},
    restore: async () => {
      restored = true
    }
  })
    .restore()
    .then(
      () => 'resumed',
      (error: Error) => error.message
    )
  assert.equal(restored, true)
  assert.match(verdict, /Restart Hermes/)
})

test('names what the package gateways are doing without pausing or stopping anything', async (): Promise<void> => {
  const calls: { args?: readonly string[]; timeoutMs?: number; home?: string }[] = []
  let stdout = JSON.stringify({ active_work: [{ kind: 'chat' }] })

  const run = (async (_python: string, _module: string, options: Parameters<typeof runAppInstallerChecker>[2]) => {
    calls.push({ args: options?.args, timeoutMs: options?.timeoutMs, home: options?.env?.HERMES_HOME })

    return { code: 0, stdout }
  }) as unknown as typeof runAppInstallerChecker

  const { activeWork } = packageUpdateGateways({
    python: 'python.exe',
    pythonPath: 'payload',
    env: {},
    hermesHome: 'home',
    ownerPid: 77,
    log: () => {},
    run,
    record: 'pause.json',
    teardown: () => assert.fail('nothing stops for a question'),
    restore: async () => {}
  })

  assert.deepEqual(await activeWork(), [{ kind: 'chat' }])
  assert.deepEqual(calls, [{ args: ['active-work'], timeoutMs: 5_000, home: 'home' }])

  // The deadline, a crash and a runtime without the command all answer without a list.
  for (stdout of [JSON.stringify({ available: null, error: 'checker timed out after 5000ms' }), '', 'null']) {
    assert.deepEqual(await activeWork(), [])
  }
})
