import assert from 'node:assert/strict'

import { test } from 'vitest'

import type { runAppInstallerChecker } from '../appinstaller-checker'

import { packageUpdateGateways } from './package-update-gateways'
import { packageGatewayPauseRecord } from './relaunch-waiter'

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

test('waitForExitSeconds passes --wait-seconds, raises timeout, and succeeds once all gateways exit', async (): Promise<void> => {
  const seen: { args?: readonly string[]; timeoutMs?: number }[] = []

  const run = (async (_python: string, _module: string, options: { args?: readonly string[]; timeoutMs?: number }) => {
    seen.push({ args: options.args, timeoutMs: options.timeoutMs })

    return { code: 0, stdout: '{"gateways": [{"pid": 41, "exited": true}], "all_exited": true}' }
  }) as unknown as typeof runAppInstallerChecker

  await packageUpdateGateways({
    python: 'python.exe',
    pythonPath: 'payload',
    env: {},
    hermesHome: 'home',
    ownerPid: 91,
    log: () => {},
    run,
    record: 'C:\\Temp\\pause.json',
    waitForExitSeconds: 60,
    teardown: () => {},
    restore: async () => {}
  }).teardown()

  assert.deepEqual(seen, [
    {
      args: ['pause', '--owner-pid', '91', '--wait-seconds', '60', '--record', 'C:\\Temp\\pause.json'],
      timeoutMs: 80_000
    }
  ])
})

test('waitForExitSeconds reports a busy gateway only when the helper confirms all_exited is false', async (): Promise<void> => {
  const run = (async () => ({
    code: 0,
    stdout: '{"gateways": [{"pid": 41, "exited": false}], "all_exited": false, "verified": true}'
  })) as unknown as typeof runAppInstallerChecker

  await assert.rejects(
    () =>
      packageUpdateGateways({
        python: 'python.exe',
        pythonPath: 'payload',
        env: {},
        hermesHome: 'home',
        ownerPid: 92,
        log: () => {},
        run,
        record: 'C:\\Temp\\pause.json',
        waitForExitSeconds: 60,
        teardown: () => {},
        restore: async () => {}
      }).teardown(),
    /background Hermes gateway is still running.*hermes gateway stop/
  )
})

test('waitForExitSeconds reports a verification failure instead of hermes gateway stop when the helper fails or cannot verify', async (): Promise<void> => {
  for (const response of [
    { code: 1, stdout: '' },
    { code: 0, stdout: 'not-json' },
    { code: 0, stdout: '{"gateways": [], "all_exited": false, "verified": false, "error": "permission denied"}' }
  ]) {
    const run = (async () => response) as unknown as typeof runAppInstallerChecker

    await assert.rejects(
      () =>
        packageUpdateGateways({
          python: 'python.exe',
          pythonPath: 'payload',
          env: {},
          hermesHome: 'home',
          ownerPid: 93,
          log: () => {},
          run,
          record: 'C:\\Temp\\pause.json',
          waitForExitSeconds: 60,
          teardown: () => {},
          restore: async () => {}
        }).teardown(),
      (err: unknown) => {
        if (!(err instanceof Error)) {
          return false
        }

        assert.match(err.message, /could not verify that background gateways/i)
        assert.doesNotMatch(err.message, /hermes gateway stop/i)

        return true
      }
    )
  }
})
