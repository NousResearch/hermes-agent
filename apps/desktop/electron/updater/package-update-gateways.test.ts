import assert from 'node:assert/strict'

import { test } from 'vitest'

import type { runAppInstallerChecker } from '../appinstaller-checker'

import { packageUpdateGateways } from './package-update-gateways'

test('the package update pauses its gateways after the app backends stop, and a failed update cancels the pause first', async (): Promise<void> => {
  const events: string[] = []

  const run = (async (python: string, module: string, options: { args?: readonly string[]; env?: NodeJS.ProcessEnv; waitForExit?: boolean }) => {
    events.push(`${module} ${(options.args ?? []).join(' ')} home=${options.env?.HERMES_HOME} wait=${options.waitForExit}`)

    return { code: 0, stdout: '{"gateways": []}' }
  }) as unknown as typeof runAppInstallerChecker

  const handoff = packageUpdateGateways({
    python: 'python.exe', pythonPath: 'payload', env: {}, hermesHome: 'C:\\Users\\me\\.hermes', ownerPid: 77,
    log: () => {}, run, record: 'C:\\Temp\\pause.json',
    teardown: () => { events.push('teardown') },
    restore: async () => { events.push('restore') }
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
