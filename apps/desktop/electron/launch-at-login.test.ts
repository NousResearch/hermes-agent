import assert from 'node:assert/strict'

import type { LoginItemSettings, Settings } from 'electron'
import { test } from 'vitest'

import { createLaunchAtLogin } from './launch-at-login'

const execPath = 'C:\\Users\\Some One\\Hermes\\Hermes.exe'

/** Windows as Electron reports it: one Run value plus Task Manager's switch. */
function windows({ isPackaged = true, refuseWrites = false } = {}) {
  let command: string | null = null
  let approved = true
  const describe = (item: Settings = {}) => [item.path, ...(item.args ?? [])].join(' ')

  return {
    app: {
      isPackaged,
      getLoginItemSettings: (item?: Settings) =>
        ({
          openAtLogin: command !== null && command === describe(item),
          executableWillLaunchAtLogin: command !== null && approved
        }) as LoginItemSettings,
      setLoginItemSettings: (item: Settings) => {
        if (!refuseWrites) {
          command = item.openAtLogin ? describe(item) : null
          approved = item.enabled !== false
        }
      }
    },
    command: () => command,
    disableInTaskManager: () => {
      approved = false
    }
  }
}

test('turning it on registers this executable to start hidden, and off removes it', () => {
  const host = windows()
  const login = createLaunchAtLogin({ app: host.app, execPath })

  assert.equal(login.get(), false)
  assert.equal(login.set(true), true)
  assert.equal(host.command(), `${execPath} --start-hidden`)
  assert.equal(login.get(), true)
  assert.equal(login.set(false), false)
  assert.equal(host.command(), null)
})

test('a login item disabled in Task Manager reads as off and can be turned on again', () => {
  const host = windows()
  const login = createLaunchAtLogin({ app: host.app, execPath })

  login.set(true)
  host.disableInTaskManager()
  assert.equal(login.get(), false)
  assert.equal(login.set(true), true)
})

test('a login item left by another installation reads as off', () => {
  const host = windows()

  createLaunchAtLogin({ app: host.app, execPath: 'D:\\Old\\Hermes.exe' }).set(true)
  assert.equal(createLaunchAtLogin({ app: host.app, execPath }).get(), false)
})

test('a write Windows refused is an error, not a silent success', () => {
  const login = createLaunchAtLogin({ app: windows({ refuseWrites: true }).app, execPath })

  assert.throws(() => login.set(true), /did not save/)
  assert.equal(login.get(), false)
})

test('a development build never registers the bare Electron binary', () => {
  const host = windows({ isPackaged: false })

  assert.throws(() => createLaunchAtLogin({ app: host.app, execPath }).set(true), /installed Hermes/)
  assert.equal(host.command(), null)
})
