import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterAll, describe, expect, it, vi } from 'vitest'

const electron = vi.hoisted(() => ({
  handlers: new Map<string, (...args: unknown[]) => unknown>(),
  userData: ''
}))

vi.mock('electron', () => ({
  app: { getPath: () => electron.userData, getVersion: () => '0.0.0' },
  BrowserWindow: { getAllWindows: () => [] },
  ipcMain: {
    handle: (channel: string, handler: (...args: unknown[]) => unknown) => electron.handlers.set(channel, handler)
  }
}))

import { evictConnectionCaches } from '../connection-caches'

import type { DescriptorHost } from './descriptor'
import { deviceExecEnv, registerUserDeviceIpc } from './ipc'
import { USER_DEVICE_SETTINGS_FILE } from './settings'

describe('deviceExecEnv', () => {
  it("keeps the user's shell env but never the app's credentials or settings", () => {
    const env = deviceExecEnv(
      {
        AWS_ACCESS_KEY_ID: 'a',
        AWS_SECRET_ACCESS_KEY: 's',
        DB_PASSWORD: 'p',
        GITHUB_TOKEN: 'g',
        GOOGLE_APPLICATION_CREDENTIALS: '/c.json',
        HERMES_DESKTOP_REMOTE_TOKEN: 'r',
        HERMES_HOME: '/h',
        HF_TOKEN: 'hf',
        HOME: '/home/u',
        LANG: 'en_US.UTF-8',
        npm_config_cache: '/x',
        OPENAI_API_KEY: 'o',
        PATH: '/usr/bin',
        SHELL: '/bin/bash',
        SSH_AUTH_SOCK: '/tmp/agent',
        STRIPE_KEY: 'k',
        USER: 'u'
      },
      false,
      null
    )

    expect(env).toEqual({
      AWS_ACCESS_KEY_ID: 'a',
      HOME: '/home/u',
      LANG: 'en_US.UTF-8',
      PATH: '/usr/bin',
      SHELL: '/bin/bash',
      SSH_AUTH_SOCK: '/tmp/agent',
      USER: 'u'
    })
  })
})

const host = (): DescriptorHost => ({
  appVersion: '0.0.0',
  arch: 'x64',
  env: {},
  exists: file => file === '/bin/bash',
  findOnPath: () => null,
  hermesToolsDirs: [],
  home: '/home/u',
  hostname: 'h',
  platform: 'linux',
  readText: () => '',
  readdir: () => [],
  release: '6.0',
  run: () => '',
  tmpdir: '/tmp',
  username: 'u',
  version: ''
})

describe('hermes:user-device:set-mode', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'user-device-ipc-'))

  afterAll(() => fs.rmSync(dir, { force: true, recursive: true }))

  it('a save that fails leaves the mode where the renderer shows it; an older Off reads as not asked', async () => {
    electron.userData = dir
    // An older build saved a machine-wide `mode` (Off by default): the setting is per agent now, asked first.
    fs.writeFileSync(
      path.join(dir, USER_DEVICE_SETTINGS_FILE),
      JSON.stringify({ deviceId: 'device-aaaa-1111', mode: 'off' })
    )

    const api = registerUserDeviceIpc({ findOnPath: () => null, hermesHome: dir, host, rememberLog: () => undefined })
    const call = (channel: string, ...args: unknown[]) =>
      electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)
    const authorize = { device_id: 'device-aaaa-1111', session_id: 's1', summary: 'ls', tool: 'terminal' }

    // The settings path is now a directory: writing the file fails.
    fs.rmSync(path.join(dir, USER_DEVICE_SETTINGS_FILE))
    fs.mkdirSync(path.join(dir, USER_DEVICE_SETTINGS_FILE))

    const agent = { connectionId: 'spark', profile: 'coder' }

    expect(() => call('set-mode', agent, 'off')).toThrow()
    expect(call('state')).toMatchObject({ agents: {} })
    expect(call('authorize', authorize, agent)).toEqual({
      ok: true,
      result: { denied: true, reason: 'not allowed yet' }
    })
    expect(call('authorize', authorize, agent, true)).toMatchObject({ ok: true, result: { scope: 'session' } })

    api.dispose()
  })
})

describe("an older build's saved settings", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'user-device-legacy-'))

  afterAll(() => fs.rmSync(dir, { force: true, recursive: true }))

  it('reads Ask every time and Always allow as not asked yet, and keeps Off', () => {
    electron.userData = dir
    const key = (profile: string) => JSON.stringify(['spark', profile])

    fs.writeFileSync(
      path.join(dir, USER_DEVICE_SETTINGS_FILE),
      JSON.stringify({
        agents: { [key('asker')]: 'ask', [key('always')]: 'always', [key('quiet')]: 'off' },
        deviceId: 'device-cccc-3333'
      })
    )

    const api = registerUserDeviceIpc({ findOnPath: () => null, hermesHome: dir, host, rememberLog: () => undefined })
    const call = (channel: string, ...args: unknown[]) =>
      electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)
    const authorize = (profile: string) =>
      call(
        'authorize',
        { device_id: 'device-cccc-3333', profile, session_id: 's1', summary: 'ls', tool: 'terminal' },
        {
          connectionId: 'spark',
          profile
        }
      )

    expect(call('state')).toEqual(expect.objectContaining({ agents: { [key('quiet')]: 'off' } }))
    expect(authorize('asker')).toEqual({ ok: true, result: { denied: true, reason: 'not allowed yet' } })
    expect(authorize('always')).toEqual({ ok: true, result: { denied: true, reason: 'not allowed yet' } })
    expect(authorize('quiet')).toEqual({ ok: true, result: { denied: true, reason: 'off' } })

    api.dispose()
  })
})

describe('a removed connection', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'user-device-evict-'))
  const DEVICE = 'device-bbbb-2222'

  afterAll(() => fs.rmSync(dir, { force: true, recursive: true }))

  it("ends an On agent's chat grant and running command: no saved setting is needed to revoke it", async () => {
    electron.userData = dir
    fs.writeFileSync(path.join(dir, USER_DEVICE_SETTINGS_FILE), JSON.stringify({ deviceId: DEVICE }))

    // Commands run in the home it reports: one that exists here.
    const api = registerUserDeviceIpc({
      findOnPath: () => null,
      hermesHome: dir,
      host: () => ({ ...host(), home: dir }),
      rememberLog: () => undefined
    })

    const call = (channel: string, ...args: unknown[]) =>
      electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)
    const agent = { connectionId: 'spark', profile: 'coder' }
    const exec = (grant: string, command: string) =>
      call('exec', { command, device_id: DEVICE, exec_id: command, grant, profile: 'coder', session_id: 's1' }, agent)

    // Allowed on its first-use card (nothing saved for it): the chat's grant.
    const authorize = { device_id: DEVICE, profile: 'coder', session_id: 's1', summary: 'sleep', tool: 'terminal' }
    const { result } = call('authorize', authorize, agent, true) as { result: { grant: string } }
    const running = exec(result.grant, 'sleep 30')

    evictConnectionCaches('spark')

    expect(await running).toMatchObject({
      ok: true,
      result: { output: expect.stringContaining('[Command cancelled]') }
    })
    expect(await exec(result.grant, 'echo after')).toMatchObject({ code: 4403, ok: false })

    api.dispose()
  })
})
