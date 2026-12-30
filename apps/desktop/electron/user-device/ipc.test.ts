import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterAll, describe, expect, it, vi } from 'vitest'

import type { UserDeviceState } from '../../../shared/src/user-device'

import type { UserDeviceBridge } from './bridge-types'
import type { DeviceExecOutcome, RunningDeviceExec } from './executor'

const electron = vi.hoisted(() => ({
  exposeInMainWorld: vi.fn(),
  handlers: new Map<string, (...args: unknown[]) => unknown>(),
  light: false,
  userData: '',
  windows: [] as unknown[]
}))

vi.mock('../install-stamp', () => ({ isLightVariant: () => electron.light }))

// Keep each command pending until the real authority cancels it. IPC tests run without packaged helpers.
vi.mock('./executor', () => ({
  setDeviceRipgrep: () => undefined,
  runDeviceExec(): RunningDeviceExec {
    const { promise, resolve } = Promise.withResolvers<DeviceExecOutcome>()

    return {
      cancel: () => resolve({ exit_code: 130, output: '[Command cancelled]', truncated: false }),
      done: promise
    }
  }
}))

vi.mock('electron', () => ({
  app: { getName: () => 'Hermes Light', getPath: () => electron.userData, getVersion: () => '0.0.0' },
  BrowserWindow: { fromWebContents: (webContents: unknown) => ({ webContents }), getAllWindows: () => electron.windows },
  contextBridge: { exposeInMainWorld: electron.exposeInMainWorld },
  ipcRenderer: {
    invoke: async (channel: string, ...args: unknown[]) => electron.handlers.get(channel)!({}, ...args),
    on: () => undefined,
    sendSync: () => ({})
  },
  ipcMain: {
    handle: (channel: string, handler: (...args: unknown[]) => unknown) => electron.handlers.set(channel, handler)
  }
}))

import { CLOUD_BINDING_MAX_AGE_MS, createCloudAgentAuth, createCloudAgentRegistry } from '../cloud-agent-auth'
import { AGENT_URL, memoryIo } from '../cloud-agent-auth.test-helpers'
import { evictConnectionCaches } from '../connection-caches'
import { normalizeRemoteBaseUrl } from '../connection-config'
import { LightTools } from '../light-tools'

import type { DescriptorHost } from './descriptor'
import { deviceExecEnv, registerUserDeviceIpc } from './ipc'
import { deviceTarget, LIGHT_USER_DEVICE_SETTINGS_FILE, USER_DEVICE_SETTINGS_FILE } from './settings'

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
  cores: 8,
  cpuModel: 'Test CPU',
  env: {},
  exists: file => file === '/bin/bash',
  findOnPath: () => null,
  hermesToolsDirs: [],
  home: '/home/u',
  hostname: 'h',
  memoryBytes: 2 ** 34,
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
    fs.writeFileSync(path.join(dir, USER_DEVICE_SETTINGS_FILE), JSON.stringify({ deviceId: 'device-aaaa-1111', mode: 'off' }))

    const api = registerUserDeviceIpc({ findOnPath: () => null, hermesHome: dir, host, rememberLog: () => undefined })
    const call = (channel: string, ...args: unknown[]) => electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)
    const authorize = { device_id: 'device-aaaa-1111', session_id: 's1', summary: 'ls', tool: 'terminal' }

    // The settings path is now a directory: writing the file fails.
    fs.rmSync(path.join(dir, USER_DEVICE_SETTINGS_FILE))
    fs.mkdirSync(path.join(dir, USER_DEVICE_SETTINGS_FILE))

    const agent = { connectionId: 'spark', profile: 'coder' }

    expect(() => call('set-mode', agent, 'off')).toThrow()
    expect(call('state')).toMatchObject({ agents: {} })
    expect(call('authorize', authorize, agent)).toEqual({ ok: true, result: { denied: true, reason: 'not allowed yet' } })
    expect(call('authorize', authorize, agent, true)).toMatchObject({ ok: true, result: { scope: 'session' } })

    api.dispose()
  })
})

describe('hermes:user-device:set-may-ask', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'user-device-may-ask-'))
  const DEVICE = 'device-dddd-4444'
  const file = path.join(dir, USER_DEVICE_SETTINGS_FILE)

  afterAll(() => fs.rmSync(dir, { force: true, recursive: true }))

  it('is saved, survives later saves and a restart, and refuses agents that were only asked', async () => {
    electron.userData = dir
    fs.writeFileSync(file, JSON.stringify({ deviceId: DEVICE }))

    const start = () =>
      registerUserDeviceIpc({ findOnPath: () => null, hermesHome: dir, host, rememberLog: () => undefined })
    const api = start()
    const call = (channel: string, ...args: unknown[]) => electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)
    const agent = (profile: string) => ({ connectionId: 'spark', profile })
    const authorize = (profile: string) =>
      call('authorize', { device_id: DEVICE, profile, session_id: 's1', summary: 'ls', tool: 'terminal' }, agent(profile), true)

    expect(call('state')).toMatchObject({ mayAsk: true })
    call('set-mode', agent('coder'), 'on')

    // Allowed on its card, nothing saved: this chat's grant ends with the switch.
    const { result } = authorize('asked') as { result: { grant: string } }
    const exec = () =>
      call('exec', { command: 'true', device_id: DEVICE, exec_id: 'x', grant: result.grant, profile: 'asked', session_id: 's1' }, agent('asked'))

    expect(call('set-may-ask', false)).toMatchObject({ mayAsk: false })
    expect(await exec()).toMatchObject({ code: 4403, ok: false })
    expect(authorize('asked')).toEqual({ ok: true, result: { denied: true, reason: 'off' } })
    expect(authorize('coder')).toMatchObject({ ok: true, result: { scope: 'session' } })

    // A later save of another setting keeps it.
    call('set-mode', agent('other'), 'on')
    expect(JSON.parse(fs.readFileSync(file, 'utf8'))).toMatchObject({ mayAsk: false })
    // Anything but a boolean changes nothing.
    expect(call('set-may-ask', 'yes')).toMatchObject({ mayAsk: false })

    api.dispose()
    const restarted = start()

    expect(call('state')).toMatchObject({ mayAsk: false })
    expect(authorize('asked')).toEqual({ ok: true, result: { denied: true, reason: 'off' } })
    expect(authorize('other')).toMatchObject({ ok: true, result: { scope: 'session' } })

    expect(call('set-may-ask', true)).toMatchObject({ mayAsk: true })
    expect(JSON.parse(fs.readFileSync(file, 'utf8'))).not.toHaveProperty('mayAsk')
    expect(authorize('asked')).toMatchObject({ ok: true, result: { scope: 'session' } })
    restarted.dispose()
  })

  it('stays off when the file lost its device id, as the saved answers next to it do', () => {
    const noId = fs.mkdtempSync(path.join(dir, 'no-id-'))

    electron.userData = noId
    fs.writeFileSync(
      path.join(noId, USER_DEVICE_SETTINGS_FILE),
      JSON.stringify({ agents: { [JSON.stringify(['spark', 'coder'])]: 'on' }, mayAsk: false })
    )

    const api = registerUserDeviceIpc({ findOnPath: () => null, hermesHome: noId, host, rememberLog: () => undefined })
    const call = (channel: string, ...args: unknown[]) => electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)

    expect(call('state')).toMatchObject({ agents: { [JSON.stringify(['spark', 'coder'])]: 'on' }, mayAsk: false })
    expect(JSON.parse(fs.readFileSync(path.join(noId, USER_DEVICE_SETTINGS_FILE), 'utf8'))).toMatchObject({ mayAsk: false })
    api.dispose()
  })

  it('a save that fails leaves agents able to ask, as the renderer still shows', () => {
    const broken = fs.mkdtempSync(path.join(dir, 'broken-'))

    electron.userData = broken
    fs.writeFileSync(path.join(broken, USER_DEVICE_SETTINGS_FILE), JSON.stringify({ deviceId: DEVICE }))

    const api = registerUserDeviceIpc({ findOnPath: () => null, hermesHome: broken, host, rememberLog: () => undefined })
    const call = (channel: string, ...args: unknown[]) => electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)

    fs.rmSync(path.join(broken, USER_DEVICE_SETTINGS_FILE))
    fs.mkdirSync(path.join(broken, USER_DEVICE_SETTINGS_FILE))

    expect(() => call('set-may-ask', false)).toThrow()
    expect(call('state')).toMatchObject({ mayAsk: true })
    api.dispose()
  })

  it('a window that cannot be told still leaves one answer: saved, enforced and reported off', () => {
    const closing = fs.mkdtempSync(path.join(dir, 'closing-'))
    const file = path.join(closing, USER_DEVICE_SETTINGS_FILE)

    electron.userData = closing
    fs.writeFileSync(file, JSON.stringify({ deviceId: DEVICE }))

    const api = registerUserDeviceIpc({ findOnPath: () => null, hermesHome: closing, host, rememberLog: () => undefined })
    const call = (channel: string, ...args: unknown[]) => electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)
    const send = () => {
      throw new Error('window is closing')
    }

    electron.windows = [{ isDestroyed: () => false, webContents: { isDestroyed: () => false, send } }]

    try {
      expect(() => call('set-may-ask', false)).toThrow('window is closing')
    } finally {
      electron.windows = []
    }

    expect(call('state')).toMatchObject({ mayAsk: false })
    call('set-mode', { connectionId: 'spark', profile: 'coder' }, 'on')
    expect(JSON.parse(fs.readFileSync(file, 'utf8'))).toMatchObject({ mayAsk: false })
    api.dispose()
  })

  it('does nothing in Light, which never asks', () => {
    const lite = fs.mkdtempSync(path.join(dir, 'lite-'))

    electron.userData = lite
    electron.light = true

    try {
      const rememberLog = vi.fn()
      const api = registerUserDeviceIpc({ findOnPath: () => null, hermesHome: lite, host, rememberLog })
      const call = (channel: string, ...args: unknown[]) => electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)

      expect(call('set-may-ask', false)).not.toHaveProperty('mayAsk')
      expect(rememberLog).not.toHaveBeenCalled()
      expect(JSON.parse(fs.readFileSync(path.join(lite, LIGHT_USER_DEVICE_SETTINGS_FILE), 'utf8'))).not.toHaveProperty('mayAsk')
      api.dispose()
    } finally {
      electron.light = false
    }
  })
})

describe('an older build\'s saved settings', () => {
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

    const start = () =>
      registerUserDeviceIpc({ findOnPath: () => null, hermesHome: dir, host, rememberLog: () => undefined })
    const api = start()
    const call = (channel: string, ...args: unknown[]) => electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)
    const authorize = (profile: string) =>
      call('authorize', { device_id: 'device-cccc-3333', profile, session_id: 's1', summary: 'ls', tool: 'terminal' }, {
        connectionId: 'spark',
        profile
      })

    expect(call('state')).toEqual(expect.objectContaining({ defaultMode: 'unset', agents: { [key('quiet')]: 'off' } }))
    expect(authorize('asker')).toEqual({ ok: true, result: { denied: true, reason: 'not allowed yet' } })
    expect(authorize('always')).toEqual({ ok: true, result: { denied: true, reason: 'not allowed yet' } })
    expect(authorize('quiet')).toEqual({ ok: true, result: { denied: true, reason: 'off' } })

    call('set-mode', { connectionId: 'spark', profile: 'always' }, 'on')
    api.dispose()
    const restarted = start()

    expect(authorize('always')).toMatchObject({ ok: true, result: { scope: 'session' } })
    expect(authorize('quiet')).toEqual({ ok: true, result: { denied: true, reason: 'off' } })
    expect(authorize('asker')).toEqual({ ok: true, result: { denied: true, reason: 'not allowed yet' } })
    restarted.dispose()
  })
})

describe('Lite device consent', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'user-device-lite-'))

  afterAll(() => {
    electron.light = false
    fs.rmSync(dir, { force: true, recursive: true })
  })

  it('finds a downloaded tool, and stops offering it as soon as it is removed', async () => {
    electron.userData = path.join(dir, 'tools')
    electron.light = true
    vi.stubEnv('LOCALAPPDATA', '')
    const folder = path.join(electron.userData, 'light-tools', 'cua-driver-0.0.1')
    fs.mkdirSync(folder, { recursive: true })
    fs.writeFileSync(path.join(folder, 'cua-driver'), '')
    const api = registerUserDeviceIpc({
      findOnPath: () => null,
      hermesHome: electron.userData,
      rememberLog: () => undefined
    })
    const state = () => electron.handlers.get('hermes:user-device:state')!() as UserDeviceState
    const sender = { mainFrame: {} }

    try {
      expect(state().descriptor.computer_use).toBe(true)
      await electron.handlers.get('hermes:light-tools')!({ sender, senderFrame: sender.mainFrame }, 'remove')
      expect(state().descriptor.computer_use).toBe(false)
      expect(fs.existsSync(folder)).toBe(false)
    } finally {
      api.dispose()
      vi.unstubAllEnvs()
    }
  })

  it('readies the Git this build carries when access is turned on, and once per run while it stays on', () => {
    electron.userData = path.join(dir, 'unpack')
    electron.light = true
    fs.mkdirSync(electron.userData)
    const unpack = vi.spyOn(LightTools.prototype, 'unpackBundled').mockResolvedValue(true)
    const agent = { connectionId: 'spark', profile: 'coder' }
    const row = { id: 'spark', kind: 'remote' as const, label: 'Spark', url: 'https://spark.test' }
    const start = () =>
      registerUserDeviceIpc({
        findOnPath: () => null,
        hermesHome: electron.userData,
        readConnections: () => [row],
        rememberLog: () => undefined
      })
    const call = (channel: string, ...args: unknown[]) =>
      electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)

    let api = start()
    call('state')
    expect(unpack).not.toHaveBeenCalled()
    call('set-mode', agent, 'on', deviceTarget(row))
    call('state')
    expect(unpack).toHaveBeenCalledOnce()
    api.dispose()

    unpack.mockClear()
    api = start()
    call('state')
    call('state')
    expect(unpack).toHaveBeenCalledOnce()
    call('set-mode', agent, 'off')
    expect(unpack).toHaveBeenCalledOnce()
    api.dispose()
    unpack.mockRestore()
  })

  it('asks for a refresh instead of opting in a replacement gateway under the displayed id', async () => {
    electron.userData = path.join(dir, 'repointed')
    electron.light = true
    await import('../preload')
    const desktop = electron.exposeInMainWorld.mock.calls.find(([name]) => name === 'hermesDesktop')![1]
    const bridge: UserDeviceBridge = desktop.userDevice
    const agent = { connectionId: 'spark', profile: 'coder' }
    const row = {
      id: 'spark',
      kind: 'remote' as const,
      label: 'Spark',
      url: 'https://spark.test',
      cloudAccountId: 'team',
      cloudMachineId: 'first'
    }
    const api = registerUserDeviceIpc({
      findOnPath: () => null,
      hermesHome: electron.userData,
      host,
      readConnections: () => [row],
      rememberLog: () => undefined
    })
    const file = path.join(electron.userData, LIGHT_USER_DEVICE_SETTINGS_FILE)
    const before = fs.readFileSync(file, 'utf8')
    const displayed = deviceTarget(row)

    try {
      row.url = 'https://replacement.test'
      await expect(bridge.setMode(agent, 'on', displayed)).rejects.toThrow(/refresh/i)
      row.url = 'https://spark.test'
      row.cloudMachineId = 'second'
      await expect(bridge.setMode(agent, 'on', displayed)).rejects.toThrow(/refresh/i)
      await expect(bridge.setMode(agent, 'on')).rejects.toThrow(/refresh/i)
      expect(await bridge.state()).toMatchObject({ agents: {} })
      expect(fs.readFileSync(file, 'utf8')).toBe(before)

      const enabled = await bridge.setMode(agent, 'on', deviceTarget(row))
      const params = {
        device_id: enabled.descriptor.device_id,
        profile: 'coder',
        session_id: 's1',
        summary: 'ls',
        tool: 'terminal'
      }

      expect(enabled).toMatchObject({ agents: { '["spark","coder"]': 'on' } })
      expect(await bridge.authorize(params, agent)).toMatchObject({ ok: true, result: { scope: 'session' } })
      row.url = 'https://replacement.test'
      expect(await bridge.authorize(params, agent, true)).toEqual({ ok: true, result: { denied: true, reason: 'off' } })
    } finally {
      api.dispose()
    }
  })

  it('revokes consent when automatic Portal rediscovery replaces the agent without editing the saved row', async () => {
    electron.userData = path.join(dir, 'rediscovery')
    electron.light = true
    const disk = memoryIo()
    const agent = { connectionId: 'spark', profile: 'coder' }
    const row = { id: 'spark', kind: 'cloud' as const, label: 'Spark', url: AGENT_URL, portalAgentId: 'first' }
    const start = (portal: ReturnType<typeof createCloudAgentRegistry>) =>
      registerUserDeviceIpc({
        findOnPath: () => null,
        hermesHome: electron.userData,
        host,
        portal,
        readConnections: () => [row],
        rememberLog: () => undefined
      })
    const call = (channel: string, ...args: unknown[]) =>
      electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)
    const enable = () => call('set-mode', agent, 'on', deviceTarget(row))
    const first = createCloudAgentRegistry(disk.io, normalizeRemoteBaseUrl)

    first.replaceAll({ [normalizeRemoteBaseUrl(AGENT_URL)]: { agentId: 'first', confirmedAt: 1 } })
    const initial = start(first)

    expect(enable()).toMatchObject({ agents: { '["spark","coder"]': 'on' } })
    initial.dispose()

    const registry = createCloudAgentRegistry(disk.io, normalizeRemoteBaseUrl)
    const auth = createCloudAgentAuth({
      normalizeBaseUrl: normalizeRemoteBaseUrl,
      registry,
      nowMs: () => CLOUD_BINDING_MAX_AGE_MS + 2,
      discoverAgents: async () => [{ id: 'second', dashboardUrl: AGENT_URL }],
      exchangeForAgent: vi.fn(),
      storeAgentTokens: vi.fn(),
      clearAgentTokens: vi.fn(),
      listStoredTokenUrls: () => [],
      loadStoredTokens: () => null,
      clearPortalSession: vi.fn()
    })
    const restarted = start(registry)

    try {
      expect(call('state')).toMatchObject({ agents: { '["spark","coder"]': 'on' } })
      await expect(auth.confirmedAgentIdFor(AGENT_URL)).resolves.toBe('second')
      // Revoked on discovery itself, before any subsequent IPC or explicit selection.
      const file = path.join(electron.userData, LIGHT_USER_DEVICE_SETTINGS_FILE)

      expect(JSON.parse(fs.readFileSync(file, 'utf8')).agents).toEqual({})
      expect(enable).toThrow(/pick|select/i)
      row.portalAgentId = 'second'
      expect(call('state')).toMatchObject({ agents: {} })
      expect(enable()).toMatchObject({ agents: { '["spark","coder"]': 'on' } })
    } finally {
      restarted.dispose()
    }
  })

  it('persists only explicit opt-ins and revokes a running command and its grant immediately', async () => {
    electron.userData = dir
    electron.light = true
    const agent = { connectionId: 'spark', profile: 'coder' }
    const legacy = JSON.stringify({
      agents: { '["spark","coder"]': 'always', '["spark","other"]': 'on' },
      deviceId: 'device-full'
    })
    const full = path.join(dir, USER_DEVICE_SETTINGS_FILE)

    fs.writeFileSync(full, legacy)
    const row = { id: 'spark', kind: 'remote' as const, label: 'Spark', url: 'https://spark.test' }
    const displayed = deviceTarget(row)
    const start = () =>
      registerUserDeviceIpc({
        findOnPath: () => null,
        hermesHome: dir,
        host: () => ({ ...host(), home: dir }),
        readConnections: () => [row],
        rememberLog: () => undefined
      })
    let api = start()
    const call = (channel: string, ...args: unknown[]) =>
      electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)
    const {
      descriptor: { device_id }
    } = call('state') as { descriptor: { device_id: string } }
    const params = { device_id, session_id: 'chat', summary: 'ls', tool: 'terminal' }
    const authorize = (profile: null | string, connectionId: null | string = 'spark') =>
      call('authorize', { ...params, profile }, { ...agent, connectionId })
    const denied = { ok: true, result: { denied: true, reason: 'off' } }

    expect(authorize('coder')).toEqual(denied)
    expect(authorize('other')).toEqual(denied)
    expect(call('authorize', { ...params, profile: 'coder' }, agent, true)).toEqual(denied)
    expect(call('set-mode', agent, 'on', displayed)).toMatchObject({
      defaultMode: 'off',
      agents: { '["spark","coder"]': 'on' }
    })
    api.dispose()
    api = start()
    expect(authorize('sibling')).toEqual(denied)
    expect(call('authorize', { ...params, profile: 'sibling' }, agent, true)).toEqual(denied)
    expect(authorize('coder', 'other')).toEqual(denied)
    expect(authorize(null)).toEqual(denied)
    expect(() => call('set-mode', { ...agent, connectionId: null }, 'on', displayed)).toThrow(/refresh/i)
    expect(authorize('coder', null)).toEqual(denied)
    const {
      result: { grant }
    } = authorize('coder') as { result: { grant: string } }
    const exec = (command: string) =>
      call('exec', { ...params, command, exec_id: command, grant, profile: 'coder' }, agent)
    const running = exec('sleep 30')

    expect(call('set-mode', agent, 'off')).toMatchObject({ agents: {} })
    expect(await running).toMatchObject({ ok: true, result: { exit_code: 130 } })
    expect(authorize('coder')).toEqual(denied)
    call('set-mode', agent, 'on', displayed)
    expect(await exec('echo after')).toMatchObject({ ok: false, code: 4403 })
    evictConnectionCaches('spark')
    api.dispose()
    api = start()
    expect(authorize('coder')).toEqual(denied)
    expect(fs.readFileSync(full, 'utf8')).toBe(legacy)

    // Another writer can repoint a saved id while Lite is closed, without a live eviction.
    call('set-mode', agent, 'on', displayed)
    api.dispose()
    row.url = 'https://another.test'
    api = start()
    expect(call('state')).toEqual(expect.objectContaining({ agents: {} }))
    expect(authorize('coder')).toEqual(denied)
    expect(() => call('set-mode', { ...agent, connectionId: 'gone' }, 'on', displayed)).toThrow(/refresh/i)
    expect(call('state')).toMatchObject({ agents: {} })

    // An invalidated grant must not come back if the old endpoint returns later.
    api.dispose()
    row.url = 'https://spark.test'
    api = start()
    expect(authorize('coder')).toEqual(denied)

    // Revocation still takes effect in memory if the disk becomes unwritable.
    call('set-mode', agent, 'on', displayed)
    const file = path.join(dir, LIGHT_USER_DEVICE_SETTINGS_FILE)

    fs.rmSync(file)
    fs.mkdirSync(file)
    expect(() => call('set-mode', agent, 'off')).toThrow()
    expect(authorize('coder')).toEqual(denied)
    api.dispose()
  })

  it('still cancels a running command and releases a grant when the connections store is unreadable', async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'user-device-unreadable-'))
    const row = { id: 'spark', kind: 'remote' as const, label: 'Spark', url: 'https://spark.test' }
    let readable = true
    electron.userData = tmp
    electron.light = true
    const api = registerUserDeviceIpc({
      findOnPath: () => null,
      hermesHome: tmp,
      host: () => ({ ...host(), home: tmp }),
      readConnections: () => {
        if (!readable) {
          throw new Error('gateway connections store is unreadable')
        }

        return [row]
      },
      rememberLog: () => undefined
    })

    try {
      const call = (channel: string, ...args: unknown[]) =>
        electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)
      const agent = { connectionId: 'spark', profile: 'coder' }
      const {
        descriptor: { device_id }
      } = call('state') as { descriptor: { device_id: string } }

      call('set-mode', agent, 'on', deviceTarget(row))
      const {
        result: { grant }
      } = call('authorize', { device_id, profile: 'coder', session_id: 'chat' }, agent) as { result: { grant: string } }
      const running = call(
        'exec',
        { command: 'sleep 30', device_id, exec_id: 'e1', grant, profile: 'coder', session_id: 'chat' },
        agent
      )

      readable = false
      expect(() => call('authorize', { device_id, profile: 'coder', session_id: 'chat2' }, agent)).toThrow(/unreadable/)
      expect(() =>
        call(
          'exec',
          { command: 'echo x', device_id, exec_id: 'e2', grant, profile: 'coder', session_id: 'chat' },
          agent
        )
      ).toThrow(/unreadable/)
      expect(call('cancel', { device_id, exec_id: 'e1', profile: 'coder', session_id: 'chat' }, agent)).toEqual({
        ok: true,
        result: { cancelled: true }
      })
      expect(await running).toMatchObject({
        ok: true,
        result: { output: expect.stringContaining('[Command cancelled]') }
      })
      expect(call('release', { device_id, grant, profile: 'coder', session_id: 'chat' }, agent)).toEqual({
        ok: true,
        result: { released: true }
      })
      readable = true
      expect(
        await call(
          'exec',
          { command: 'echo after', device_id, exec_id: 'e3', grant, profile: 'coder', session_id: 'chat' },
          agent
        )
      ).toMatchObject({ code: 4403, ok: false })
    } finally {
      api.dispose()
      fs.rmSync(tmp, { force: true, recursive: true })
    }
  })
})

describe('a removed connection', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'user-device-evict-'))
  const DEVICE = 'device-bbbb-2222'

  afterAll(() => fs.rmSync(dir, { force: true, recursive: true }))

  it("ends an On agent's chat grant and running command: no saved setting is needed to revoke it", async () => {
    electron.userData = dir
    fs.writeFileSync(path.join(dir, USER_DEVICE_SETTINGS_FILE), JSON.stringify({ deviceId: DEVICE }))

    const api = registerUserDeviceIpc({
      findOnPath: () => null,
      hermesHome: dir,
      host: () => ({ ...host(), home: dir }),
      rememberLog: () => undefined
    })

    const call = (channel: string, ...args: unknown[]) => electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)
    const agent = { connectionId: 'spark', profile: 'coder' }
    const exec = (grant: string, command: string) =>
      call('exec', { command, device_id: DEVICE, exec_id: command, grant, profile: 'coder', session_id: 's1' }, agent)

    // Allowed on its first-use card (nothing saved for it): the chat's grant.
    const authorize = { device_id: DEVICE, profile: 'coder', session_id: 's1', summary: 'sleep', tool: 'terminal' }
    const { result } = call('authorize', authorize, agent, true) as { result: { grant: string } }
    const running = exec(result.grant, 'sleep 30')

    evictConnectionCaches('spark')

    expect(await running).toMatchObject({ ok: true, result: { output: expect.stringContaining('[Command cancelled]') } })
    expect(await exec(result.grant, 'echo after')).toMatchObject({ code: 4403, ok: false })

    api.dispose()
  })
})
