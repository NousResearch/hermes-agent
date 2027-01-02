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
  lacksTool: false,
  light: false,
  userData: ''
}))

vi.mock('../install-stamp', () => ({ isLightVariant: () => electron.light }))

// Keep each command pending until the real authority cancels it. IPC tests run without packaged helpers.
vi.mock('./executor', () => ({
  lacksTool: async () => electron.lacksTool,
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
  BrowserWindow: { fromWebContents: (webContents: unknown) => ({ webContents }), getAllWindows: () => [] },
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
import type { ConnectionRegistry } from '../connection-registry'
import { LightTools } from '../light-tools'

import type { DescriptorHost } from './descriptor'
import { deviceExecEnv, registerUserDeviceIpc } from './ipc'
import { deviceTarget, dialedRoute, dialedSource, LIGHT_USER_DEVICE_SETTINGS_FILE, USER_DEVICE_SETTINGS_FILE } from './settings'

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
      false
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

    expect(call('state')).toEqual(expect.objectContaining({ agents: { [key('quiet')]: 'off' } }))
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

describe('full Desktop’s tools for remote agents', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'user-device-full-'))

  afterAll(() => {
    Reflect.deleteProperty(process, 'resourcesPath')
    fs.rmSync(dir, { force: true, recursive: true })
  })

  it.each([false, true])('an allowed agent waits for them only on a computer that lacks some (%s)', async lacksTool => {
    electron.userData = path.join(dir, String(lacksTool))
    electron.lacksTool = lacksTool
    const bundled = path.join(electron.userData, 'resources', 'device-tools')
    fs.mkdirSync(bundled, { recursive: true })
    fs.writeFileSync(path.join(bundled, 'toolkit.json'), JSON.stringify({ id: '0123456789abcdef' }))
    Object.defineProperty(process, 'resourcesPath', { configurable: true, value: path.dirname(bundled) })
    vi.stubEnv('LOCALAPPDATA', '')
    const api = registerUserDeviceIpc({ findOnPath: () => null, hermesHome: dir, host, rememberLog: () => undefined })
    const call = (channel: string, ...args: unknown[]) => electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)
    const sender = { mainFrame: {} }
    const row = (action: string) =>
      electron.handlers.get('hermes:light-tools')!({ sender, senderFrame: sender.mainFrame }, action)
    const agent = { connectionId: 'spark', profile: 'coder' }
    const { descriptor } = call('state') as UserDeviceState
    const params = { device_id: descriptor.device_id, profile: 'coder', session_id: 's1', summary: 'ls', tool: 'terminal' }
    const placed = path.join(electron.userData, 'device-tools', 'toolkit-0123456789abcdef')

    try {
      // Looking and being refused copy nothing.
      expect(descriptor.computer_use).toBe(false)
      expect(await row('state')).toMatchObject({ status: lacksTool ? 'missing' : 'none' })
      expect(call('authorize', params, agent)).toMatchObject({ result: { denied: true } })
      expect(fs.existsSync(placed)).toBe(false)

      expect(await call('authorize', params, agent, true)).toMatchObject({ ok: true, result: { scope: 'session' } })
      expect(fs.existsSync(placed)).toBe(lacksTool)
      await row('remove')
      expect(await call('authorize', { ...params, session_id: 's2' }, agent)).toMatchObject({ ok: true })
      expect(fs.existsSync(placed)).toBe(false)
    } finally {
      api.dispose()
      vi.unstubAllEnvs()
    }
  })
})

describe('Lite device consent', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'user-device-lite-'))

  afterAll(() => {
    electron.light = false
    fs.rmSync(dir, { force: true, recursive: true })
  })

  it('finds the tools it put in place, and stops offering them as soon as they are removed', async () => {
    electron.userData = path.join(dir, 'tools')
    electron.light = true
    vi.stubEnv('LOCALAPPDATA', '')
    const folder = path.join(electron.userData, 'light-tools', 'toolkit-1')
    fs.mkdirSync(path.join(folder, 'cua-driver-0.0.1'), { recursive: true })
    fs.writeFileSync(path.join(folder, 'cua-driver-0.0.1', 'cua-driver'), '')
    fs.writeFileSync(path.join(folder, 'toolkit.json'), '{}')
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
      const dialed = { ...agent, target: deviceTarget(row) }

      expect(await bridge.authorize(params, dialed)).toMatchObject({ ok: true, result: { scope: 'session' } })
      row.url = 'https://replacement.test'
      // The replacement was never answered for, and a consent claimed for it is not one main saved.
      expect(await bridge.authorize(params, { ...agent, target: deviceTarget(row) }, true)).toEqual({
        ok: true,
        result: { denied: true, reason: 'not allowed yet' }
      })

      // Allowed on the replacement: a chat still on the first gateway's socket gets none of it.
      await bridge.setMode(agent, 'on', deviceTarget(row))
      const moved = { code: 4403, message: expect.stringMatching(/connection changed/i), ok: false }

      expect(await bridge.authorize(params, dialed)).toEqual(moved)
      expect(await bridge.authorize(params, agent)).toEqual(moved)
      const allowed = await bridge.authorize(params, { ...agent, target: deviceTarget(row) })
      const grant = allowed.ok && allowed.result.grant ? allowed.result.grant : ''

      expect(grant).not.toBe('')
      expect(
        await bridge.exec({ command: 'ls', cwd: '/', exec_id: 'e1', grant, timeout_s: 5, ...params }, dialed)
      ).toEqual(moved)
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

  it('asks each agent once, binds Allow to its gateway, and revokes a running command and its grant immediately', async () => {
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
    let rows = [row]
    const displayed = deviceTarget(row)
    const start = () =>
      registerUserDeviceIpc({
        findOnPath: () => null,
        hermesHome: dir,
        host: () => ({ ...host(), home: dir }),
        readConnections: () => rows,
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
      call('authorize', { ...params, profile }, { ...agent, connectionId, target: deviceTarget(row) })
    const denied = { ok: true, result: { denied: true, reason: 'off' } }
    const unasked = { ok: true, result: { denied: true, reason: 'not allowed yet' } }
    const dialed = { ...agent, target: displayed }

    // Full Desktop's answers are its own.
    expect(authorize('coder')).toEqual(unasked)
    expect(authorize('other')).toEqual(unasked)
    expect(call('authorize', { ...params, profile: 'coder' }, dialed, true)).toEqual(unasked)
    expect(call('set-mode', agent, 'on', displayed)).toMatchObject({
      boundToGateway: true,
      agents: { '["spark","coder"]': 'on' }
    })
    api.dispose()
    api = start()
    expect(authorize('sibling')).toEqual(unasked)
    expect(call('authorize', { ...params, profile: 'sibling' }, dialed, true)).toEqual(unasked)
    expect(authorize('coder', 'other')).toMatchObject({ code: 4403, ok: false })
    expect(authorize(null)).toEqual(unasked)
    // An older gateway names no agent: its card is answered for that chat.
    expect(call('authorize', { ...params, profile: null }, dialed, true)).toMatchObject({ result: { scope: 'session' } })
    expect(() => call('set-mode', { ...agent, connectionId: null }, 'on', displayed)).toThrow(/refresh/i)
    expect(authorize('coder', null)).toEqual(unasked)
    const {
      result: { grant }
    } = authorize('coder') as { result: { grant: string } }
    const exec = (command: string) =>
      call('exec', { ...params, command, exec_id: command, grant, profile: 'coder' }, dialed)
    const running = exec('sleep 30')

    expect(call('set-mode', agent, 'off')).toMatchObject({ agents: { '["spark","coder"]': 'off' } })
    expect(await running).toMatchObject({ ok: true, result: { exit_code: 130 } })
    expect(authorize('coder')).toEqual(denied)
    call('set-mode', agent, 'on', displayed)
    expect(await exec('echo after')).toMatchObject({ ok: false, code: 4403 })

    // Edited while the app is open: the Allow goes at once, and a no stays a no. Removed: both go.
    call('set-mode', { ...agent, profile: 'quiet' }, 'off')
    evictConnectionCaches('spark')
    expect((call('state') as UserDeviceState).agents).toEqual({ '["spark","quiet"]': 'off' })
    rows = []
    evictConnectionCaches('spark')
    expect((call('state') as UserDeviceState).agents).toEqual({})
    rows = [row]
    api.dispose()
    api = start()
    expect(authorize('coder')).toEqual(unasked)
    expect(fs.readFileSync(full, 'utf8')).toBe(legacy)

    // Removed while Lite was closed: the no goes too, or a new gateway given the same id would inherit it.
    call('set-mode', { ...agent, profile: 'quiet' }, 'off')
    api.dispose()
    rows = []
    api = start()
    expect((call('state') as UserDeviceState).agents).toEqual({})
    rows = [row]
    expect(authorize('quiet')).toEqual(unasked)

    // Another writer can repoint a saved id while Lite is closed, without a live eviction.
    // The Allow goes; a sibling's Off, which gives nothing away, stays.
    const quiet = { '["spark","quiet"]': 'off' }

    call('set-mode', agent, 'on', displayed)
    call('set-mode', { ...agent, profile: 'quiet' }, 'off')
    api.dispose()
    row.url = 'https://another.test'
    api = start()
    expect(call('state')).toEqual(expect.objectContaining({ agents: quiet }))
    expect(authorize('coder')).toEqual(unasked)
    expect(authorize('quiet')).toEqual(denied)
    expect(() => call('set-mode', { ...agent, connectionId: 'gone' }, 'on', displayed)).toThrow(/refresh/i)
    expect((call('state') as UserDeviceState).agents).toEqual(quiet)

    // An invalidated grant must not come back if the old endpoint returns later.
    api.dispose()
    row.url = 'https://spark.test'
    api = start()
    expect(authorize('coder')).toEqual(unasked)

    // Revocation still takes effect in memory if the disk becomes unwritable.
    call('set-mode', agent, 'on', displayed)
    const file = path.join(dir, LIGHT_USER_DEVICE_SETTINGS_FILE)

    fs.rmSync(file)
    fs.mkdirSync(file)
    expect(() => call('set-mode', agent, 'off')).toThrow()
    expect(authorize('coder')).toEqual(denied)
    api.dispose()
  })

  it('offers the Git it still has packed, and holds an allowed agent until it is unpacked', async () => {
    electron.userData = path.join(dir, 'packed')
    electron.light = true
    fs.mkdirSync(electron.userData)
    const bash = 'C:\\light-tools\\git-2.0\\bin\\bash.exe'
    const row = { id: 'spark', kind: 'remote' as const, label: 'Spark', url: 'https://spark.test' }
    const agent = { connectionId: 'spark', profile: 'coder', target: deviceTarget(row) }
    let job = Promise.withResolvers<boolean>()
    const git = { gaveUp: false, settling: false, shell: bash }
    let left: null | typeof git = git
    const packed = vi.spyOn(LightTools.prototype, 'packedGit').mockImplementation(() => left)
    const unpack = vi.spyOn(LightTools.prototype, 'unpackBundled').mockImplementation(() => job.promise)
    const api = registerUserDeviceIpc({
      findOnPath: () => null,
      hermesHome: electron.userData,
      host: () => ({ ...host(), exists: () => false }),
      readConnections: () => [row],
      rememberLog: () => undefined
    })
    const call = (channel: string, ...args: unknown[]) =>
      electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)

    try {
      const { descriptor } = call('state') as UserDeviceState
      const params = { device_id: descriptor.device_id, profile: 'coder', session_id: 's1', summary: 'ls', tool: 'terminal' }

      expect(descriptor).toMatchObject({ shell: bash, shell_available: true })
      // Asking costs nothing: only an allowed agent unpacks it.
      expect(call('authorize', params, agent)).toMatchObject({ result: { denied: true } })
      expect(unpack).not.toHaveBeenCalled()

      call('set-mode', agent, 'on', deviceTarget(row))
      const held = Promise.resolve(call('authorize', params, agent, true))

      await expect(Promise.race([held, Promise.resolve('waiting')])).resolves.toBe('waiting')
      // Cancelled or failed: no grant, and the waiting agent does not start it over.
      git.gaveUp = true
      job.resolve(false)
      await expect(held).resolves.toMatchObject({ code: 4500, ok: false })
      // One that asks only after the try ended is told the same: no grant, and no new try.
      const tries = unpack.mock.calls.length
      expect(call('authorize', params, agent)).toMatchObject({ code: 4500, ok: false })
      expect(unpack).toHaveBeenCalledTimes(tries)

      // Where Allow is not saved, it is the user's only way to ask for another try.
      job = Promise.withResolvers<boolean>()
      const unsaved = Promise.resolve(call('authorize', params, { connectionId: null }, true))
      left = null
      job.resolve(true)
      await expect(unsaved).resolves.toMatchObject({ ok: true, result: { scope: 'session' } })
      expect(unpack).toHaveBeenCalledTimes(tries + 1)
    } finally {
      api.dispose()
      packed.mockRestore()
      unpack.mockRestore()
    }
  })

  it('holds an allowed agent while an older Git is being replaced, whose shell may already be gone', async () => {
    electron.userData = path.join(dir, 'replacing')
    electron.light = true
    fs.mkdirSync(electron.userData)
    const row = { id: 'spark', kind: 'remote' as const, label: 'Spark', url: 'https://spark.test' }
    const agent = { connectionId: 'spark', profile: 'coder', target: deviceTarget(row) }
    const job = Promise.withResolvers<boolean>()
    let git: ReturnType<LightTools['packedGit']> = { gaveUp: false, settling: true, shell: 'new' }
    const packed = vi.spyOn(LightTools.prototype, 'packedGit').mockImplementation(() => git)
    const unpack = vi.spyOn(LightTools.prototype, 'unpackBundled').mockImplementation(() => job.promise)
    const api = registerUserDeviceIpc({
      findOnPath: () => null,
      hermesHome: electron.userData,
      host,
      readConnections: () => [row],
      rememberLog: () => undefined
    })
    const call = (channel: string, ...args: unknown[]) =>
      electron.handlers.get(`hermes:user-device:${channel}`)!({}, ...args)

    try {
      const { descriptor } = call('state') as UserDeviceState
      const params = { device_id: descriptor.device_id, profile: 'coder', session_id: 's1', summary: 'ls', tool: 'terminal' }

      expect(descriptor.shell_available).toBe(true) // the older one, as last looked up
      call('set-mode', agent, 'on', deviceTarget(row))
      const held = Promise.resolve(call('authorize', params, agent))

      await expect(Promise.race([held, Promise.resolve('waiting')])).resolves.toBe('waiting')
      git = null
      job.resolve(true)
      await expect(held).resolves.toMatchObject({ ok: true, result: { scope: 'session' } })
    } finally {
      api.dispose()
      packed.mockRestore()
      unpack.mockRestore()
    }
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
      const agent = { connectionId: 'spark', profile: 'coder', target: deviceTarget(row) }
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

it('only Light names the saved gateway a descriptor was dialled for, and never this computer', () => {
  const row = { id: 'spark', kind: 'remote' as const, label: 'Spark', url: 'https://spark.test' }
  const local = { id: 'local', kind: 'local' as const, label: 'This device' }
  const registry: ConnectionRegistry = {
    connections: [local, row],
    lastUsed: 'spark',
    launchMode: 'primary',
    primary: 'spark',
    version: 2
  }
  const connection = { authMode: 'token', baseUrl: row.url, mode: 'remote' as const, remoteKind: 'url' as const }
  const deviceTargetOf = { connectionId: 'spark', target: deviceTarget(row) }
  const spark = { connectionId: 'spark', deviceTarget: deviceTargetOf }

  electron.light = true
  expect(dialedSource(row)).toEqual(spark)
  expect(dialedSource(local)).toEqual({ connectionId: 'local' })
  expect(dialedRoute(registry, { connectionId: 'spark' }, connection)).toEqual({ ...connection, ...spark })
  // An address set outside the list still finds its row, and keeps that row's id with its digest: resolved again
  // after the row was pointed elsewhere, it would match none. An unknown address has neither.
  expect(dialedRoute(registry, {}, connection)).toEqual({ ...connection, deviceTarget: deviceTargetOf })
  const unknown = { ...connection, baseUrl: 'https://other.test' }
  expect(dialedRoute(registry, {}, unknown)).toEqual(unknown)
  electron.light = false
  expect(dialedSource(row)).toEqual({ connectionId: 'spark' })
  expect(dialedRoute(registry, { connectionId: 'spark' }, connection)).toEqual({ ...connection, connectionId: 'spark' })
})
