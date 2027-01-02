import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterAll, beforeAll, expect, it, vi } from 'vitest'

import type * as GatewayStore from './gateway-connections-store'

const home = mkdtempSync(join(tmpdir(), 'window-config-'))
type Handler = (event: unknown, input?: unknown, options?: unknown) => Promise<{ remoteOauthConnected: boolean }>
const handlers = new Map<string, Handler>()
const load = vi.fn()
let ready = false
const windows: {
  isDestroyed: () => boolean
  webContents: { isDestroyed: () => boolean; send: ReturnType<typeof vi.fn> }
}[] = []
const jar = {
  cookies: { get: vi.fn(), remove: vi.fn() },
  setPermissionRequestHandler: vi.fn(),
  setPermissionCheckHandler: vi.fn(),
  webRequest: new Proxy({}, { get: () => vi.fn() }),
  flushStorageData: vi.fn()
}

// Register the actual IPC handlers without opening windows, starting a backend or watching files.
vi.mock('./gateway-connections-store', async importOriginal => {
  const real = await importOriginal<typeof GatewayStore>()
  return {
    ...real,
    createDesktopGatewayConnectionsStore: (deps: Parameters<typeof real.createDesktopGatewayConnectionsStore>[0]) => ({
      ...real.createDesktopGatewayConnectionsStore(deps),
      watch: vi.fn()
    })
  }
})
vi.mock('./native-token-store', () => ({
  createNativeTokenCache: () => ({ clear: vi.fn(), forgetMemory: vi.fn(), load })
}))
vi.mock('./connection-config-apply', () => ({ applyConnectionConfigAtomically: async () => {} }))
vi.mock('electron', () => ({
  app: {
    getPath: () => home,
    getAppPath: () => home,
    getVersion: () => '1.0.0',
    getName: () => 'Hermes',
    on: vi.fn(),
    once: vi.fn(),
    setPath: vi.fn(),
    setName: vi.fn(),
    setAboutPanelOptions: vi.fn(),
    commandLine: { appendSwitch: vi.fn(), hasSwitch: () => false },
    disableHardwareAcceleration: vi.fn(),
    requestSingleInstanceLock: () => true,
    isReady: () => ready,
    whenReady: () => new Promise(() => {}),
    setAsDefaultProtocolClient: vi.fn(),
    isDefaultProtocolClient: () => true,
    setAppUserModelId: vi.fn()
  },
  ipcMain: { handle: (name: string, handler: Handler) => handlers.set(name, handler), on: vi.fn() },
  nativeTheme: {},
  Menu: { setApplicationMenu: vi.fn() },
  protocol: { registerSchemesAsPrivileged: vi.fn() },
  safeStorage: { isEncryptionAvailable: () => false },
  session: { fromPartition: () => jar },
  BrowserWindow: class {
    webContents = new Proxy({}, { get: (_target, key) => (key === 'isDestroyed' ? () => true : vi.fn()) })
    destroy = vi.fn()
    isDestroyed = () => false
    isVisible = () => true
    loadURL = async () => {}
    on = vi.fn()
    once = vi.fn()
    static getAllWindows = () => windows
  },
  globalShortcut: {},
  powerSaveBlocker: {},
  powerMonitor: {},
  screen: {},
  shell: {},
  clipboard: {},
  dialog: {},
  net: {},
  webContents: {},
  systemPreferences: {},
  crashReporter: {}
}))

const remoteUrl = 'https://config.example'
beforeAll(async () => {
  vi.stubEnv('HERMES_HOME', home)
  vi.stubEnv('HERMES_DESKTOP_USER_DATA_DIR', home)
  vi.stubEnv('HERMES_DESKTOP_REMOTE_URL', '')
  writeFileSync(
    join(home, 'connection.json'),
    JSON.stringify({ mode: 'remote', remote: { url: remoteUrl, authMode: 'oauth' } })
  )
  await import('./main')
})
afterAll(() => {
  vi.unstubAllEnvs()
  rmSync(home, { recursive: true, force: true })
})

it.each(['save', 'apply'])('%s reports the same window login as Get after a shared replacement', async action => {
  const event = { sender: { send: vi.fn() } }
  const get = () => handlers.get('hermes:connection-config:get')!(event)
  load.mockReturnValue({ loginId: 'native:A' })
  expect((await get()).remoteOauthConnected).toBe(true)
  load.mockReturnValue({ loginId: 'native:B' })
  expect((await get()).remoteOauthConnected).toBe(false)
  const saved = await handlers.get(`hermes:connection-config:${action}`)!(event, {
    mode: 'remote',
    remoteUrl,
    remoteAuthMode: 'oauth'
  })
  expect(saved.remoteOauthConnected).toBe(false)
})

it('offers retry when the cookie jar recovers after sign-out', async () => {
  const event = { sender: { send: vi.fn() } }
  const get = () => handlers.get('hermes:connection-config:get')!(event)
  const logout = () => handlers.get('hermes:connection-config:oauth-logout')!(event, remoteUrl)
  const cookie = { name: 'hermes_session_at', value: 'fixture', domain: 'config.example', path: '/', secure: true }
  ready = true
  load.mockReturnValue(null)
  jar.cookies.get.mockResolvedValue([cookie])
  jar.cookies.remove.mockImplementation(async () => {
    jar.cookies.get.mockResolvedValue([])
  })
  expect((await get()).remoteOauthConnected).toBe(true)
  jar.cookies.get.mockRejectedValue(new Error('unavailable'))
  await logout()
  expect(jar.cookies.remove).not.toHaveBeenCalled()
  jar.cookies.get.mockResolvedValue([cookie])
  expect((await get()).remoteOauthConnected).toBe(true)
  await logout()
  expect(jar.cookies.remove).toHaveBeenCalledOnce()
  expect((await get()).remoteOauthConnected).toBe(false)
})

it('a renewal leaves the refused session alone and is signed in only by a new one', async () => {
  const send = vi.fn()
  const event = { sender: { send } }
  const session = (value: string) => [
    { name: 'hermes_session_at', value, domain: 'config.example', path: '/', secure: true }
  ]
  ready = true
  load.mockReturnValue(null)
  jar.cookies.remove.mockClear()
  jar.cookies.get.mockReset().mockResolvedValue(session('refused'))
  let settled = false
  const login = handlers.get('hermes:connection-config:oauth-login')!(event, remoteUrl, { renew: true })
  void login.finally(() => {
    settled = true
  })
  // The window has polled the jar and is still waiting on the person.
  await vi.waitFor(() => expect(jar.cookies.get.mock.calls.length).toBeGreaterThan(3), { timeout: 20_000 })
  expect(settled).toBe(false)
  jar.cookies.get.mockResolvedValue(session('new'))
  await expect(login).resolves.toMatchObject({ connected: true })
  expect(jar.cookies.remove).not.toHaveBeenCalled()
  expect(send).not.toHaveBeenCalledWith('hermes:remote-logout', expect.anything())
}, 30_000)

it.each(['remote', 'cloud'])(
  'tells every window which saved %s machine a confirmed sign-in reached, and only then',
  async kind => {
    const url = `https://team-${kind}.example`
    const changes = () =>
      windows.map(win =>
        win.webContents.send.mock.calls
          .filter(([channel]) => channel === 'hermes:connections:changed')
          .map(call => call[1])
      )
    const open = () => ({ isDestroyed: () => false, webContents: { isDestroyed: () => false, send: vi.fn() } })
    const { connection: saved } = (await handlers.get('hermes:connections:save')!(
      {},
      { authMode: 'oauth', kind, label: `Team ${kind}`, url }
    )) as unknown as { connection: { id: string } }
    const signIn = (address: string) =>
      handlers.get('hermes:connection-config:oauth-login')!({ sender: { send: vi.fn() } }, address, {
        authMode: 'oauth',
        connectionId: saved.id,
        kind
      })
    ready = true
    load.mockReturnValue(null)
    windows.push(open(), open())

    try {
      const cookie = {
        domain: new URL(url).hostname,
        name: 'hermes_session_at',
        path: '/',
        secure: true,
        value: 'fixture'
      }
      jar.cookies.get.mockReset().mockResolvedValue([cookie])
      await expect(signIn('https://unsaved.example')).resolves.toMatchObject({ connected: true })
      expect(changes()).toEqual([[], []])
      await expect(signIn(url)).resolves.toMatchObject({ connected: true })
      const signedIn = [{ connectionId: saved.id, reason: 'signed-in' }]
      expect(changes()).toEqual([signedIn, signedIn])
    } finally {
      windows.length = 0
    }
  },
  30_000
)
