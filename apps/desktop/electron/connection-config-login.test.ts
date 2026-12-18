import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterAll, beforeAll, expect, it, vi } from 'vitest'

import type * as GatewayStore from './gateway-connections-store'

const home = mkdtempSync(join(tmpdir(), 'window-config-'))
type Handler = (event: unknown, input?: unknown) => Promise<{ remoteOauthConnected: boolean }>
const handlers = new Map<string, Handler>()
const load = vi.fn()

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
vi.mock('./native-token-store', () => ({ createNativeTokenCache: () => ({ load }) }))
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
    isReady: () => false,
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
  session: { fromPartition: () => null },
  BrowserWindow: {},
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
