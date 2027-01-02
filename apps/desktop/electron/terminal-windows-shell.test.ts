import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, expect, test, vi } from 'vitest'

// The Electron surface and the native PTY are stubbed. findOnPath answers null, as
// it does on Windows for an app execution alias: fs.stat cannot follow one.
const handles = vi.hoisted(() => new Map<string, (...args: unknown[]) => unknown>())
const spawn = vi.hoisted(() => vi.fn())

vi.mock('electron', () => ({
  app: { getPath: () => process.cwd(), getVersion: () => '0.0.0-test' },
  ipcMain: {
    handle: (channel: string, listener: (...args: unknown[]) => unknown) => {
      handles.set(channel, listener)
    }
  }
}))
vi.mock('node-pty', () => ({ default: { spawn } }))

import { registerTerminalIpc } from './terminal-ipc'

let root: string
let alias: string
let powershell: string

beforeEach(() => {
  root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-windows-shell-'))
  alias = path.join(root, 'Microsoft', 'WindowsApps', 'pwsh.exe')
  powershell = path.join(root, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe')

  for (const file of [alias, powershell]) {
    fs.mkdirSync(path.dirname(file), { recursive: true })
    fs.writeFileSync(file, '', { mode: 0o755 })
  }

  vi.stubEnv('LOCALAPPDATA', root)
  vi.stubEnv('SystemRoot', root)
  vi.stubEnv('HERMES_DESKTOP_SHELL', '')
  spawn.mockReset().mockReturnValue({ kill: vi.fn(), onData: vi.fn(), onExit: vi.fn(), pid: 1, write: vi.fn() })
})

afterEach(() => {
  vi.unstubAllEnvs()
  fs.rmSync(root, { force: true, recursive: true })
})

async function openTerminal() {
  registerTerminalIpc({
    activeSshTerminalTarget: () => null,
    ensureBackend: async () => undefined,
    ensureGatewayBackend: async () => undefined,
    findOnPath: () => null,
    gatewayTarget: () => 'local',
    getSshConnectionState: () => undefined,
    isWindows: true,
    rememberLog: () => {},
    sshBinary: () => 'ssh'
  })

  const sender = { id: 7, isDestroyed: () => false, once: vi.fn(), send: vi.fn() }
  const start = handles.get('hermes:terminal:start') as (event: unknown, payload: object) => Promise<{ shell: string }>
  const { shell } = await start({ sender }, {})

  return { shell, tried: spawn.mock.calls.map(([command]) => command) }
}

test.each([
  ['by default', ''],
  ['named in HERMES_DESKTOP_SHELL', 'pwsh']
])('opens the PowerShell 7 that winget installed, %s', async (_case, override) => {
  vi.stubEnv('HERMES_DESKTOP_SHELL', override)

  expect(await openTerminal()).toEqual({ shell: 'pwsh.exe', tried: [alias] })
})

test('opens the next shell when Windows refuses to start that PowerShell 7', async () => {
  spawn.mockImplementationOnce(() => {
    throw new Error('Cannot create process, error code: 1920')
  })

  expect(await openTerminal()).toEqual({ shell: 'powershell.exe', tried: [alias, powershell] })
})
