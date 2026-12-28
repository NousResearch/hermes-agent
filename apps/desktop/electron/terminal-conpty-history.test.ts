import { Terminal } from '@xterm/xterm'
import nodePty from 'node-pty'
import { afterEach, describe, expect, it, vi } from 'vitest'

// Real ConPTY and a real xterm: only the Electron surface is stubbed.
const handles = vi.hoisted(() => ({ map: new Map<string, (...args: unknown[]) => unknown>() }))

vi.mock('electron', () => ({
  app: { getPath: () => process.cwd(), getVersion: () => '0.0.0-test' },
  ipcMain: {
    handle: (channel: string, listener: (...args: unknown[]) => unknown) => {
      handles.map.set(channel, listener)
    }
  }
}))

import { registerTerminalIpc } from './terminal-ipc'

const invoke = (channel: string, ...args: unknown[]) => handles.map.get(`hermes:terminal:${channel}`)?.(...args)

const isRunning = (pid: number) => {
  try {
    process.kill(pid, 0)

    return true
  } catch {
    return false
  }
}

const rows = (term: Terminal) =>
  Array.from(
    { length: term.buffer.active.length },
    (_, y) => term.buffer.active.getLine(y)?.translateToString(true) ?? ''
  )

describe.runIf(process.platform === 'win32')('a new shell under restored history on Windows (#175941)', () => {
  const spawned = vi.spyOn(nodePty, 'spawn')
  const shellPid = (): number => spawned.mock.results.at(-1)?.value.pid

  async function startShell(onData: (data: string) => void) {
    vi.stubEnv('HERMES_DESKTOP_SHELL', process.env.COMSPEC || 'cmd.exe')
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

    const sender = {
      id: 7,
      isDestroyed: () => false,
      once: () => {},
      send: (channel: string, payload: string) => {
        if (channel.endsWith(':data')) {
          onData(payload)
        }
      }
    }

    const { id } = (await invoke('start', { sender }, { cols: 80, rows: 24 })) as { id: string }

    return { attach: () => invoke('attach', { sender }, id), id }
  }

  afterEach(() => {
    vi.unstubAllEnvs()

    if (isRunning(shellPid())) {
      process.kill(shellPid())
    }
  })

  it('starts below the history on screen instead of clearing it', async () => {
    const term = new Terminal({ allowProposedApi: true, cols: 80, rows: 24 })
    await new Promise<void>(resolve => term.write('restored one\r\nrestored two\r\n', resolve))

    const shell = await startShell(data => term.write(data))
    term.onData(data => void invoke('write', {}, shell.id, data))
    shell.attach()

    await vi.waitFor(() => expect(rows(term).some(row => row.endsWith('>'))).toBe(true), { timeout: 15_000 })

    expect(rows(term).slice(0, 2)).toEqual(['restored one', 'restored two'])
    invoke('dispose', {}, shell.id)
    term.dispose()
  })

  it('leaves no shell running when its tab closes before attaching', async () => {
    const shell = await startShell(() => {})

    invoke('dispose', {}, shell.id)

    await vi.waitFor(() => expect(isRunning(shellPid())).toBe(false), { timeout: 5_000 })
  })
})
