import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'

import { test, vi } from 'vitest'

// terminal-ipc.ts imports the Electron and native PTY modules at module scope;
// neither loads under plain node, so both are stubbed and the spawned PTY is
// a fake that captures its onData/onExit listeners.
const handles = vi.hoisted(() => ({ map: new Map<string, (...args: never[]) => unknown>() }))
const spawnMock = vi.hoisted(() => ({ fn: vi.fn() }))

vi.mock('electron', () => ({
  app: { getPath: () => '/tmp', getVersion: () => '0.0.0-test' },
  ipcMain: {
    handle: (channel: string, listener: (...args: never[]) => unknown) => {
      handles.map.set(channel, listener)
    }
  }
}))
vi.mock('node-pty', () => ({ default: { spawn: (...args: unknown[]) => spawnMock.fn(...args) } }))

import { registerTerminalIpc } from './terminal-ipc'

interface FakePty {
  listeners: { exit: null | ((event: { exitCode: number | null; signal: number | null }) => void) }
  pty: {
    kill: ReturnType<typeof vi.fn>
    onData: ReturnType<typeof vi.fn>
    onExit: ReturnType<typeof vi.fn>
    pid: number
    resize: ReturnType<typeof vi.fn>
    write: ReturnType<typeof vi.fn>
  }
}

function makeFakePty(): FakePty {
  const listeners: FakePty['listeners'] = { exit: null }

  return {
    listeners,
    pty: {
      kill: vi.fn(),
      onData: vi.fn(),
      onExit: vi.fn((callback: FakePty['listeners']['exit']) => {
        listeners.exit = callback
      }),
      pid: 4242,
      resize: vi.fn(),
      write: vi.fn()
    }
  }
}

function makeSender(id: number) {
  return Object.assign(new EventEmitter(), {
    id,
    isDestroyed: () => false,
    send: vi.fn()
  })
}

async function startSession({ isWindows = false } = {}) {
  registerTerminalIpc({
    isWindows,
    findOnPath: () => null,
    rememberLog: () => {},
    activeSshTerminalTarget: () => null,
    sshBinary: () => '/usr/bin/ssh',
    ensureBackend: async () => undefined,
    getSshConnectionState: () => undefined,
    gatewayTarget: () => 'local',
    ensureGatewayBackend: async () => undefined
  })

  const sender = makeSender(7)
  const fake = makeFakePty()

  spawnMock.fn.mockReturnValueOnce(fake.pty)

  const start = handles.map.get('hermes:terminal:start') as (
    event: { sender: ReturnType<typeof makeSender> },
    payload: Record<string, unknown>
  ) => Promise<{ cwd: string | null; id: string; shell: string }>

  const session = await start({ sender }, {})

  assert.ok(session?.id)

  return { fake, sender, session }
}

function fireExit(fake: FakePty, event: { exitCode: number | null; signal: number | null }) {
  assert.ok(fake.listeners.exit, 'the session must subscribe to PTY exit')

  fake.listeners.exit(event)
}

test('an exited shell releases its PTY handle without waiting for tab dispose', async () => {
  const { fake, sender, session } = await startSession()

  // The child is gone; the /dev/ptmx master fd must be released right here.
  // Waiting for the tab to close (or the renderer to attach) leaks PTYs until
  // macOS cannot allocate one (#128942). node-pty reports signal 0 for a normal exit.
  fireExit(fake, { exitCode: 0, signal: 0 })
  assert.equal(fake.pty.kill.mock.calls.length >= 1, true)

  // Killing the handle must not break the buffered-exit delivery: a renderer
  // attaching after the fast exit still gets the output gate's exit payload…
  const attach = handles.map.get('hermes:terminal:attach') as (
    event: { sender: ReturnType<typeof makeSender> },
    id: string
  ) => boolean

  assert.equal(attach({ sender }, session.id), true)

  const exitSend = sender.send.mock.calls.find(([channel]) => String(channel).endsWith(':exit'))

  assert.deepEqual(exitSend?.[1], { code: 0, signal: null })

  // …and once the exit is flushed the session is fully gone.
  const write = handles.map.get('hermes:terminal:write') as (event: unknown, id: string, data: string) => boolean

  assert.equal(write({}, session.id, 'echo hi'), false)
})

test.each(['render-process-gone', 'did-navigate', 'destroyed'])('%s retires running and pending shells', async event => {
  const { fake, sender } = await startSession()
  const start = handles.map.get('hermes:terminal:start') as (event: unknown) => Promise<unknown>
  const calls = spawnMock.fn.mock.calls.length
  const pending = start({ sender })

  sender.emit(event)
  await assert.rejects(pending, /renderer/i)
  assert.equal(spawnMock.fn.mock.calls.length, calls)
  assert.equal(fake.pty.kill.mock.calls.length, 1)
  assert.equal(sender.listenerCount('destroyed'), 0)
})

test('repeated open and close on one renderer shares a single lifecycle listener', async () => {
  const { sender, session } = await startSession()
  const start = handles.map.get('hermes:terminal:start') as (event: unknown) => Promise<{ id: string }>
  const dispose = handles.map.get('hermes:terminal:dispose') as (event: unknown, id: string) => boolean
  dispose({}, session.id)
  for (let index = 0; index < 12; index++) {
    spawnMock.fn.mockReturnValueOnce(makeFakePty().pty)
    dispose({}, (await start({ sender })).id)
  }
  assert.equal(sender.listenerCount('destroyed'), 1)
})

test('explicit dispose kills the PTY and drops the session', async () => {
  const { fake, session } = await startSession()

  const dispose = handles.map.get('hermes:terminal:dispose') as (event: unknown, id: string) => boolean

  assert.equal(dispose({}, session.id), true)
  assert.equal(fake.pty.kill.mock.calls.length >= 1, true)

  const write = handles.map.get('hermes:terminal:write') as (event: unknown, id: string, data: string) => boolean

  assert.equal(write({}, session.id, 'echo hi'), false)
  assert.equal(dispose({}, session.id), false)
})

test.each(['write', 'resize'] as const)('%s returns false if the PTY closes before exit delivery', async operation => {
  const { fake, session } = await startSession()
  const invoke = handles.map.get(`hermes:terminal:${operation}`) as (
    event: unknown,
    id: string,
    data: unknown
  ) => boolean
  const data = operation === 'write' ? 'hello' : { cols: 90, rows: 30 }

  assert.equal(invoke({}, session.id, data), true)
  fake.pty[operation].mockImplementationOnce(() => {
    throw new Error('PTY closed')
  })
  assert.equal(invoke({}, session.id, data), false)
  fireExit(fake, { exitCode: 0, signal: null })
})

test.each([
  { name: 'answers for a tab that never did', replies: [], expected: ['\x1b[1;1R'] },
  { name: 'leaves an answered query alone', replies: ['\x1b[12;1R'], expected: ['\x1b[12;1R'] }
])('closing a Windows shell $name before the kill (#175941)', async ({ expected, replies }) => {
  const { fake, session } = await startSession({ isWindows: true })

  // The query exists only because the shell starts below the restored history.
  assert.equal(spawnMock.fn.mock.lastCall?.[2].conptyInheritCursor, true)

  const invoke = (operation: string, ...args: unknown[]) =>
    (handles.map.get(`hermes:terminal:${operation}`) as (...args: unknown[]) => boolean)({}, session.id, ...args)

  replies.forEach(reply => invoke('write', reply))
  invoke('dispose')

  assert.deepEqual(
    fake.pty.write.mock.calls.map(([data]) => data),
    expected
  )
  assert.ok(fake.pty.write.mock.invocationCallOrder[0] < fake.pty.kill.mock.invocationCallOrder[0])
})
