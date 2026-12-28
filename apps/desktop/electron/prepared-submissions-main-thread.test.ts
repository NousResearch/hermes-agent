import type * as ChildProcess from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, expect, test, vi } from 'vitest'

// Windows sends: each journal write narrows the file's DACL with `icacls`, a process start that can
// take seconds under antivirus. These drive the registered IPC handlers as win32 with stand-in tools.
const host = vi.hoisted(() => ({
  handlers: new Map<string, (...args: unknown[]) => unknown>(),
  quit: [] as (() => void)[],
  release: [] as (() => void)[],
  syncSpawns: [] as string[],
  tightened: [] as string[],
  userData: ''
}))

vi.mock('electron', () => ({
  app: {
    getPath: () => host.userData,
    on: (event: string, listener: () => void) => event === 'quit' && host.quit.push(listener)
  },
  ipcMain: {
    handle: (channel: string, handler: (...args: unknown[]) => unknown) => host.handlers.set(channel, handler)
  }
}))

vi.mock('node:child_process', async importActual => {
  const actual = await importActual<typeof ChildProcess>()
  const answer = (file: string) => (file === 'icacls' ? '' : '"PC\\\\me","S-1-5-21-1-2-3-4"')

  const execFileSync = (file: string) => {
    host.syncSpawns.push(path.win32.basename(file))

    return answer(file)
  }

  const execFile = (
    file: string,
    args: string[],
    _options: object,
    done: (error: null, result: { stdout: string }) => void
  ) => {
    const finish = () => done(null, { stdout: answer(file) })

    if (file !== 'icacls') {
      return finish()
    }
    host.release.push(() => {
      host.tightened.push(fs.readFileSync(args[0], 'utf8'))
      finish()
    })
  }

  return { ...actual, default: { ...actual, execFile, execFileSync }, execFile, execFileSync }
})

import { registerPreparedSubmissions } from './prepared-submissions'

const platform = Object.getOwnPropertyDescriptor(process, 'platform')!
const sender = { senderFrame: { url: 'http://localhost:5174/' } }
const invoke = (operation: string, ...args: unknown[]) =>
  Promise.resolve(host.handlers.get(`hermes:prepared-submissions:${operation}`)!(sender, ...args))
const nextAcl = () => vi.waitFor(() => expect(host.release).toHaveLength(1)).then(() => host.release.shift()!())

beforeEach(() => {
  host.userData = fs.mkdtempSync(path.join(os.tmpdir(), 'prepared-main-thread-'))
  Object.defineProperty(process, 'platform', { ...platform, value: 'win32' })
  registerPreparedSubmissions()
})

afterEach(() => {
  Object.defineProperty(process, 'platform', platform)
  fs.rmSync(host.userData, { recursive: true, force: true })
  host.release.length = host.syncSpawns.length = host.tightened.length = 0
})

test('a send journals without a synchronous process start, and is acknowledged only once private and on disk', async () => {
  const entry = JSON.stringify({ id: 'a', text: 'hello' })
  let acknowledged = false
  const write = invoke('update', 'key', entry).then(() => (acknowledged = true))

  await vi.waitFor(() => expect(host.syncSpawns.length + host.release.length).toBeGreaterThan(0))
  expect(host.syncSpawns).toEqual([])
  expect(acknowledged).toBe(false)
  expect(fs.readdirSync(host.userData).filter(name => name.endsWith('.json'))).toEqual([])

  await nextAcl()
  await write
  expect(host.tightened).toEqual([`{"key":${entry}}`])
  expect(JSON.parse((await invoke('read')) as string)).toEqual({ key: JSON.parse(entry) })
})

test('two windows racing for one slot while a write is pending: one wins, neither loses the other key', async () => {
  const [a, b] = ['a', 'b'].map(id => JSON.stringify({ id }))
  const other = invoke('update', 'other', a)
  const first = invoke('compare-and-set', 'slot', null, a)
  const second = invoke('compare-and-set', 'slot', null, b)

  if (host.syncSpawns.length === 0) {
    await nextAcl()
    await nextAcl()
  }

  await other
  expect(await first).toEqual({ applied: true, current: a })
  expect(await second).toEqual({ applied: false, current: a })
  expect(JSON.parse((await invoke('read')) as string)).toEqual({ other: { id: 'a' }, slot: { id: 'a' } })
})

// Last: the module stays in its app-is-ending state afterwards.
test('a quit does not complete before running, queued and later changes are in the journal file', async () => {
  const [a, b] = ['a', 'b'].map(id => JSON.stringify({ id }))
  const running = invoke('update', 'running', a)
  await vi.waitFor(() => expect(host.release).toHaveLength(1))
  const queued = invoke('compare-and-set', 'queued', null, b)
  const [journal] = fs
    .readdirSync(host.userData)
    .map(name => path.join(host.userData, name.replace(/\.json.*$/, '.json')))
  const onDisk = () => (fs.existsSync(journal) ? JSON.parse(fs.readFileSync(journal, 'utf8')) : {})

  host.quit.forEach(listener => listener())
  expect(onDisk()).toEqual({ running: { id: 'a' }, queued: { id: 'b' } })

  const later = invoke('update', 'later', a)
  host.release.shift()!() // the interrupted icacls returns after all; its older text must not win
  await Promise.all([running, later])
  expect(await queued).toEqual({ applied: true, current: b })
  expect(onDisk()).toEqual({ running: { id: 'a' }, queued: { id: 'b' }, later: { id: 'a' } })
})
