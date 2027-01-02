import { chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, expect, it, onTestFinished, vi } from 'vitest'

vi.mock('electron', () => ({ app: { getName: () => 'Hermes Light', getPath: () => '/app-data' } }))
vi.mock('./install-stamp', async importOriginal => ({ ...(await importOriginal<object>()), isLightVariant: () => true }))
const disk = vi.hoisted(() => ({
  rename: null as (() => Promise<void>) | null,
  hold: null as ((dir: string) => Promise<void> | undefined) | null,
  stuck: (_dir: string): boolean => false
}))
vi.mock('node:fs/promises', async importOriginal => {
  const real = await importOriginal<{
    rename: (from: string, to: string) => Promise<void>
    rm: (dir: string, options: object) => Promise<void>
  }>()
  return {
    ...real,
    rename: (from: string, to: string) => (disk.rename ?? (() => real.rename(from, to)))(),
    rm: async (dir: string, options: object) => {
      if (disk.stuck(dir)) {
        throw new Error('EBUSY: a file is open')
      }
      await disk.hold?.(dir)
      return real.rm(dir, options)
    }
  }
})

import { type LightToolPin, lightToolPins, LightTools, lightToolsDir } from './light-tools'
import type { LightToolName } from './user-device/bridge-types'

const TOOLKIT = { 'python-3/bin/python3': 'python', 'toolkit.json': '{}' }
const GIT = { 'bin/bash.exe': 'bash', 'cmd/git.exe': 'git' }

function pin(files: Record<string, string>, version = '2.0.0') {
  const place = vi.fn<LightToolPin['place']>(async (_bundled, target, signal) => {
    signal.throwIfAborted()
    for (const [name, text] of Object.entries(files)) {
      mkdirSync(path.dirname(path.join(target, name)), { recursive: true })
      writeFileSync(path.join(target, name), text)
    }
  })
  return { bundled: '/app', place, version }
}
const changed = vi.fn()
let root: string
let present: Set<LightToolName>

const tools = (pins: Partial<Record<LightToolName, LightToolPin>> = { toolkit: pin(TOOLKIT) }) =>
  new LightTools({
    changed,
    log: () => undefined,
    missing: () => (['git', 'toolkit'] as const).filter(name => !present.has(name)),
    pins,
    root
  })

beforeEach(() => {
  root = path.join(mkdtempSync(path.join(tmpdir(), 'light-tools-')), 'tools')
  present = new Set()
})
afterEach(() => {
  changed.mockReset()
  disk.rename = null
  disk.hold = null
  disk.stuck = () => false
  rmSync(path.dirname(root), { force: true, recursive: true })
})

it('puts the tools in place once something needs them, keeps nothing that failed, and removes what it put there', async () => {
  const toolkit = pin(TOOLKIT)
  const light = tools({ toolkit })
  expect(await light.act('state')).toMatchObject({ installed: [], status: 'missing', tools: ['toolkit'] })
  expect(light.packedToolkit()).toBe(true)
  expect(light.toolkitDir()).toBeNull()

  toolkit.place.mockImplementationOnce(async (_bundled, target) => writeFileSync(path.join(target, 'half'), ''))
  expect(await light.unpackBundled()).toBe(false)
  expect((await light.act('state')).status).toBe('failed')
  expect(light.packedToolkit()).toBe(false)
  expect(readdirSync(root)).toEqual([])

  expect(await light.unpackBundled()).toBe(true)
  expect(light.toolkitDir()).toBe(path.join(root, 'toolkit-2.0.0'))
  expect(readFileSync(path.join(root, 'toolkit-2.0.0/python-3/bin/python3'), 'utf8')).toBe('python')
  expect(await light.act('state')).toMatchObject({ installed: ['toolkit'], status: 'installed', tools: ['toolkit'] })

  expect((await light.act('remove')).status).toBe('missing')
  expect(existsSync(root)).toBe(false)
  // Removed by the user: no agent or restart brings them back, only the user does.
  for (const later of [light, tools({ toolkit })]) {
    expect(later.packedToolkit()).toBe(false)
    await later.unpackBundled()
    expect(existsSync(root)).toBe(false)
  }
  const renewed = tools({ toolkit })
  expect(renewed.packedToolkit(true)).toBe(true)
  expect(await renewed.unpackBundled({ asked: true })).toBe(true)
  expect(tools({ toolkit }).toolkitDir()).not.toBeNull()
})

it('serves the older toolkit until the new one is in, then drops it', async () => {
  mkdirSync(path.join(root, 'toolkit-1.0.0'), { recursive: true })
  writeFileSync(path.join(root, 'toolkit-1.0.0', 'toolkit.json'), '{}')
  const light = tools()
  expect(light.toolkitDir()).toBe(path.join(root, 'toolkit-1.0.0'))
  expect(light.packedToolkit()).toBe(true)
  expect(await light.unpackBundled()).toBe(true)
  expect(readdirSync(root)).toEqual(['toolkit-2.0.0'])
})

it('keeps the Python that virtual environments run on through updates, until the user removes the tools', async () => {
  const withPython = (python: string, text: string, version: string) =>
    tools({ toolkit: pin({ [`${python}/bin/python3`]: text, 'toolkit.json': JSON.stringify({ python }) }, version) })
  const interpreter = path.join(root, 'python-3.1', 'bin', 'python3')

  await withPython('python-3.1', 'first', '1').unpackBundled()
  expect(readFileSync(interpreter, 'utf8')).toBe('first')
  // Another tool changed: what an agent installed into this Python stays too.
  await withPython('python-3.1', 'again', '2').unpackBundled()
  expect(readFileSync(interpreter, 'utf8')).toBe('first')
  const newer = withPython('python-3.2', 'newer', '3')
  await newer.unpackBundled()
  expect(readdirSync(root).sort()).toEqual(['python-3.1', 'python-3.2', 'toolkit-3'])

  rmSync(path.join(root, 'python-3.2'), { recursive: true })
  expect(newer.packedToolkit()).toBe(true)
  await newer.act('remove')
  expect(existsSync(root)).toBe(false)
})

it.skipIf(process.platform === 'win32')('never leaves half a tool where agents look for it', async () => {
  const light = tools()
  await light.act('install')
  const parent = path.dirname(root)

  // The folder is in use and cannot move: everything stays.
  chmodSync(parent, 0o500)
  expect(await light.act('remove')).toMatchObject({ status: 'removeFailed', tools: ['toolkit'] })
  expect(light.toolkitDir()).not.toBeNull()
  chmodSync(parent, 0o700)

  // One file cannot be deleted: the tools are out of use, and removing again finishes the job.
  disk.stuck = dir => dir.endsWith('.removed') && existsSync(dir)
  expect((await light.act('remove')).status).toBe('removeFailed')
  expect(existsSync(root)).toBe(false)
  disk.stuck = () => false
  expect((await light.act('remove')).status).toBe('missing')
  expect(readdirSync(parent)).toEqual(['tools.off'])
})

it('leaves Git the computer already has alone', async () => {
  present.add('git')
  const git = pin(GIT)
  expect((await tools({ git }).act('install')).status).toBe('none')
  expect(git.place).not.toHaveBeenCalled()
})

it('an old version that cannot be deleted is out of the lookups first', async () => {
  mkdirSync(path.join(root, 'toolkit-1.9.0'), { recursive: true })
  disk.stuck = dir => existsSync(dir) && !dir.endsWith('.partial')
  expect((await tools().act('install')).status).toBe('installed')
  expect(readdirSync(root)).toEqual(['toolkit-2.0.0'])
})

it.runIf(process.platform === 'win32')('a cancel still counts while Windows holds the new folder', async () => {
  const light = tools()
  const held = Promise.withResolvers<void>()
  disk.rename = async () => {
    disk.rename = null
    held.resolve()
    throw new Error('EPERM: held by a scan')
  }
  const pending = light.act('install')
  await held.promise
  expect((await light.act('cancel')).status).toBe('cancelled')
  await pending
  expect(readdirSync(root)).toEqual([])
})

it('stops counting on its packed Git once the user cancels unpacking it', async () => {
  const light = tools({ git: pin(GIT) })
  expect(light.packedGit()).toMatchObject({ gaveUp: false, shell: path.join(root, 'git-2.0.0', 'bin', 'bash.exe') })

  const unpacking = light.unpackBundled()
  // It starts a microtask later; a cancel before that has nothing to stop.
  await Promise.resolve()
  expect((await light.act('cancel')).status).toBe('cancelled')
  expect(await unpacking).toBe(false)
  expect(light.packedGit()).toMatchObject({ gaveUp: true })

  // The same when an agent joins a try the user started in Safety: cancelled, it is not started over.
  const retry = light.act('install')
  const joined = light.unpackBundled()
  await light.act('cancel')
  await retry
  expect(await joined).toBe(false)
  expect((await light.act('state')).status).toBe('cancelled')
  expect(existsSync(path.join(root, 'git-2.0.0'))).toBe(false)

  await light.act('install')
  expect(light.packedGit()).toBeNull()
  await light.act('remove')
  expect(light.packedGit()).toMatchObject({ gaveUp: true })
})

it('unpacks everything once for agents that ask together, and brings back a program that went missing', async () => {
  const git = pin(GIT)
  const toolkit = pin(TOOLKIT)
  const light = tools({ git, toolkit })
  expect(await Promise.all([light.unpackBundled(), light.unpackBundled()])).toEqual([true, true])
  expect(git.place).toHaveBeenCalledOnce()
  expect(toolkit.place).toHaveBeenCalledOnce()
  expect(changed).toHaveBeenCalledOnce()

  // Commands need bash and plugins need git: losing either one brings both back.
  for (const program of [path.join('cmd', 'git.exe'), path.join('bin', 'bash.exe')]) {
    rmSync(path.join(root, 'git-2.0.0', program))
    expect(await light.unpackBundled()).toBe(true)
    expect(existsSync(path.join(root, 'git-2.0.0', program))).toBe(true)
  }
  expect(await tools({}).unpackBundled()).toBe(false)
})

it('unpacks only Git for a plugin, and leaves the toolkit the user removed alone', async () => {
  const git = pin(GIT)
  const light = tools({ git, toolkit: pin(TOOLKIT) })
  await light.act('install')
  await light.act('remove')
  expect(await light.unpackBundled({ only: 'git' })).toBe(true)
  expect(readdirSync(root)).toEqual(['git-2.0.0'])
  expect(light.packedToolkit()).toBe(false)
  // macOS and Linux builds have Git in the toolkit, and the app runs it from there.
  expect(await tools().unpackBundled({ only: 'git' })).toBe(false)
  expect(readdirSync(root)).toEqual(['git-2.0.0'])
})

it('counts its Git as packed until it is announced, however slow the cleanup after it', async () => {
  const light = tools({ git: pin(GIT) })
  const cleaning = Promise.withResolvers<void>()
  const cleaned = Promise.withResolvers<void>()
  disk.hold = () => (existsSync(path.join(root, 'git-2.0.0')) ? (cleaning.resolve(), cleaned.promise) : undefined)

  const unpacking = light.unpackBundled()
  await cleaning.promise
  // In place, but nobody was told: an agent granted now would find no shell.
  expect(changed).not.toHaveBeenCalled()
  expect(light.packedGit()).toMatchObject({ gaveUp: false, settling: true })
  const waiting = light.unpackBundled()

  cleaned.resolve()
  expect(await unpacking).toBe(true)
  expect(await waiting).toBe(true)
  expect(changed).toHaveBeenCalledOnce()
  expect(light.packedGit()).toBeNull()
})

it('copies the toolkit out of the app under the id its build gave it', async () => {
  const resources = path.join(path.dirname(root), 'resources')
  const bundled = path.join(resources, 'device-tools')
  expect(lightToolPins('linux-x64', resources)).toEqual({})
  mkdirSync(path.join(bundled, 'uv-1'), { recursive: true })
  writeFileSync(path.join(bundled, 'uv-1', 'uv'), 'uv')
  writeFileSync(path.join(bundled, 'toolkit.json'), JSON.stringify({ id: '0123456789abcdef' }))

  const light = tools(lightToolPins('linux-x64', resources))
  expect(await light.unpackBundled()).toBe(true)
  expect(light.toolkitDir()).toBe(path.join(root, 'toolkit-0123456789abcdef'))
  expect(readFileSync(path.join(light.toolkitDir()!, 'uv-1', 'uv'), 'utf8')).toBe('uv')
})

it('builds full Desktop’s copy from its agent payload, with the launchers this build adds', async () => {
  const resources = path.join(path.dirname(root), 'resources')
  const write = (file: string, text: string) => {
    mkdirSync(path.dirname(path.join(resources, file)), { recursive: true })
    writeFileSync(path.join(resources, file), text)
  }
  const payload = { 'node-1/bin/node': 'program', 'node-1/include/node.h': 'header', 'python-3/bin/python3': 'python' }
  Object.entries(payload).forEach(([file, text]) => write(`agent-payload/tools/${file}`, text))
  write('agent-payload/tools/ffmpeg-1/ffmpeg', 'only for the local agent')
  write('device-tools/node-1/bin/node', 'launcher')
  const copy = {
    copy: ['python-3', 'node-1'],
    id: '0123456789abcdef',
    moves: [['node-1/bin/node', 'node-1/libexec/node']],
    python: 'python-3',
    skip: ['node-1/include']
  }
  write('device-tools/toolkit.json', JSON.stringify(copy))

  const light = tools(lightToolPins('linux-x64', resources))
  expect(await light.unpackBundled()).toBe(true)
  const placed = light.toolkitDir()!
  expect(readdirSync(placed).sort()).toEqual(['node-1', 'toolkit.json'])
  expect(readdirSync(path.join(placed, 'node-1')).sort()).toEqual(['bin', 'libexec'])
  expect(readFileSync(path.join(placed, 'node-1/bin/node'), 'utf8')).toBe('launcher')
  expect(readFileSync(path.join(placed, 'node-1/libexec/node'), 'utf8')).toBe('program')
  expect(readFileSync(path.join(root, 'python-3/bin/python3'), 'utf8')).toBe('python')
  // What the local agent runs is untouched.
  for (const [file, text] of Object.entries(payload)) {
    expect(readFileSync(path.join(resources, 'agent-payload/tools', file), 'utf8')).toBe(text)
  }
})

it.runIf(process.platform === 'win32')('keeps the tools of an isolated run apart from the installed app', () => {
  onTestFinished(() => void vi.unstubAllEnvs())
  const local = path.join(tmpdir(), 'local')
  vi.stubEnv('LOCALAPPDATA', local)
  vi.stubEnv('HERMES_DATA_DIR_SUFFIX', '')
  vi.stubEnv('HERMES_DESKTOP_USER_DATA_DIR', '')
  expect(lightToolsDir()).toBe(path.join(local, 'Hermes Light', 'light-tools'))

  vi.stubEnv('HERMES_DATA_DIR_SUFFIX', '-rehearsal')
  expect(lightToolsDir()).toBe(path.join(local, 'Hermes Light-rehearsal', 'light-tools'))

  vi.stubEnv('HERMES_DESKTOP_USER_DATA_DIR', path.join(tmpdir(), 'isolated'))
  expect(lightToolsDir()).toBe(path.join(tmpdir(), 'isolated', 'light-tools'))
})
