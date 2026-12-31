import { createHash } from 'node:crypto'
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync
} from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { gzipSync } from 'node:zlib'

import { zipSync } from 'fflate'
import { afterEach, beforeEach, expect, it, onTestFinished, vi } from 'vitest'

vi.mock('electron', () => ({ app: { getName: () => 'Hermes Light', getPath: () => '/app-data' } }))
vi.mock('./install-stamp', async importOriginal => ({
  ...(await importOriginal<object>()),
  isLightVariant: () => true
}))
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

import { type LightToolPin, LightTools, lightToolsDir } from './light-tools'
import type { LightToolName } from './user-device/bridge-types'

function tar(files: Record<string, string>) {
  const blocks = Object.entries(files).flatMap(([name, text]) => {
    const body = Buffer.from(text)
    const header = Buffer.alloc(512)
    header.write(name)
    header.write('0000755', 100)
    header.write(body.length.toString(8).padStart(11, '0'), 124)
    header.write('0', 156)
    return [header, body, Buffer.alloc((512 - (body.length % 512)) % 512)]
  })
  return gzipSync(Buffer.concat([...blocks, Buffer.alloc(1024)]))
}

const pin = (bytes: Uint8Array, url: string, version = '2.0.0'): LightToolPin => ({
  megabytes: 30,
  sha256: createHash('sha256').update(bytes).digest('hex'),
  url,
  version
})
const driver = tar({ 'cua-driver': 'driver', 'helpers/run.sh': 'helper' })
const driverPin = pin(driver, 'https://example.test/cua-driver.tar.gz')
const request = vi.fn<typeof fetch>()
const changed = vi.fn()
let root: string
let present: Set<LightToolName>

const tools = (pins: Partial<Record<LightToolName, LightToolPin>> = { 'cua-driver': driverPin }) =>
  new LightTools({
    changed,
    log: () => undefined,
    missing: () => (['git', 'cua-driver'] as const).filter(name => !present.has(name)),
    pins,
    root
  })

beforeEach(() => {
  root = path.join(mkdtempSync(path.join(tmpdir(), 'light-tools-')), 'tools')
  present = new Set()
  vi.stubGlobal('fetch', request)
})
afterEach(() => {
  vi.unstubAllGlobals()
  request.mockReset()
  changed.mockReset()
  disk.rename = null
  disk.hold = null
  disk.stuck = () => false
  rmSync(path.dirname(root), { force: true, recursive: true })
})

it('downloads nothing until asked, keeps nothing it could not verify, and removes only what it installed', async () => {
  const light = tools()
  expect(await light.act('state')).toMatchObject({ megabytes: 30, status: 'missing', tools: ['cua-driver'] })
  expect(request).not.toHaveBeenCalled()

  request.mockResolvedValueOnce(new Response(Buffer.concat([driver, Buffer.alloc(1)])))
  expect(await light.act('install')).toMatchObject({ status: 'failed', tools: ['cua-driver'] })
  expect(readdirSync(root)).toEqual([])

  request.mockResolvedValueOnce(new Response(driver))
  expect(await light.act('install')).toMatchObject({ megabytes: 0, status: 'installed', tools: ['cua-driver'] })
  const folder = path.join(root, 'cua-driver-2.0.0')
  expect(readdirSync(root)).toEqual(['cua-driver-2.0.0'])
  expect(readFileSync(path.join(folder, 'helpers', 'run.sh'), 'utf8')).toBe('helper')
  if (process.platform !== 'win32') {
    expect(statSync(path.join(folder, 'cua-driver')).mode & 0o111).toBeTruthy()
  }

  changed.mockClear()
  expect(await tools().act('remove')).toMatchObject({ status: 'missing' })
  expect(existsSync(root)).toBe(false)
  expect(changed).toHaveBeenCalledOnce()
})

it.skipIf(process.platform === 'win32')('never leaves half a tool where agents look for it', async () => {
  const light = tools()
  request.mockResolvedValueOnce(new Response(driver))
  await light.act('install')
  const parent = path.dirname(root)

  // The folder is in use and cannot move: everything stays.
  chmodSync(parent, 0o500)
  expect(await light.act('remove')).toMatchObject({ status: 'removeFailed', tools: ['cua-driver'] })
  expect(readFileSync(path.join(root, 'cua-driver-2.0.0', 'cua-driver'), 'utf8')).toBe('driver')
  chmodSync(parent, 0o700)

  // One file cannot be deleted: the tool is gone, and removing again finishes the job.
  chmodSync(path.join(root, 'cua-driver-2.0.0', 'helpers'), 0o500)
  expect((await light.act('remove')).status).toBe('removeFailed')
  expect(existsSync(root)).toBe(false)
  chmodSync(path.join(`${root}.removed`, 'cua-driver-2.0.0', 'helpers'), 0o700)
  expect((await light.act('remove')).status).toBe('missing')
  expect(readdirSync(parent)).toEqual([])
})

it('leaves a tool the computer already has alone', async () => {
  present.add('git').add('cua-driver')
  const light = tools({ 'cua-driver': driverPin, git: pin(driver, 'https://example.test/git.7z.exe') })
  expect((await light.act('state')).status).toBe('none')
  expect((await light.act('install')).status).toBe('none')
  expect(request).not.toHaveBeenCalled()
})

it('offers an update when Light pins a newer version, and the old copy goes once the new one is in', async () => {
  mkdirSync(path.join(root, 'cua-driver-1.9.0'), { recursive: true })
  writeFileSync(path.join(root, 'cua-driver-1.9.0', 'cua-driver'), 'old')
  present.add('cua-driver').add('git')
  const light = tools()
  expect((await light.act('state')).status).toBe('missing')
  request.mockResolvedValueOnce(new Response('gone', { status: 404 }))
  expect((await light.act('install')).status).toBe('failed')
  expect(readdirSync(root)).toEqual(['cua-driver-1.9.0'])
  request.mockResolvedValueOnce(new Response(driver))
  expect((await light.act('install')).status).toBe('installed')
  expect(readdirSync(root)).toEqual(['cua-driver-2.0.0'])
})

it('puts back a tool whose program is gone', async () => {
  const light = tools()
  request.mockImplementation(async () => new Response(driver))
  await light.act('install')
  const program = path.join(root, 'cua-driver-2.0.0', 'cua-driver')
  rmSync(program)
  expect((await light.act('state')).status).toBe('missing')
  expect((await light.act('install')).status).toBe('installed')
  expect(readFileSync(program, 'utf8')).toBe('driver')
  expect(readdirSync(path.dirname(root))).toEqual(['tools'])
})

it('an old version that cannot be deleted is out of the lookups first', async () => {
  mkdirSync(path.join(root, 'cua-driver-1.9.0'), { recursive: true })
  disk.stuck = dir => existsSync(dir) && !dir.endsWith('.partial')
  request.mockResolvedValueOnce(new Response(driver))
  expect((await tools().act('install')).status).toBe('installed')
  expect(readdirSync(root)).toEqual(['cua-driver-2.0.0'])
})

it.runIf(process.platform === 'win32')('a cancel still counts while Windows holds the new folder', async () => {
  const light = tools()
  request.mockResolvedValueOnce(new Response(driver))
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

it('drops the wrapping folder of the macOS archive so its app bundle is found', async () => {
  const bundle = 'CuaDriver.app/Contents/MacOS/cua-driver'
  const mac = tar({ [`release-darwin/${bundle}`]: 'signed', 'release-darwin/cua-driver': 'bare' })
  request.mockResolvedValueOnce(new Response(mac))
  await tools({ 'cua-driver': pin(mac, 'https://example.test/mac.tar.gz') }).act('install')
  expect(readFileSync(path.join(root, 'cua-driver-2.0.0', bundle), 'utf8')).toBe('signed')
})

it('stops counting on its packed Git once the user cancels unpacking it', async () => {
  const packed = tar({ 'bin/bash.exe': 'bash', 'cmd/git.exe': 'git' })
  const shipped = path.join(path.dirname(root), 'portable-git.sfx')
  writeFileSync(shipped, packed)
  const light = tools({ git: { ...pin(packed, 'https://example.test/git.tar.gz'), bundled: shipped } })
  expect(light.packedGit()).toMatchObject({ gaveUp: false })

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

  // Nor is Git the user removed counted on again, until something asks for it anew.
  await light.act('install')
  expect(light.packedGit()).toBeNull()
  await light.act('remove')
  expect(light.packedGit()).toMatchObject({ gaveUp: true })
  expect(await light.unpackBundled()).toBe(true)

  // The same when only the deleting failed: the folder was already moved out of use.
  disk.stuck = dir => dir.endsWith('.removed') && existsSync(dir)
  expect((await light.act('remove')).status).toBe('removeFailed')
  expect(existsSync(root)).toBe(false)
  expect(light.packedGit()).toMatchObject({ gaveUp: true })
})

it('unpacks the package this build carries when something needs it, without downloading', async () => {
  const packed = tar({ 'bin/bash.exe': 'bash', 'cmd/git.exe': 'git' })
  const shipped = path.join(path.dirname(root), 'portable-git.sfx')
  writeFileSync(shipped, 'damaged')
  const git = { ...pin(packed, 'https://example.test/git.tar.gz'), bundled: shipped }
  const light = tools({ 'cua-driver': driverPin, git })
  expect(await light.act('state')).toMatchObject({ megabytes: 30, status: 'missing', tools: ['cua-driver'] })
  expect(light.packedGit()).toMatchObject({ gaveUp: false, shell: path.join(root, 'git-2.0.0', 'bin', 'bash.exe') })

  expect(await light.unpackBundled()).toBe(false)
  // Damaged: it is no longer a shell this computer can be said to have.
  expect(light.packedGit()).toMatchObject({ gaveUp: true })
  expect(await light.act('state')).toMatchObject({ installed: [], status: 'failed' })

  writeFileSync(shipped, packed)
  changed.mockClear()
  const both = Promise.all([light.unpackBundled(), light.unpackBundled()])
  let state = await light.act('state')
  while (state.status === 'failed') {
    state = await light.act('state')
  }
  expect(state).toMatchObject({ megabytes: 0, status: 'installing', tools: ['git'] })
  expect(await both).toEqual([true, true])
  expect(changed).toHaveBeenCalledOnce()
  expect(readFileSync(path.join(root, 'git-2.0.0', 'bin', 'bash.exe'), 'utf8')).toBe('bash')
  expect(await light.act('state')).toMatchObject({ installed: ['git'], status: 'missing', tools: ['cua-driver'] })
  expect(light.packedGit()).toBeNull()

  // Commands need bash and plugins need git: losing either one brings both back.
  for (const program of [path.join('cmd', 'git.exe'), path.join('bin', 'bash.exe')]) {
    rmSync(path.join(root, 'git-2.0.0', program))
    expect(await light.unpackBundled()).toBe(true)
    expect(existsSync(path.join(root, 'git-2.0.0', program))).toBe(true)
  }
  expect(request).not.toHaveBeenCalled()

  present.add('git').add('cua-driver')
  rmSync(root, { recursive: true })
  expect(await light.unpackBundled()).toBe(true)
  expect(existsSync(root)).toBe(false)
  expect(await tools().unpackBundled()).toBe(false)
})

it('refuses a package that writes outside its folder or holds no program', async () => {
  for (const files of [{ '../escaped': 'x', 'cua-driver.exe': 'x' }, { 'readme.txt': 'x' }]) {
    const zip = zipSync(Object.fromEntries(Object.entries(files).map(([name, text]) => [name, Buffer.from(text)])))
    request.mockResolvedValueOnce(new Response(Buffer.from(zip)))
    const light = tools({ 'cua-driver': pin(zip, 'https://example.test/win.zip') })
    expect((await light.act('install')).status).toBe('failed')
    expect(readdirSync(root)).toEqual([])
  }
})

it('cancels a download in flight without leaving files, and can try again', async () => {
  const light = tools()
  const started = Promise.withResolvers<void>()
  request.mockImplementationOnce(async (_url, init) => {
    started.resolve()
    return new Promise((_resolve, reject) =>
      init!.signal!.addEventListener('abort', () => reject(init!.signal!.reason))
    )
  })
  const pending = light.act('install')
  await started.promise
  expect((await light.act('install')).status).toBe('installing')
  expect((await light.act('cancel')).status).toBe('cancelled')
  await pending
  expect(readdirSync(root)).toEqual([])
  request.mockResolvedValueOnce(new Response(driver))
  expect((await light.act('install')).status).toBe('installed')
  expect(request).toHaveBeenCalledTimes(2)
})

it('announces its unpacked Git at once, and holds no agent for the download that follows', async () => {
  const packed = tar({ 'bin/bash.exe': 'bash', 'cmd/git.exe': 'git' })
  const shipped = path.join(path.dirname(root), 'portable-git.sfx')
  writeFileSync(shipped, packed)
  const git = { ...pin(packed, 'https://example.test/git.tar.gz'), bundled: shipped }
  const light = tools({ git, 'cua-driver': driverPin })
  const downloading = Promise.withResolvers<void>()
  const response = Promise.withResolvers<Response>()
  request.mockImplementationOnce(() => (downloading.resolve(), response.promise))

  const retry = light.act('install')
  const waiting = light.unpackBundled()
  await downloading.promise
  expect(changed).toHaveBeenCalledOnce()
  expect(await waiting).toBe(true)
  expect((await light.act('state')).status).toBe('installing')
  // One that asks during the download has nothing to wait for either.
  expect(await light.unpackBundled()).toBe(true)

  response.resolve(new Response(driver))
  expect((await retry).status).toBe('installed')
})

it('counts its Git as packed until it is announced, however slow the cleanup after it', async () => {
  const packed = tar({ 'bin/bash.exe': 'bash', 'cmd/git.exe': 'git' })
  const shipped = path.join(path.dirname(root), 'portable-git.sfx')
  writeFileSync(shipped, packed)
  const light = tools({ git: { ...pin(packed, 'https://example.test/git.tar.gz'), bundled: shipped } })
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

it('offers another try only once the last one has cleaned up, so the click counts', async () => {
  const light = tools()
  const cleaning = Promise.withResolvers<void>()
  const cleaned = Promise.withResolvers<void>()
  request.mockImplementationOnce(async () => {
    disk.hold = () => (cleaning.resolve(), cleaned.promise)
    return new Response('gone', { status: 404 })
  })
  const failing = light.act('install')
  await cleaning.promise
  expect((await light.act('state')).status).toBe('installing')
  cleaned.resolve()
  expect((await failing).status).toBe('failed')
  expect((await light.act('state')).status).toBe('failed')

  disk.hold = null
  request.mockResolvedValueOnce(new Response(driver))
  expect((await light.act('install')).status).toBe('installed')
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
