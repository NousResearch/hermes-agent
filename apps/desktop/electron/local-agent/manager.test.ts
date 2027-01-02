import { execFileSync } from 'node:child_process'
import { createHash, randomBytes } from 'node:crypto'
import fs from 'node:fs'
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import os from 'node:os'
import path from 'node:path'
import zlib from 'node:zlib'

import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest'

import { releaseTagVersion } from '../feature-flags'

import { type LifecycleResult, LocalAgent, type LocalAgentHost } from './manager'
import { fetchAgentRelease, findAgentRelease, LocalAgentFailure } from './release'
import { type AgentRecord, agentStoreRoot, buildKeys, linkedInPlace } from './store'
import type { LocalAgentState } from './types'
import { unpackAgent } from './unpack'

const OLD = 'canary.20270101T000000Z-v1.0.0'
const NEW = 'canary.20270102T000000Z-v1.0.0'
const COMMIT = 'a'.repeat(40)
const LINUX = { platform: 'linux', arch: 'x64' }

let tmp: string
let root: string
let server: http.Server
let origin: string
let files: Map<string, Buffer>
let ranges: string[]
let serve: (body: Buffer, from: number, res: http.ServerResponse) => void

function payload(dir: string, tag: string): string {
  const base = path.join(dir, 'agent-payload')
  const runtime = {
    repoDir: 'repo',
    toolsDir: 'tools',
    storePython: 'tools/python',
    sitePackages: 'site',
    commands: { hermes: 'bin/hermes' }
  }

  for (const sub of ['repo', 'tools', 'site', 'bin']) {
    fs.mkdirSync(path.join(base, sub), { recursive: true })
  }

  fs.writeFileSync(
    path.join(base, 'repo/install-stamp.json'),
    JSON.stringify({ payload: 'bundled', tag, commit: COMMIT, runtime })
  )
  fs.writeFileSync(path.join(base, 'bin/hermes'), '#!/bin/sh\n', { mode: 0o755 })
  fs.writeFileSync(path.join(base, 'tools/python'), '#!/bin/sh\n', { mode: 0o755 })
  fs.writeFileSync(path.join(base, 'site/data'), randomBytes(200_000))
  fs.symlinkSync('hermes', path.join(base, 'bin/link'))

  return dir
}

function publish(tag: string, change: Record<string, unknown> = {}, packed = tag) {
  const dir = payload(fs.mkdtempSync(path.join(tmp, 'src-')), packed)
  const archive = zlib.zstdCompressSync(execFileSync('tar', ['-cf', '-', '-C', dir, 'agent-payload']))
  const at = `/releases/tag/${tag}`
  const manifest = {
    schema: 1,
    tag,
    version: releaseTagVersion(tag),
    commit: COMMIT,
    arch: 'x64',
    file: 'agent.tar.zst',
    size: archive.length,
    sha256: createHash('sha256').update(archive).digest('hex'),
    unpackedSize: 300_000,
    ...change
  }
  files.set(`${at}/agent.tar.zst`, archive)
  files.set(`${at}/hermes-agent-linux-x64.json`, Buffer.from(JSON.stringify(manifest)))
}

function feed(tag: string) {
  files.set('/releases/linux/canary/canary-linux.yml', Buffer.from(`version: ${releaseTagVersion(tag)}\n`))
}

function launch(tag = OLD, overrides: Partial<LocalAgentHost> = {}) {
  const seen: { state?: LocalAgentState; record?: AgentRecord | null } = {}
  const host: LocalAgentHost = {
    root,
    tag,
    findRelease: () => findAgentRelease(origin, tag, LINUX),
    releaseFor: next => fetchAgentRelease(origin, next, LINUX),
    findExisting: async () => null,
    hasSourceInstall: async () => false,
    holdBorrowed: async () => true,
    checkCompatible: async () => undefined,
    lifecycle: vi.fn(async (): Promise<LifecycleResult> => ({ status: 'ok', detail: '' })),
    storeInUse: async () => false,
    discardUnused: async key => {
      fs.rmSync(path.join(root, key), { recursive: true })

      return true
    },
    linkCli: vi.fn(),
    unlinkCli: vi.fn(),
    freeBytes: async () => 1e12,
    currentRemote: () => 'lab',
    apply: record => void (seen.record = record),
    added: vi.fn(),
    removed: vi.fn(async () => undefined),
    hold: vi.fn(),
    forget: vi.fn(),
    start: vi.fn(async () => undefined),
    changed: state => void (seen.state = state),
    log: () => undefined,
    retryDelaysMs: [1],
    ...overrides
  }
  const agent = new LocalAgent(host)

  const install = async () => {
    await agent.act('state')
    await agent.act('install')
    await vi.waitFor(() => expect(['downloading', 'installing']).not.toContain(seen.state?.status), { timeout: 15_000 })

    return seen.state!
  }

  return { agent, host, seen, install }
}

const whole = (body: Buffer, from: number, res: http.ServerResponse) => void res.end(body.subarray(from))

beforeEach(async () => {
  tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'local-agent-'))
  root = path.join(tmp, 'store')
  files = new Map()
  ranges = []
  serve = whole
  server = http.createServer((req, res) => {
    const body = files.get(req.url ?? '')

    if (!body) {
      res.writeHead(404).end()

      return
    }

    const range = req.headers.range
    const from = range ? Number(/bytes=(\d+)-/.exec(range)![1]) : 0

    if (range) {
      ranges.push(range)
      res.writeHead(206, { 'content-range': `bytes ${from}-${body.length - 1}/${body.length}` })
    } else {
      res.writeHead(200, { 'content-length': body.length })
    }

    if (req.url!.endsWith('.tar.zst')) {
      serve(body, from, res)
    } else {
      res.end(body)
    }
  })
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`
})

afterEach(() => {
  server.closeAllConnections()
  server.close()
  fs.rmSync(tmp, { recursive: true, force: true })
})

describe.runIf(process.platform === 'linux')('local agent', () => {
  test('installs, survives a relaunch and removes its files', async () => {
    publish(OLD)
    const first = launch()
    expect(await first.agent.act('state')).toMatchObject({
      status: 'available',
      size: expect.any(Number),
      installedSize: 300_000
    })
    expect(await first.install()).toMatchObject({ status: 'ready', version: releaseTagVersion(OLD), error: null })
    expect(first.seen.record?.fallback).toBe('lab')
    expect(first.host.added).toHaveBeenCalledOnce()

    const bytecodeCache = path.join(tmp, 'pycache')
    const cached = path.join(bytecodeCache, root, first.seen.record!.build)
    const foreign = path.join(bytecodeCache, 'elsewhere')
    fs.mkdirSync(cached, { recursive: true })
    fs.mkdirSync(foreign)
    const second = launch(OLD, { bytecodeCache })
    expect(second.seen.record?.build).toBe(first.seen.record?.build)
    await second.agent.catchUp()
    expect(fs.existsSync(cached)).toBe(true)
    const running = (await second.agent.payload())!
    expect(fs.readlinkSync(path.join(running.root, 'bin/link'))).toBe('hermes')

    expect(await second.agent.act('remove')).toMatchObject({ status: 'available', error: null })
    expect(second.host.lifecycle).toHaveBeenCalledWith(running, 'retire')
    expect(second.host.removed).toHaveBeenCalledWith('lab')
    expect(fs.readdirSync(root)).toEqual([])
    expect([fs.existsSync(cached), fs.existsSync(foreign)]).toEqual([false, true])
    expect(launch().seen.record).toBeNull()
  })

  test('an archive unpacks as it was packed, and a cut-off one is refused', async () => {
    const dir = payload(path.join(tmp, 'src'), OLD)
    const base = path.join(dir, 'agent-payload')
    const deep = path.join(base, ...Array.from({ length: 12 }, () => 'a-folder-with-a-long-name'))
    fs.mkdirSync(deep, { recursive: true })
    fs.writeFileSync(path.join(deep, 'ünïcode'), 'deep', { mode: 0o600 })
    fs.writeFileSync(path.join(base, 'large'), randomBytes(3_000_001))
    fs.linkSync(path.join(base, 'large'), path.join(base, 'same'))
    fs.utimesSync(path.join(base, 'large'), 1e9, 1e9)
    const tar = execFileSync('tar', ['--format=posix', '-cf', '-', '-C', dir, 'agent-payload'], { maxBuffer: 1e8 })
    const archive = path.join(tmp, 'agent.tar.zst')
    const into = () => fs.mkdtempSync(path.join(tmp, 'into-'))

    fs.writeFileSync(archive, zlib.zstdCompressSync(tar))
    const out = into()
    await unpackAgent(archive, out)
    expect(execFileSync('diff', ['-r', '--no-dereference', dir, out]).toString()).toBe('')
    const unpacked = (...name: string[]) => fs.statSync(path.join(out, 'agent-payload', ...name))
    expect(unpacked('bin/hermes').mode & 0o777).toBe(0o755)
    expect(unpacked('large').mtimeMs).toBe(1e12)
    expect(unpacked('same').ino).toBe(unpacked('large').ino)

    // Complete files, but not the end of the stream: then its checksum never ran.
    const padded = zlib.zstdCompressSync(Buffer.concat([tar, Buffer.alloc(1_000_000)]))

    for (const length of [padded.length - 4, 100_000]) {
      fs.writeFileSync(archive, padded.subarray(0, length))
      await expect(unpackAgent(archive, into())).rejects.toMatchObject({ code: 'verify' })
    }
  })

  test('a cancelled or dropped download resumes where it stopped', async () => {
    publish(OLD)
    serve = (body, _from, res) => void res.write(body.subarray(0, 50_000))
    const { agent, install, seen } = launch()
    await agent.act('state')
    await agent.act('install')
    await vi.waitFor(() => expect(seen.state?.received).toBe(50_000), { timeout: 15_000 })
    await expect(agent.prepareUpdate(releaseTagVersion(NEW)!, () => undefined)).rejects.toThrow(/being installed/)
    expect(await agent.act('cancel')).toMatchObject({ status: 'available', error: null })

    serve = (body, from, res) => {
      serve = whole
      res.write(body.subarray(from, from + 50_000), () => setTimeout(() => res.destroy(), 50))
    }
    expect((await install()).status).toBe('ready')
    expect(ranges).toEqual(['bytes=50000-', 'bytes=100000-'])
  })

  test.each([
    ['a wrong checksum', () => publish(OLD, { sha256: 'b'.repeat(64) }), {}, 'verify'],
    ['another release inside', () => publish(OLD, {}, NEW), {}, 'verify'],
    ['a path for a file name', () => publish(OLD, { file: '../x.tar.zst' }), {}, 'verify'],
    ['a full disk', () => publish(OLD), { freeBytes: async () => 1000 }, 'space'],
    [
      'newer saved data',
      () => publish(OLD),
      {
        checkCompatible: async () => {
          throw new LocalAgentFailure('incompatible', 'newer')
        }
      },
      'incompatible'
    ]
  ] as [string, () => void, Partial<LocalAgentHost>, string][])(
    '%s installs nothing',
    async (_name, arrange, host, error) => {
      arrange()
      const run = launch(OLD, host)
      expect(await run.install()).toMatchObject({ status: 'available', error })
      expect(run.seen.record).toBeNull()
      expect(fs.existsSync(root) ? fs.readdirSync(root).filter(name => name !== '.downloads') : []).toEqual([])
    }
  )

  test('a refused removal keeps the agent and lets it start again', async () => {
    publish(OLD)
    const run = launch(OLD, { lifecycle: async () => ({ status: 'busy', detail: 'a chat' }) })
    await run.install()
    expect(await run.agent.act('remove')).toMatchObject({ status: 'ready', error: 'busy', detail: 'a chat' })
    expect(vi.mocked(run.host.hold).mock.calls).toEqual([[true], [false]])
    expect(run.host.removed).not.toHaveBeenCalled()
    expect(await run.agent.payload()).not.toBeNull()
  })

  test.each(['remove', 'repair'] as const)('reports busy immediately for %s during an app update', async action => {
    publish(OLD)
    publish(NEW)
    const { agent, host, install } = launch()
    await install()
    let release: () => void
    serve = (body, from, res) => {
      res.write(body.subarray(from, from + 1000))
      release = () => whole(body, from + 1000, res)
    }
    const progress = vi.fn()
    const update = agent.prepareUpdate(releaseTagVersion(NEW)!, progress)
    await vi.waitFor(() => expect(progress).toHaveBeenCalled(), { timeout: 15_000 })
    const response = vi.fn()
    const request = agent.act(action).then(response)

    try {
      expect(await agent.act('state')).toMatchObject({ status: 'ready', error: null })
      expect(response).toHaveBeenCalledWith(expect.objectContaining({ status: 'ready', error: 'busy' }))
      expect(host.hold).not.toHaveBeenCalled()
    } finally {
      serve = whole
      release!()
      await Promise.all([update, request])
    }
    expect(host.lifecycle).not.toHaveBeenCalled()
    expect((await agent.act('remove')).status).toBe('available')
  })

  test('an update fetches its agent first and moves to it at the next launch', async () => {
    publish(OLD)
    publish(NEW)
    const run = launch()
    await run.install()
    const before = (await run.agent.payload())!
    const archive = files.get(`/releases/tag/${NEW}/agent.tar.zst`)!

    files.delete(`/releases/tag/${NEW}/agent.tar.zst`)
    await expect(run.agent.prepareUpdate(releaseTagVersion(NEW)!, () => undefined)).rejects.toThrow(/404/)
    files.set(`/releases/tag/${NEW}/agent.tar.zst`, archive)
    await run.agent.prepareUpdate(releaseTagVersion(NEW)!, () => undefined)
    expect(await run.agent.payload()).toEqual(before)

    const unapplied = launch(OLD)
    await unapplied.agent.catchUp()
    expect(await unapplied.agent.payload()).toEqual(before)
    expect(buildKeys(root)).toHaveLength(2)

    const updated = launch(NEW)
    const done = updated.agent.catchUp()
    const after = (await updated.agent.payload())!
    expect(updated.host.lifecycle).toHaveBeenCalledWith(after, 'adopt')
    await done
    expect((await updated.agent.act('state')).version).toBe(releaseTagVersion(NEW))
    expect(fs.existsSync(before.root)).toBe(false)

    const downgraded = launch(OLD)
    await downgraded.agent.catchUp()
    expect(await downgraded.agent.payload()).toEqual(after)
  })

  test('an app updated by hand catches up, and a release without an agent does not hold the app back', async () => {
    publish(OLD)
    const run = launch()
    await run.install()
    await run.agent.prepareUpdate(releaseTagVersion(NEW)!, () => undefined)
    expect(buildKeys(root)).toHaveLength(1)

    publish(NEW)
    await launch(NEW).agent.catchUp()
    expect((await launch(NEW).agent.act('state')).version).toBe(releaseTagVersion(NEW))
  })

  test('an app that lands on an older release than was staged still gets its own agent', async () => {
    const LATER = 'canary.20270103T000000Z-v1.0.0'
    ;[OLD, NEW, LATER].forEach(tag => publish(tag))
    const run = launch()
    await run.install()
    await run.agent.prepareUpdate(releaseTagVersion(LATER)!, () => undefined)

    await launch(NEW).agent.catchUp()
    expect((await launch(NEW).agent.act('state')).version).toBe(releaseTagVersion(NEW))
  })

  test('damaged files are reported and repaired', async () => {
    publish(OLD)
    const run = launch()
    await run.install()
    fs.rmSync((await run.agent.payload())!.shim)
    await expect(run.agent.payload()).rejects.toThrow(/damaged/)
    expect((await run.agent.act('state')).status).toBe('damaged')
    expect((await run.install()).status).toBe('ready')
    await run.agent.catchUp()
    expect(buildKeys(root)).toHaveLength(1)
  })

  test('an agent that looks intact can be repaired, and removed when its helper cannot run', async () => {
    publish(OLD)
    let inUse = true
    const run = launch(OLD, {
      lifecycle: async () => ({ status: 'broken', detail: 'no module' }),
      storeInUse: async () => inUse
    })
    await run.install()
    run.agent.chose('lastUsed')
    const before = run.seen.record!.build
    expect((await run.agent.act('install')).status).toBe('ready')

    await run.agent.act('repair')
    await vi.waitFor(() => expect(run.seen.state?.status).toBe('ready'), { timeout: 15_000 })
    expect(run.seen.record!.build).not.toBe(before)
    expect(launch().seen.record?.chosen).toEqual(['lastUsed'])

    expect(await run.agent.act('remove')).toMatchObject({ status: 'ready', error: 'in-use' })
    inUse = false
    expect(await run.agent.act('remove')).toMatchObject({ status: 'available', error: null })
  })

  test('a lost source install stays damaged when its repair is cancelled or fails', async () => {
    publish(OLD)
    let source: null | string = ''
    const run = launch(OLD, { findExisting: async () => source, hasSourceInstall: async () => source === '' })
    await run.install()
    source = null
    expect((await run.agent.act('state')).status).toBe('damaged')

    serve = (body, _from, res) => void res.write(body.subarray(0, 50_000))
    await run.agent.act('install')
    await vi.waitFor(() => expect(run.seen.state?.received).toBe(50_000), { timeout: 15_000 })
    expect(await run.agent.act('cancel')).toMatchObject({ status: 'damaged', error: null })

    serve = (_body, _from, res) => void res.destroy()
    expect(await run.install()).toMatchObject({ status: 'damaged', error: 'network' })
    serve = whole
    expect(await run.install()).toMatchObject({ status: 'ready', borrowed: false })
  })

  test('space held by another release’s partial download counts as free', async () => {
    publish(OLD)
    fs.mkdirSync(path.join(root, '.downloads'), { recursive: true })
    const stale = path.join(root, '.downloads', `${'c'.repeat(64)}.tar.zst`)
    fs.writeFileSync(stale, 'old')
    const run = launch(OLD, { freeBytes: async () => (fs.existsSync(stale) ? 0 : 1e12) })
    expect((await run.install()).status).toBe('ready')
  })

  test('repair downloads once, and uses a build already fetched', async () => {
    publish(OLD)
    publish(NEW)
    const run = launch()
    await run.install()
    fs.rmSync((await run.agent.payload())!.shim)
    const damaged = launch()
    await damaged.agent.catchUp()
    expect(buildKeys(root)).toHaveLength(1)

    await damaged.install()
    await damaged.agent.prepareUpdate(releaseTagVersion(NEW)!, () => undefined)
    fs.rmSync((await damaged.agent.payload())!.shim)
    files.delete(`/releases/tag/${NEW}/agent.tar.zst`)
    const later = launch(OLD, { findRelease: () => fetchAgentRelease(origin, NEW, LINUX) })
    expect(await later.install()).toMatchObject({ status: 'ready', version: releaseTagVersion(NEW) })
  })

  test('another install is borrowed, followed and never removed', async () => {
    let other = payload(path.join(tmp, 'other-1'), OLD)
    const run = launch(OLD, { findExisting: async () => other })
    expect((await run.agent.act('state')).status).toBe('existing')
    expect(await run.install()).toMatchObject({ status: 'ready', borrowed: true })

    fs.rmSync(other, { recursive: true })
    other = payload(path.join(tmp, 'other-2'), NEW)
    expect((await run.agent.payload())!.root).toBe(path.join(other, 'agent-payload'))
    await run.agent.prepareUpdate(releaseTagVersion(NEW)!, () => undefined)

    expect((await run.agent.act('remove')).status).toBe('existing')
    expect(run.host.lifecycle).not.toHaveBeenCalled()
    expect(fs.existsSync(other)).toBe(true)
  })

  test('install downloads only what the user was shown', async () => {
    publish(OLD)
    feed(OLD)
    let offline = true
    const run = launch(NEW, {
      findRelease: async () => {
        if (offline) {
          throw new LocalAgentFailure('network', 'offline')
        }

        return findAgentRelease(origin, NEW, LINUX)
      }
    })
    expect(await run.agent.act('state')).toMatchObject({ status: 'available', size: null, error: 'network' })

    offline = false
    await run.agent.act('install')
    await vi.waitFor(() => expect(run.seen.state?.status).toBe('available'), { timeout: 15_000 })
    const shown = run.seen.state!
    expect(shown).toMatchObject({ status: 'available', installedSize: 300_000, error: null })
    expect(shown.size).toBe(files.get(`/releases/tag/${OLD}/agent.tar.zst`)!.length)

    publish(NEW, { unpackedSize: 400_000 })
    const newer = await run.install()
    expect(newer).toMatchObject({ status: 'available', installedSize: 400_000 })
    expect(newer.size).toBe(files.get(`/releases/tag/${NEW}/agent.tar.zst`)!.length)
    expect(buildKeys(root)).toEqual([])

    expect(await run.install()).toMatchObject({ status: 'ready', version: releaseTagVersion(NEW) })
  })

  test('without its own agent the app offers the current one, or none', async () => {
    expect((await launch().agent.act('state')).status).toBe('unavailable')
    publish(OLD)
    feed(OLD)
    expect((await findAgentRelease(origin, NEW, LINUX))?.tag).toBe(OLD)
  })

  test('an install that cannot read the saved data is not borrowed', async () => {
    publish(NEW)
    const others = [payload(path.join(tmp, 'other-1'), OLD)]
    const refused = new Set([path.join(others[0], 'agent-payload')])
    const run = launch(NEW, {
      findExisting: async (skip = []) => others.find(dir => !skip.includes(dir)) ?? null,
      checkCompatible: async found => {
        if (refused.has(found.root)) {
          throw new LocalAgentFailure('incompatible', 'newer')
        }
      }
    })
    expect(await run.agent.act('state')).toMatchObject({ status: 'available', installedSize: 300_000 })
    expect(await run.install()).toMatchObject({ status: 'ready', borrowed: false })
    await run.agent.act('remove')

    refused.clear()
    await run.agent.act('state')
    const kept = others[0]
    const again = launch(NEW, { findExisting: run.host.findExisting, checkCompatible: run.host.checkCompatible })
    expect(await again.install()).toMatchObject({ status: 'ready', borrowed: true })
    const other = payload(path.join(tmp, 'other-2'), OLD)
    others.unshift(other)
    refused.add(path.join(other, 'agent-payload'))
    expect((await again.agent.payload())!.root).toBe(path.join(kept, 'agent-payload'))
    expect(again.seen.record?.borrowed).toBe(kept)

    others.pop()
    const third = launch(NEW, { findExisting: run.host.findExisting, checkCompatible: run.host.checkCompatible })
    await third.agent.act('remove')
    others.push(kept)
    expect(await third.install()).toMatchObject({ status: 'ready', borrowed: true })
    expect(third.seen.record?.borrowed).toBe(kept)
  })

  test.each(['', null])('a rejected previous build stays rejected with fallback %j', async source => {
    const builds = [payload(path.join(tmp, 'previous'), OLD)]
    const first = launch(OLD, { findExisting: async () => builds[0] })
    await first.install()

    // Another install wrote newer data while Light was closed. Neither bundle can read it now.
    builds.unshift(payload(path.join(tmp, 'other'), NEW))
    const checkCompatible = vi.fn(async () => {
      throw new LocalAgentFailure('incompatible', 'newer data')
    })
    const { agent, host } = launch(NEW, {
      findExisting: async (skip = []) => builds.find(dir => !skip.includes(dir)) ?? source,
      checkCompatible,
      holdBorrowed: vi.fn(async () => true)
    })
    const result = agent.payload()
    if (source === '') {
      await expect(result).resolves.toBeNull()
      expect(launch().seen.record?.borrowed).toBe('')
    } else {
      await expect(result).rejects.toThrow(/damaged|incompatible/i)
      expect((await agent.act('state')).status).toBe('damaged')
    }
    expect(checkCompatible).toHaveBeenCalledWith(expect.objectContaining({ root: path.join(builds[1], 'agent-payload') }))
    expect(host.holdBorrowed).not.toHaveBeenCalled()
  })

  test('builds stay while the record of what was installed cannot be read', async () => {
    publish(OLD)
    await launch().install()
    const record = path.join(root, 'agent.json')
    const saved = fs.readFileSync(record)
    fs.writeFileSync(record, '{')
    await launch().agent.catchUp()
    expect(buildKeys(root)).toHaveLength(1)

    fs.writeFileSync(record, saved)
    expect((await launch().agent.act('state')).status).toBe('ready')
  })

  test('a failed switch to the agent keeps the remote that was in front', async () => {
    publish(OLD)
    const run = launch()
    await run.install()
    await expect(run.agent.withoutFallback(async () => Promise.reject(new Error('disk')))).rejects.toThrow('disk')
    expect(launch().seen.record?.fallback).toBe('lab')

    await run.agent.withoutFallback(async () => expect(run.seen.record?.fallback).toBe(''))
    expect(launch().seen.record?.fallback).toBe('')
  })

  test('separate Hermes homes and app data get separate stores', () => {
    const env = { XDG_DATA_HOME: '/data' }
    const usual = agentStoreRoot(env, '/u', '/u/.hermes', OLD)
    expect(usual).toBe('/data/hermes/light-agent')

    const others = [
      agentStoreRoot(env, '/u', '/u/.hermes-beta', OLD),
      agentStoreRoot(env, '/u', '/elsewhere', OLD),
      agentStoreRoot({ ...env, HERMES_DATA_DIR_SUFFIX: '-beta' }, '/u', '/u/.hermes', OLD),
      agentStoreRoot({ ...env, HERMES_DESKTOP_USER_DATA_DIR: '/rehearsal' }, '/u', '/u/.hermes', OLD)
    ]
    expect(new Set([usual, ...others]).size).toBe(5)
    expect(others.every(other => other.endsWith('/hermes/light-agent'))).toBe(true)
  })

  test('a failure to move windows off a removed agent still deletes its files and is reported', async () => {
    publish(OLD)
    const errors: unknown[] = []
    const run = launch(OLD, {
      removed: async () => Promise.reject(new Error('locked')),
      changed: state => {
        run.seen.state = state

        if (state.status === 'available') {
          errors.push(state.error)
        }
      }
    })
    await run.install()
    errors.length = 0
    expect(await run.agent.act('remove')).toMatchObject({
      status: 'available',
      installedSize: 300_000,
      error: 'failed',
      detail: 'locked'
    })
    expect(buildKeys(root)).toHaveLength(0)
    expect(run.host.unlinkCli).toHaveBeenCalled()
    expect(errors).not.toContain(null)
  })

  test('an app unpacked outside the shared cache is found through its CLI link', () => {
    const bin = path.join(tmp, 'bin')
    const cache = path.join(tmp, 'share', 'hermes', 'bundles')
    const link = (dir: string) => {
      payload(dir, OLD)
      fs.rmSync(path.join(bin, 'hermes'), { force: true })
      fs.symlinkSync(path.join(dir, 'agent-payload', 'bin', 'hermes'), path.join(bin, 'hermes'))
    }
    fs.mkdirSync(bin)
    expect(linkedInPlace(bin, cache)).toBeNull()

    for (const managed of [path.join(cache, 'k1'), path.join(tmp, 'share', 'hermes', 'light-agent', 'k2')]) {
      link(managed)
      expect(linkedInPlace(bin, cache)).toBeNull()
    }

    const unpacked = path.join(fs.realpathSync(tmp), 'squashfs-root', 'resources')
    link(unpacked)
    expect(linkedInPlace(bin, cache)).toBe(unpacked)
  })

  test('only choosing the agent as primary ends the fallback to a remote', async () => {
    publish(OLD)
    const run = launch()
    await run.install()
    run.agent.primaryChosen('home')
    expect(launch().seen.record?.fallback).toBe('home')
    run.agent.primaryChosen('local')
    expect(launch().seen.record?.fallback).toBe('')
  })

  test('a retained build is checked once per launch and kept ahead of a source install', async () => {
    const kept = payload(path.join(tmp, 'kept'), OLD)
    await launch(OLD, { findExisting: async () => kept }).install()
    const checkCompatible = vi.fn(async () => undefined)
    const { agent } = launch(OLD, { findExisting: async () => '', checkCompatible })
    await Promise.all([agent.payload(), agent.payload()])
    expect((await agent.payload())!.root).toBe(path.join(kept, 'agent-payload'))
    expect(checkCompatible).toHaveBeenCalledOnce()
  })

  test('a build refused after disconnecting is not reused from memory', async () => {
    const builds = [payload(path.join(tmp, 'a'), OLD), payload(path.join(tmp, 'b'), OLD)]
    let refused = ''
    const run = launch(OLD, {
      findExisting: async (skip = []) => builds.find(dir => !skip.includes(dir)) ?? null,
      checkCompatible: async found => {
        if (found.root === refused) {
          throw new LocalAgentFailure('incompatible', 'newer')
        }
      }
    })
    await run.install()
    await run.agent.payload()
    refused = path.join(builds[0], 'agent-payload')
    await run.agent.act('remove')
    await run.install()
    expect(run.seen.record?.borrowed).toBe(builds[1])
    expect((await run.agent.payload())!.root).toBe(path.join(builds[1], 'agent-payload'))
  })

  test('choosing a remote after the agent puts a remote in front again', async () => {
    publish(OLD)
    const run = launch()
    await run.install()
    run.agent.primaryChosen('local')
    run.agent.primaryChosen('home')
    expect(launch().seen.record).toMatchObject({ fallback: 'home', chosen: ['default', 'lastUsed'] })
    await run.agent.act('remove')
    expect(run.host.removed).toHaveBeenCalledWith('home')
  })
})
