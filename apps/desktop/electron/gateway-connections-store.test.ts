import assert from 'node:assert/strict'
import type * as ChildProcess from 'node:child_process'
import { execFile } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { promisify } from 'node:util'
import { Worker } from 'node:worker_threads'

import { afterEach, test, vi } from 'vitest'

const aclExec = vi.hoisted(() => ({
  calls: [] as { args: readonly string[]; file: string }[],
  onStage: undefined as ((target: string) => void) | undefined,
  sid: 'S-1-5-21-200-300-400-500'
}))

// hardening.ts resolves the user SID and writes the DACL through
// execFileSync; keep the real execFile for the Python interop tests.
vi.mock('node:child_process', async importActual => {
  const actual = await importActual<typeof ChildProcess>()
  const execFileSync = ((file: string, args: readonly string[]) => {
    if (file !== 'icacls' && file !== 'whoami' && !file.endsWith('whoami.exe')) {
      throw new Error(`unexpected execFileSync in the gateway store test: ${file}`)
    }

    aclExec.calls.push({ args, file })

    if (file === 'icacls') {
      if (String(args[0]).endsWith('.tmp')) {
        aclExec.onStage?.(String(args[0]))
      }

      return ''
    }

    return `"CORP\\me","${aclExec.sid}"\r\n`
  }) as typeof actual.execFileSync

  return { ...actual, default: { ...actual, execFileSync }, execFileSync }
})

import { applyConnectionConfigAtomically } from './connection-config-apply'
import { createConnectionConfigStore } from './connection-config-file'
import {
  mergeConnectionInput,
  normalizeConnectionInput,
  normalizeRegistry,
  reconcileAppliedGlobalConnection
} from './connection-registry'
import {
  createGatewayConnectionsStore,
  GATEWAY_CONNECTION_TOKENS_FILE,
  GATEWAY_CONNECTIONS_FILE,
  readLegacyUserDataRegistry,
  registryChanges,
  withStoreLockSync
} from './gateway-connections-store'
import { createNativeAccessTokenCoordinator, NativeAuthChangedError } from './native-access-token'
import { parseTokenResponse } from './native-oauth'
import { createNativeTokenCache, loadNativeTokenSet, persistNativeTokenSet } from './native-token-store'
import { mintGatewayWsTicketWithRetries } from './oauth-rest-request'
import { parseAgentTokenResponse } from './portal-oauth'
import { RemoteLogins } from './remote-logins'
import { createBrowserHeaderLookup } from './remote-ws-headers'

// Desktop (this module) and the Webapp's Python server (hermes_cli/gateway_connections.py)
// keep ONE saved-gateways list. Existing Desktop users must keep everything on the move.
const repo = path.resolve(import.meta.dirname, '../../..')
const python = process.env.HERMES_PYTHON || 'python3'

const fixture = JSON.parse(
  fs.readFileSync(path.join(repo, 'tests/fixtures/gateway_connections/normalize_cases.json'), 'utf8')
)

const dirs: string[] = []

afterEach(() => {
  for (const dir of dirs.splice(0)) {
    fs.rmSync(dir, { force: true, recursive: true })
  }
})

function scratch() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-gw-conns-'))
  dirs.push(dir)
  const root = path.join(dir, 'hermes')
  const userData = path.join(dir, 'userData')
  fs.mkdirSync(root, { recursive: true })
  fs.mkdirSync(userData, { recursive: true })

  return { dir, root, userData }
}

// safeStorage stand-in: "enc:<x>" opens to <x>; "locked:" never opens.
const decrypt = (secret: any) => {
  if (!secret || typeof secret !== 'object') {
    return ''
  }

  if (secret.encoding !== 'safeStorage') {
    return String(secret.value || '')
  }

  const value = Buffer.from(String(secret.value || ''), 'base64').toString('utf8')

  return value.startsWith('enc:') ? value.slice(4) : ''
}

const sealed = (plain: string) => ({ encoding: 'safeStorage', value: Buffer.from(`enc:${plain}`).toString('base64') })
const locked = { encoding: 'safeStorage', value: Buffer.from('locked:x').toString('base64') }

function storeFor(root: string, userData: string, v1: unknown = {}) {
  return createGatewayConnectionsStore({
    root,
    userData,
    legacyRegistry: () => readLegacyUserDataRegistry(userData, v1),
    decrypt
  })
}

const readJson = (file: string) => JSON.parse(fs.readFileSync(file, 'utf8'))
const writeJson = (file: string, doc: unknown) => fs.writeFileSync(file, JSON.stringify(doc))

function browserRoutes() {
  const { root, userData } = scratch()
  const config = createConnectionConfigStore(path.join(userData, 'connection.json'))
  const registry = storeFor(root, userData)
  config.write({ mode: 'local', remote: {}, profiles: {} })
  registry.read()
  const lookup = createBrowserHeaderLookup(config, registry, (_url, current, saved) => ({
    mode: current.mode,
    route: saved.connections.find(row => row.id === 'work')?.url ?? ''
  }))

  return { config, registry, lookup }
}

test('warm browser header checks start together and do not stat either file synchronously', async () => {
  const { config, registry, lookup } = browserRoutes()
  const hold = Promise.withResolvers<void>()
  const original = fs.promises.stat.bind(fs.promises)
  const stat = vi.spyOn(fs.promises, 'stat').mockImplementationOnce(async file => {
    await hold.promise

    return original(file)
  })
  const sync = vi.spyOn(fs, 'statSync')

  try {
    const events: string[] = []
    const pending = lookup('https://gateway.example/login').then(result => {
      events.push('headers')

      return result
    })
    const observedFiles = stat.mock.calls.map(([file]) => file)
    assert.deepEqual(observedFiles, [config.file, registry.file])
    await new Promise<void>(resolve => setImmediate(resolve))
    events.push('tick')
    hold.resolve()
    assert.deepEqual(await pending, { mode: 'local', route: '' })
    assert.deepEqual(events, ['tick', 'headers'])
    assert.equal(
      sync.mock.calls.some(([file]) => file === config.file || file === registry.file),
      false
    )
  } finally {
    hold.resolve()
    stat.mockRestore()
    sync.mockRestore()
  }
})

test('a settings write and registry invalidation win while a browser header check is pending', async () => {
  const { config, registry, lookup } = browserRoutes()
  const observed = fs.statSync(registry.file)
  const hold = Promise.withResolvers<fs.Stats>()
  const stat = vi
    .spyOn(fs.promises, 'stat')
    .mockResolvedValueOnce(fs.statSync(config.file))
    .mockReturnValueOnce(hold.promise)

  try {
    const pending = lookup('https://gateway.example/login')
    await new Promise<void>(resolve => setImmediate(resolve))
    config.write({ mode: 'ssh', remote: {}, profiles: {} })
    const doc = readJson(registry.file)
    doc.connections.push({ id: 'work', kind: 'remote', label: 'Work', url: 'https://work.example' })
    doc.revision++
    writeJson(registry.file, doc)
    registry.invalidate()
    hold.resolve(observed)
    assert.deepEqual(await pending, { mode: 'ssh', route: 'https://work.example' })
  } finally {
    hold.resolve(observed)
    stat.mockRestore()
  }
})

test.each([0, 1])('an external rewrite wins while route stat %i is delayed', async delayed => {
  const { config, registry, lookup } = browserRoutes()
  const before = [fs.statSync(config.file), fs.statSync(registry.file)]
  const hold = Promise.withResolvers<fs.Stats>()
  const first = before.map(stat => Promise.resolve(stat))
  first[delayed] = hold.promise
  const stat = vi.spyOn(fs.promises, 'stat').mockReturnValueOnce(first[0]).mockReturnValueOnce(first[1])

  try {
    const pending = lookup('https://gateway.example/login')
    await new Promise<void>(resolve => setImmediate(resolve))
    // Neither writer updates this process's cache or fires its file watcher.
    writeJson(config.file, { mode: 'ssh', remote: {}, profiles: {} })
    const doc = readJson(registry.file)
    doc.connections.push({ id: 'work', kind: 'remote', label: 'Work', url: 'https://work.example' })
    doc.revision++
    writeJson(registry.file, doc)
    hold.resolve(before[delayed])

    assert.deepEqual(await pending, { mode: 'ssh', route: 'https://work.example' })
  } finally {
    hold.resolve(before[delayed])
    stat.mockRestore()
  }
})

test('a request after detach must recheck a shared second observation that started before detach', async () => {
  const { config, registry } = browserRoutes()
  const url = 'https://work.example'
  const doc = readJson(registry.file)
  doc.connections.push({ id: 'work', kind: 'remote', label: 'Work', url })
  writeJson(registry.file, doc)
  const lookup = createBrowserHeaderLookup(config, registry, (target, _config, current) => ({
    route: current.connections.find(row => row.id === 'work' && row.url === target)?.url ?? ''
  }))
  assert.deepEqual(await lookup(url), { route: url })

  const ready = Promise.withResolvers<void>()
  const held = Promise.withResolvers<fs.Stats>()
  const before = fs.statSync(registry.file)
  const settings = fs.statSync(config.file)
  const stat = vi
    .spyOn(fs.promises, 'stat')
    .mockResolvedValueOnce(settings)
    .mockResolvedValueOnce(before)
    .mockResolvedValueOnce(settings)
    .mockImplementationOnce(() => {
      ready.resolve()

      return held.promise
    })

  try {
    const earlier = lookup('https://other.example')
    await ready.promise
    // The old stat has sampled the file but hasn't delivered its result yet.
    doc.connections.pop()
    writeJson(registry.file, doc)
    const later = lookup(url)
    held.resolve(before)
    assert.deepEqual(await Promise.all([earlier, later]), [{ route: '' }, { route: '' }])
  } finally {
    held.resolve(before)
    stat.mockRestore()
  }
})

test('a detach during a registry read cannot stamp the old credentials with the new revision', async () => {
  const { config, registry } = browserRoutes()
  const url = 'https://work.example'
  const detached = registry.file + '.next'
  const doc = readJson(registry.file)
  writeJson(detached, { ...doc, revision: doc.revision + 2 })
  const headers = { 'X-Access': { encoding: 'plain', value: 'before-detach' } }
  doc.connections.push({ id: 'work', kind: 'remote', label: 'Work', url, headers })
  doc.revision++
  writeJson(registry.file, doc)
  const lookup = createBrowserHeaderLookup(config, registry, (target, _config, current) => ({
    access: decrypt(current.connections.find(row => row.url === target)?.headers?.['X-Access'])
  }))

  // Emulate the other writer replacing the file after the read obtained its
  // bytes, before the store can remember them. The next request starts later.
  const readFile = fs.readFileSync.bind(fs)
  const read = vi.spyOn(fs, 'readFileSync').mockImplementationOnce(() => {
    const raw = readFile(registry.file, 'utf8')
    fs.renameSync(detached, registry.file)

    return raw
  })
  try {
    await lookup('https://other.example')
    assert.equal(read.mock.calls[0][0], registry.file)
  } finally {
    read.mockRestore()
  }

  assert.deepEqual(await lookup(url), { access: '' })
})

test('a single sharing error retries both observations before using browser credentials', async () => {
  const { registry, lookup } = browserRoutes()
  const url = 'https://work.example'
  const stat = vi.spyOn(fs.promises, 'stat').mockRejectedValueOnce(Object.assign(new Error('busy'), { code: 'EPERM' }))
  try {
    assert.deepEqual(await lookup(url), { mode: 'local', route: '' })
  } finally {
    stat.mockRestore()
  }

  const doc = readJson(registry.file)
  doc.connections.push({ id: 'work', kind: 'remote', label: 'Work', url })
  doc.revision++
  writeJson(registry.file, doc)
  const read = vi.spyOn(fs, 'readFileSync').mockImplementationOnce(() => {
    throw Object.assign(new Error('replacing'), { code: 'EBUSY' })
  })
  try {
    assert.deepEqual(await lookup(url), { mode: 'local', route: url })
    assert.equal(read.mock.calls[0][0], registry.file)
  } finally {
    read.mockRestore()
  }
})

test('a sharing error during strict config reload cannot preserve the previous mode', async () => {
  const { config, lookup } = browserRoutes()
  writeJson(config.file, { mode: 'remote', remote: { url: 'https://work.example' }, profiles: {} })
  const read = vi.spyOn(fs, 'readFileSync').mockImplementationOnce(() => {
    throw Object.assign(new Error('locked'), { code: 'EBUSY' })
  })
  try {
    assert.equal((await lookup('https://work.example')).mode, 'remote')
    assert.equal(read.mock.calls[0][0], config.file)
  } finally {
    read.mockRestore()
  }
})

test('a stuck worker cannot prevent two fresh samples after the async pool recovers', async () => {
  const { config, registry, lookup } = browserRoutes()
  const url = 'https://work.example'
  const hold = Promise.withResolvers<fs.Stats>()
  const stat = vi.spyOn(fs.promises, 'stat').mockReturnValue(hold.promise)
  const post = vi.spyOn(Worker.prototype, 'postMessage').mockImplementation(() => {})
  vi.useFakeTimers()
  try {
    const first = assert.rejects(lookup(url), /timed out/)
    // Pool deadline, worker deadline, then one turn for any queued reply.
    await vi.advanceTimersByTimeAsync(2101)
    await first
    await assert.rejects(lookup(url), /still unavailable/)
    assert.equal(stat.mock.calls.length, 2)
    assert.equal(post.mock.calls.length, 1)
    hold.resolve(fs.statSync(registry.file))
    await vi.advanceTimersByTimeAsync(0)
    stat.mockRestore()

    const reads = vi.spyOn(fs.promises, 'stat').mockImplementation(async file => {
      await new Promise<void>(resolve => setTimeout(resolve, 150))

      return fs.statSync(file)
    })
    try {
      const headers = { mode: 'local', route: '' }
      const recovered = Promise.all([lookup(url), lookup(url)])
      const checked = assert.doesNotReject(recovered)
      await vi.advanceTimersByTimeAsync(310)
      await checked
      assert.deepEqual(await recovered, [headers, headers])
      assert.deepEqual(
        reads.mock.calls.map(([file]) => file),
        [config.file, registry.file, config.file, registry.file]
      )
      assert.equal(post.mock.calls.length, 1)
    } finally {
      reads.mockRestore()
    }
  } finally {
    vi.useRealTimers()
    stat.mockRestore()
    const worker = post.mock.contexts[0]
    post.mockRestore()
    if (worker instanceof Worker) {
      await worker.terminate()
    }
  }
})

test('an unreadable config never supplies its cached token or prevents registry checks', async () => {
  const { config, registry } = browserRoutes()
  const url = 'https://work.example'
  config.write({ mode: 'remote', remote: { url }, profiles: {} })
  const lookup = createBrowserHeaderLookup(config, registry, (_url, current, saved) => ({
    current: current.mode,
    route: saved.connections.find(row => row.id === 'work')?.url ?? ''
  }))
  assert.deepEqual(await lookup(url), { current: 'remote', route: '' })
  const doc = readJson(registry.file)
  doc.connections.push({ id: 'work', kind: 'remote', label: 'Work', url })
  doc.revision++
  writeJson(registry.file, doc)
  const original = fs.promises.stat.bind(fs.promises)
  const stat = vi.spyOn(fs.promises, 'stat').mockImplementation(file => {
    if (file === config.file) {
      throw Object.assign(new Error('access denied'), { code: 'EACCES' })
    }

    return original(file)
  })
  try {
    assert.deepEqual(await lookup(url), { current: 'local', route: url })
    assert.deepEqual(await lookup('wss://work.example'), { current: 'local', route: url })
    fs.unlinkSync(registry.file)
    fs.mkdirSync(registry.file)
    await assert.rejects(lookup(url))
  } finally {
    stat.mockRestore()
  }
  assert.equal(config.read().mode, 'remote')
})

test('a failed registry read cannot send cached browser credentials after a detach', async () => {
  const { config, registry } = browserRoutes()
  const doc = readJson(registry.file)
  const url = 'https://work.example'
  const headers = { 'X-Access': { encoding: 'plain', value: 'before-detach' } }
  doc.connections.push({ id: 'work', kind: 'remote', label: 'Work', url, headers })
  doc.revision++
  writeJson(registry.file, doc)
  const lookup = createBrowserHeaderLookup(config, registry, (_url, _config, current) => ({
    access: decrypt(current.connections.find(row => row.id === 'work')?.headers?.['X-Access'])
  }))

  assert.deepEqual(await lookup(url), { access: 'before-detach' })
  doc.connections.pop()
  doc.revision++
  writeJson(registry.file, doc)
  const deny = () => {
    throw Object.assign(new Error('access denied'), { code: 'EACCES' })
  }
  const read = vi.spyOn(fs, 'readFileSync').mockImplementationOnce(deny).mockImplementationOnce(deny)
  try {
    await assert.rejects(lookup(url), /access denied/)
    assert.deepEqual(
      read.mock.calls.map(([file]) => file),
      [registry.file, registry.file]
    )
  } finally {
    read.mockRestore()
  }
  assert.deepEqual(await lookup(url), { access: '' })
})

test.each(['{', '\uFEFF{"mode":"remote"}'])(
  'an invalid connection file clears the previous remote without canceling browser traffic: %s',
  async text => {
    const { config, registry } = browserRoutes()
    const url = 'https://gateway.example'
    const lookup = createBrowserHeaderLookup(config, registry, (_url, current) => ({
      mode: current.mode,
      ...current.remote
    }))
    config.write({ mode: 'remote', remote: { url }, profiles: {} })
    assert.equal((await lookup(url)).url, url)

    fs.writeFileSync(config.file, text)
    assert.deepEqual(await lookup(url), { mode: 'local' })
    assert.equal(fs.readFileSync(config.file, 'utf8'), text)

    fs.unlinkSync(config.file)
    assert.equal(config.read().mode, 'local')
    assert.deepEqual(await lookup(url), { mode: 'local' })

    fs.mkdirSync(config.file)
    // An ordinary settings fallback cannot turn an I/O error into a cache hit.
    assert.equal(config.read().mode, 'local')
    assert.deepEqual(await lookup(url), { mode: 'local' })
  }
)

test('blocked filesystem workers cannot hold up warm browser requests or hide an external edit', async () => {
  const { config, registry, lookup } = browserRoutes()
  const observed = fs.statSync(registry.file)
  const hold = Promise.withResolvers<fs.Stats>()
  const stat = vi.spyOn(fs.promises, 'stat').mockReturnValue(hold.promise)
  const sync = vi.spyOn(fs, 'statSync')

  try {
    const http = 'https://gateway.example'
    const socket = 'wss://gateway.example/ws'
    const replies = await Promise.all([lookup(http), lookup(socket)])
    assert.deepEqual(replies, [
      { mode: 'local', route: '' },
      { mode: 'local', route: '' }
    ])
    assert.equal(
      sync.mock.calls.some(([file]) => file === config.file || file === registry.file),
      false
    )

    const doc = readJson(registry.file)
    doc.connections.push({ id: 'work', kind: 'remote', label: 'Work', url: http })
    writeJson(registry.file, doc)
    assert.deepEqual(await lookup(socket), { mode: 'local', route: http })
    fs.unlinkSync(registry.file)
    fs.mkdirSync(registry.file)
    await assert.rejects(lookup(http))
    // Neither a burst nor follow-up lookups queue extra work in the blocked pool.
    assert.deepEqual(
      stat.mock.calls.map(([file]) => file),
      [config.file, registry.file]
    )
  } finally {
    hold.resolve(observed)
    stat.mockRestore()
    sync.mockRestore()
  }
})

const tokenSet = (access: string) => ({
  accessToken: access,
  refreshToken: `rt-${access}`,
  expiresAt: 99,
  provider: 'p',
  userId: 'u'
})

const link = { accountId: 'u:o', machineId: 'm1' }
const hand = {
  id: 'hand', kind: 'remote', label: 'Hand', url: 'https://hand.example', authMode: 'oauth',
  cloudAccountId: link.accountId, cloudMachineId: link.machineId
}

test.each(['linked', 'linked, id left out', 'legacy', 'legacy replacement'])('ticket renewal preserves the selected login: %s', async mode => {
  const { root, userData } = scratch()
  const store = storeFor(root, userData)
  const { url } = hand
  writeJson(path.join(userData, 'connections.json'), { version: 2, connections: [hand] })
  const cache = createNativeTokenCache(store.nativeTokenIo(), u => u)
  const linked = mode.startsWith('linked')
  cache.store(url, { ...tokenSet('before'), loginId: linked ? 'native:A' : undefined })
  const coordinator = createNativeAccessTokenCoordinator({
    loadTokens: cache.load, clearTokens: cache.clear, storeTokens: cache.store,
    commitRefresh: cache.commitRefresh, normalizeBaseUrl: u => u, tokenNeedsRefresh: () => true,
    isRefreshAuthRejection: () => false,
    refreshTokens: async (_, old) => ({ ...tokenSet('rotated'), loginId: mode === 'linked' ? old.loginId : undefined })
  })
  const logins = new RemoteLogins(() => {}, cache)
  const first = logins.dial(url, 'test')
  const issue = () => mintGatewayWsTicketWithRetries(url, {
    ensureNativeAccessToken: coordinator.ensure, fetchJsonViaOauthSession: vi.fn(),
    fetchJson: async (_, __, options) => {
      assert.equal(options.bearer, 'rotated')
      return { ticket: 'ticket' }
    }
  })
  assert.equal(await logins.mint(url, issue), 'ticket')
  cache.forgetMemory()
  assert.equal(await logins.mint(url, async () => 'second'), 'second')
  assert.equal(logins.dial(url, 'test'), first)
  if (mode === 'legacy replacement') {
    cache.store(url, tokenSet('other'))
    assert.throws(() => logins.dial(url, 'test'))
  }
  const post = vi.fn(async (_url: string, _body: unknown) => ({ revoked: true }))
  const result = await logins.logout(url, {
    clear: coordinator.clearTokens, cloud: () => false, post,
    clearCookies: async () => true, liveCookies: async () => false
  })
  assert.equal(result.remoteConfirmed, linked)
  assert.deepEqual(post.mock.calls.map(call => call[1]), linked
    ? [{ token: 'rt-rotated', access_token: 'rotated', login_id: 'native:A' }]
    : [])
  assert.equal(loadNativeTokenSet(url, store.nativeTokenIo())?.accessToken, mode === 'legacy replacement' ? 'other' : undefined)
})

test.each(['replacement', 'replacement reloaded', 'rotation', 'contention', 'failed save', 'failed save then reload'])('cached sign-out: %s', async mode => {
  const { dir, root, userData } = scratch()
  const store = storeFor(root, userData)
  const { url } = hand
  writeJson(path.join(userData, 'connections.json'), { version: 2, connections: [hand] })
  const desktop = createNativeTokenCache(store.nativeTokenIo(), u => u)
  const coordinator = createNativeAccessTokenCoordinator({
    loadTokens: desktop.load, clearTokens: desktop.clear, storeTokens: desktop.store,
    commitRefresh: desktop.commitRefresh, normalizeBaseUrl: u => u, tokenNeedsRefresh: () => false,
    isRefreshAuthRejection: () => false, refreshTokens: async (_, tokens) => tokens
  })
  const events: string[] = []
  const logins = new RemoteLogins(event => events.push(event), desktop)
  const id = () => new URL(logins.dial(url, 'test')).searchParams.get('desktop_login')
  const disk = () => loadNativeTokenSet(url, store.nativeTokenIo())?.accessToken
  const web = (name: string, hold = false) => promisify(execFile)(python, ['-c', `
from hermes_cli import gateway_connections as store, gateway_connections_oauth as oauth
from contextlib import contextmanager
import os, pathlib, time
original = store._locked
@contextmanager
def locked(file):
    with original(file) as owns:
        (pathlib.Path(os.environ['HOME']) / 'ready').touch()
        time.sleep(0.5)
        yield owns
${hold ? 'store._locked = locked' : ''}
oauth._store_tokens('hand', '${url}', ${JSON.stringify({ ...tokenSet(name), loginId: `native:${name}` })})`], {
    env: { HERMES_HOME: root, HOME: dir, PATH: process.env.PATH, PYTHONPATH: repo }
  })
  if (mode.startsWith('failed save')) {
    id()
    await web('older')
    desktop.forgetMemory()
    logins.signIn(url)
    id()
  }
  const rename = fs.renameSync
  const spy = vi.spyOn(fs, 'renameSync').mockImplementation((from, to) => {
    if (mode.startsWith('failed save') && to === store.tokensFile) {
      throw new Error('test rename failure')
    }
    rename(from, to)
  })
  try {
    coordinator.storeTokens(url, parseTokenResponse({ access_token: 'A', refresh_token: 'rt-A', login_id: 'native:A' }))
    logins.signIn(url)
  } finally {
    spy.mockRestore()
  }
  const first = id()
  const writer = mode === 'contention' ? web('B', true) : null
  if (writer) {
    await vi.waitFor(() => assert.ok(fs.existsSync(path.join(dir, 'ready'))), { timeout: 4000 })
  } else if (mode.startsWith('replacement')) {
    await web('B')
    if (mode === 'replacement reloaded') {
      desktop.forgetMemory()
      assert.equal(desktop.load(url)?.loginId, 'native:B')
    }
  } else if (mode === 'rotation') {
    desktop.store(url, { ...tokenSet('rotated'), loginId: 'native:A' })
  }
  if (mode === 'failed save then reload') {
    desktop.forgetMemory()
    assert.equal(desktop.load(url)?.accessToken, 'older')
  }
  const reply = Promise.withResolvers<{ revoked: boolean }>()
  const post = vi.fn((_url: string, _body: unknown) => reply.promise)
  const logout = () => logins.logout(url, {
    clear: coordinator.clearTokens, cloud: () => false, post,
    clearCookies: async () => true, liveCookies: async () => false
  })
  const one = logout()
  reply.resolve({ revoked: true })
  await writer
  const result = await one
  const access = mode === 'rotation' ? 'rotated' : 'A'
  assert.deepEqual(post.mock.calls.map(call => call[1]), [{ token: `rt-${access}`, access_token: access, login_id: 'native:A' }])
  assert.deepEqual(events, [first])
  assert.equal(result.remoteConfirmed, true)
  const expected = mode.startsWith('failed save') ? 'older' : mode === 'rotation' ? undefined : 'B'
  assert.equal(disk(), expected)
  assert.equal(result.replaced, Boolean(expected))
  assert.equal(result.connected, false)
  desktop.forgetMemory()
  assert.throws(id)
  desktop.store(url, { ...tokenSet('fresh'), loginId: 'native:fresh' })
  logins.signIn(url)
  assert.notEqual(id(), first)
}, 10000)

const machinePass = () =>
  parseAgentTokenResponse({ access_token: 'fixture', expires_in: 900 }, 'm1', Math.floor(Date.now() / 1000))

function refreshFixture() {
  const { root, userData } = scratch()
  const store = storeFor(root, userData)
  writeJson(path.join(userData, 'connections.json'), { version: 2, connections: [hand] })
  const desktop = createNativeTokenCache(store.nativeTokenIo(), url => url)
  const web = createNativeTokenCache(store.nativeTokenIo(), url => url)
  desktop.store(hand.url, tokenSet('old'))
  const refresh = (mint: () => Promise<ReturnType<typeof tokenSet>>) => createNativeAccessTokenCoordinator({
    normalizeBaseUrl: url => url,
    tokenNeedsRefresh: () => true,
    isRefreshAuthRejection: () => true,
    loadTokens: desktop.load,
    storeTokens: desktop.store,
    clearTokens: desktop.clear,
    commitRefresh: desktop.commitRefresh,
    refreshTokens: mint
  }).ensure(hand.url)

  return { desktop, web, store, refresh }
}

test('a pending refresh cannot undo sign-out or clear a newer login on rejection', async () => {
  const { desktop, web, refresh, store } = refreshFixture()
  const pending = refresh(async () => tokenSet('stale'))
  web.clear(hand.url)
  await assert.rejects(pending, NativeAuthChangedError)
  assert.equal(desktop.load(hand.url), null)
  assert.equal(loadNativeTokenSet(hand.url, store.nativeTokenIo()), null)

  desktop.store(hand.url, tokenSet('old'))
  const replaced = refresh(async () => tokenSet('stale'))
  web.store(hand.url, tokenSet('replacement'))
  await assert.rejects(replaced, NativeAuthChangedError)
  assert.equal(desktop.load(hand.url)?.accessToken, 'replacement')

  const rejected = refresh(async () => { throw new Error('expired') })
  web.store(hand.url, tokenSet('new'))
  desktop.forgetMemory()
  await assert.rejects(rejected, NativeAuthChangedError)
  assert.equal(loadNativeTokenSet(hand.url, store.nativeTokenIo())?.accessToken, 'new')
})

test('a verified write failure keeps the rotation but an unreadable baseline withholds it', async () => {
  const { desktop, store, refresh } = refreshFixture()
  const rename = fs.renameSync
  const failure = vi.spyOn(fs, 'renameSync').mockImplementation((from, to) => {
    if (to === store.tokensFile) {
      throw new Error('write failed')
    }

    rename(from, to)
  })

  try {
    desktop.store(hand.url, tokenSet('login'))
    assert.equal(desktop.load(hand.url)?.accessToken, 'login')
    assert.equal(await refresh(async () => tokenSet('first')), 'first')
    assert.equal(desktop.load(hand.url)?.accessToken, 'first')
  } finally {
    failure.mockRestore()
  }

  assert.equal(loadNativeTokenSet(hand.url, store.nativeTokenIo())?.accessToken, 'old')
  assert.equal(await refresh(async () => tokenSet('second')), 'second')
  assert.equal(loadNativeTokenSet(hand.url, store.nativeTokenIo())?.accessToken, 'second')
  const pending = refresh(async () => tokenSet('unchecked'))
  fs.writeFileSync(store.tokensFile, '{')
  await assert.rejects(pending)
  assert.equal(fs.readFileSync(store.tokensFile, 'utf8'), '{')
})

test('an adopted row loses the gateway machine pass on account detach', async () => {
  const { dir, root, userData } = scratch()
  const store = storeFor(root, userData)
  const file = path.join(root, GATEWAY_CONNECTIONS_FILE)
  const other = (id: string) => ({ ...hand, id, label: id, url: `https://${id}.example`, cloudMachineId: id })
  const connections = [hand, other('legacy'), other('portal'), other('oauth')]
  writeJson(file, { version: 2, revision: 1, primary: 'local', connections })
  const before = store.read()
  const io = store.nativeTokenIo()
  const cache = createNativeTokenCache(io, url => url)
  const pass = { ...machinePass(), machinePassSource: link }
  cache.store(hand.url, pass)
  cache.store(other('legacy').url, { ...machinePass(), userId: 'legacy' })
  cache.store(other('portal').url, { ...machinePass(), userId: 'portal', machinePassSource: 'portal' })
  cache.store(other('oauth').url, tokenSet('independent'))
  assert.equal(cache.load(hand.url)?.accessToken, pass.accessToken)
  assert.equal(cache.load(other('legacy').url)?.accessToken, pass.accessToken)

  const env = { HERMES_HOME: root, HOME: dir, PATH: process.env.PATH, PYTHONPATH: repo }
  await promisify(execFile)(python, [
    '-c', 'from hermes_cli.cloud_agents.sync import detach_account; detach_account("u:o")'
  ], { env })
  // The gateway also cleans the shared file when Desktop is not running.
  assert.deepEqual(Object.keys(readJson(store.tokensFile).tokens).sort(), ['oauth', 'portal'])
  const after = store.read()
  assert.deepEqual(registryChanges(before, after), connections.map(c => ({ connectionId: c.id, reason: 'updated' })))
  assert.equal(after.connections.find(c => c.id === 'hand')?.url, hand.url)
  assert.equal(cache.load(hand.url), null)
  assert.equal(cache.load(other('legacy').url), null)
  assert.equal(loadNativeTokenSet(other('portal').url, io)?.machinePassSource, 'portal')
  assert.deepEqual(loadNativeTokenSet(other('oauth').url, io), tokenSet('independent'))
})

test.each([
  ['unparseable', () => '{'],
  ['an empty object', () => '{}'],
  ['no connection list', (doc: object) => JSON.stringify({ ...doc, connections: null })]
])('a registry that is %s keeps the saved machine passes', (_name, broken) => {
  const { root, userData } = scratch()
  const store = storeFor(root, userData)
  const file = path.join(root, GATEWAY_CONNECTIONS_FILE)
  const legacy = { ...hand, id: 'legacy', label: 'legacy', url: 'https://legacy.example' }
  writeJson(file, { version: 2, revision: 1, primary: 'local', connections: [hand, legacy] })
  store.read()
  const io = store.nativeTokenIo()
  persistNativeTokenSet(hand.url, { ...machinePass(), machinePassSource: link }, io)
  persistNativeTokenSet(legacy.url, { ...machinePass(), userId: 'legacy' }, io)

  const valid = readJson(file)
  fs.writeFileSync(file, broken(valid))
  store.read()
  assert.deepEqual(Object.keys(readJson(store.tokensFile).tokens).sort(), ['hand', 'legacy'])

  writeJson(file, { ...valid, revision: valid.revision + 5 })
  assert.deepEqual(loadNativeTokenSet(hand.url, io)?.machinePassSource, link)
  assert.equal(loadNativeTokenSet(legacy.url, io)?.userId, 'legacy')
})

test('a detach published while the registry was unreadable still retires the old passes', () => {
  const { root, userData } = scratch()
  const store = storeFor(root, userData)
  const file = path.join(root, GATEWAY_CONNECTIONS_FILE)
  const legacy = { ...hand, id: 'legacy', label: 'legacy', url: 'https://legacy.example' }
  writeJson(file, { version: 2, revision: 1, primary: 'local', connections: [hand, legacy] })
  store.read()
  const io = store.nativeTokenIo()
  persistNativeTokenSet(hand.url, { ...machinePass(), machinePassSource: link }, io)
  persistNativeTokenSet(legacy.url, { ...machinePass(), userId: 'legacy' }, io)
  const valid = readJson(file)

  fs.writeFileSync(file, '{')
  store.read()
  // A writer that does not clean the tokens file detaches both rows.
  const unlink = ({ cloudAccountId: _a, cloudMachineId: _m, ...row }: typeof hand) => row
  writeJson(file, { ...valid, revision: valid.revision + 5, connections: [unlink(hand), unlink(legacy)] })
  store.read()

  assert.deepEqual(Object.keys(readJson(store.tokensFile).tokens), [])
  assert.equal(loadNativeTokenSet(legacy.url, io), null)
})

test('re-reading a list rebuilt after corruption keeps the passes of rows it left out', () => {
  const { root, userData } = scratch()
  const store = storeFor(root, userData)
  const file = path.join(root, GATEWAY_CONNECTIONS_FILE)
  const legacy = { ...hand, id: 'legacy', label: 'legacy', url: 'https://legacy.example' }
  writeJson(file, { version: 2, revision: 1, primary: 'local', connections: [hand, legacy] })
  const registry = structuredClone(store.read())
  const io = store.nativeTokenIo()
  persistNativeTokenSet(hand.url, { ...machinePass(), machinePassSource: link }, io)
  persistNativeTokenSet(legacy.url, { ...machinePass(), userId: 'legacy' }, io)
  const valid = readJson(file)

  fs.writeFileSync(file, '{')
  store.write({ ...registry, connections: registry.connections.map(c => (c.id === 'hand' ? { ...c, label: 'Renamed' } : c)) })
  fs.copyFileSync(file, `${file}.copy`)
  fs.renameSync(`${file}.copy`, file)
  store.read()
  writeJson(file, { ...valid, revision: valid.revision + 50 })

  assert.deepEqual(Object.keys(readJson(store.tokensFile).tokens).sort(), ['hand', 'legacy'])
  assert.equal(loadNativeTokenSet(legacy.url, io)?.userId, 'legacy')
})

test('a sign-out cleanup that fails is retried on the next read', () => {
  const { root, userData } = scratch()
  const store = storeFor(root, userData)
  const file = path.join(root, GATEWAY_CONNECTIONS_FILE)
  writeJson(file, { version: 2, revision: 1, primary: 'local', connections: [hand] })
  store.read()
  const io = store.nativeTokenIo()
  persistNativeTokenSet(hand.url, { ...machinePass(), userId: 'legacy' }, io)
  const doc = readJson(file)
  const { cloudAccountId: _a, cloudMachineId: _m, ...detached } = hand
  writeJson(file, { ...doc, revision: doc.revision + 5, connections: [detached] })

  const mode = fs.statSync(store.tokensFile).mode
  fs.chmodSync(store.tokensFile, 0o000)
  try {
    store.read()
  } finally {
    fs.chmodSync(store.tokensFile, mode)
  }

  assert.equal(loadNativeTokenSet(hand.url, io), null)
  assert.deepEqual(Object.keys(readJson(store.tokensFile).tokens), [])
})

test.each(['import', 'cleanup'])(
  'browser reads use a detached route while %s is locked and retry later',
  async operation => {
    const { root, userData } = scratch()
    const registry = storeFor(root, userData)
    const config = createConnectionConfigStore(path.join(userData, 'connection.json'))
    const url = hand.url
    const lookup = createBrowserHeaderLookup(config, registry, (_url, _config, current) => ({
      machine: current.connections.find(c => c.id === hand.id)?.cloudMachineId ?? ''
    }))
    writeJson(registry.file, { version: 2, revision: 1, primary: 'local', connections: [hand] })
    assert.deepEqual(await lookup(url), { machine: hand.cloudMachineId })
    persistNativeTokenSet(url, { ...machinePass(), machinePassSource: link }, registry.nativeTokenIo())
    const doc = readJson(registry.file)
    const { cloudAccountId: _a, cloudMachineId: _m, ...detached } = hand
    if (operation === 'import') {
      delete doc.importedFrom
    }
    writeJson(registry.file, { ...doc, revision: doc.revision + 1, connections: [detached] })

    const locked = (operation === 'import' ? registry.file : registry.tokensFile) + '.lock'
    fs.mkdirSync(locked)
    const sleep = vi.spyOn(Atomics, 'wait').mockImplementation(() => {
      throw new Error('unexpected blocking lock wait')
    })
    try {
      assert.deepEqual(await lookup(url), { machine: '' })
      assert.deepEqual(await lookup(url), { machine: '' })
      if (operation !== 'import') {
        const detachedList = registry.readStrict()
        registry.write({
          ...detachedList,
          connections: detachedList.connections.map(row => (row.id === hand.id ? { ...row, label: 'Renamed' } : row))
        })
      }
      assert.ok(readJson(registry.tokensFile).tokens.hand)
      assert.equal(sleep.mock.calls.length, 0)
    } finally {
      sleep.mockRestore()
      fs.rmdirSync(locked)
    }

    registry.readStrict()
    assert.deepEqual(await lookup(url), { machine: '' })
    assert.deepEqual(readJson(registry.tokensFile).tokens, {})
  }
)

test.each(['first import', 'local save'])(
  'the first external unlink after %s retires a legacy machine pass',
  source => {
    const { root, userData } = scratch()
    const store = storeFor(root, userData)
    const linked = { version: 2, primary: 'local', connections: [hand] }
    const pass = machinePass()
    if (source === 'first import') {
      writeJson(path.join(userData, 'connections.json'), linked)
      writeJson(path.join(userData, 'native-oauth-tokens.json'), { [hand.url]: sealed(JSON.stringify(pass)) })
      store.readObserved(null)
    } else {
      store.readStrict()
      store.write(normalizeRegistry(linked))
      persistNativeTokenSet(hand.url, pass, store.nativeTokenIo())
    }
    assert.deepEqual(loadNativeTokenSet(hand.url, store.nativeTokenIo()), pass)

    const doc = readJson(store.file)
    const { cloudAccountId: _a, cloudMachineId: _m, ...detached } = hand
    writeJson(store.file, { ...doc, revision: doc.revision + 1, connections: [detached] })
    store.readStrict()
    assert.deepEqual(readJson(store.tokensFile).tokens, {})
    assert.equal(loadNativeTokenSet(hand.url, store.nativeTokenIo()), null)
  }
)

test('a failed import falls back on a first read, preserves a valid cache and leaves strict readers strict', () => {
  const { root, userData } = scratch()
  const registry = storeFor(root, userData)
  const legacyFile = path.join(userData, 'connections.json')
  fs.mkdirSync(legacyFile)
  const ids = () => registry.readObserved(null).connections.map(row => row.id)

  assert.deepEqual(ids(), ['local'])
  assert.throws(() => registry.readStrict(), /store is unreadable/)
  fs.rmdirSync(legacyFile)
  writeJson(legacyFile, { version: 2, connections: [hand] })
  assert.deepEqual(ids(), ['local', hand.id])

  fs.unlinkSync(legacyFile)
  fs.mkdirSync(legacyFile)
  writeJson(registry.file, { version: 2, connections: null })
  assert.deepEqual(ids(), ['local', hand.id])
  assert.throws(() => registry.readStrict(), /store is unreadable/)
})

test.each(['cloudAccountId', 'cloudMachineId'] as const)('a changed %s retires its pass and rejects a late save', field => {
  const { root, userData } = scratch()
  const store = storeFor(root, userData)
  const file = path.join(root, GATEWAY_CONNECTIONS_FILE)
  writeJson(file, { version: 2, revision: 1, primary: 'local', connections: [hand] })
  const io = store.nativeTokenIo()
  const pass = { ...machinePass(), machinePassSource: link }
  persistNativeTokenSet(hand.url, pass, io)
  assert.equal(loadNativeTokenSet(hand.url, io)?.accessToken, pass.accessToken)
  const delayed = storeFor(root, userData)
  delayed.read()
  const doc = readJson(file)
  const row = doc.connections.find((c: typeof hand) => c.id === hand.id)
  row[field] = 'replacement'
  writeJson(file, { ...doc, revision: doc.revision + 1 })

  const restarted = storeFor(root, userData)
  assert.equal(loadNativeTokenSet(hand.url, restarted.nativeTokenIo()), null)
  store.read()
  assert.equal(readJson(store.tokensFile).tokens.hand, undefined)
  const cache = createNativeTokenCache(io, url => url)
  assert.throws(() => cache.store(hand.url, pass), /Authentication changed/)
  assert.equal(readJson(store.tokensFile).tokens.hand, undefined)

  // Another Desktop can save a replacement before the first one notices the change.
  const replacement = {
    ...pass,
    userId: row.cloudMachineId,
    machinePassSource: { accountId: row.cloudAccountId, machineId: row.cloudMachineId }
  }
  persistNativeTokenSet(hand.url, replacement, io)
  assert.deepEqual(loadNativeTokenSet(hand.url, delayed.nativeTokenIo()), replacement)
})

test('a registry update keeps an independent Portal pass but drops a legacy pass only on detach', () => {
  const { root, userData } = scratch()
  const store = storeFor(root, userData)
  const file = path.join(root, GATEWAY_CONNECTIONS_FILE)
  const portal = { ...hand, id: 'portal', label: 'Portal', url: 'https://portal.example' }
  writeJson(file, { version: 2, revision: 1, primary: 'local', connections: [hand, portal] })
  const io = store.nativeTokenIo()
  const legacy = machinePass()
  const independent = { ...legacy, machinePassSource: 'portal' as const }
  persistNativeTokenSet(hand.url, legacy, io)
  persistNativeTokenSet(portal.url, independent, io)
  const doc = readJson(file)
  writeJson(file, { ...doc, revision: doc.revision + 1 })
  assert.deepEqual(loadNativeTokenSet(hand.url, io), legacy)
  for (const row of doc.connections) {
    delete row.cloudAccountId
    delete row.cloudMachineId
  }
  writeJson(file, { ...doc, revision: doc.revision + 2 })
  assert.equal(loadNativeTokenSet(hand.url, io), null)
  assert.deepEqual(loadNativeTokenSet(portal.url, io), independent)
})

test('the TypeScript normalizer produces the shared fixture the Python twin is held to', () => {
  for (const [name, raw] of Object.entries(fixture.inputs)) {
    assert.deepEqual(normalizeRegistry(raw), fixture.expected[name], name)
  }

  const registry = normalizeRegistry(fixture.saveRegistry)

  fixture.saves.forEach((input: any, index: number) => {
    const existing = input.id ? registry.connections.find(c => c.id === input.id) : null
    let got

    try {
      got = { entry: normalizeConnectionInput(mergeConnectionInput(input, existing), registry) }
    } catch (error) {
      got = { error: (error as Error).message }
    }

    assert.deepEqual(got, fixture.expectedSaves[index])
  })
})

function assertPrivateRegistry(root: string) {
  if (process.platform !== 'win32') {
    assert.equal(fs.statSync(path.join(root, GATEWAY_CONNECTIONS_FILE)).mode & 0o777, 0o600)

    return
  }

  // Windows protects the staged file with a DACL. stat().mode cannot report it.
  const prefix = path.join(root, `.${GATEWAY_CONNECTIONS_FILE}.`)
  const staged = aclExec.calls.find(({ file, args }) => file === 'icacls' && String(args[0]).startsWith(prefix))
  assert.ok(staged)
  assert.ok(staged.args.includes('/inheritance:r'))
  assert.ok(staged.args.includes(`*${aclExec.sid}:F`))
}

test('a v1-only user (connection.json, no connections.json) migrates with the token made plain', () => {
  const { root, userData } = scratch()

  const v1 = {
    mode: 'remote',
    remote: {
      url: 'https://gw.example:8443',
      authMode: 'token',
      token: sealed('v1-token'),
      headers: { 'X-A': sealed('ha') }
    },
    profiles: { coder: { mode: 'ssh', host: 'alice@box.lan:2222', remoteProfile: 'coder' } }
  }

  writeJson(path.join(userData, 'connection.json'), v1)
  const registry = storeFor(root, userData, v1).read()
  const doc = readJson(path.join(root, GATEWAY_CONNECTIONS_FILE))

  assert.equal(doc.primary, 'gw-example-8443')
  assert.deepEqual(doc.connections[1], {
    id: 'gw-example-8443',
    kind: 'remote',
    label: 'gw.example:8443',
    url: 'https://gw.example:8443',
    authMode: 'token',
    token: { encoding: 'plain', value: 'v1-token' },
    headers: { 'X-A': { encoding: 'plain', value: 'ha' } }
  })
  assert.deepEqual(doc.connections[2], {
    id: 'box-lan',
    kind: 'ssh',
    label: 'box.lan',
    host: 'box.lan',
    user: 'alice',
    port: 2222,
    remoteProfile: 'coder'
  })
  assert.equal(registry.connections.length, 3)
  assertPrivateRegistry(root)
  assert.equal(fs.existsSync(path.join(userData, 'connections.json')), false, 'userData is never written')
})

test('a win32 write gives the registry and token temp files the owner-only DACL', () => {
  const { root, userData } = scratch()
  const store = storeFor(root, userData)
  const registry = store.read()
  const platform = Object.getOwnPropertyDescriptor(process, 'platform')!
  aclExec.calls.length = 0
  Object.defineProperty(process, 'platform', { ...platform, value: 'win32' })

  try {
    store.write({
      ...registry,
      connections: [...registry.connections, { id: 'desk', kind: 'ssh', label: 'Desk', host: 'd' }]
    })
    store.nativeTokenIo().writeStoreText(
      JSON.stringify({ 'https://hand.example': { encoding: 'plain', value: JSON.stringify(tokenSet('win')) } })
    )
  } finally {
    Object.defineProperty(process, 'platform', platform)
  }

  const acls = aclExec.calls.filter(call => call.file === 'icacls')
  const targets = acls.map(call => String(call.args[0]))

  assert.ok(
    targets.some(target => target.includes(GATEWAY_CONNECTIONS_FILE) && target.endsWith('.tmp')),
    'the registry is tightened while still staged'
  )
  assert.ok(
    targets.some(target => target.includes(GATEWAY_CONNECTION_TOKENS_FILE) && target.endsWith('.tmp')),
    'the token store is tightened while still staged'
  )

  for (const call of acls) {
    assert.ok(call.args.includes('/inheritance:r'))
    assert.ok(call.args.includes('*S-1-5-21-200-300-400-500:F'))
    assert.ok(call.args.includes('*S-1-5-18:F'))
    assert.ok(call.args.includes('*S-1-5-32-544:F'))
  }
})

test('on win32 this process reads its own sign-in write back without a second icacls; another writer’s file gets one', () => {
  const { root, userData } = scratch()
  const store = storeFor(root, userData)
  const tokens = path.join(root, GATEWAY_CONNECTION_TOKENS_FILE)
  const platform = Object.getOwnPropertyDescriptor(process, 'platform')!
  const aclTargets = () => aclExec.calls.filter(call => call.file === 'icacls').map(call => String(call.args[0]))

  store.read()
  aclExec.calls.length = 0
  Object.defineProperty(process, 'platform', { ...platform, value: 'win32' })

  try {
    const io = store.nativeTokenIo()
    io.writeStoreText(
      JSON.stringify({ 'https://hand.example': { encoding: 'plain', value: JSON.stringify(tokenSet('win')) } })
    )
    assert.match(io.readStoreText(), /hand\.example/)
    assert.equal(aclTargets().filter(target => target === tokens).length, 0)

    fs.utimesSync(tokens, 1, 1) // another writer's replacement carries its own mtime
    io.readStoreText()
    assert.equal(aclTargets().filter(target => target === tokens).length, 1)
  } finally {
    Object.defineProperty(process, 'platform', platform)
  }
})

test.skipIf(process.platform === 'win32')('a sign-in file loosened right after a save is private again once read', () => {
  const { root, userData } = scratch()
  const io = storeFor(root, userData).nativeTokenIo()
  const tokens = path.join(root, GATEWAY_CONNECTION_TOKENS_FILE)
  io.writeStoreText(
    JSON.stringify({ 'https://hand.example': { encoding: 'plain', value: JSON.stringify(tokenSet('posix')) } })
  )
  fs.chmodSync(tokens, 0o644)
  assert.match(io.readStoreText(), /hand\.example/)
  assert.equal(fs.statSync(tokens).mode & 0o777, 0o600)
})

test('a lock reclaimed during the win32 ACL call keeps the newer save', () => {
  const { root, userData } = scratch()
  const store = storeFor(root, userData)
  const file = path.join(root, GATEWAY_CONNECTIONS_FILE)
  const platform = Object.getOwnPropertyDescriptor(process, 'platform')!
  let stageError: unknown
  let otherSaved = false

  Object.defineProperty(process, 'platform', { ...platform, value: 'win32' })
  aclExec.onStage = () => {
    try {
      // The DACL call is slow enough that this writer's lock now looks stale.
      fs.utimesSync(`${file}.lock`, 0, 0)
      withStoreLockSync(file, () => {
        writeJson(file, {
          version: 3,
          revision: 9,
          connections: [{ id: 'other', kind: 'ssh', label: 'Other', host: 'o' }]
        })
        otherSaved = true
      })
    } catch (error) {
      stageError = error
    }
  }

  try {
    const seen = store.read()
    assert.throws(
      () =>
        store.write({
          ...seen,
          connections: [...seen.connections, { id: 'ours', kind: 'ssh', label: 'Ours', host: 'h' }]
        }),
      /gateway connections store is busy/,
      'the writer that lost the lock must not rename over the newer save'
    )
  } finally {
    aclExec.onStage = undefined
    Object.defineProperty(process, 'platform', platform)
  }

  assert.equal(stageError, undefined)
  assert.equal(otherSaved, true, 'the other writer committed while the ACL call was in flight')
  assert.deepEqual(readJson(file).connections.map((row: { id: string }) => row.id), ['other'])
  assert.deepEqual(fs.readdirSync(root).filter(name => name.endsWith('.tmp')), [], 'the staging file is dropped')
})

test('a v2 user keeps every connection, field, secret, quarantined entry and sign-in', () => {
  const { root, userData } = scratch()

  const legacy = {
    version: 2,
    primary: 'homelab',
    launchMode: 'last-used',
    lastUsed: 'box',
    connections: [
      { id: 'local', kind: 'local', label: 'Studio Mac' },
      {
        id: 'homelab',
        kind: 'remote',
        label: 'Homelab',
        url: 'http://10.0.0.5:9119',
        authMode: 'token',
        token: sealed('tok-1'),
        headers: { 'CF-Access-Client-Id': sealed('cid'), 'CF-Access-Client-Secret': locked }
      },
      { id: 'gw', kind: 'remote', label: 'OAuth gw', url: 'https://gw.example', authMode: 'oauth' },
      {
        id: 'cloud',
        kind: 'cloud',
        label: 'Cloud',
        url: 'https://c.example',
        authMode: 'oauth',
        org: 'acme',
        name: 'inst'
      },
      { id: 'stuck', kind: 'remote', label: 'Stuck', url: 'http://stuck:1', authMode: 'token', token: locked },
      {
        id: 'box',
        kind: 'ssh',
        label: 'Box',
        host: 'box.lan',
        user: 'alice',
        port: 2222,
        keyPath: '~/.ssh/id',
        remoteHermesPath: '/opt/h',
        remoteProfile: 'coder',
        token: sealed('ssh-tok')
      }
    ],
    quarantined: [{ reason: 'entry-missing-url', entry: { kind: 'remote', label: 'Broken', token: sealed('q-tok') } }]
  }

  writeJson(path.join(userData, 'connections.json'), legacy)
  writeJson(path.join(userData, 'native-oauth-tokens.json'), {
    'https://gw.example': sealed(JSON.stringify(tokenSet('gw-at'))),
    'https://c.example': { encoding: 'plain', value: JSON.stringify(tokenSet('cloud-at')) },
    'https://pending.example': sealed(JSON.stringify(tokenSet('pending-at'))),
    'https://dead.example': locked
  })
  const before = fs.readFileSync(path.join(userData, 'connections.json'), 'utf8')

  const store = storeFor(root, userData)
  store.read()
  const doc = readJson(path.join(root, GATEWAY_CONNECTIONS_FILE))

  const plainLegacy = JSON.parse(JSON.stringify(legacy), (key, value) =>
    value && typeof value === 'object' && value.encoding === 'safeStorage' && decrypt(value)
      ? { encoding: 'plain', value: decrypt(value) }
      : value
  )

  for (const key of ['primary', 'launchMode', 'lastUsed', 'connections', 'quarantined']) {
    assert.deepEqual(doc[key], plainLegacy[key], key)
  }

  assert.deepEqual(doc.importNotices, [
    { connectionId: 'homelab', field: 'headers.CF-Access-Client-Secret', reason: 'undecryptable' },
    { connectionId: 'stuck', field: 'token', reason: 'undecryptable' }
  ])

  const tokens = readJson(path.join(root, GATEWAY_CONNECTION_TOKENS_FILE))
  // Each imported set keeps the URL main's file keyed it by: it is bound to that gateway.
  assert.deepEqual(tokens.tokens, {
    gw: { ...tokenSet('gw-at'), baseUrl: 'https://gw.example' },
    cloud: { ...tokenSet('cloud-at'), baseUrl: 'https://c.example' }
  })
  assert.deepEqual(tokens.unbound, { 'https://pending.example': tokenSet('pending-at') })
  assert.deepEqual(tokens.undecrypted, { 'https://dead.example': locked })

  // Signed in with no re-login: main's loader finds each set through the new io.
  const io = store.nativeTokenIo()
  assert.deepEqual(loadNativeTokenSet('https://gw.example', io), tokenSet('gw-at'))
  assert.deepEqual(loadNativeTokenSet('https://pending.example', io), tokenSet('pending-at'))
  persistNativeTokenSet('https://gw.example', tokenSet('gw-2'), io)
  assert.deepEqual(readJson(path.join(root, GATEWAY_CONNECTION_TOKENS_FILE)).tokens.gw, {
    ...tokenSet('gw-2'),
    baseUrl: 'https://gw.example'
  })

  assert.equal(fs.readFileSync(path.join(userData, 'connections.json'), 'utf8'), before, 'userData untouched')
})

test('a store the Webapp created first is merged into, never overwritten, and never re-imported', () => {
  const { root, userData } = scratch()
  writeJson(path.join(root, GATEWAY_CONNECTIONS_FILE), {
    version: 2,
    revision: 3,
    primary: 'local',
    launchMode: 'primary',
    lastUsed: 'local',
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      {
        id: 'web',
        kind: 'remote',
        label: 'Web added',
        url: 'http://web:1',
        authMode: 'token',
        token: { encoding: 'plain', value: 'w' }
      },
      { id: 'homelab', kind: 'remote', label: 'Same URL', url: 'http://10.0.0.5:9119/', authMode: 'token' }
    ]
  })
  writeJson(path.join(userData, 'connections.json'), {
    version: 2,
    primary: 'homelab',
    launchMode: 'last-used',
    lastUsed: 'web',
    connections: [
      { id: 'local', kind: 'local', label: 'Studio' },
      {
        id: 'homelab',
        kind: 'remote',
        label: 'Homelab',
        url: 'http://10.0.0.5:9119',
        authMode: 'token',
        token: sealed('t')
      },
      { id: 'web', kind: 'remote', label: 'Web added', url: 'http://other:1', authMode: 'token', token: sealed('o') },
      { id: 'box', kind: 'ssh', label: 'Box', host: 'box.lan' }
    ]
  })

  const store = storeFor(root, userData)
  const merged = store.read()

  assert.deepEqual(
    merged.connections.map(c => [c.id, c.label, c.url || c.host, (c.token as any)?.value]),
    [
      ['local', 'Studio', undefined, undefined],
      ['web', 'Web added', 'http://web:1', 'w'],
      ['homelab', 'Same URL', 'http://10.0.0.5:9119/', 't'],
      ['web-added-2', 'Web added 2', 'http://other:1', 'o'],
      ['box', 'Box', 'box.lan', undefined]
    ]
  )
  assert.deepEqual([merged.primary, merged.launchMode, merged.lastUsed], ['homelab', 'last-used', 'web-added-2'])
  assert.equal(readJson(path.join(root, GATEWAY_CONNECTIONS_FILE)).revision, 4)

  // Removed in the shared list: a later launch must not bring it back from userData.
  store.write({ ...merged, connections: merged.connections.filter(c => c.id !== 'box') })
  const relaunched = storeFor(root, userData)
  assert.equal(
    relaunched.read().connections.some(c => c.id === 'box'),
    false
  )
})

test('a write made from a stale read keeps the other writer’s save', () => {
  const { root, userData } = scratch()
  const store = storeFor(root, userData)
  const seen = store.read()
  const doc = readJson(path.join(root, GATEWAY_CONNECTIONS_FILE))

  doc.connections.push({ id: 'web', kind: 'remote', label: 'Web', url: 'http://w:1', authMode: 'oauth' })
  doc.revision += 1
  writeJson(path.join(root, GATEWAY_CONNECTIONS_FILE), doc)

  store.write({ ...seen, connections: [...seen.connections, { id: 'desk', kind: 'ssh', label: 'Desk', host: 'd' }] })
  assert.deepEqual(
    readJson(path.join(root, GATEWAY_CONNECTIONS_FILE)).connections.map((c: any) => c.id),
    ['local', 'web', 'desk']
  )
})

test('Webapp saves preserve Light’s Portal pick without granting it machine-sync ownership', async () => {
  const { dir, root, userData } = scratch()
  const store = storeFor(root, userData)
  const picked = reconcileAppliedGlobalConnection(
    store.read(),
    { mode: 'cloud', remote: { name: 'Atlas', url: 'https://atlas.example', authMode: 'oauth' } },
    'agent-atlas'
  )
  store.write(picked)

  const web = async (action: string) => {
    const env = { HERMES_HOME: root, HOME: dir, PATH: process.env.PATH, PYTHONPATH: repo }
    const script = `from hermes_cli import gateway_connections as g\n${action}`
    await promisify(execFile)(python, ['-c', script], { env })
    return store.read().connections.find(row => row.id === picked.primary)
  }

  const afterRename = await web('g.save_connection({"kind": "local", "id": "local", "label": "Workstation"})')
  assert.equal(afterRename?.portalAgentId, 'agent-atlas')
  const edited = await web(
    'g.save_connection({"kind": "cloud", "id": g.read_registry()["primary"], "label": "New", "portalAgentId": "other"})'
  )
  assert.equal(edited?.label, 'New')
  assert.equal(edited?.portalAgentId, 'agent-atlas')
  assert.equal(edited?.cloudMachineId, undefined)
  assert.equal(await web('g.remove_connection(g.read_registry()["primary"])'), undefined)
  assert.deepEqual(store.read().disconnectedCloudMachines ?? [], [])

  const rePicked = reconcileAppliedGlobalConnection(
    store.read(),
    { mode: 'cloud', remote: { name: 'Atlas', url: 'https://atlas.example', authMode: 'oauth' } },
    'agent-atlas'
  )
  store.write(rePicked)
  const { stdout: switched } = await promisify(execFile)(
    python,
    [
      '-c',
      'import json; from hermes_cli import gateway_connections as g; pub, _ = g.save_connection({"kind": "remote", "id": g.read_registry()["primary"], "label": "New", "url": "https://atlas.example", "token": "tok"}); print(json.dumps(pub))'
    ],
    { env: { HERMES_HOME: root, HOME: dir, PATH: process.env.PATH, PYTHONPATH: repo } }
  )
  assert.equal(JSON.parse(switched).portalAgentId, undefined)
  assert.equal(
    readJson(path.join(root, GATEWAY_CONNECTIONS_FILE)).connections.find((row: any) => row.id === rePicked.primary)
      ?.portalAgentId,
    undefined
  )
})

test('the Python writer and this module share one file, one lock and each other’s saves', async () => {
  const { dir, root, userData } = scratch()
  const store = storeFor(root, userData)
  const seen = store.read()
  store.write({ ...seen, connections: [...seen.connections, { id: 'desk', kind: 'ssh', label: 'Desk', host: 'd' }] })

  const env = { HERMES_HOME: root, HOME: dir, PATH: process.env.PATH, PYTHONPATH: repo }

  const script = [
    'from hermes_cli import gateway_connections as g',
    'g.save_connection({"kind": "remote", "label": "From web", "url": "http://web:1", "token": "t"})',
    'print(",".join(c["id"] for c in g.read_registry()["connections"]))'
  ].join('\n')

  const { stdout } = await promisify(execFile)(python, ['-c', script], { env })
  assert.equal(stdout.trim(), 'local,desk,from-web')
  assert.deepEqual(
    store.read().connections.map(c => c.id),
    ['local', 'desk', 'from-web']
  )
})

test('another writer’s save replays as the same per-connection pushes a local save sends', () => {
  const before = normalizeRegistry({
    connections: [
      { id: 'a', kind: 'remote', label: 'A', url: 'http://a' },
      { id: 'b', kind: 'remote', label: 'B', url: 'http://b' },
      { id: 'c', kind: 'remote', label: 'C', url: 'http://c' }
    ]
  })

  const after = normalizeRegistry({
    connections: [
      { id: 'a', kind: 'remote', label: 'A renamed', url: 'http://a' },
      { id: 'b', kind: 'remote', label: 'B', url: 'http://b2' },
      { id: 'd', kind: 'ssh', label: 'D', host: 'd' }
    ]
  })

  assert.deepEqual(registryChanges(before, after), [
    { connectionId: 'a', reason: 'saved' },
    { connectionId: 'b', reason: 'updated' },
    { connectionId: 'c', reason: 'removed' },
    { connectionId: 'd', reason: 'saved' }
  ])
  assert.deepEqual(registryChanges(after, { ...after, primary: 'd' }), [{ connectionId: 'd', reason: 'saved' }])
})

test('concurrent Electron remove preserves disconnectedCloudMachines alongside another writer’s synced machine', async () => {
  const { dir, root, userData } = scratch()
  const store = storeFor(root, userData)
  const initial = store.read()
  store.write({
    ...initial,
    connections: [
      ...initial.connections,
      {
        id: 'alpha',
        kind: 'cloud',
        label: 'Alpha',
        url: 'https://alpha.example',
        authMode: 'oauth',
        cloudAccountId: 'u1:o1',
        cloudMachineId: 'm1',
        autoDiscovered: true
      }
    ]
  })

  // Cache is now at rev 2; simulate the gateway adding beta on disk while Electron holds rev 2.
  const seen = store.read()
  const diskDoc = readJson(path.join(root, GATEWAY_CONNECTIONS_FILE))
  diskDoc.revision += 1
  diskDoc.connections.push({
    id: 'beta',
    kind: 'cloud',
    label: 'Beta',
    url: 'https://beta.example',
    authMode: 'oauth',
    cloudAccountId: 'u1:o1',
    cloudMachineId: 'm2',
    autoDiscovered: true
  })
  writeJson(path.join(root, GATEWAY_CONNECTIONS_FILE), diskDoc)

  const { removeConnection } = await import('./connection-registry')
  store.write(removeConnection(seen, 'alpha'))

  const merged = readJson(path.join(root, GATEWAY_CONNECTIONS_FILE))
  assert.deepEqual(
    merged.connections.map((c: any) => c.id),
    ['local', 'beta']
  )
  assert.deepEqual(merged.disconnectedCloudMachines, [{ accountId: 'u1:o1', machineId: 'm1' }])

  const env = { HERMES_HOME: root, HOME: dir, PATH: process.env.PATH, PYTHONPATH: repo }
  const script = [
    'import json',
    'from hermes_cli import gateway_connections as g',
    'print(json.dumps(g.read_registry().get("disconnectedCloudMachines")))'
  ].join('\n')
  const { stdout } = await promisify(execFile)(python, ['-c', script], { env })
  assert.deepEqual(JSON.parse(stdout.trim()), [{ accountId: 'u1:o1', machineId: 'm1' }])
})

for (const name of ['connections.json', 'native-oauth-tokens.json']) {
  test(`retries migration after a temporary read failure for ${name}`, () => {
    const { root, userData } = scratch()
    const store = storeFor(root, userData)
    const file = path.join(userData, name)
    fs.mkdirSync(file)
    store.read()
    fs.rmdirSync(file)
    writeJson(path.join(userData, 'connections.json'), { version: 2, connections: [hand] })
    writeJson(path.join(userData, 'native-oauth-tokens.json'), { [hand.url]: sealed(JSON.stringify(tokenSet('legacy'))) })

    assert.ok(store.read().connections.some(row => row.id === hand.id))
    assert.equal(createNativeTokenCache(store.nativeTokenIo(), url => url).load(hand.url)?.accessToken, 'legacy')
  })
}

test('Apply and its rollback preserve a Webapp addition observed during preflight', async () => {
  const { root, userData } = scratch()
  const store = storeFor(root, userData)
  const previousRegistry = store.read()
  const ids = () => store.readStrict().connections.map(row => row.id)
  let applied: string[] = []

  await assert.rejects(applyConnectionConfigAtomically({
    previousRegistry,
    nextRegistry: normalizeRegistry({ version: 2, connections: [hand] }),
    previousConfig: {}, nextConfig: {}, writeConfig: () => {},
    writeRegistry: store.write,
    preflight: async () => {
      const doc = readJson(store.file)
      doc.connections.push({ id: 'web', kind: 'ssh', label: 'Web', host: 'w' })
      writeJson(store.file, { ...doc, revision: doc.revision + 1 })
      store.invalidate()
      assert.deepEqual(ids(), ['local', 'web'])
    },
    apply: async () => {
      applied = ids()
      throw new Error('activation failed')
    }
  }), /activation failed/)
  assert.deepEqual(applied, ['local', 'web', 'hand'])
  assert.deepEqual(ids(), ['local', 'web'])
})

test('Apply rolls back both stores if token cleanup fails after registry replacement', async () => {
  const { root, userData } = scratch()
  const store = storeFor(root, userData)
  writeJson(path.join(userData, 'connections.json'), { version: 2, connections: [hand] })
  const previousRegistry = store.read()
  fs.mkdirSync(store.tokensFile)
  let config = 'old'
  let activated = false

  await assert.rejects(applyConnectionConfigAtomically({
    previousRegistry,
    nextRegistry: normalizeRegistry(null),
    previousConfig: config,
    nextConfig: 'new',
    writeConfig: value => { config = value },
    writeRegistry: store.write,
    apply: async () => { activated = true }
  }), /gateway connections store is unreadable/)

  assert.equal(activated, false)
  assert.equal(config, 'old')
  assert.deepEqual(readJson(store.file).connections.map((row: { id: string }) => row.id), ['local', 'hand'])
})

test("reports another app's changes even when this app writes before noticing them, and never its own", () => {
  const { root, userData } = scratch()
  const row = (id: string) => ({ id, kind: 'ssh' as const, label: id, host: id })
  writeJson(path.join(userData, 'connections.json'), { version: 2, connections: ['a', 'b', 'c'].map(row) })
  const store = storeFor(root, userData)
  const web = storeFor(root, userData)
  const listeners: Array<() => void> = []
  const watch = vi.spyOn(fs, 'watch').mockImplementation(((_dir: unknown, _options: unknown, listener: (ev: string, name: string) => void) => {
    listeners.push(() => listener('change', path.basename(store.file)))
    return { close: () => undefined, on: () => undefined }
  }) as never)
  const watchFile = vi.spyOn(fs, 'watchFile').mockImplementation(((file: string, _options: unknown, poll: () => void) => {
    if (file === store.file) {listeners.push(poll)}
  }) as never)
  const intervals: Array<() => void> = []
  const setInt = vi.spyOn(globalThis, 'setInterval').mockImplementation(((fn: () => void) => {
    intervals.push(fn)
    return { unref: () => undefined }
  }) as never)
  const reported: string[][] = []
  const onRegistry = (changes: ReturnType<typeof registryChanges>) =>
    void reported.push(changes.map(change => `${change.reason} ${change.connectionId}`))
  const stop = store.watch({ onRegistry, onTokens: () => {} })

  try {
    const poll = () => {
      for (const fn of listeners.length ? listeners : intervals) {fn()}
    }
    const remove = (from: typeof store, id: string) => {
      const list = from.readStrict()
      from.write({ ...list, connections: list.connections.filter(entry => entry.id !== id) })
    }
    store.read()
    remove(web, 'a')
    store.write({ ...store.readStrict(), lastUsed: 'b' })
    remove(store, 'b')
    poll()
    poll()
    assert.deepEqual(reported, [['removed a']])

    remove(store, 'c')
    poll()
    assert.deepEqual(reported, [['removed a']])
  } finally {
    stop()
    watch.mockRestore()
    watchFile.mockRestore()
    setInt.mockRestore()
  }
})
