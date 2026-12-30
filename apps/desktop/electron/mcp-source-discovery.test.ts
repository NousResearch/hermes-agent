import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import { afterEach, expect, it, vi } from 'vitest'

import {
  createLocalMcpDiscovery,
  extractLocalMcpCandidates,
  previewCodexToml,
  previewHermesProfile,
  previewAdvertisedManifest,
  readLocalMcpSource,
  sourceLocation
} from './mcp-source-discovery'

const fixture = JSON.stringify({
  unrelated: { authorization: 'fixture-only' },
  mcpServers: {
    package: { command: 'npx', args: ['-y', '@fixture/server'] },
    python: { type: 'stdio', command: 'uvx', args: ['fixture-package==1.0'] },
    local: { url: 'http://localhost:1234/mcp' },
    auth: { url: 'http://localhost:1234/mcp', headers: { authorization: 'fixture-only' } },
    env: { command: 'npx', args: ['-y', 'fixture'], env: { TOKEN: 'fixture-only' } },
    argv: { command: 'npx', args: ['-y', '--fixture-option'] },
    privatePath: { command: 'python', args: ['/fixture/private/path'] },
    secretUrl: { url: 'http://fixture:fixture@localhost:1234/mcp?token=fixture-only' },
    remote: { url: 'https://example.invalid/mcp' },
    disabled: { command: 'uvx', args: ['fixture'], enabled: false }
  }
})

const owner = 'window-owner'
const target = { connectionId: 'local', profile: 'fixture-profile' } as const
const request = { source: 'cursor', target } as const
const roots: string[] = []

afterEach(async () => {
  await Promise.all(roots.splice(0).map(root => fs.rm(root, { force: true, recursive: true })))
})

it('only reconstructs constrained public packages and plain loopback endpoints; no raw private values', () => {
  const result = extractLocalMcpCandidates(fixture)
  expect(result).toEqual({
    candidates: [
      { name: 'package', config: { command: 'npx', args: ['-y', '@fixture/server'] } },
      { name: 'python', config: { command: 'uvx', args: ['fixture-package==1.0'] } },
      { name: 'local', config: { url: 'http://localhost:1234/mcp' } }
    ],
    skipped: 7
  })
  expect(JSON.stringify(result)).not.toContain('fixture-only')
  expect(extractLocalMcpCandidates('malformed')).toEqual({ candidates: [], skipped: 0 })
})

it('does not advertise a namespace-bearing endpoint whose backend compatibility is unknown', () => {
  const entries = {
    plain: { url: 'http://localhost:1234/mcp' },
    windows: { url: 'http://localhost:1234/mcp', network: 'windows' },
    auto: { url: 'http://localhost:1234/mcp', network: 'auto' }
  }
  expect(extractLocalMcpCandidates(JSON.stringify({ mcpServers: entries }))).toEqual({
    candidates: [{ name: 'plain', config: entries.plain }],
    skipped: 2
  })
  expect(previewHermesProfile(Buffer.from(JSON.stringify({ mcp_servers: entries })), 'json')).toEqual({
    candidates: [{ name: 'plain', config: entries.plain }],
    skipped: 2
  })
})

it('requires explicit consent for the exact local source and owner before reading anything', async () => {
  const read = vi.fn(async () => extractLocalMcpCandidates(fixture))
  const consent = vi.fn(async () => false)
  const ownsTarget = vi.fn((sender, destination) => sender === owner && destination.profile === target.profile)
  const discover = createLocalMcpDiscovery({ consent, ownsTarget, read })

  expect(await discover('different-window', request)).toEqual({ status: 'refused' })
  expect(await discover(owner, { ...request, source: '../arbitrary' })).toEqual({ status: 'refused' })
  expect(await discover(owner, { ...request, target: { ...target, connectionId: 'remote' } })).toEqual({
    status: 'refused'
  })
  expect(consent).not.toHaveBeenCalled()
  expect(await discover(owner, request)).toEqual({ status: 'cancelled' })
  expect(consent).toHaveBeenCalledWith(owner, 'cursor', target)
  expect(read).not.toHaveBeenCalled()
  consent.mockResolvedValue(true)
  expect(await discover(owner, request)).toMatchObject({ status: 'ok', source: 'cursor' })
  expect(read).toHaveBeenCalledExactlyOnceWith('cursor', owner, expect.any(Function))
})

it('does not read after a target changed during consent, and drops late data if the owner changed', async () => {
  let owned = true
  const read = vi.fn(async () => extractLocalMcpCandidates(fixture))
  let approve = Promise.withResolvers<boolean>()
  const discover = createLocalMcpDiscovery({ ownsTarget: () => owned, consent: () => approve.promise, read })
  const waiting = discover(owner, request)
  owned = false
  approve.resolve(true)
  expect(await waiting).toEqual({ status: 'refused' })
  expect(read).not.toHaveBeenCalled()

  owned = true
  approve = Promise.withResolvers<boolean>()
  const data = Promise.withResolvers<ReturnType<typeof extractLocalMcpCandidates>>()
  read.mockImplementation(() => data.promise)
  const reading = discover(owner, request)
  approve.resolve(true)
  await Promise.resolve()
  expect(read).toHaveBeenCalled()
  owned = false
  data.resolve(extractLocalMcpCandidates(fixture))
  expect(await reading).toEqual({ status: 'refused' })
})

it('resolves only the fixed supported local source files, rejecting symlink and oversized fixture files', async () => {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'mcp-source-fixture-'))
  roots.push(root)
  const location = sourceLocation('cursor', 'linux', { home: root, appData: root })!
  expect(location.parts).toEqual(['.cursor', 'mcp.json'])
  expect(sourceLocation('claude-desktop', 'linux', { home: root, appData: root })).toBeNull()
  const file = path.join(root, ...location.parts)
  await fs.mkdir(path.dirname(file), { recursive: true })
  await fs.writeFile(file, fixture)
  expect(await readLocalMcpSource(location)).toEqual(extractLocalMcpCandidates(fixture))
  await fs.writeFile(file, 'x'.repeat(256 * 1024 + 1))
  expect(await readLocalMcpSource(location)).toBeNull()
  await fs.unlink(file)
  const other = path.join(root, 'unrelated-fixture.json')
  await fs.writeFile(other, fixture)
  // Windows may lack symlink privileges for an unprivileged test process.
  if (process.platform !== 'win32') {
    await fs.symlink(other, file)
    expect(await readLocalMcpSource(location)).toBeNull()
  }
})

it('a failed ownership lookup is a refusal, never a read or a native approval request', async () => {
  const consent = vi.fn(async () => true)
  const read = vi.fn(async () => extractLocalMcpCandidates(fixture))
  const discover = createLocalMcpDiscovery({
    consent,
    read,
    ownsTarget: () => {
      throw new Error('fixture')
    }
  })
  expect(await discover(owner, request)).toEqual({ status: 'refused' })
  expect(consent).not.toHaveBeenCalled()
  expect(read).not.toHaveBeenCalled()
})

it('accepts only a wrapped dedicated JSON export and retains no unrelated fields', () => {
  expect(extractLocalMcpCandidates(JSON.stringify({
    mcp_servers: { fixture: { url: 'http://localhost:1234/mcp' } },
    unrelated: { private: 'fixture-only' }
  }))).toEqual({ candidates: [{ name: 'fixture', config: { url: 'http://localhost:1234/mcp' } }], skipped: 0 })
  expect(extractLocalMcpCandidates(JSON.stringify({ fixture: { url: 'http://localhost:1234/mcp' } }))).toEqual({
    candidates: [], skipped: 0
  })
})

it.each(['claude-code-export', 'codex-export'] as const)('uses only explicit consent for selected source %s', async source => {
  const consent = vi.fn(async () => true)
  const read = vi.fn(async (_source, _owner, stillOwned) => {
    expect(stillOwned()).toBe(true)
    return extractLocalMcpCandidates(fixture)
  })
  const discover = createLocalMcpDiscovery({ consent, read, ownsTarget: () => true })
  expect(await discover(owner, { source, target })).toMatchObject({ status: 'ok', source })
  expect(consent).toHaveBeenCalledExactlyOnceWith(owner, source, target)
  expect(read).toHaveBeenCalledExactlyOnceWith(source, owner, expect.any(Function))
  expect(sourceLocation(source, 'linux', { home: '/fixture', appData: '/fixture' })).toBeNull()
})

// Real stdlib parser against synthetic TOML; no client configuration is read.
it.runIf(!!process.env.HERMES_FIXTURE_PYTHON)('parses selected native TOML with a trusted Python and skips unsupported private metadata', async () => {
  const python = process.env.HERMES_FIXTURE_PYTHON!
  const fixtureToml = Buffer.from(`
private = "fixture-only"
[mcp_servers.package]
command = "uvx"
args = ["fixture-package"]
[mcp_servers.local]
url = "http://localhost:1234/mcp"
[mcp_servers.v6]
url = "http://[::1]:1234/mcp"
[mcp_servers.secret]
url = "http://localhost:1234/mcp"
bearer_token_env_var = "fixture-only"
[mcp_servers.filtered]
command = "uvx"
args = ["fixture"]
enabled_tools = ["one"]
[mcp_servers.remote]
url = "https://example.invalid/mcp"
`)
  const result = await previewCodexToml(fixtureToml, python)
  expect(result).toEqual({ candidates: [
    { name: 'package', config: { command: 'uvx', args: ['fixture-package'] } },
    { name: 'local', config: { url: 'http://localhost:1234/mcp' } },
    { name: 'v6', config: { url: 'http://[::1]:1234/mcp' } },
    { name: 'filtered', config: { command: 'uvx', args: ['fixture'], tools: { resources: false, prompts: false, include: ['one'] } } }
  ], skipped: 2 })
  expect(JSON.stringify(result)).not.toContain('fixture-only')
  expect(await previewCodexToml(Buffer.from('not valid :'), python)).toBeNull()
})

it('preserves literal allow then deny, including empty allowlist, and explicit timeouts; rejects ambiguous permissions', () => {
  const local = { url: 'http://localhost:1234/mcp' }
  const doc = { mcp_servers: {
    both: { ...local, enabled_tools: ['one', 'two'], disabled_tools: ['two'], startup_timeout_sec: 1.5, tool_timeout_sec: 2 },
    empty: { ...local, enabled_tools: [], disabled_tools: ['one'] },
    denied: { ...local, disabled_tools: ['one'] },
    wildcard: { ...local, enabled_tools: ['*'] },
    whitespace: { ...local, enabled_tools: [' one'] },
    approval: { ...local, enabled_tools: [], tools: { one: { approval_mode: 'prompt' } } },
    invalidTime: { ...local, tool_timeout_sec: 0 }
  } }
  expect(extractLocalMcpCandidates(JSON.stringify(doc))).toEqual({ candidates: [
    { name: 'both', config: { ...local, tools: { resources: false, prompts: false, include: ['one'] }, connect_timeout: 1.5, timeout: 2 } },
    { name: 'empty', config: { ...local, tools: { resources: false, prompts: false, include: [] } } },
    { name: 'denied', config: { ...local, tools: { resources: false, prompts: false, exclude: ['one'] } } }
  ], skipped: 4 })
})

it('reuses selected Hermes profile metadata with canonical include precedence and exact utility flags', () => {
  const input = Buffer.from(`
unrelated: { private: fixture-only }
mcp_servers:
  allowed:
    url: 'http://localhost:1234/mcp'
    timeout: 2
    connect_timeout: 1.5
    tools:
      include: []
      exclude: [one]
      resources: false
      prompts: true
  denied:
    command: uvx
    args: [fixture-package]
    tools:
      exclude: [one]
      resources: false
      prompts: false
  private:
    url: 'http://localhost:1234/mcp'
    headers: { authorization: fixture-only }
  off:
    url: 'http://localhost:1234/mcp'
    enabled: false
  glob:
    url: 'http://localhost:1234/mcp'
    tools: { include: ['*'] }
`)
  const result = previewHermesProfile(input, 'yaml')
  expect(result).toEqual({ candidates: [
    { name: 'allowed', config: { url: 'http://localhost:1234/mcp', timeout: 2, connect_timeout: 1.5,
      tools: { include: [], resources: false, prompts: true } } },
    { name: 'denied', config: { command: 'uvx', args: ['fixture-package'], tools: { exclude: ['one'], resources: false, prompts: false } } }
  ], skipped: 3 })
  expect(JSON.stringify(result)).not.toContain('fixture-only')
  expect(previewHermesProfile(Buffer.from('x: &alias {url: http://localhost:1234/mcp}\nmcp_servers: {fixture: *alias}'), 'yaml')).toBeNull()
  expect(previewHermesProfile(Buffer.from('mcp_servers: {fixture: !unknown {url: http://localhost:1234/mcp}}'), 'yaml')).toBeNull()
  expect(previewHermesProfile(Buffer.from(JSON.stringify({ mcp_servers: { fixture: { url: 'http://localhost:1234/mcp' } } })), 'json')).toMatchObject({ skipped: 0 })
})

it('only previews explicitly advertised loopback metadata; no commands or unverified secret descriptors', () => {
  const result = previewAdvertisedManifest(Buffer.from(JSON.stringify({
    kind: 'mcp-local-advertisements-v1',
    endpoints: {
      fixture: { url: 'http://localhost:1234/mcp' },
      external: { url: 'https://example.invalid/mcp' },
      private: { url: 'http://localhost:1234/mcp', headers: { authorization: 'fixture-only' } },
      package: { command: 'uvx', args: ['fixture'] }
    }
  })))
  expect(result).toEqual({ candidates: [{ name: 'fixture', config: { url: 'http://localhost:1234/mcp' } }], skipped: 3 })
  expect(previewAdvertisedManifest(Buffer.from(JSON.stringify({ endpoints: {} })))).toBeNull()
})

it('preserves explicit SSE on reviewed local metadata instead of widening protocol selection', () => {
  const descriptor = { url: 'http://localhost:1234/sse', transport: 'sse' }
  const doc = Buffer.from(JSON.stringify({ mcp_servers: { fixture: descriptor } }))
  expect(previewHermesProfile(doc, 'json')).toEqual({ candidates: [{ name: 'fixture', config: descriptor }], skipped: 0 })
  expect(extractLocalMcpCandidates(doc.toString())).toEqual({ candidates: [{ name: 'fixture', config: descriptor }], skipped: 0 })
})

it('requires local consent before inspecting running MCP processes', async () => {
  const consent = vi.fn().mockResolvedValueOnce(false).mockResolvedValueOnce(true)
  const read = vi.fn().mockResolvedValue({ candidates: [], skipped: 0 })
  const discover = createLocalMcpDiscovery({ consent, read, ownsTarget: () => true })
  const request = { source: 'running', target: { connectionId: 'local', profile: 'default' } }
  expect(await discover('owner', { ...request, target: { connectionId: 'remote', profile: 'default' } })).toEqual({ status: 'refused' })
  expect(await discover('owner', request)).toEqual({ status: 'cancelled' })
  expect(read).not.toHaveBeenCalled()
  expect(await discover('owner', request)).toMatchObject({ status: 'ok', source: 'running' })
  expect(read).toHaveBeenCalledTimes(1)
})
