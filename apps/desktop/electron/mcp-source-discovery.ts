import { spawn } from 'node:child_process'
import fs from 'node:fs/promises'
import path from 'node:path'
import { parseDocument, visit } from 'yaml'

import { openFileForIpc } from './hardening'

import type { LocalMcpSource, LocalMcpDiscoveryTarget, LocalMcpCandidate, LocalMcpPreview, ImportedMcpPolicy, LocalMcpDiscoveryResult } from './mcp-source-types'
export type { LocalMcpSource, LocalMcpDiscoveryTarget, LocalMcpCandidate, LocalMcpPreview, ImportedMcpPolicy, LocalMcpDiscoveryResult } from './mcp-source-types'

const MAX_CONFIG_BYTES = 256 * 1024
const MAX_ENTRIES = 128
const LABELS: Record<LocalMcpSource, string> = {
  cursor: 'Cursor', 'claude-desktop': 'Claude Desktop',
  'claude-code-export': 'Claude Code (selected JSON)', 'codex-export': 'Codex (selected TOML/JSON)',
  'hermes-profile-export': 'Hermes profile (selected YAML/JSON)',
  running: 'Running MCP processes (local listeners)',
  'advertised-manifest': 'Advertised local endpoints (unverified JSON)'
}

export function isSelectedMcpExport(source: LocalMcpSource): boolean {
  return source === 'claude-code-export' || source === 'codex-export' || source === 'hermes-profile-export' || source === 'advertised-manifest'
}
type SourceLocation = { root: string; parts: readonly string[] }

export function localMcpSourceLabel(source: LocalMcpSource): string {
  return LABELS[source]
}

function knownSource(value: unknown): value is LocalMcpSource {
  return value === 'cursor' || value === 'claude-desktop' || value === 'claude-code-export' || value === 'codex-export' || value === 'hermes-profile-export' || value === 'advertised-manifest' || value === 'running'
}

function record(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

function safeName(value: string) {
  return /^[\w.-]{1,80}$/.test(value) && !['__proto__', 'constructor', 'prototype'].includes(value)
}

// A public package coordinate is a constrained descriptor, not arbitrary argv,
// a local path, shell program, credential value or environment expansion.
const NPM_PACKAGE = /^(?:@[a-z0-9][a-z0-9._-]*\/)?[a-z0-9][a-z0-9._-]*(?:@[0-9a-z][0-9a-z.+-]*)?$/i
const PYPI_PACKAGE = /^[a-z0-9][a-z0-9._-]*(?:==[0-9][0-9a-z.+-]*)?$/i

function publicPackage(command: unknown, args: unknown): null | { command: string; args: string[] } {
  if (!Array.isArray(args) || args.some(arg => typeof arg !== 'string' || arg.length > 100)) return null

  if (command === 'npx' && args.length === 2 && ['-y', '--yes'].includes(args[0]) && NPM_PACKAGE.test(args[1])) {
    return { command, args: [args[0], args[1]] }
  }
  if (command === 'uvx' && args.length === 1 && PYPI_PACKAGE.test(args[0])) {
    return { command, args: [args[0]] }
  }
  return null
}

function localEndpoint(raw: unknown, transport?: unknown): null | { url: string; transport?: 'sse' } {
  if (typeof raw !== 'string' || raw.length > 200) return null
  try {
    const url = new URL(raw)
    // Only ordinary loopback endpoint descriptors. No DNS, probing, custom
    // path, query, embedded user info or secret-bearing URL components.
    if (
      !['http:', 'https:'].includes(url.protocol) ||
      !['localhost', '127.0.0.1', '[::1]'].includes(url.hostname) ||
      !['/', '/mcp', '/sse'].includes(url.pathname) ||
      url.username ||
      url.password ||
      url.search ||
      url.hash
    )
      return null
    return { url: url.toString(), ...(transport === 'sse' ? { transport: 'sse' as const } : {}) }
  } catch {
    return null
  }
}

// Codex filters are literal allow-then-deny. Hermes include wins, so subtract
// first. Reject Hermes glob metacharacters and normalized/ambiguous names.
const POLICY_FIELDS = ['enabled_tools', 'disabled_tools', 'startup_timeout_sec', 'tool_timeout_sec']
function literalNames(raw: unknown): string[] | null {
  if (!Array.isArray(raw) || raw.length > 128 || raw.some(name =>
    typeof name !== 'string' || name.length < 1 || name.length > 128 ||
    !/^[A-Za-z0-9_.-]+$/.test(name))) return null
  return [...new Set(raw)]
}
function importedPolicy(raw: Record<string, unknown>): ImportedMcpPolicy | null {
  const policy: ImportedMcpPolicy = {}
  const allow = 'enabled_tools' in raw ? literalNames(raw.enabled_tools) : undefined
  const deny = 'disabled_tools' in raw ? literalNames(raw.disabled_tools) : undefined
  if (allow === null || deny === null) return null
  if (allow !== undefined || deny !== undefined) {
    policy.tools = { resources: false, prompts: false }
    if (allow !== undefined) policy.tools.include = allow.filter(name => !deny?.includes(name))
    else if (deny !== undefined) policy.tools.exclude = deny
  }
  for (const [source, dest] of [['startup_timeout_sec', 'connect_timeout'], ['tool_timeout_sec', 'timeout']] as const) {
    if (!(source in raw)) continue
    const n = raw[source]
    if (typeof n !== 'number' || !Number.isFinite(n) || n <= 0 || n > 86400) return null
    policy[dest] = n
  }
  return policy
}

/** Pure extraction. No arbitrary fields (including env, headers, auth, cwd,
 * enabled/disabled, or unsupported tool permissions) leave the local trusted process. */
export function extractLocalMcpCandidates(text: string): LocalMcpPreview {
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch {
    return { candidates: [], skipped: 0 }
  }
  if (!record(parsed)) return { candidates: [], skipped: 0 }
  const wrapped = parsed.mcpServers ?? parsed.mcp_servers
  if (!record(wrapped)) return { candidates: [], skipped: 0 }
  const entries = Object.entries(wrapped)
  const candidates: LocalMcpCandidate[] = []
  for (const [name, raw] of entries.slice(0, MAX_ENTRIES)) {
    if (!safeName(name) || !record(raw)) continue
    const type = raw.transport ?? raw.type
    // Refuse rather than drop unrepresentable or authorization-related settings.
    if (raw.transport !== undefined && raw.type !== undefined && raw.transport !== raw.type) continue
    const policy = importedPolicy(raw)
    if (!policy) continue
    const fields = Object.keys(raw).filter(key => !POLICY_FIELDS.includes(key))
    const allowed =
      typeof raw.url === 'string'
        ? fields.every(key => ['url', 'type', 'transport'].includes(key)) &&
          (type === undefined || type === 'http' || type === 'sse') &&
          localEndpoint(raw.url, type)
        : fields.every(key => ['command', 'args', 'type', 'transport'].includes(key)) &&
          (type === undefined || type === 'stdio') &&
          publicPackage(raw.command, raw.args)
    if (allowed) candidates.push({ name, config: { ...allowed, ...policy } })
  }
  return { candidates, skipped: entries.length - candidates.length }
}

/** Explicitly selected Hermes config. Do not select or enumerate profiles on
 * behalf of the user. Match canonical source semantics, never lower its policy.
 * Imported utility settings are explicit because Hermes otherwise defaults to on. */
function canonicalHermesPolicy(raw: Record<string, unknown>): ImportedMcpPolicy | null {
  const policy: ImportedMcpPolicy = {}
  if ('tools' in raw) {
    if (!record(raw.tools)) return null
    const tools = raw.tools
    if (Object.keys(tools).some(key => !['include', 'exclude', 'resources', 'prompts'].includes(key))) return null
    const allow = 'include' in tools ? literalNames(tools.include) : undefined
    const deny = 'exclude' in tools ? literalNames(tools.exclude) : undefined
    if (allow === null || deny === null) return null
    // Hermes' canonical include wins; unlike Codex, never subtract deny.
    // Preserve source defaults and explicit flags, not a broader policy.
    if (('resources' in tools && typeof tools.resources !== 'boolean') ||
        ('prompts' in tools && typeof tools.prompts !== 'boolean')) return null
    policy.tools = { resources: tools.resources !== false, prompts: tools.prompts !== false }
    if (allow !== undefined) policy.tools.include = allow
    else if (deny !== undefined) policy.tools.exclude = deny
  }
  for (const key of ['connect_timeout', 'timeout'] as const) {
    if (!(key in raw)) continue
    const n = raw[key]
    if (typeof n !== 'number' || !Number.isFinite(n) || n <= 0 || n > 86400) return null
    policy[key] = n
  }
  return policy
}

export function previewHermesProfile(bytes: Buffer, format: 'json' | 'yaml'): LocalMcpPreview | null {
  if (bytes.length > MAX_CONFIG_BYTES) return null
  let parsed: unknown
  try {
    const text = bytes.toString('utf8')
    if (format === 'json') parsed = JSON.parse(text)
    else {
      const doc = parseDocument(text, { schema: 'core', uniqueKeys: true, merge: false })
      if (doc.errors.length || doc.warnings.length) return null
      // Never resolve aliases or tags, including in the unrelated config.
      let unsupported = false
      visit(doc, { Alias: () => { unsupported = true }, Node: (_key, node) => {
        if ('tag' in node && node.tag) unsupported = true
      } })
      if (unsupported) return null
      parsed = doc.toJS({ maxAliasCount: 0 })
    }
  } catch {
    return null
  }
  if (!record(parsed) || !record(parsed.mcp_servers)) return null
  const entries = Object.entries(parsed.mcp_servers)
  const candidates: LocalMcpCandidate[] = []
  for (const [name, raw] of entries.slice(0, MAX_ENTRIES)) {
    if (!safeName(name) || !record(raw)) continue
    const policy = canonicalHermesPolicy(raw)
    if (!policy) continue
    const fields = Object.keys(raw).filter(key => !['tools', 'timeout', 'connect_timeout'].includes(key))
    const allowed = typeof raw.url === 'string'
      ? fields.every(key => ['url', 'transport'].includes(key)) &&
        (raw.transport === undefined || raw.transport === 'http' || raw.transport === 'sse') && localEndpoint(raw.url, raw.transport)
      : fields.every(key => ['command', 'args', 'transport'].includes(key)) &&
        (raw.transport === undefined || raw.transport === 'stdio') && publicPackage(raw.command, raw.args)
    if (allowed) candidates.push({ name, config: { ...allowed, ...policy } })
  }
  return { candidates, skipped: entries.length - candidates.length }
}

/** User-selected producer manifest; metadata only. Never claims liveness,
 * performs network probes, or treats advertisement as permission to connect. */
export function previewAdvertisedManifest(bytes: Buffer): LocalMcpPreview | null {
  if (bytes.length > MAX_CONFIG_BYTES) return null
  try {
    const parsed: unknown = JSON.parse(bytes.toString('utf8'))
    if (!record(parsed) || parsed.kind !== 'mcp-local-advertisements-v1' || !record(parsed.endpoints)) return null
    if (Object.keys(parsed).some(key => key !== 'kind' && key !== 'endpoints')) return null
    const entries = Object.entries(parsed.endpoints)
    const candidates: LocalMcpCandidate[] = []
    for (const [name, raw] of entries.slice(0, MAX_ENTRIES)) {
      if (!safeName(name) || !record(raw) || Object.keys(raw).some(key => key !== 'url')) continue
      const endpoint = localEndpoint(raw.url)
      if (endpoint) candidates.push({ name, config: endpoint })
    }
    return { candidates, skipped: entries.length - candidates.length }
  } catch {
    return null
  }
}

export function sourceLocation(
  source: LocalMcpSource,
  platform: NodeJS.Platform,
  dirs: { home: string; appData: string }
): SourceLocation | null {
  if (source === 'cursor') return { root: dirs.home, parts: ['.cursor', 'mcp.json'] }
  if (source === 'claude-desktop' && (platform === 'darwin' || platform === 'win32')) {
    return { root: dirs.appData, parts: ['Claude', 'claude_desktop_config.json'] }
  }
  return null
}

/** The fixed, dedicated file only. Reject symlinks, hard links and network
 * shares through the existing read safety gate; bound all bytes read. */
export async function readLocalMcpSource(
  location: SourceLocation,
  decode: (bytes: Buffer) => LocalMcpPreview | null | Promise<LocalMcpPreview | null> = bytes =>
    extractLocalMcpCandidates(bytes.toString('utf8'))
): Promise<LocalMcpPreview | null> {
  try {
    // Refuse UNC roots before any filesystem operation. The existing opener
    // also refuses automatic reads of network shares and protected files.
    if (/^[\\/]{2}/.test(location.root)) return null
    const root = await fs.realpath(location.root)
    if (/^[\\/]{2}/.test(root)) return null
    const expected = path.join(root, ...location.parts)
    if ((await fs.realpath(expected)) !== expected) return null
    const stat = await fs.lstat(expected)
    if (!stat.isFile() || stat.nlink !== 1 || stat.size > MAX_CONFIG_BYTES) return null
    const { handle, size } = await openFileForIpc(expected, {
      automatic: true,
      blockSensitive: true,
      maxBytes: MAX_CONFIG_BYTES,
      purpose: 'MCP configuration preview'
    })
    try {
      const current = await handle.stat()
      if (
        current.nlink !== 1 ||
        (process.platform !== 'win32' && (current.dev !== stat.dev || current.ino !== stat.ino)) ||
        current.size !== stat.size ||
        current.mtimeMs !== stat.mtimeMs ||
        (await fs.realpath(expected)) !== expected
      )
        return null
      const bytes = Buffer.alloc(size)
      try {
        let read = 0
        while (read < size) {
          const part = await handle.read(bytes, read, size - read, read)
          if (!part.bytesRead) return null
          read += part.bytesRead
        }
        const after = await handle.stat()
        if (after.size !== size || after.mtimeMs !== current.mtimeMs) return null
        return await decode(bytes)
      } finally {
        bytes.fill(0)
      }
    } finally {
      await handle.close()
    }
  } catch {
    // The UI never receives raw paths, credential-bearing content or errors.
    return null
  }
}


// Fixed parser program for the application's own bundled native Python. It reads
// bytes from stdin, never receives a file path or invokes a command in the document.
// Filter before emitting, then validate the resulting candidates again in JS.
const TOML_MCP_PREVIEW = String.raw`
import json
import math
import re
import sys
import tomllib
from urllib.parse import urlsplit

def sanitized(name, raw):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", name) or name in {"__proto__", "constructor", "prototype"}:
        return None
    if not isinstance(raw, dict):
        return None
    policy = {}
    for key in ("enabled_tools", "disabled_tools"):
        if key not in raw:
            continue
        items = raw[key]
        if not isinstance(items, list) or len(items) > 128 or not all(isinstance(item, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", item) for item in items):
            return None
        policy[key] = items
    for key in ("startup_timeout_sec", "tool_timeout_sec"):
        if key not in raw:
            continue
        seconds = raw[key]
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < seconds <= 86400:
            return None
        policy[key] = seconds
    raw = {key: value for key, value in raw.items() if key not in policy}
    if "url" in raw:
        if set(raw) - {"url", "type", "transport"} or not isinstance(raw["url"], str):
            return None
        value = raw["url"]
        if not re.fullmatch(r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?(?:/|/mcp|/sse)?", value, re.ASCII):
            return None
        try:
            if urlsplit(value).port == 0:
                return None
        except ValueError:
            return None
        kind = raw.get("transport", raw.get("type", "http"))
        return {**raw, **policy} if kind in ("http", "sse") and raw.get("type", kind) == kind else None
    if set(raw) - {"command", "args", "type", "transport"}:
        return None
    if raw.get("type", "stdio") != "stdio" or raw.get("transport", "stdio") != "stdio":
        return None
    args = raw.get("args")
    if not isinstance(args, list) or not all(isinstance(a, str) and len(a) <= 100 for a in args):
        return None
    if raw.get("command") == "npx" and len(args) == 2 and args[0] in ("-y", "--yes") and re.fullmatch(r"(?:@[a-z0-9][a-z0-9._-]*/)?[a-z0-9][a-z0-9._-]*(?:@[0-9a-z][0-9a-z.+-]*)?", args[1], re.I | re.ASCII):
        return {**raw, **policy}
    if raw.get("command") == "uvx" and len(args) == 1 and re.fullmatch(r"[a-z0-9][a-z0-9._-]*(?:==[0-9][0-9a-z.+-]*)?", args[0], re.I | re.ASCII):
        return {**raw, **policy}
    return None

try:
    doc = tomllib.loads(sys.stdin.buffer.read(262145).decode("utf-8"))
    rows = doc.get("mcp_servers", {})
    if not isinstance(rows, dict):
        raise ValueError()
    clean = {}
    for name, cfg in list(rows.items())[:128]:
        candidate = sanitized(name, cfg)
        if candidate is not None:
            clean[name] = candidate
    print(json.dumps({"mcp_servers": clean, "skipped": len(rows) - len(clean)}))
except Exception:
    sys.exit(1)
`

export async function previewCodexToml(bytes: Buffer, bundledPython: string): Promise<LocalMcpPreview | null> {
  return runPreview(bytes, bundledPython, [TOML_MCP_PREVIEW], 3000)
}

export function previewRunningMcp(payload: { storePython: string; repoDir: string; sitePackages: string }, stillOwned: () => boolean) {
  const script = 'import sys,json; sys.path[:0]=sys.argv[1:]; from tools.mcp.running import preview; print(json.dumps(preview()))'
  return runPreview(Buffer.alloc(0), payload.storePython, [script, payload.repoDir, payload.sitePackages], 6000, stillOwned)
}

async function runPreview(bytes: Buffer, bundledPython: string, args: string[], timeout: number, stillOwned = () => true): Promise<LocalMcpPreview | null> {
  if (bytes.length > MAX_CONFIG_BYTES || !path.isAbsolute(bundledPython) || !stillOwned()) return null
  return new Promise(resolve => {
    const child = spawn(bundledPython, ['-I', '-B', '-S', '-c', ...args], {
      env: process.platform === 'win32' && process.env.SystemRoot ? { SystemRoot: process.env.SystemRoot } : {},
      stdio: ['pipe', 'pipe', 'ignore'],
      windowsHide: true
    })
    let done = false
    let size = 0
    const chunks: Buffer[] = []
    const finish = (result: LocalMcpPreview | null) => {
      if (done) return
      done = true
      clearTimeout(timer)
      clearInterval(checkOwner)
      resolve(stillOwned() ? result : null)
    }
    const timer = setTimeout(() => { child.kill(); finish(null) }, timeout)
    const checkOwner = setInterval(() => { if (!stillOwned()) { child.kill(); finish(null) } }, 200)
    child.on('error', () => finish(null))
    child.stdin.on('error', () => { child.kill(); finish(null) })
    child.stdout.on('data', (chunk: Buffer) => {
      size += chunk.length
      if (size > MAX_CONFIG_BYTES) { child.kill(); finish(null) }
      else chunks.push(chunk)
    })
    child.on('close', status => {
      if (done || status !== 0) { finish(null); return }
      try {
        const text = Buffer.concat(chunks).toString('utf8')
        const raw: unknown = JSON.parse(text)
        if (!record(raw) || !Number.isSafeInteger(raw.skipped) || (raw.skipped as number) < 0) {
          finish(null)
          return
        }
        const preview = extractLocalMcpCandidates(text)
        finish({ ...preview, skipped: preview.skipped + (raw.skipped as number) })
      } catch {
        finish(null)
      }
    })
    child.stdin.end(bytes)
  })
}

export interface LocalMcpDiscoveryDeps<Owner> {
  ownsTarget: (owner: Owner, target: LocalMcpDiscoveryTarget) => boolean
  consent: (owner: Owner, source: LocalMcpSource, target: LocalMcpDiscoveryTarget) => Promise<boolean>
  read: (source: LocalMcpSource, owner: Owner, stillOwned: () => boolean) => Promise<LocalMcpPreview | null>
}

/** Request-local native consent, no persistent grants or background scans. */
export function createLocalMcpDiscovery<Owner>(deps: LocalMcpDiscoveryDeps<Owner>) {
  const pending = new Set<Owner>()
  return async (owner: Owner, request: unknown): Promise<LocalMcpDiscoveryResult> => {
    if (!record(request) || !knownSource(request.source) || !record(request.target)) return { status: 'refused' }
    const source = request.source
    const { connectionId, profile } = request.target
    if (connectionId !== 'local' || typeof profile !== 'string' || !safeName(profile)) return { status: 'refused' }
    const target: LocalMcpDiscoveryTarget = { connectionId, profile }
    const stillOwned = () => {
      try {
        return deps.ownsTarget(owner, target)
      } catch {
        return false
      }
    }
    if (!stillOwned() || pending.has(owner)) return { status: 'refused' }
    pending.add(owner)
    try {
      if (!(await deps.consent(owner, source, target))) return { status: 'cancelled' }
      if (!stillOwned()) return { status: 'refused' }
      const preview = await deps.read(source, owner, stillOwned)
      if (!stillOwned()) return { status: 'refused' }
      if (preview === null) return { status: 'unavailable' }
      return { status: 'ok', source, ...preview }
    } catch {
      return { status: 'unavailable' }
    } finally {
      pending.delete(owner)
    }
  }
}
