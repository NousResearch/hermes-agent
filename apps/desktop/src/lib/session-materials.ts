import type { ChatMessage, ChatMessagePart } from '@/lib/chat-messages/types'
import type { ContextBreakdown, ContextFileSource, UsageStats } from '@/types/hermes'

export type FileOpKind = 'read' | 'edited' | 'created' | 'searched'

export interface TouchedFileMaterial {
  path: string
  name: string
  ops: FileOpKind[]
  calls: number
  lastTimestamp?: number
}

export interface WebMaterial {
  kind: 'url' | 'search'
  value: string
  label: string
  host?: string
  calls: number
  lastTimestamp?: number
}

export interface SkillMaterial {
  name: string
  action: 'viewed' | 'managed'
  calls: number
  lastTimestamp?: number
}

export interface ShellMaterial {
  /** Collapsed, truncated display preview. */
  command: string
  /** Full, untruncated command as the agent ran it (what Copy must put on the clipboard). */
  rawCommand: string
  calls: number
  hasError: boolean
  interrupted: boolean
  lastTimestamp?: number
}

export interface ToolUsageStat {
  name: string
  calls: number
  errors: number
  interrupted: number
  inFlight: number
}

export interface MediaMaterial {
  id: string
  kind: 'image' | 'file'
  label: string
  /** `remote` = http(s) URL (open externally, never in the preview webview); `local` = filesystem path. */
  origin: 'local' | 'remote'
  value: string
  timestamp?: number
}

export interface SessionMaterialsSummary {
  turns: number
  assistantReplies: number
  totalToolCalls: number
  failedToolCalls: number
  files: TouchedFileMaterial[]
  web: WebMaterial[]
  skills: SkillMaterial[]
  shell: ShellMaterial[]
  tools: ToolUsageStat[]
  media: MediaMaterial[]
}

const FILE_OP_ORDER: readonly FileOpKind[] = ['created', 'edited', 'read', 'searched']
const SHELL_PREVIEW_MAX = 160
const WRAPPER_TOOL = 'tool_call'

type Args = Record<string, unknown>

interface ToolCall {
  name: string
  args: Args
  isError: boolean
  interrupted: boolean
  inFlight: boolean
  timestamp?: number
}

interface Accumulator {
  files: Map<string, TouchedFileMaterial>
  web: Map<string, WebMaterial>
  skills: Map<string, SkillMaterial>
  shell: Map<string, ShellMaterial>
  media: Map<string, MediaMaterial>
}

type ToolHandler = (acc: Accumulator, call: ToolCall) => void

const isRecord = (value: unknown): value is Args => !!value && typeof value === 'object' && !Array.isArray(value)

const str = (value: unknown): string => (typeof value === 'string' ? value.trim() : '')

const latest = (a?: number, b?: number): number | undefined =>
  a === undefined ? b : b === undefined ? a : Math.max(a, b)

function parseArgs(value: unknown): Args {
  if (isRecord(value)) {
    return value
  }

  if (typeof value === 'string' && value.trim()) {
    try {
      const parsed: unknown = JSON.parse(value)

      return isRecord(parsed) ? parsed : {}
    } catch {
      return {}
    }
  }

  return {}
}

function partArgs(part: { args?: unknown; argsText?: string }): Args {
  const direct = parseArgs(part.args)

  return Object.keys(direct).length ? direct : parseArgs(part.argsText)
}

const baseName = (path: string) =>
  path
    .replace(/[\\/]+$/, '')
    .split(/[\\/]/)
    .pop() || path

/** Strict http(s) URL: anything else (javascript:, data:, file:, ...) is not a web material. */
function safeHttpUrl(raw: unknown): URL | null {
  const text = str(raw)

  if (!text) {
    return null
  }

  try {
    const url = new URL(text)

    return url.protocol === 'http:' || url.protocol === 'https:' ? url : null
  } catch {
    return null
  }
}

const collapse = (text: string, max: number) => {
  const flat = text.replace(/\s+/g, ' ').trim()

  return flat.length > max ? `${flat.slice(0, max - 1)}…` : flat
}

function touchFile(acc: Accumulator, rawPath: unknown, op: FileOpKind, timestamp?: number) {
  const path = canonicalizeMediaValue(str(rawPath))

  if (!path || (op === 'searched' && path === '.') || mediaOrigin(path) !== 'local') {
    return
  }

  const key = path.replace(/\\/g, '/').replace(/\/+$/, '') || path
  const prev = acc.files.get(key)

  acc.files.set(key, {
    path,
    name: baseName(path),
    ops: prev?.ops.includes(op) ? prev.ops : [...(prev?.ops ?? []), op],
    calls: (prev?.calls ?? 0) + 1,
    lastTimestamp: latest(prev?.lastTimestamp, timestamp)
  })
}

const fileHandler =
  (op: FileOpKind): ToolHandler =>
  (acc, call) =>
    touchFile(acc, call.args.path, op, call.timestamp)

function touchWeb(
  acc: Accumulator,
  kind: WebMaterial['kind'],
  value: string,
  label: string,
  host: string | undefined,
  timestamp?: number
) {
  const key = `${kind}:${value}`
  const prev = acc.web.get(key)

  acc.web.set(key, {
    kind,
    value,
    label,
    ...(host ? { host } : {}),
    calls: (prev?.calls ?? 0) + 1,
    lastTimestamp: latest(prev?.lastTimestamp, timestamp)
  })
}

function touchSkill(acc: Accumulator, name: unknown, action: SkillMaterial['action'], timestamp?: number) {
  const clean = str(name)

  if (!clean) {
    return
  }

  const key = `${action}:${clean.toLowerCase()}`
  const prev = acc.skills.get(key)

  acc.skills.set(key, {
    name: prev?.name ?? clean,
    action,
    calls: (prev?.calls ?? 0) + 1,
    lastTimestamp: latest(prev?.lastTimestamp, timestamp)
  })
}

const TOOL_HANDLER_TABLE: Record<string, ToolHandler> = {
  read_file: fileHandler('read'),
  patch: fileHandler('edited'),
  write_file: fileHandler('created'),
  search_files: fileHandler('searched'),
  web_extract: (acc, { args, timestamp }) => {
    const raw = [...(Array.isArray(args.urls) ? args.urls : []), args.url]

    for (const item of raw) {
      const url = safeHttpUrl(item)

      if (url) {
        touchWeb(acc, 'url', url.href, url.host + (url.pathname === '/' ? '' : url.pathname), url.host, timestamp)
      }
    }
  },
  web_search: (acc, { args, timestamp }) => {
    const query = collapse(str(args.query), SHELL_PREVIEW_MAX)

    if (query) {
      touchWeb(acc, 'search', query, query, undefined, timestamp)
    }
  },
  skill_view: (acc, { args, timestamp }) => touchSkill(acc, args.name, 'viewed', timestamp),
  skill_manage: (acc, { args, timestamp }) => {
    const ops = Array.isArray(args.operations) ? args.operations : []
    const names = ops.map(op => (isRecord(op) ? op.name : undefined))

    for (const name of [...names, args.name]) {
      touchSkill(acc, name, 'managed', timestamp)
    }
  },
  terminal: (acc, { args, isError, interrupted, timestamp }) => {
    const rawCommand = typeof args.command === 'string' ? args.command : ''
    const command = collapse(rawCommand, SHELL_PREVIEW_MAX)

    if (!command) {
      return
    }

    const prev = acc.shell.get(rawCommand)

    acc.shell.set(rawCommand, {
      command,
      rawCommand,
      calls: (prev?.calls ?? 0) + 1,
      hasError: (prev?.hasError ?? false) || isError,
      interrupted: (prev?.interrupted ?? false) || interrupted,
      lastTimestamp: latest(prev?.lastTimestamp, timestamp)
    })
  },
  vision_analyze: (acc, { args, timestamp }) => {
    const value = canonicalizeMediaValue(str(args.image_url))

    if (value) {
      addMedia(acc, 'image', value, timestamp)
    }
  }
}

// A Map, not the table itself: a tool named `__proto__` / `constructor` must never resolve inherited members.
const TOOL_HANDLERS = new Map<string, ToolHandler>(Object.entries(TOOL_HANDLER_TABLE))

const SCHEME = /^([a-z][a-z0-9+.-]*):/i
const WINDOWS_DRIVE = /^[a-z]:[\\/]/i

/** Strip whitespace and enclosing Markdown backticks so scheme checks see the exact same string
 *  that `localPreviewTarget` resolves. */
export function canonicalizeMediaValue(value: string): string {
  return value
    .trim()
    .replace(/^`+|`+$/g, '')
    .trim()
}

/** `remote` for http(s), `local` for a filesystem path or file: URL, null for any other scheme
 *  (javascript:, data:, vbscript:, ...), which is never a material. */
export function mediaOrigin(value: string): MediaMaterial['origin'] | null {
  const text = canonicalizeMediaValue(value)

  if (!text) {
    return null
  }

  if (WINDOWS_DRIVE.test(text)) {
    return 'local'
  }

  const scheme = SCHEME.exec(text)?.[1]?.toLowerCase()

  if (!scheme) {
    return 'local'
  }

  if (scheme === 'http' || scheme === 'https') {
    return safeHttpUrl(text) ? 'remote' : null
  }

  return scheme === 'file' ? 'local' : null
}

function addMedia(acc: Accumulator, kind: MediaMaterial['kind'], rawValue: string, timestamp?: number) {
  const value = canonicalizeMediaValue(rawValue)
  const origin = mediaOrigin(value)

  if (!origin) {
    return
  }

  const id = `${kind}:${value}`
  const prev = acc.media.get(id)

  acc.media.set(id, {
    id,
    kind,
    label: baseName(value.split(/[?#]/)[0] ?? value),
    origin,
    value,
    timestamp: latest(prev?.timestamp, timestamp)
  })
}

/** `@file:path` / `@image:path`, optionally with quotes or backticks around the path. */
function attachmentRef(ref: string): { kind: 'file' | 'image'; value: string } | null {
  const match = /^@(file|image):(.+)$/s.exec(ref.trim())
  const value = match?.[2]
    ?.trim()
    .replace(/^(["'`])(.*)\1$/s, '$2')
    .trim()

  return match && value ? { kind: match[1] as 'file' | 'image', value } : null
}

function toolCallsOf(part: ChatMessagePart): ToolCall[] {
  if (part.type !== 'tool-call') {
    return []
  }

  const timestamp = typeof part.timestamp === 'number' ? part.timestamp : undefined
  const interrupted = part.interrupted === true
  const isError = part.isError === true
  const inFlight = part.result === undefined && !interrupted
  const args = partArgs(part)
  const name = part.storedResultToolName || part.toolName

  if (part.toolName === WRAPPER_TOOL && Array.isArray(args.calls) && args.calls.length) {
    return args.calls.flatMap(inner => {
      const row = isRecord(inner) ? inner : null
      const innerName = str(row?.name)

      return row && innerName
        ? [{ name: innerName, args: parseArgs(row.arguments), isError, interrupted, inFlight, timestamp }]
        : []
    })
  }

  return [{ name, args, isError, interrupted, inFlight, timestamp }]
}

// Newest first, then busiest; untimed rows compare explicitly (-Infinity - -Infinity is NaN).
const recency = <T extends { calls: number; lastTimestamp?: number }>(rows: Iterable<T>): T[] =>
  [...rows].sort((a, b) => {
    const at = a.lastTimestamp ?? Number.NEGATIVE_INFINITY
    const bt = b.lastTimestamp ?? Number.NEGATIVE_INFINITY

    return at === bt ? b.calls - a.calls : bt > at ? 1 : -1
  })

export function extractSessionMaterials(messages: readonly ChatMessage[]): SessionMaterialsSummary {
  const acc: Accumulator = {
    files: new Map(),
    web: new Map(),
    skills: new Map(),
    shell: new Map(),
    media: new Map()
  }

  const tools = new Map<string, ToolUsageStat>()
  let turns = 0
  let assistantReplies = 0
  let totalToolCalls = 0
  let failedToolCalls = 0

  for (const message of messages) {
    if (message.role === 'user' && !message.hidden) {
      turns += 1
    }

    if (message.role === 'assistant' && !message.hidden && !message.interim) {
      assistantReplies += 1
    }

    for (const ref of message.attachmentRefs ?? []) {
      const parsed = attachmentRef(ref)

      if (!parsed) {
        continue
      }

      if (parsed.kind === 'image') {
        addMedia(acc, 'image', parsed.value, message.timestamp)
      } else {
        const origin = mediaOrigin(parsed.value)

        if (origin === 'remote') {
          addMedia(acc, 'file', parsed.value, message.timestamp)
        } else if (origin === 'local') {
          touchFile(acc, parsed.value, 'read', message.timestamp)
        }
      }
    }

    for (const part of message.parts) {
      for (const call of toolCallsOf(part)) {
        totalToolCalls += 1

        const stat = tools.get(call.name) ?? { name: call.name, calls: 0, errors: 0, interrupted: 0, inFlight: 0 }

        stat.calls += 1
        stat.errors += call.isError ? 1 : 0
        stat.interrupted += call.interrupted ? 1 : 0
        stat.inFlight += call.inFlight ? 1 : 0
        failedToolCalls += call.isError ? 1 : 0
        tools.set(call.name, stat)

        TOOL_HANDLERS.get(call.name)?.(acc, call)
      }
    }
  }

  const files = recency(
    [...acc.files.values()].map(file => ({
      ...file,
      ops: FILE_OP_ORDER.filter(op => file.ops.includes(op))
    }))
  )

  return {
    turns,
    assistantReplies,
    totalToolCalls,
    failedToolCalls,
    files,
    web: recency(acc.web.values()),
    skills: recency(acc.skills.values()),
    shell: recency(acc.shell.values()),
    tools: [...tools.values()].sort((a, b) => b.calls - a.calls || a.name.localeCompare(b.name)),
    media: [...acc.media.values()]
  }
}

// ---------------------------------------------------------------------------
// Context ledger
// ---------------------------------------------------------------------------

export type ContextLedgerGroup = 'conversation' | 'setup'

export interface ContextLedgerSegment {
  id: string
  label: string
  color: string
  tokens: number
  shareOfWindow: number
  shareOfUsed: number
  group: ContextLedgerGroup
}

export interface ContextLedgerSummary {
  used: number
  limit: number
  percent: number
  estimated: boolean
  compactionThresholdPercent: number
  freeTokens: number
  segments: ContextLedgerSegment[]
  conversationSegments: ContextLedgerSegment[]
  setupSegments: ContextLedgerSegment[]
  conversationTokens: number
  setupTokens: number
  cacheHitPct: number | null
  inputTokens: number
  outputTokens: number
  totalTokens: number
  apiCalls: number
  avgTps: number | null
  costUsd: number | null
  compressions: number
  contextFiles: ContextFileSource[]
}

const nonNegativeFinite = (value: unknown): number =>
  typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : 0

const nonNegativeFiniteOrNull = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null

const positiveFinite = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : null

const clampPercent = (value: number) => Math.max(0, Math.min(100, value))

const GROUP_BY_CATEGORY = new Map<string, ContextLedgerGroup>([['conversation', 'conversation']])

const ratio = (part: number, whole: number) => (whole > 0 ? part / whole : 0)

/** `compactionThresholdPercent` stays 0 (unknown): no authoritative threshold reaches the renderer. */
export function computeContextLedger(
  breakdown: ContextBreakdown | null,
  usage: UsageStats | null
): ContextLedgerSummary {
  const breakdownLimit = positiveFinite(breakdown?.context_max)

  let used: number
  let limit: number
  let estimated: boolean
  let percent: number

  const categories = (breakdown?.categories ?? [])
    .map(category => ({ category, tokens: nonNegativeFinite(category.tokens) }))
    .filter(({ category, tokens }) => (category.id === 'conversation' ? tokens >= 0 : tokens > 0))

  const categoryTotal = categories.reduce((sum, { tokens }) => sum + tokens, 0)
  const fallbackUsed = nonNegativeFinite(breakdown?.estimated_total) || categoryTotal

  // Mirrors the status bar's gauge: a breakdown that knows its window is the live reading
  // (post-/compress, Refresh); streamed usage only carries the gauge without one. When an
  // agentless breakdown still supplies category counts without a window limit, fall back to
  // the estimated category sum so the share bar stays proportional instead of showing 0 / 100%.
  if (breakdown && breakdownLimit) {
    limit = breakdownLimit
    used = nonNegativeFinite(breakdown.context_used) || fallbackUsed
    estimated = breakdown.context_estimated === true || !nonNegativeFinite(breakdown.context_used)
    percent = nonNegativeFinite(breakdown.context_percent) || (used / limit) * 100
  } else {
    const rawUsed = nonNegativeFinite(usage?.context_used) || nonNegativeFinite(breakdown?.context_used)

    used = rawUsed || fallbackUsed
    limit = nonNegativeFinite(usage?.context_max)
    estimated =
      usage?.context_estimated === true || breakdown?.context_estimated === true || (!rawUsed && fallbackUsed > 0)
    percent = nonNegativeFinite(usage?.context_percent) || (limit > 0 ? (used / limit) * 100 : 0)
  }

  const segments: ContextLedgerSegment[] = categories.map(({ category, tokens }) => ({
    id: category.id,
    label: category.label,
    color: category.color,
    tokens,
    shareOfWindow: ratio(tokens, limit),
    shareOfUsed: ratio(tokens, used || categoryTotal),
    group: GROUP_BY_CATEGORY.get(category.id) ?? 'setup'
  }))

  const conversationSegments = segments.filter(segment => segment.group === 'conversation')
  const setupSegments = segments.filter(segment => segment.group === 'setup')
  const sum = (rows: ContextLedgerSegment[]) => rows.reduce((total, row) => total + row.tokens, 0)

  return {
    used,
    limit,
    percent: clampPercent(percent),
    estimated,
    compactionThresholdPercent: 0,
    freeTokens: Math.max(0, limit - used),
    segments,
    conversationSegments,
    setupSegments,
    conversationTokens: sum(conversationSegments),
    setupTokens: sum(setupSegments),
    cacheHitPct: nonNegativeFiniteOrNull(usage?.cache_hit_pct),
    inputTokens: nonNegativeFinite(usage?.input),
    outputTokens: nonNegativeFinite(usage?.output),
    totalTokens: nonNegativeFinite(usage?.total),
    apiCalls: nonNegativeFinite(usage?.calls),
    avgTps: positiveFinite(usage?.avg_tps),
    costUsd: positiveFinite(usage?.cost_usd),
    compressions: nonNegativeFinite(usage?.compressions),
    contextFiles: breakdown?.context_files ?? []
  }
}
