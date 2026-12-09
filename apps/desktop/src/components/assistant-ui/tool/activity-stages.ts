import { connectorTitle, connectorToolName, toolLabels } from '@/lib/connector-tools'
import { brandFor, MCP_BRAND_ICONS } from '@/lib/mcp-brands'

import {
  buildToolView,
  isFileEditTool,
  parseMaybeObject,
  toolCallFailed,
  type ToolPart,
  type ToolStatus
} from './fallback-model'
import { detectMemoryActivity, isMemoryTool, type MemoryActivityInfo } from './memory-activity'
import type { ToolCallLike } from './run-summary'

type ActivityStage = 'delegate' | 'edit' | 'explore' | 'mcp' | 'memory' | 'research' | 'run' | 'skill' | 'tool'

export interface McpToolIdentity {
  action: string
  displayName: string
  kind: 'connector' | 'mcp'
  server: string
}

interface ActivityStageMeta {
  icon: string
  noun: [string, string]
  past: string
  present: string
  shortLabel: string
}

export const ACTIVITY_STAGE_META: Record<ActivityStage, ActivityStageMeta> = {
  delegate: {
    icon: 'organization',
    noun: ['agent', 'agents'],
    past: 'Delegated',
    present: 'Delegating',
    shortLabel: 'delegated'
  },
  edit: { icon: 'edit', noun: ['file', 'files'], past: 'Edited', present: 'Editing', shortLabel: 'edited' },
  explore: { icon: 'search', noun: ['file', 'files'], past: 'Explored', present: 'Exploring', shortLabel: 'explored' },
  mcp: { icon: 'plug', noun: ['action', 'actions'], past: 'Called', present: 'Calling', shortLabel: 'connected' },
  memory: { icon: 'brain', noun: ['memory', 'memories'], past: 'Updated', present: 'Updating', shortLabel: 'memory' },
  research: {
    icon: 'globe',
    noun: ['source', 'sources'],
    past: 'Researched',
    present: 'Researching',
    shortLabel: 'researched'
  },
  run: { icon: 'terminal', noun: ['command', 'commands'], past: 'Ran', present: 'Running', shortLabel: 'ran' },
  skill: { icon: 'book', noun: ['skill', 'skills'], past: 'Loaded', present: 'Loading', shortLabel: 'skills' },
  tool: { icon: 'tools', noun: ['tool', 'tools'], past: 'Used', present: 'Using', shortLabel: 'tools' }
}

const KNOWN_MCP_PREFIXES = [
  ...new Set([...Object.keys(MCP_BRAND_ICONS).map(prefix => prefix.replace(/-/g, '_')), 'google_docs'])
].sort((a, b) => b.length - a.length)

/**
 * Parse a tool call into a connector or MCP server identity when applicable.
 * Supports:
 * - `connectors__<slug>__<action>`
 * - `mcp__<server>__<action>` (double-underscore convention)
 * - `mcp_<server>_<action>` (Hermes MCP bridge prefix)
 * - bridged `toolLabels(args)` entries
 */
export function parseMcpToolIdentity(toolName: string, args?: unknown): McpToolIdentity | null {
  const connector = connectorToolName(toolName)

  if (connector) {
    return {
      action: connector.action,
      displayName: connectorTitle(connector.connector),
      kind: 'connector',
      server: connector.connector.toLowerCase()
    }
  }

  const doubleUnderscore = /^mcp__([a-z0-9_-]+)__(.+)$/i.exec(toolName)

  if (doubleUnderscore) {
    const server = doubleUnderscore[1]!.toLowerCase()
    const action = doubleUnderscore[2]!.replace(/_/g, ' ').trim()

    return {
      action,
      displayName: connectorTitle(server),
      kind: 'mcp',
      server
    }
  }

  if (/^mcp_/i.test(toolName)) {
    const rest = toolName.slice(4)
    const lowerRest = rest.toLowerCase()

    // Check known multi-word or brand server prefixes first (e.g. mcp_google_calendar_list_events).
    for (const prefix of KNOWN_MCP_PREFIXES) {
      if (lowerRest.startsWith(`${prefix}_`) && lowerRest.length > prefix.length + 1) {
        const server = prefix.replace(/_/g, '-')
        const action = rest
          .slice(prefix.length + 1)
          .replace(/_/g, ' ')
          .trim()
        const branded = brandFor(prefix)

        return {
          action,
          displayName: connectorTitle(branded ? prefix : server),
          kind: 'mcp',
          server: branded ? prefix : server
        }
      }
    }

    const firstSep = rest.indexOf('_')

    if (firstSep > 0 && firstSep < rest.length - 1) {
      const server = rest.slice(0, firstSep).toLowerCase()
      const action = rest
        .slice(firstSep + 1)
        .replace(/_/g, ' ')
        .trim()

      return {
        action,
        displayName: connectorTitle(server),
        kind: 'mcp',
        server
      }
    }

    if (rest) {
      const server = rest.toLowerCase()

      return {
        action: '',
        displayName: connectorTitle(server),
        kind: 'mcp',
        server
      }
    }
  }

  const labels = toolLabels(args as never)
  const firstLabel = labels.find(label => label.kind === 'connector' || label.kind === 'mcp')

  if (firstLabel) {
    const parsedFromLabel = parseMcpToolIdentity(firstLabel.name)

    if (parsedFromLabel) {
      return {
        ...parsedFromLabel,
        kind: firstLabel.kind === 'connector' ? 'connector' : parsedFromLabel.kind
      }
    }

    const server = firstLabel.name.toLowerCase()

    return {
      action: '',
      displayName: connectorTitle(server),
      kind: firstLabel.kind === 'connector' ? 'connector' : 'mcp',
      server
    }
  }

  return null
}

export function classifyToolStage(toolName: string, args?: unknown): ActivityStage {
  if (isMemoryTool(toolName)) {
    return 'memory'
  }

  if (parseMcpToolIdentity(toolName, args)) {
    return 'mcp'
  }

  if (isFileEditTool(toolName)) {
    return 'edit'
  }

  switch (toolName) {
    case 'read_file':
    case 'search_files':
    case 'list_files':
      return 'explore'
    case 'web_search':
    case 'web_extract':
    case 'session_search':
    case 'session_search_recall':
      return 'research'
    case 'terminal':
    case 'execute_code':
      return 'run'
    case 'skill_view':
    case 'skills_list':
    case 'skill_manage':
      return 'skill'
    case 'delegate_task':
      return 'delegate'
    default:
      if (toolName.startsWith('browser_')) {
        return 'research'
      }

      return 'tool'
  }
}

export interface ActivityStageGroup {
  endIndex: number
  failedCount: number
  icon: string
  live: boolean
  mcpIdentities?: readonly McpToolIdentity[]
  mcpIdentity?: McpToolIdentity
  stage: ActivityStage
  startIndex: number
  summary: string
  tools: readonly ToolCallLike[]
}

function stageGroupSummary(
  stage: ActivityStage,
  count: number,
  live: boolean,
  mcpIdentity?: McpToolIdentity,
  tools?: readonly ToolCallLike[]
): string {
  if (stage === 'mcp' && mcpIdentity) {
    const noun = count === 1 ? 'action' : 'actions'

    return live
      ? `${mcpIdentity.displayName} · running ${count} ${noun}`
      : `${mcpIdentity.displayName} · ${count} ${noun}`
  }

  if (stage === 'memory' && tools?.length) {
    const operations = tools.map(tool => detectMemoryActivity(resolveRawToolName(tool), tool.args)?.operation)
    const noun = count === 1 ? 'memory' : 'memories'

    if (operations.every(operation => operation === 'recall')) {
      return `${live ? 'Recalling' : 'Recalled'} ${count} ${noun}`
    }

    if (operations.every(operation => operation === 'reflect')) {
      return `${live ? 'Reflecting on' : 'Reflected on'} ${count} ${noun}`
    }

    if (operations.includes('recall') || operations.includes('reflect')) {
      return `Memory · ${live ? 'running ' : ''}${count} ${count === 1 ? 'action' : 'actions'}`
    }

    return `${live ? 'Updating' : 'Updated'} ${count} ${noun}`
  }

  const meta = ACTIVITY_STAGE_META[stage]
  const verb = live ? meta.present : meta.past
  const noun = meta.noun[count === 1 ? 0 : 1]

  return `${verb} ${count} ${noun}`
}

/**
 * Partition consecutive tool calls inside a run into semantic stage sub-groups.
 * Consecutive calls of the same stage merge into one group; singletons stay
 * length-1 so callers can render them flat without a redundant wrapper.
 */
export function groupConsecutiveStages(tools: readonly ToolCallLike[], runLive: boolean): ActivityStageGroup[] {
  const groups: {
    endIndex: number
    mcpByServer: Map<string, McpToolIdentity>
    stage: ActivityStage
    startIndex: number
    tools: ToolCallLike[]
  }[] = []

  tools.forEach((tool, index) => {
    const stage = classifyToolStage(tool.toolName, tool.args)
    const mcpIdentity = stage === 'mcp' ? (parseMcpToolIdentity(tool.toolName, tool.args) ?? undefined) : undefined
    const prev = groups.at(-1)
    const sameGroup = Boolean(prev && prev.stage === stage)

    if (sameGroup && prev) {
      prev.endIndex = index
      prev.tools.push(tool)

      if (mcpIdentity && !prev.mcpByServer.has(mcpIdentity.server)) {
        prev.mcpByServer.set(mcpIdentity.server, mcpIdentity)
      }
    } else {
      const mcpByServer = new Map<string, McpToolIdentity>()

      if (mcpIdentity) {
        mcpByServer.set(mcpIdentity.server, mcpIdentity)
      }

      groups.push({
        endIndex: index,
        mcpByServer,
        stage,
        startIndex: index,
        tools: [tool]
      })
    }
  })

  return groups.map((group, groupIndex) => {
    const isLast = groupIndex === groups.length - 1
    const hasPending = group.tools.some(tool => tool.result === undefined && tool.completedAt === undefined)
    const live = runLive && (hasPending || isLast)
    const failedCount = group.tools.filter(toolCallFailed).length
    const uniqueMcps = [...group.mcpByServer.values()]
    const singleMcp = uniqueMcps.length === 1 ? uniqueMcps[0] : undefined

    return {
      endIndex: group.endIndex,
      failedCount,
      icon: ACTIVITY_STAGE_META[group.stage].icon,
      live,
      mcpIdentities: uniqueMcps.length > 1 ? uniqueMcps : undefined,
      mcpIdentity: singleMcp,
      stage: group.stage,
      startIndex: group.startIndex,
      summary: stageGroupSummary(group.stage, group.tools.length, live, singleMcp, group.tools),
      tools: group.tools
    }
  })
}

interface TurnActivityPill {
  count: number
  label: string
  stage: ActivityStage
}

export interface TurnActivityOverview {
  failedCount: number
  hasSubgroups?: boolean
  pills: readonly TurnActivityPill[]
  thoughtCount?: number
  totalTools: number
}

const OVERVIEW_STAGE_ORDER: readonly ActivityStage[] = [
  'explore',
  'research',
  'edit',
  'run',
  'mcp',
  'memory',
  'skill',
  'delegate',
  'tool'
]

/** Compact category breakdown shown on the collapsed/expanded TurnWorkSummary header. */
export function summarizeTurnActivity(tools: readonly ToolCallLike[], thoughtCount = 0): TurnActivityOverview {
  const counts = new Map<ActivityStage, number>()
  let failedCount = 0

  for (const tool of tools) {
    const stage = classifyToolStage(tool.toolName, tool.args)
    counts.set(stage, (counts.get(stage) ?? 0) + 1)

    if (toolCallFailed(tool)) {
      failedCount += 1
    }
  }

  const pills: TurnActivityPill[] = []

  for (const stage of OVERVIEW_STAGE_ORDER) {
    const count = counts.get(stage) ?? 0

    if (count > 0) {
      pills.push({
        count,
        label: `${count} ${ACTIVITY_STAGE_META[stage].shortLabel}`,
        stage
      })
    }
  }

  const hasSubgroups = groupConsecutiveStages(tools, false).some(group => group.tools.length >= 2)

  return {
    failedCount,
    ...(hasSubgroups ? { hasSubgroups: true } : {}),
    pills,
    ...(thoughtCount > 0 ? { thoughtCount } : {}),
    totalTools: tools.length
  }
}

export function mergeTurnActivityOverviews(
  overviews: readonly TurnActivityOverview[]
): TurnActivityOverview | undefined {
  if (overviews.length === 0) {
    return undefined
  }

  const counts = new Map<ActivityStage, number>()
  let totalTools = 0
  let failedCount = 0
  let thoughtCount = 0
  let hasSubgroups = false

  for (const overview of overviews) {
    totalTools += overview.totalTools
    failedCount += overview.failedCount
    thoughtCount += overview.thoughtCount ?? 0
    hasSubgroups ||= Boolean(overview.hasSubgroups)

    for (const pill of overview.pills) {
      counts.set(pill.stage, (counts.get(pill.stage) ?? 0) + pill.count)
    }
  }

  const pills = OVERVIEW_STAGE_ORDER.flatMap(stage => {
    const count = counts.get(stage) ?? 0

    return count > 0 ? [{ count, label: `${count} ${ACTIVITY_STAGE_META[stage].shortLabel}`, stage }] : []
  })

  return {
    failedCount,
    ...(hasSubgroups ? { hasSubgroups: true } : {}),
    pills,
    ...(thoughtCount > 0 ? { thoughtCount } : {}),
    totalTools
  }
}

export type ActivityFilter = ActivityStage | 'failed' | 'thinking'

const CONTEXT_ARG_KEYS = [
  'id',
  'issue_id',
  'issue',
  'repo',
  'repository',
  'pattern',
  'query',
  'channel',
  'topic',
  'title',
  'name',
  'key',
  'path'
] as const

function trimInlineChip(raw: string, maxLen = 40): string {
  const singleLine = raw.replace(/\s+/g, ' ').trim()

  if (!singleLine) {
    return ''
  }

  return singleLine.length > maxLen ? `${singleLine.slice(0, maxLen - 1)}…` : singleLine
}

/**
 * Extract a concise, high-signal inline target chip (e.g. `INF-412`,
 * `decrux/infra`, `@cloudflare/sandbox`) when the tool's title doesn't already
 * display it.
 */
export function extractActivityRowContext(args: unknown, title: string, hasBadge: boolean): string | null {
  const record = parseMaybeObject(args)

  if (Object.keys(record).length === 0) {
    return null
  }
  const lowerTitle = title.toLowerCase()
  const isGenericSearch = lowerTitle === 'searched files' || lowerTitle === 'search files' || lowerTitle === 'searched'

  if (!hasBadge && !isGenericSearch) {
    return null
  }

  for (const key of CONTEXT_ARG_KEYS) {
    const val = record[key]

    if (typeof val !== 'string') {
      continue
    }

    const chip = trimInlineChip(val, 36)

    if (!chip || lowerTitle.includes(chip.toLowerCase())) {
      continue
    }

    return chip
  }

  return null
}

/** Extract a concise single-line error reason for collapsed failed tool rows. */
export function extractInlineErrorReason(result: unknown, errorText?: string): string | null {
  if (typeof errorText === 'string' && errorText.trim()) {
    return trimInlineChip(errorText.split('\n')[0] ?? '', 56) || null
  }

  let parsed: unknown = result

  if (typeof result === 'string') {
    const trimmed = result.trim()

    if (trimmed.startsWith('{')) {
      try {
        parsed = JSON.parse(trimmed)
      } catch {
        parsed = trimmed
      }
    }
  }

  if (parsed && typeof parsed === 'object') {
    const record = parsed as Record<string, unknown>

    for (const key of ['error', 'message', 'detail', 'stderr']) {
      if (typeof record[key] === 'string' && record[key].trim()) {
        return trimInlineChip(record[key].split('\n')[0] ?? '', 56) || null
      }
    }
  }

  if (typeof parsed === 'string' && parsed.trim()) {
    return trimInlineChip(parsed.split('\n')[0] ?? '', 56) || null
  }

  return null
}

type TimedToolCallLike = ToolCallLike & {
  completedAt?: number
  timestamp?: number
}

/** Elapsed seconds for a stage sub-group when its calls carry timestamps. */
export function stageGroupDurationS(tools: readonly TimedToolCallLike[]): number | undefined {
  let earliest: number | undefined
  let latest: number | undefined

  for (const tool of tools) {
    if (typeof tool.timestamp === 'number' && Number.isFinite(tool.timestamp)) {
      earliest = earliest === undefined ? tool.timestamp : Math.min(earliest, tool.timestamp)
    }

    const end =
      typeof tool.completedAt === 'number' && Number.isFinite(tool.completedAt) ? tool.completedAt : tool.timestamp

    if (typeof end === 'number' && Number.isFinite(end)) {
      latest = latest === undefined ? end : Math.max(latest, end)
    }
  }

  if (earliest === undefined || latest === undefined || latest <= earliest) {
    return undefined
  }

  const seconds = Math.round(latest - earliest)

  return seconds >= 1 ? seconds : undefined
}

/** Multi-token case-insensitive substring matcher for inline Activity Log search. */
export function matchesActivityQuery(query: string, fields: readonly (string | null | undefined)[]): boolean {
  const tokens = query.trim().toLowerCase().split(/\s+/).filter(Boolean)

  if (tokens.length === 0) {
    return true
  }

  const haystack = fields
    .filter((value): value is string => typeof value === 'string' && value.length > 0)
    .join(' ')
    .toLowerCase()

  return tokens.every(token => haystack.includes(token))
}

export function resolveRawToolName(part: { innerToolName?: string; toolName: string }): string {
  return part.innerToolName || part.toolName
}

export function formatToolEntryTitle(title: string, mcpIdentity: McpToolIdentity | null): string {
  if (!mcpIdentity?.action) {
    return title
  }

  const lower = title.toLowerCase()
  const serverToken = mcpIdentity.server.replace(/[-_]/g, ' ').toLowerCase()

  if (lower.startsWith('mcp ') || lower.startsWith(`connectors ${serverToken}`) || lower.startsWith(serverToken)) {
    const action = mcpIdentity.action.trim()

    return action ? action.charAt(0).toUpperCase() + action.slice(1) : title
  }

  return title
}

export function toolMatchesActivityFilter(
  stage: ActivityStage,
  status: ToolStatus,
  filter: ActivityFilter | null
): boolean {
  if (!filter) {
    return true
  }

  if (filter === 'thinking') {
    return false
  }

  return filter === 'failed' ? status === 'error' : stage === filter
}

export function toolMatchesActivitySearch(
  query: string,
  input: {
    args?: unknown
    mcpIdentity?: McpToolIdentity | null
    memoryActivity?: MemoryActivityInfo | null
    rawToolName: string
    result?: unknown
    stage: ActivityStage
    title: string
  }
): boolean {
  if (!query.trim()) {
    return true
  }

  const contextChip = extractActivityRowContext(
    input.args,
    input.title,
    Boolean(input.mcpIdentity || input.memoryActivity)
  )
  const errorReason = extractInlineErrorReason(input.result)
  const argPreview = Object.values(parseMaybeObject(input.args))
    .filter((value): value is string => typeof value === 'string')
    .join(' ')

  return matchesActivityQuery(query, [
    input.title,
    input.rawToolName,
    input.stage,
    ACTIVITY_STAGE_META[input.stage].past,
    ACTIVITY_STAGE_META[input.stage].shortLabel,
    input.mcpIdentity?.displayName,
    input.mcpIdentity?.action,
    input.memoryActivity?.provider,
    input.memoryActivity?.target,
    contextChip,
    errorReason,
    argPreview
  ])
}

export function stageGroupMatchesActivityControl(
  group: ActivityStageGroup,
  filter: ActivityFilter | null,
  query: string
): boolean {
  if (filter === 'thinking') {
    return false
  }

  if (filter === 'failed' && group.failedCount === 0) {
    return false
  }

  if (filter && filter !== 'failed' && group.stage !== filter) {
    return false
  }

  if (!query.trim()) {
    return true
  }

  return group.tools.some(tool => {
    const part = { ...tool, type: 'tool-call' } as ToolPart
    const rawToolName = resolveRawToolName(tool)
    const mcpIdentity = parseMcpToolIdentity(rawToolName, tool.args)
    const memoryActivity = detectMemoryActivity(rawToolName, tool.args)
    const view = buildToolView(part, '')

    return toolMatchesActivitySearch(query, {
      args: tool.args,
      mcpIdentity,
      memoryActivity,
      rawToolName,
      result: tool.result,
      stage: group.stage,
      title: formatToolEntryTitle(view.title, mcpIdentity)
    })
  })
}

export interface ActivityTraceStep {
  context?: string | null
  error?: string | null
  failed?: boolean
  provider?: string | null
  title: string
}

/** Build one markdown trace step directly from the message part, independent of mounted DOM state. */
export function buildActivityTraceStep(part: ToolPart): ActivityTraceStep {
  const rawToolName = resolveRawToolName(part)
  const mcpIdentity = parseMcpToolIdentity(rawToolName, part.args)
  const memoryActivity = detectMemoryActivity(rawToolName, part.args)
  const view = buildToolView(part, '')
  const title = formatToolEntryTitle(view.title, mcpIdentity)

  const memoryProvider = memoryActivity?.provider
    ? memoryActivity.target
      ? `${memoryActivity.provider} · ${memoryActivity.target}`
      : memoryActivity.provider
    : null

  return {
    context: extractActivityRowContext(part.args, title, Boolean(mcpIdentity || memoryActivity)),
    error: view.status === 'error' ? extractInlineErrorReason(part.result) : null,
    failed: view.status === 'error',
    provider: mcpIdentity?.displayName ?? memoryProvider,
    title
  }
}

/** Build a clean Markdown execution trace for copying from the Activity Log bar. */
export function buildActivityTraceMarkdown(
  durationS: number | undefined,
  overview: TurnActivityOverview | undefined,
  steps: readonly ActivityTraceStep[]
): string {
  const meta: string[] = []

  if (durationS !== undefined) {
    meta.push(`${durationS}s`)
  }

  if (overview?.totalTools) {
    meta.push(`${overview.totalTools} ${overview.totalTools === 1 ? 'step' : 'steps'}`)
  }

  if (overview && overview.failedCount > 0) {
    meta.push(`${overview.failedCount} failed`)
  }

  if (overview?.thoughtCount && overview.thoughtCount > 0) {
    meta.push(`${overview.thoughtCount} ${overview.thoughtCount === 1 ? 'thought' : 'thoughts'}`)
  }

  const header = meta.length > 0 ? `### Activity Log (${meta.join(' · ')})` : '### Activity Log'
  const lines = [header]

  if (overview && overview.pills.length > 0) {
    lines.push(`Stages: ${overview.pills.map(pill => pill.label).join(' · ')}`)
  }

  if (steps.length > 0) {
    lines.push('')

    for (const step of steps) {
      const failed = step.failed ?? Boolean(step.error)
      const statusMark = failed ? '[x]' : '[✓]'
      const extras = [
        step.context ? `\`${step.context}\`` : null,
        step.provider ? `(${step.provider})` : null,
        step.error ? `— Error: ${step.error}` : null
      ].filter(Boolean)

      lines.push(`- ${statusMark} ${step.title}${extras.length ? ` ${extras.join(' ')}` : ''}`)
    }
  }

  return lines.join('\n')
}
